"""Leave a model's weights in system memory while it is on the card.

Moving a model off the card used to copy every weight back, although the card
never changes them: about half of the swap between the text model and the image
model that each new prompt needs. Here the system-memory weights are kept while
the card uses its own copy, so moving off is only putting them back.

A weight that was replaced meanwhile (a LoRA merged into it, a changed dtype) no
longer matches what was sent, and takes the normal way back.
"""
import psutil

# Keeping the copy costs as much system memory as the model takes on the card.
# Below this much free memory the old way is better than making Windows page.
KEEP_FREE_BYTES = 6 * 1024 * 1024 * 1024


def _weights(model):
    for module in model.modules():
        for name, p in module._parameters.items():
            if p is not None:
                yield module, name, p


def _address(t):
    return t.data_ptr(), t.dtype, tuple(t.data.shape), getattr(t, 'baked', None)


def before_loading(model):
    """The weights in system memory, to be passed to after_loading."""
    if psutil.virtual_memory().available < KEEP_FREE_BYTES:
        return {}
    # GGUF weights are rearranged once, right after the first load. What is in
    # system memory before that is not what the card will hold.
    if not getattr(model, 'gguf_baked', False) and any(getattr(p, 'gguf_cls', None) is not None for p in model.parameters()):
        return {}
    # bitsandbytes weights change their contents when they reach the card.
    return {(module, name): p.data for module, name, p in _weights(model)
            if p.device.type == 'cpu' and not hasattr(p, 'bnb_quantized')}


def after_loading(model, was_home):
    kept = getattr(model, 'home_copies', {})
    for module, name, p in _weights(model):
        if p.device.type != 'cpu' and (module, name) in was_home:
            kept[(module, name)] = (was_home[(module, name)], _address(p))
    model.home_copies = kept


def bring_home(model):
    """Put back every weight the card did not change. The caller moves the rest."""
    for (module, name), (data, sent) in getattr(model, 'home_copies', {}).items():
        p = module._parameters.get(name)
        if p is None or p.device.type == 'cpu' or _address(p) != sent:
            continue
        # The same Parameter gets its old data back, as torch's own .to() does,
        # so weights that two layers share stay shared.
        p.data = data
    forget(model)


def forget(model):
    model.home_copies = {}
