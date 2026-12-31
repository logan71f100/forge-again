def register(options_templates, options_section, OptionInfo):
    options_templates.update(options_section((None, "Forge Hidden options"), {
        "forge_unet_storage_dtype": OptionInfo('Automatic'),
        "forge_inference_memory": OptionInfo(1024),
        "forge_async_loading": OptionInfo('Async'),
        "forge_pin_shared_memory": OptionInfo('Shared'),
        "forge_preset": OptionInfo('sd'),
        "forge_additional_modules": OptionInfo([]),
    }))
    options_templates.update(options_section(('ui_alternatives', "UI alternatives", "ui"), {
        "forge_canvas_plain": OptionInfo(False, "ForgeCanvas: use plain background").needs_reload_ui(),
        "forge_canvas_toolbar_always": OptionInfo(False, "ForgeCanvas: toolbar always visible").needs_reload_ui(),
    }))
    options_templates.update(options_section(('system', "System", "ui"), {
        # Off by default: a log file that grows and that nobody reads until something breaks.
        "forge_client_forensics": OptionInfo(False, "Keep a copy of the console in a log file, for finding the cause of a problem"),
    }))
