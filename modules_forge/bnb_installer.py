import importlib.metadata

from modules.launch_utils import run_pip

# 0.51 carries the binaries for both PyTorch builds card_setup.py installs (CUDA 12.6 and CUDA 13)
target_bitsandbytes_version = '0.51.0'


def try_install_bnb():
    try:
        bitsandbytes_version = importlib.metadata.version('bitsandbytes')
    except Exception:
        bitsandbytes_version = None

    try:
        if bitsandbytes_version != target_bitsandbytes_version:
            run_pip(
                f"install -U bitsandbytes=={target_bitsandbytes_version}",
                f"bitsandbytes=={target_bitsandbytes_version}",
            )
    except Exception as e:
        print(f'Cannot install bitsandbytes. Skipped.')
