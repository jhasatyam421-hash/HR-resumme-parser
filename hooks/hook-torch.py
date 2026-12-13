"""Collect only the CPU inference parts of Torch needed by this application."""

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)


def _include_inference_module(module_name: str) -> bool:
    """Keep model-inference modules and skip unrelated training or accelerator trees."""
    included_prefixes = (
        "torch.nn",
        "torch.serialization",
        "torch.amp",
        "torch.backends",
        "torch.fx",
        "torch.utils.data",
        "torch.utils._pytree",
        "torch._dynamo.polyfills",
        "torch._C",
        "torch._tensor",
        "torch._utils",
    )
    excluded_prefixes = (
        "torch.backends.cuda",
        "torch.backends.cudnn",
        "torch.backends.mps",
        "torch.backends.xpu",
    )
    return module_name == "torch._dynamo" or (
        module_name.startswith(included_prefixes)
        and not module_name.startswith(excluded_prefixes)
    )


hiddenimports = collect_submodules("torch", filter=_include_inference_module)
datas = collect_data_files(
    "torch",
    excludes=[
        "**/*.h",
        "**/*.hpp",
        "**/*.cuh",
        "**/*.lib",
        "**/*.cpp",
        "**/*.pyi",
        "**/*.cmake",
    ],
)
binaries = collect_dynamic_libs("torch")
module_collection_mode = "pyz+py"
warn_on_missing_hiddenimports = False
