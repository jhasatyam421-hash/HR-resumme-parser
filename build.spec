# Build the one-folder app by default. Set HRASSISTANT_ONEFILE=1 for one-file output.

import os
from pathlib import Path

from huggingface_hub import snapshot_download
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)


PROJECT_ROOT = Path(SPECPATH).resolve()
APP_NAME = "HRAssistant"
ICON_PATH = PROJECT_ROOT / "assets" / "hr_assistant.ico"
ONE_FILE = os.environ.get("HRASSISTANT_ONEFILE") == "1"
EMBEDDING_REPOSITORY = "sentence-transformers/all-MiniLM-L6-v2"

embedding_model_directory = Path(
    snapshot_download(
        repo_id=EMBEDDING_REPOSITORY,
        local_files_only=True,
    )
)
if not embedding_model_directory.is_dir():
    raise FileNotFoundError(
        f"Cached embedding model '{EMBEDDING_REPOSITORY}' was not found."
    )

datas = []
for package in (
    "sentence_transformers",
    "transformers",
    "spacy",
    "en_core_web_sm",
    "faiss",
    "torch",
    "llama_cpp",
):
    datas.extend(collect_data_files(package))

for distribution in (
    "sentence-transformers",
    "spacy",
    "en-core-web-sm",
    "faiss-cpu",
    "torch",
    "llama-cpp-python",
):
    datas.extend(copy_metadata(distribution))

for model_file in embedding_model_directory.rglob("*"):
    if model_file.is_file():
        relative_directory = model_file.relative_to(embedding_model_directory).parent
        destination_directory = Path("models/all-MiniLM-L6-v2") / relative_directory
        datas.append((str(model_file), str(destination_directory)))

llama_model_file = PROJECT_ROOT / "models" / "model.gguf"
if llama_model_file.is_file():
    datas.append((str(llama_model_file), "models"))

hiddenimports = []
binaries = []
for package in (
    "sentence_transformers",
    "transformers",
    "spacy",
    "faiss",
    "torch",
    "llama_cpp",
):
    if package == "torch":
        # Limit explicit Torch imports to CPU inference modules and skip optional extras.
        hiddenimports.extend(
            collect_submodules(
                package,
                filter=lambda name: name.startswith(
                    (
                        "torch.nn",
                        "torch.serialization",
                        "torch.amp",
                        "torch.utils.data",
                        "torch.utils._pytree",
                    )
                ),
            )
        )
    else:
        hiddenimports.extend(collect_submodules(package))

for package in ("faiss", "torch", "llama_cpp"):
    binaries.extend(collect_dynamic_libs(package))

hiddenimports.extend(
    [
        "en_core_web_sm",
        "llama_cpp._utils",
        "llama_cpp.llama_cpp",
        "llama_cpp.llama_cpp_ext",
    ]
)

analysis = Analysis(
    [str(PROJECT_ROOT / "app.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[str(PROJECT_ROOT / "hooks")],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["streamlit"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(analysis.pure)

icon = str(ICON_PATH) if ICON_PATH.is_file() else None
if ONE_FILE:
    executable = EXE(
        pyz,
        analysis.scripts,
        analysis.binaries,
        analysis.datas,
        [],
        name=APP_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=icon,
    )
else:
    executable = EXE(
        pyz,
        analysis.scripts,
        [],
        exclude_binaries=True,
        name=APP_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=icon,
    )
    executable = COLLECT(
        executable,
        analysis.binaries,
        analysis.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name=APP_NAME,
    )
