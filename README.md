# HR Policy RAG & Resume Parser

A Windows desktop app for ranking resume PDFs and asking questions about HR
policy PDFs. It uses a PySide6 interface and keeps PDF processing and the FAISS
index on the local machine.

## Development setup

Use Python 3.13 on Windows. Create and activate a virtual environment, then
install the development dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

On Windows, install the prebuilt CPU `llama-cpp-python` wheel before the
requirements to avoid building it from source:

```powershell
python -m pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python -m pip install -r requirements-dev.txt
```

Install the spaCy English model and cache the sentence-transformers model once.
The app and packaging build use these models locally afterward:

```powershell
python -m spacy download en_core_web_sm
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

Run the desktop app from the repository root:

```powershell
python app.py
```

The app defaults to the local Ollama backend. Install and start Ollama, then
download the configured model (`qwen2.5:3b`), or change `LLM_BACKEND` in
`src/config.py` to `llama_cpp`. For llama.cpp, put a compatible GGUF model at
`models\model.gguf` before building; the spec includes it when present. GGUF
files are not included by default because they can be several gigabytes. The
executable will show a startup warning if the configured model is absent.

## Build the Windows executable

The build specification collects the cached `all-MiniLM-L6-v2` embedding model,
the installed spaCy model, and the runtime dependencies. Build from the
repository root after following the development setup:

```powershell
python -m PyInstaller --noconfirm build.spec
```

The default one-folder executable is `dist\HRAssistant\HRAssistant.exe`. Run
it from that folder and keep the entire folder together. Do not launch the
intermediate executable under `build\build`; it has no adjacent runtime DLLs.
To request the optional one-file build:

```powershell
$env:HRASSISTANT_ONEFILE = "1"
python -m PyInstaller --noconfirm --distpath . build.spec
Remove-Item Env:\HRASSISTANT_ONEFILE
```

This creates a standalone `HRAssistant.exe` in the repository root. It can be
copied and run from another folder; the first launch extracts its bundled
runtime files to a temporary directory. The one-folder build requires keeping
the `HRAssistant.exe` beside its `_internal` folder.

The one-folder build is approximately **1.3 GB** on the tested CPU setup,
primarily because it includes Torch, spaCy, and the embedding model. The first
build can take several minutes. No icon asset is included yet; the spec uses an
icon only if `assets\hr_assistant.ico` is present.

## Local data and models

- The embedding model and spaCy model are included in the build. For a build,
  the Hugging Face model must already be cached locally and the spaCy model
  must be installed in the build environment.
- A llama.cpp GGUF file is optional and is included only when
  `models\model.gguf` exists at build time. Keep it at the path configured by
  `LLAMA_CPP_MODEL_PATH` in `src/config.py`.
- The FAISS index, application log, and settings directory are stored under
  `%LOCALAPPDATA%\HRAssistant`, not beside the executable.
- Selected PDFs are read into memory and are not copied into the app's data
  directory.
