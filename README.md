# ClipsFlow

ClipsFlow is an offline desktop caption editor for short-form video. Trim a clip, transcribe speech with Whisper on your CPU, edit the words and timing, then export a UTF-8 SRT or an MP4 with captions burned in. Once the packages and a checkpoint are on your machine, editing, transcription, preview, and export work offline. No account or API key is required.

## Requirements

- Use **64-bit Python 3.11 or 3.12** on macOS or Windows. Python 3.11 is the tested choice on Intel macOS. On Apple Silicon, use a native ARM64 interpreter.
- Choose a writable checkout. ClipsFlow stores Brand Kits in `brand_presets.json` beside the application and unpacks the macOS desktop client into `.runtime/`.
- The Flet desktop client and the FFmpeg executable come from prebuilt wheels. ClipsFlow adds the bundled FFmpeg to its process PATH for Whisper. A system `ffprobe` is optional. The bundled FFmpeg can inspect streams on its own.
- Automatic transcription needs a local Whisper checkpoint. Manual captioning, preview, and rendering work before you install a model.

## Install

Open a terminal in the checkout directory containing `main.py`. On macOS, create and activate the environment with:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
```

On Windows, use PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell restricts activation, use `.\.venv\Scripts\python.exe` for each `python` command below. For Python 3.12, substitute `python3.12` or `py -3.12` when creating the environment.

On a connected setup machine, install and check the full runtime:

```sh
python -m pip install -r requirements.txt
python -m pip check
```

The requirements include Flet Desktop, imageio-ffmpeg, and the bundled Python-only Whisper wheel. Pip installs native dependencies, including PyTorch, from wheels. If pip reports “No matching distribution”, check the interpreter version and architecture. For an editor-only installation, use `requirements-ui.txt`. The pinned Flet release provides native playback and a built-in audio fallback. The separate `flet-audio` package is optional. See the [Whisper wheel provenance and checksum](wheels/PROVENANCE.md).

### Install on a disconnected computer

On a connected computer with the **same OS, CPU architecture and Python minor version** as the target, run this from the project root:

```sh
python -m pip download --dest wheelhouse -r requirements.txt
```

Transfer the checkout and the populated `wheelhouse/` together. Create and activate a fresh environment on the target as above, then run:

```sh
python -m pip install --no-index --find-links ./wheelhouse -r requirements.txt
python -m pip check
```

### Add a model and launch

Copy an official Whisper checkpoint into `models/` under its published filename. Start with `models/tiny.pt` on Intel Macs. The model menu includes larger choices through Large-v3, and ClipsFlow verifies the selected file’s SHA-256 before loading it. Provision models once on a connected computer or transfer them from local storage. See the [supported models, filenames, and download links](MODEL_OPTIONS.md).

```sh
python main.py
```

After setup, you can also double-click **Launch ClipsFlow.command** on macOS or **Launch ClipsFlow.cmd** on Windows.

## Caption a clip

1. Choose a video under **Source Video**. Use **Open video by path** if the file dialog is unavailable. Set the start and end of the clip.
2. Pick a canvas. **Vertical** fits the source inside 1080×1920, **Square** uses 1080×1080, and **Original** preserves the source display aspect ratio, including 16:9 footage. ClipsFlow pads the frame to fit.
3. Choose a local model and **Generate captions**, or use **Add caption** to write your own. Reels mode splits speech into short phrases. You can adjust words per line and highlight the spoken word.
4. Review the trimmed clip with the preview transport, edit caption rows, and drag captions into position. Style controls use a 720-pixel reference height. Preview and export scale that geometry to the target canvas and use the same local fonts and subtitle renderer.
5. Save reusable styles as **Brand Kits**. Casing and punctuation cleanup apply at preview and export time, preserving the wording in the editor.
6. Choose **Export .srt** for timed text or **Render video** for a styled `<source>_captioned.mp4`. Both use clip-relative timestamps. Export an SRT to retain editable captions. Brand Kits store styling preferences.

## Verify the installation

From the project root, with the environment active:

```sh
python -m pip check
python -B -c "import flet, flet_desktop, imageio_ffmpeg, whisper, torch, main, ui"
python -B -m unittest discover -s tests -v
```

The suite uses Python’s standard library and creates temporary test media with bundled FFmpeg. It covers real exports, trim-boundary frames, preview geometry, edit and seek races, and concurrent preset saves. Tests run without a model download.

The release verification target is Intel macOS with Python 3.11. Before tagging for multiple platforms, exercise native playback with speakers, play/pause and scrubbing, text-field focus, save dialogs, and window close on a real desktop. Repeat installation and these checks on Apple Silicon, Windows, and Python 3.12.

## License

ClipsFlow is distributed under the [MIT License](LICENSE). Inter and JetBrains Mono are distributed under the [SIL Open Font License](assets/fonts/OFL.txt). The bundled Whisper wheel includes its upstream MIT license.
