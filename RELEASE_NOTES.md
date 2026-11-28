# ClipsFlow v1.0.0

ClipsFlow is an offline desktop studio for turning speech into editable captions. Once you install the dependencies and copy a Whisper checkpoint into `models/`, you can take a local video from transcription through export without an account, API key, or internet connection.

- Trim a clip and transcribe the selected range on CPU. Reels mode breaks speech into short phrases and can highlight each word as it is spoken.
- Edit caption text and timing while reviewing the preview. Save reusable Brand Kits with casing, colors, outlines, background boxes, and caption position.
- Export a 9:16 vertical or 1:1 square canvas, or keep the original display ratio for footage such as 16:9. The preview and renderer share a 720-pixel reference height for caption sizing, with ASS coordinates mapped to the output canvas.
- Save clip-relative timed text as UTF-8 SRT or burn styled captions into an MP4. Empty formatted captions trigger a warning and preserve existing exports.

## Platform notes

Use 64-bit Python 3.11 or 3.12. The clean installation and automated suite passed on Intel macOS 13.7.8 with Python 3.11.18. Native window, speaker, and file-dialog checks require a live desktop session. Apple Silicon, Windows, and Python 3.12 still need end-to-end verification.

For installation, local model provisioning, and the offline wheelhouse procedure, see the [README](README.md).
