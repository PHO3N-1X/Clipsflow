# Whisper model options

The menu supports Tiny, Base, Small, Medium, Turbo and Large-v3, plus English-only variants of Tiny through Medium. Large-v3 is the largest standard model. Accuracy depends on the recording and language; size is not a guarantee.

A fresh checkout starts with an empty model directory. The menu shows which checkpoints you have installed. The application never downloads models during transcription. Provision checkpoints once, then use them offline. Reselect the model after copying its file. Larger models need more memory and CPU time.

## Official checkpoints

- [Tiny · fastest](https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt) → `models/tiny.pt`
- [Tiny · English only](https://openaipublic.azureedge.net/main/whisper/models/d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03/tiny.en.pt) → `models/tiny.en.pt`
- [Base · balanced](https://openaipublic.azureedge.net/main/whisper/models/ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e/base.pt) → `models/base.pt`
- [Base · English only](https://openaipublic.azureedge.net/main/whisper/models/25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead/base.en.pt) → `models/base.en.pt`
- [Small · higher accuracy](https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt) → `models/small.pt`
- [Small · English only](https://openaipublic.azureedge.net/main/whisper/models/f953ad0fd29cacd07d5a9eda5624af0f6bcf2258be67c92b79389873d91e0872/small.en.pt) → `models/small.en.pt`
- [Medium · slower on CPU](https://openaipublic.azureedge.net/main/whisper/models/345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1/medium.pt) → `models/medium.pt`
- [Medium · English only](https://openaipublic.azureedge.net/main/whisper/models/d7440d1dc186f76616474e0ff0b3b6b879abc9d1a4926b7adfa41db2d497ab4f/medium.en.pt) → `models/medium.en.pt`
- [Turbo · optimized large model](https://openaipublic.azureedge.net/main/whisper/models/aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a/large-v3-turbo.pt) → `models/large-v3-turbo.pt`
- [Large-v3 · largest model](https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v3.pt) → `models/large-v3.pt`

Every checkpoint is SHA-256 verified before loading. All models run on CPU with fp16=False. Medium, Turbo, Large-v3 and English-only variants have not been inference-tested on this Mac.
