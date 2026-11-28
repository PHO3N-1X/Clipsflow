# Whisper wheel provenance

This wheel was packaged locally from OpenAI's unmodified Python-only source.
The wheel contains Python code and tokenizer assets. Native dependencies are installed separately from platform wheels.

- Upstream release: https://pypi.org/project/openai-whisper/20250625/
- Source URL: https://files.pythonhosted.org/packages/35/8e/d36f8880bcf18ec026a55807d02fe4c7357da9f25aebd92f85178000c0dc/openai_whisper-20250625.tar.gz
- Source SHA-256: `37a91a3921809d9f44748ffc73c0a55c9f366c85a3ef5c2ae0cc09540432eb96`
- Wheel: `openai_whisper-20250625-py3-none-any.whl`
- Wheel SHA-256: `7f9db1bb1a9ff9b4ca4439f16c865d5166ae8d061ea3531af799624af35dc227`
- Build interpreter: Python 3.11.18, Intel macOS
- Build tools: setuptools 80.9.0, wheel 0.45.1
- License: MIT; the upstream license is included inside the wheel.

The build used a separate environment from the application:

```bash
python -m pip wheel --no-deps --no-build-isolation --no-index --wheel-dir wheels openai_whisper-20250625.tar.gz
```

The delivered wheel can be installed offline. Native dependencies and model
checkpoints are separate; `requirements.txt` refuses source distributions.
