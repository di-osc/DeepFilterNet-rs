# Denoise.rs

Real-time speech denoising in Rust, with Python bindings.
DeepFilterNet3 and Hush weights are included for offline use.

## Install

```bash
pip install .
```

Install from a repository checkout with Python 3.10–3.12 and Rust.
The previous PyPI release is [deepfilternet-rs](https://pypi.org/project/deepfilternet-rs/),
which uses the `deepfilternet_rs` import and `deepfilternet` command.

## Python

```python
import numpy as np
from denoise_rs import DeepFilterNet, Hush

model = DeepFilterNet()  # 48 kHz, 480-sample hop
# model = Hush()        # 16 kHz, 160-sample hop

audio_chunk = np.zeros(model.frame_length * 4, dtype=np.float32)
enhanced_chunk = model.push(audio_chunk)
tail = model.finish()
```

- Pass each new chunk as a contiguous, one-dimensional `np.float32` array
  of mono PCM samples normalized to `[-1, 1]` at `model.sample_rate`.
- `push()` accepts any chunk size and returns the samples available so far.
  It can return an empty array while the model buffers input.
- Append the result of `finish()` after the last chunk. It processes any
  buffered partial frame and closes the stream. Output length may differ
  from input length. Call `close()` to discard pending audio.
- Both classes accept a `model_path` override for compatible ONNX
  `.tar.gz` bundles. `DeepFilterNetRealtime`, `process_chunk()`, and
  `finalize()` are still supported.

## CLI

```bash
denoise-rs input.wav output.wav
denoise-rs input.wav output.wav --model-path /path/to/hush-onnx.tar.gz
denoise-rs --help
```

The CLI requires FFmpeg and converts input to mono at the model's sample rate.

## Audio comparison

[Original (16 kHz)](examples/audio/original.wav) ·
[DeepFilterNet3 (48 kHz)](examples/audio/deepfilternet3.wav) ·
[Hush (16 kHz)](examples/audio/hush.wav)

Both outputs use the default model settings and retain pauses. The original
is Weya AI's [Hush demo recording](https://huggingface.co/weya-ai/hush/resolve/main/assets/audio/sample_00006_raw.wav).
The [Python example](examples/hush_denoise.py) feeds 100 ms chunks to `Hush.push()`.

```bash
denoise-rs examples/audio/original.wav deepfilternet3.wav
python examples/hush_denoise.py examples/audio/original.wav hush.wav
python examples/hush_denoise.py examples/audio/original.wav trimmed.wav --trim-silence
```

`--trim-silence` applies FFmpeg's level-based filter after enhancement.
It shortens long pauses below −45 dBFS to roughly 0.4 seconds.
The file example is adapted from [Hush's WAV demo](https://github.com/pulp-vision/Hush/blob/9f6414e91461a8f4bdf9840c0cdcdcb7da986339/deployment/examples/python/denoise_ctypes.py).

## Credits

The Rust runtime is based on [DeepFilterNet v0.5.6](https://github.com/Rikorose/DeepFilterNet/tree/v0.5.6).
The bundled Hush weights are distributed under Apache 2.0.
[Hush model](https://huggingface.co/weya-ai/hush) · [License](python/denoise_rs/models/Hush-LICENSE)
