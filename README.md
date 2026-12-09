# DeepFilterNet-rs

Real-time speech enhancement in Python using the DeepFilterNet Rust runtime.
DeepFilterNet3 and Hush weights are included for offline use.

## Install

```bash
pip install deepfilternet-rs
```

Requires Python 3.10–3.12. Building from source also requires Rust.

## Python

```python
import numpy as np
from deepfilternet_rs import DeepFilterNet, Hush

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
deepfilternet input.wav output.wav
deepfilternet input.wav output.wav --model-path /path/to/hush-onnx.tar.gz
deepfilternet --help
```

The CLI requires FFmpeg and converts input to mono at the model's sample rate.

## Credits

The Rust runtime is based on [DeepFilterNet v0.5.6](https://github.com/Rikorose/DeepFilterNet/tree/v0.5.6).
The bundled Hush weights are distributed under Apache 2.0.
[Hush model](https://huggingface.co/weya-ai/hush) · [License](python/deepfilternet_rs/models/Hush-LICENSE)
