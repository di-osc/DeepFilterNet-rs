# Denoise.rs

Real-time speech denoising with DeepFilterNet3 and Hush.

## Install

```sh
pip install voice-denoisers
cargo add denoise-rs
```

Python 3.10–3.12 is supported.
If you installed `speech-denoise-rs`, uninstall it before switching. Both
distributions provide the `denoise_rs` module.

## Python

```python
import numpy as np
from denoise_rs import DeepFilterNet, Hush

model = DeepFilterNet()  # 48 kHz. Use Hush() for 16 kHz.
chunk = np.zeros(model.frame_length * 4, dtype=np.float32)
audio = np.concatenate([model.push(chunk), model.finish()])
```

## Rust

Download a model archive to your project's working directory.
[DeepFilterNet3](https://github.com/di-osc/Denoise.rs/raw/main/python/denoise_rs/models/DeepFilterNet3_onnx.tar.gz) ·
[Hush](https://huggingface.co/weya-ai/hush/resolve/main/onnx/advanced_dfnet16k_model_best_onnx.tar.gz)

```rust
use denoise_rs::Denoiser;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = Denoiser::from_path("DeepFilterNet3_onnx.tar.gz")?;
    let chunk = vec![0.0_f32; model.frame_length() * 4];
    let mut audio = model.push(&chunk)?;
    audio.extend(model.finish()?);
    Ok(())
}
```

Both APIs accept mono `float32` PCM at the model's sample rate. Call `push`
for each chunk and append the output of `finish` at the end.

## File demo

```sh
denoise-rs examples/audio/original.wav enhanced.wav
python examples/hush_denoise.py examples/audio/original.wav trimmed.wav --trim-silence
```

Both file commands use FFmpeg. [Original](examples/audio/original.wav) ·
[DeepFilterNet3](examples/audio/deepfilternet3.wav) · [Hush](examples/audio/hush.wav)

DeepFilterNet runtime from [v0.5.6](https://github.com/Rikorose/DeepFilterNet/tree/v0.5.6).
[Hush demo and model](https://huggingface.co/weya-ai/hush) · [Hush license](python/denoise_rs/models/Hush-LICENSE)
