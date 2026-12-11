#![cfg(feature = "tract")]

use std::path::Path;

use anyhow::{bail, Context, Result};
use ndarray::Array2;

#[path = "deep_filter/lib.rs"]
mod deep_filter;
#[cfg(feature = "python")]
mod python;

use deep_filter::tract::{DfParams, DfTract, ReduceMask, RuntimeParams};

/// Stateful enhancement of mono PCM audio with a DeepFilterNet3-compatible model.
pub struct Denoiser {
    model: DfTract,
    pending: Vec<f32>,
    samples_to_drop: usize,
    closed: bool,
}

impl Denoiser {
    /// Load a compatible ONNX model archive with the default streaming settings.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let runtime = RuntimeParams::new(1, 0.0, 100.0, -15.0, 35.0, 35.0, ReduceMask::NONE);
        Self::from_path_with_options(path.as_ref(), &runtime, true)
    }

    fn from_path_with_options(
        path: &Path,
        runtime: &RuntimeParams,
        compensate_delay: bool,
    ) -> Result<Self> {
        let params =
            DfParams::new(path.to_path_buf()).context("Could not load DeepFilterNet model")?;
        let model =
            DfTract::new(params, runtime).context("Could not initialize DeepFilterNet runtime")?;
        let samples_to_drop = if compensate_delay {
            model.fft_size - model.hop_size + model.lookahead * model.hop_size
        } else {
            0
        };
        Ok(Self {
            model,
            pending: Vec::new(),
            samples_to_drop,
            closed: false,
        })
    }

    /// Input and output sample rate in Hz.
    pub fn sample_rate(&self) -> usize {
        self.model.sr
    }

    /// Model hop size in samples.
    pub fn frame_length(&self) -> usize {
        self.model.hop_size
    }

    /// Process mono PCM samples at the model's sample rate, buffering partial frames.
    pub fn push(&mut self, audio: &[f32]) -> Result<Vec<f32>> {
        self.ensure_open()?;
        self.pending.extend_from_slice(audio);
        self.process_available_frames()
    }

    /// Process any buffered partial frame with zero padding and close the stream.
    pub fn finish(&mut self) -> Result<Vec<f32>> {
        if self.closed {
            return Ok(Vec::new());
        }
        let output = if self.pending.is_empty() {
            Vec::new()
        } else {
            let hop_size = self.model.hop_size;
            self.pending.resize(hop_size, 0.0);
            self.process_available_frames()?
        };
        self.close();
        Ok(output)
    }

    /// Discard pending audio and close the stream.
    pub fn close(&mut self) {
        self.pending.clear();
        self.closed = true;
    }

    fn ensure_open(&self) -> Result<()> {
        if self.closed {
            bail!("DeepFilterNetRealtime processor is closed");
        }
        Ok(())
    }

    fn process_available_frames(&mut self) -> Result<Vec<f32>> {
        let hop_size = self.model.hop_size;
        let mut output = Vec::new();
        while self.pending.len() >= hop_size {
            let frame: Vec<f32> = self.pending.drain(..hop_size).collect();
            let noisy = Array2::from_shape_vec((1, hop_size), frame)
                .context("Could not create DeepFilterNet input frame")?;
            let mut enhanced = Array2::<f32>::zeros((1, hop_size));
            self.model
                .process(noisy.view(), enhanced.view_mut())
                .context("DeepFilterNet frame processing failed")?;
            let mut frame_output = enhanced.into_raw_vec();
            if self.samples_to_drop > 0 {
                let drop = self.samples_to_drop.min(frame_output.len());
                frame_output.drain(..drop);
                self.samples_to_drop -= drop;
            }
            output.extend(frame_output);
        }
        Ok(output)
    }
}
