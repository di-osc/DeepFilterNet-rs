use std::{path::Path, sync::Once};

use log::LevelFilter;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use crate::deep_filter::tract::{ReduceMask, RuntimeParams};
use crate::Denoiser;

static LOGGER_INIT: Once = Once::new();

fn to_py_err(err: anyhow::Error) -> PyErr {
    let details = err
        .chain()
        .map(|cause| cause.to_string())
        .collect::<Vec<_>>()
        .join(": ");
    PyRuntimeError::new_err(details)
}

#[pyclass(unsendable)]
struct DeepFilterNetRealtime(Denoiser);

#[pymethods]
impl DeepFilterNetRealtime {
    #[new]
    #[pyo3(signature = (
        model_path=None,
        atten_lim=100.0,
        log_level=None,
        compensate_delay=true,
        post_filter_beta=0.0,
        min_db_thresh=-15.0,
        max_db_erb_thresh=35.0,
        max_db_df_thresh=35.0
    ))]
    fn new(
        model_path: Option<String>,
        atten_lim: f32,
        log_level: Option<String>,
        compensate_delay: bool,
        post_filter_beta: f32,
        min_db_thresh: f32,
        max_db_erb_thresh: f32,
        max_db_df_thresh: f32,
    ) -> PyResult<Self> {
        init_logging(log_level.as_deref());
        if post_filter_beta < 0.0 {
            return Err(PyRuntimeError::new_err("post_filter_beta must be >= 0"));
        }
        let runtime = RuntimeParams::default_with_ch(1)
            .with_atten_lim(atten_lim)
            .with_thresholds(min_db_thresh, max_db_erb_thresh, max_db_df_thresh)
            .with_post_filter(post_filter_beta)
            .with_mask_reduce(ReduceMask::NONE);
        let path = model_path.ok_or_else(|| {
            PyRuntimeError::new_err(
                "No default model is embedded in the Rust extension; provide a model path",
            )
        })?;
        Denoiser::from_path_with_options(Path::new(&path), &runtime, compensate_delay)
            .map(Self)
            .map_err(to_py_err)
    }

    #[getter]
    fn sample_rate(&self) -> usize {
        self.0.sample_rate()
    }

    #[getter]
    fn frame_length(&self) -> usize {
        self.0.frame_length()
    }

    fn process_chunk<'py>(
        &mut self,
        py: Python<'py>,
        audio: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        self.0.ensure_open().map_err(to_py_err)?;
        let output = self.0.push(audio.as_slice()?).map_err(to_py_err)?;
        Ok(PyArray1::from_vec_bound(py, output))
    }

    fn finalize<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let output = self.0.finish().map_err(to_py_err)?;
        Ok(PyArray1::from_vec_bound(py, output))
    }

    fn close(&mut self) {
        self.0.close();
    }
}

fn init_logging(log_level: Option<&str>) {
    LOGGER_INIT.call_once(|| {
        let mut builder = env_logger::Builder::new();
        builder.filter_level(LevelFilter::Trace);
        builder.format_timestamp(None);
        let _ = builder.try_init();
    });
    log::set_max_level(parse_log_level(log_level));
}

fn parse_log_level(log_level: Option<&str>) -> LevelFilter {
    match log_level.unwrap_or("warn").to_ascii_lowercase().as_str() {
        "off" => LevelFilter::Off,
        "error" => LevelFilter::Error,
        "warn" | "warning" => LevelFilter::Warn,
        "info" => LevelFilter::Info,
        "debug" => LevelFilter::Debug,
        "trace" => LevelFilter::Trace,
        _ => LevelFilter::Warn,
    }
}

#[pymodule]
fn _native(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DeepFilterNetRealtime>()?;
    Ok(())
}
