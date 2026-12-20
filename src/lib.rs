//! Qwen2.5 and SmolLM2 inference on CPU or CUDA, with paged batching on CUDA.
pub mod model;
pub mod request;

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
pub mod cuda;

pub mod cpu;
pub mod generation;

#[cfg(any(feature = "cuda", test))]
mod kv;

#[cfg(feature = "cuda")]
mod batch;

#[cfg(feature = "cuda")]
pub mod distributed;
#[cfg(feature = "cuda")]
pub mod engine;
pub mod sampling;

mod completion;

#[cfg(feature = "server")]
pub mod server;
