//! Qwen2.5 inference, paged KV storage and continuous batching on CUDA.
pub mod model;
pub mod request;

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
pub mod cuda;

#[cfg(feature = "cuda")]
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

#[cfg(any(feature = "cuda", test))]
mod completion;

#[cfg(feature = "server")]
pub mod server;
