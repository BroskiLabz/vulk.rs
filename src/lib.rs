//! Model validation and request state for the vulk inference engine.
pub mod model;
pub mod request;

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
pub mod cuda;
