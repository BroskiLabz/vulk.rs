//! Run the same parity, placement and throughput tests on offline artifacts.
use std::{error::Error, fs, path::PathBuf};

pub fn selected(size: &str, precision: impl std::fmt::Display) -> Result<String, Box<dyn Error>> {
    let name = precision.to_string();
    if name == "fp16" || name == "mixed-int4-int8" || std::env::var_os("VULK_PACKED").is_none() {
        return Ok(name);
    }
    let reference = PathBuf::from(std::env::var("VULK_REFERENCE")?);
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(reference.join(format!("quality-{size}.json")))?)?;
    let group = report["measurements"][&name]["group"]
        .as_u64()
        .ok_or("missing packed group")?;
    Ok(if group == 128 {
        format!("packed-{name}")
    } else {
        format!("packed-{name}-g{group}")
    })
}

#[allow(dead_code)]
pub fn modes<T: Copy>(size: &str, uniform: [T; 3], mixed: T) -> impl Iterator<Item = T> {
    let include = size == "3B" && std::env::var_os("VULK_MIXED_REFERENCE").is_some();
    uniform.into_iter().chain(include.then_some(mixed))
}
