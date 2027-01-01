use std::path::PathBuf;

#[derive(serde::Deserialize)]
pub struct Case {
    pub prompt: String,
    pub ids: Vec<u32>,
    pub text: String,
}

pub fn case() -> (PathBuf, Case) {
    let root = std::env::var_os("VULK_MODELS").expect("set VULK_MODELS to the snapshot parent");
    let fixture = include_bytes!("../fixtures/reference/SmolLM2.json");
    (
        PathBuf::from(root).join("SmolLM2"),
        serde_json::from_slice(fixture).unwrap(),
    )
}
