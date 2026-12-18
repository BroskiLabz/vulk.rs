use std::{error::Error, fs, path::PathBuf};
use vulk::model::{Config, Message, Tokenizer, render_chat};

#[test]
fn multi_turn_render_matches_original_transformers_fixture() {
    let messages = [
        Message::System("Answer briefly.".into()),
        Message::User("What is 2 + 2?".into()),
        Message::Assistant("4".into()),
        Message::User("And 3 + 3?".into()),
    ];
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/reference/0.5B.json")).unwrap();
    assert_eq!(render_chat(&messages).unwrap(), fixture["cases"][0]["text"]);
    assert!(render_chat(&[]).is_err());
    assert!(render_chat(&messages[..1]).is_err());
    assert!(render_chat(&messages[2..]).is_err());
    assert!(render_chat(&[Message::User("a".into()), Message::User("b".into())]).is_err());
}

#[test]
#[ignore = "requires the two pinned tokenizer snapshots"]
fn streaming_decodes_complete_characters_once() -> Result<(), Box<dyn Error>> {
    for size in ["0.5B", "3B"] {
        let path = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let tok = Tokenizer::load(&path, &Config::load(&path)?)?;
        let mut held = false;
        for text in ["a  b\n\t", "नमस्ते 世界 🌍 e\u{301}", "🦀🙂🦋", "é", "�"]
        {
            let ids = tok.encode(text)?;
            let expected = tok.decode(&ids)?;
            let mut stream = tok.stream();
            let mut emitted = String::new();
            for &id in &ids {
                if let Some(part) = stream
                    .step(&[id])
                    .map_err(vulk::model::ModelError::Tokenizer)?
                {
                    emitted.push_str(&part);
                    assert!(
                        expected.starts_with(&emitted),
                        "{text:?} {ids:?} got {emitted:?}"
                    );
                } else {
                    held = true;
                }
            }

            if !expected.ends_with('�') {
                assert_eq!(emitted, expected);
            }
        }
        assert!(held);
    }
    Ok(())
}

#[test]
#[ignore = "requires the generated Transformers chat references"]
fn default_system_and_unicode_parity() -> Result<(), Box<dyn Error>> {
    for size in ["0.5B", "3B"] {
        let dir = PathBuf::from(std::env::var("VULK_MODELS")?).join(size);
        let path = PathBuf::from(std::env::var("VULK_REFERENCE")?);
        let tok = Tokenizer::load(&dir, &Config::load(&dir)?)?;
        let data: serde_json::Value =
            serde_json::from_slice(&fs::read(path.join(format!("decode-{size}.json")))?)?;
        for case in data["cases"].as_array().unwrap() {
            let messages: Vec<Message> = serde_json::from_value(case["messages"].clone())?;
            let text = render_chat(&messages)?;
            assert_eq!(text, case["text"]);
            assert_eq!(
                tok.encode(&text)?,
                serde_json::from_value::<Vec<u32>>(case["ids"].clone())?
            );
        }
    }
    Ok(())
}
