use super::*;
use crate::model::{Message, ModelFamily};
use crate::sampling::GenerationConfig;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(untagged)]
enum Stops {
    One(String),
    Many(Vec<String>),
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Scores {
    Enabled(bool),
    Count(usize),
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Input {
    model: String,
    messages: Option<Vec<Message>>,
    prompt: Option<String>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    n: Option<usize>,
    stop: Option<Stops>,
    logprobs: Option<Scores>,
    #[serde(flatten)]
    options: GenerationConfig,
}

impl Input {
    pub(super) fn prepare(
        mut self,
        chat: bool,
        model: &str,
        family: ModelFamily,
    ) -> Result<(String, GenerationConfig, bool, bool), ApiError> {
        if self.model != model {
            return Err(ApiError(StatusCode::NOT_FOUND, "unknown model"));
        }
        if self.n.unwrap_or(1) != 1 || (!self.stream && self.stream_options.is_some()) {
            return Err(BAD);
        }
        let prompt = match (chat, self.messages, self.prompt) {
            (true, Some(m), None) => family.render_chat(&m).map_err(|_| BAD)?,
            (false, None, Some(text)) if !text.is_empty() => text,
            _ => return Err(BAD),
        };
        self.options.stop = match self.stop {
            Some(Stops::One(s)) => vec![s],
            Some(Stops::Many(v)) => v,
            None => vec![],
        };
        match (chat, self.logprobs) {
            (_, None) => {}
            (true, Some(Scores::Enabled(b))) => self.options.logprobs = b,
            (false, Some(Scores::Count(k))) if self.options.top_logprobs == 0 => {
                self.options.logprobs = true;
                self.options.top_logprobs = k;
            }
            _ => return Err(BAD),
        }
        if self.options.logprobs
            && self
                .options
                .max_new_tokens
                .saturating_mul(self.options.top_logprobs.saturating_add(1))
                > 8192
        {
            return Err(ApiError(
                StatusCode::BAD_REQUEST,
                "logprobs cannot exceed 8192 token records",
            ));
        }
        Ok((
            prompt,
            self.options,
            self.stream,
            self.stream_options.is_some_and(|v| v.include_usage),
        ))
    }
}

pub(super) fn usage(g: &Generation) -> Value {
    let p = g.request.prompt().len();
    let n = g.request.output().len();
    json!({"prompt_tokens":p,"completion_tokens":n,"total_tokens":p+n})
}

pub(super) fn scores(
    client: &Client,
    g: &Generation,
    chat: bool,
    mut offset: usize,
    visible: Option<&str>,
) -> Result<Value, ApiError> {
    if g.logprobs.is_empty() {
        return Ok(Value::Null);
    }
    let bytes = |id| client.token_bytes(id).ok_or(INTERNAL);
    let mut content = Vec::new();
    let mut tokens = Vec::new();
    let mut lps = Vec::new();
    let mut all = Vec::new();
    let mut offsets = Vec::new();
    let mut remaining = visible.unwrap_or_default().as_bytes();
    for p in g
        .logprobs
        .iter()
        .take(g.logprobs.len() - usize::from(g.finish == Finish::Eos))
    {
        let raw = bytes(p.id)?;
        // Metadata must not reveal the rest of a token straddling a stop.
        if g.finish == Finish::Stop {
            let Some(rest) = remaining.strip_prefix(raw.as_slice()) else {
                break;
            };
            remaining = rest;
        }
        let token = String::from_utf8_lossy(&raw);
        if chat {
            let mut top = Vec::new();
            for alt in &p.top {
                let b = bytes(alt.id)?;
                top.push(
                    json!({"token":String::from_utf8_lossy(&b),"bytes":b,"logprob":alt.logprob}),
                );
            }
            content.push(json!({"token":token,"bytes":raw,"logprob":p.logprob,"top_logprobs":top}));
        } else {
            let mut top = serde_json::Map::new();
            for alt in &p.top {
                top.insert(
                    String::from_utf8_lossy(&bytes(alt.id)?).into_owned(),
                    json!(alt.logprob),
                );
            }
            offsets.push(offset);
            offset += raw.iter().filter(|&&b| b & 0xc0 != 0x80).count();
            tokens.push(token.into_owned());
            lps.push(p.logprob);
            all.push(top);
        }
    }
    Ok(if chat {
        json!({"content":content})
    } else {
        json!({"tokens":tokens,"token_logprobs":lps,"top_logprobs":all,"text_offset":offsets})
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn accepts_only_supported_contract() {
        let raw = json!({"model":"m","prompt":"abc","max_tokens":7,"logprobs":3,"temperature":0.7,"top_k":5,"stream":true,"stream_options":{"include_usage":true}});
        let (text, c, s, u) = serde_json::from_value::<Input>(raw.clone())
            .unwrap()
            .prepare(false, "m", ModelFamily::Qwen2)
            .unwrap();
        assert_eq!(text, "abc");
        assert_eq!((c.max_new_tokens, c.top_k, c.top_logprobs), (7, Some(5), 3));
        assert!(s && u && c.logprobs);
        for (key, bad) in [
            ("n", json!(2)),
            ("model", json!("other")),
            ("messages", json!([])),
            ("stream", json!(false)),
            ("prompt", json!("")),
            ("logprobs", json!(true)),
            ("max_tokens", json!(4096)),
        ] {
            let mut v = raw.clone();
            v[key] = bad;
            assert!(
                serde_json::from_value::<Input>(v)
                    .unwrap()
                    .prepare(false, "m", ModelFamily::Qwen2)
                    .is_err()
            );
        }
        let mut unknown = raw;
        unknown["scope"] = json!(3);
        assert!(serde_json::from_value::<Input>(unknown).is_err());
        let v = json!({"model":"m","messages":[{"role":"user","content":"hi"}],"stop":"END","max_completion_tokens":15});
        let (text, c, _, _) = serde_json::from_value::<Input>(v)
            .unwrap()
            .prepare(true, "m", ModelFamily::SmolLm2)
            .unwrap();
        assert!(text.contains("assistant named SmolLM"));
        assert_eq!(c.stop, ["END"]);
        assert_eq!(c.max_new_tokens, 15);
    }
}
