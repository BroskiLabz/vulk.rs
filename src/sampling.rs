//! Request-local sampling contract. The CPU implementation is a test oracle.
use crate::model::KvLayout;
use serde::Deserialize;
use thiserror::Error;

pub const MAX_TOP: usize = 20;
pub const MAX_BANNED: usize = 256;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GenerationConfig {
    #[serde(alias = "max_tokens", alias = "max_completion_tokens")]
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: Option<u64>,
    pub banned_tokens: Vec<u32>,
    pub stop: Vec<String>,
    pub logprobs: bool,
    pub top_logprobs: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.,
            top_k: None,
            top_p: 1.,
            repetition_penalty: 1.,
            frequency_penalty: 0.,
            presence_penalty: 0.,
            seed: None,
            banned_tokens: vec![],
            stop: vec![],
            logprobs: false,
            top_logprobs: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Error, PartialEq)]
#[error("{0}")]
pub struct SamplingError(pub &'static str);

impl GenerationConfig {
    pub fn validate(&self, legal: &[u8]) -> Result<(), SamplingError> {
        if !(1..=KvLayout::MAX_GENERATED).contains(&self.max_new_tokens) {
            return Err(SamplingError("invalid output length"));
        }
        if !(0.0..=2.).contains(&self.temperature)
            || (self.temperature != 0. && self.temperature < 1e-6)
        {
            return Err(SamplingError(
                "temperature must be zero or between 1e-6 and 2",
            ));
        }
        if !(self.top_p > 0. && self.top_p <= 1.)
            || self.top_k.is_some_and(|k| k == 0 || k > legal.len())
        {
            return Err(SamplingError("invalid top_k or top_p"));
        }
        if !(0.01..=100.).contains(&self.repetition_penalty)
            || !(-2.0..=2.).contains(&self.frequency_penalty)
            || !(-2.0..=2.).contains(&self.presence_penalty)
        {
            return Err(SamplingError("invalid penalty"));
        }
        if self.top_logprobs > MAX_TOP || (!self.logprobs && self.top_logprobs != 0) {
            return Err(SamplingError(
                "top_logprobs requires logprobs and must be at most 20",
            ));
        }
        if self.banned_tokens.len() > MAX_BANNED
            || self
                .banned_tokens
                .iter()
                .any(|&id| legal.get(id as usize) != Some(&1))
        {
            return Err(SamplingError("invalid banned token list"));
        }
        if self.stop.len() > 4 || self.stop.iter().any(|s| s.is_empty() || s.len() > 256) {
            return Err(SamplingError(
                "allow up to four nonempty stops of at most 256 bytes",
            ));
        }
        Ok(())
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn rank_limit(&self, vocab: usize) -> usize {
        if self.temperature == 0. && !self.logprobs {
            1
        } else {
            self.top_k.unwrap_or(vocab)
        }
    }
    pub(crate) fn fast(&self) -> bool {
        self.temperature == 0.
            && !self.logprobs
            && self.banned_tokens.is_empty()
            && !self.penalized()
    }
    pub(crate) fn penalized(&self) -> bool {
        self.repetition_penalty != 1. || self.frequency_penalty != 0. || self.presence_penalty != 0.
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Alternative {
    pub id: u32,
    pub logprob: f32,
}
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprob {
    pub id: u32,
    pub logprob: f32,
    pub top: Vec<Alternative>,
}

pub(crate) fn history_fits(prompt: usize, generated: usize, context: usize) -> bool {
    generated <= KvLayout::MAX_GENERATED
        && prompt.checked_add(generated).is_some_and(|n| n <= context)
}

/// Scores are normalized after filtering. Greedy scores use unit temperature
/// while the choice itself is always the first candidate.
pub fn reference(
    c: &GenerationConfig,
    logits: &[f32],
    legal: &[u8],
    prompt: &[u32],
    output: &[u32],
    draw: f32,
) -> Result<TokenLogprob, SamplingError> {
    c.validate(legal)?;
    if logits.len() != legal.len()
        || !(0.0..1.).contains(&draw)
        || !history_fits(prompt.len(), output.len(), KvLayout::MAX_CONTEXT)
        || prompt
            .iter()
            .chain(output)
            .any(|&i| legal.get(i as usize) != Some(&1))
    {
        return Err(SamplingError("invalid row or random draw"));
    }
    // Keep validation above, but avoid scanning the history for every logit.
    let prompt = if c.repetition_penalty == 1. {
        &[]
    } else {
        prompt
    };
    let output = if c.penalized() { output } else { &[] };
    let mut v = Vec::new();
    for (i, &x) in logits.iter().enumerate() {
        let id = i as u32;
        if legal[i] != 1 || c.banned_tokens.contains(&id) {
            continue;
        }
        if !x.is_finite() {
            return Err(SamplingError("nonfinite logit"));
        }
        let n = output.iter().filter(|&&t| t == id).count();
        let mut score = x;
        if n > 0 || prompt.contains(&id) {
            score = if x > 0. {
                x / c.repetition_penalty
            } else {
                x * c.repetition_penalty
            };
        }
        if n > 0 {
            score -= c.frequency_penalty * n as f32 + c.presence_penalty;
        }
        if !score.is_finite() {
            return Err(SamplingError("score overflow"));
        }
        v.push((id, score));
    }
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    v.truncate(c.top_k.unwrap_or(v.len()));
    let max = v.first().ok_or(SamplingError("no legal tokens"))?.1;
    let t = if c.temperature == 0. {
        1.
    } else {
        c.temperature
    } as f64;
    let diff = |x: f32| (f64::from(x) - f64::from(max)) / t;
    let weight = |x: f32| diff(x).exp();
    let total: f64 = v.iter().map(|p| weight(p.1)).sum();
    let mut sum = 0.;
    if c.top_p < 1. {
        for (i, &(_, x)) in v.iter().enumerate() {
            sum += weight(x);
            if sum >= total * f64::from(c.top_p) {
                v.truncate(i + 1);
                break;
            }
        }
    } else {
        sum = total;
    }
    let mut acc = 0.;
    let &(id, x) = v
        .iter()
        .find(|p| {
            acc += weight(p.1);
            acc > sum * f64::from(draw) || c.temperature == 0.
        })
        .ok_or(SamplingError("empty distribution"))?;
    let lp = |s| (diff(s) - sum.ln()) as f32;
    Ok(TokenLogprob {
        id,
        logprob: lp(x),
        top: v
            .iter()
            .take(c.top_logprobs)
            .map(|&(id, x)| Alternative { id, logprob: lp(x) })
            .collect(),
    })
}

pub(crate) struct Draws(Option<rand_chacha::ChaCha8Rng>);

impl Draws {
    pub fn new(c: &GenerationConfig) -> Result<Self, SamplingError> {
        use rand_core::{SeedableRng, TryRngCore};
        if c.temperature == 0. {
            return Ok(Self(None));
        }
        let seed = match c.seed {
            Some(s) => s,
            None => rand_core::OsRng
                .try_next_u64()
                .map_err(|_| SamplingError("randomness unavailable"))?,
        };
        Ok(Self(Some(rand_chacha::ChaCha8Rng::seed_from_u64(seed))))
    }
    // Index by committed length. Retrying a provisional step consumes no entropy.
    pub fn at(&mut self, pos: usize) -> f32 {
        self.draw(0, pos)
    }
    // Key unused speculative draws by the committed prefix and lane. A
    // discarded suffix cannot donate a draw to the next verification.
    #[cfg(feature = "cuda")]
    pub fn speculative(&mut self, start: usize, offset: usize, kind: u64) -> f32 {
        self.draw(1 + start as u64 * 3 + kind, offset)
    }
    fn draw(&mut self, stream: u64, pos: usize) -> f32 {
        use rand_core::RngCore;
        let Some(g) = &mut self.0 else { return 0. };
        if g.get_stream() != stream {
            g.set_stream(stream);
        }
        g.set_word_pos(pos as u128);
        (g.next_u32() >> 8) as f32 / 16777216.
    }
}
