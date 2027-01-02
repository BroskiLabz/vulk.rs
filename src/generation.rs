//! Single-owner generation. A provisional step becomes visible only at Request::commit.
use crate::{
    completion::StopMatcher,
    cpu::CpuModel,
    model::{Config, KvLayout, Message, ModelError, Tokenizer, WeightPrecision},
    request::{Request, RequestError},
    sampling::{self, Draws, GenerationConfig, TokenLogprob},
};
#[cfg(feature = "cuda")]
use crate::{
    cuda::{Cuda, CudaError, Greedy},
    model::{ForwardError, Qwen2},
};
use serde::Deserialize;
use std::{
    fs, io,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum GenerationError {
    #[error("deployment: {0}")]
    Deployment(String),
    #[error(transparent)]
    Sampling(#[from] crate::sampling::SamplingError),
    #[error("replica queue full")]
    Overloaded,
    #[error("replica closed")]
    Closed,
    #[error("output consumer stalled")]
    Backpressure,
    #[error(transparent)]
    Model(#[from] ModelError),
    #[cfg(feature = "cuda")]
    #[error(transparent)]
    Forward(#[from] ForwardError),
    #[cfg(feature = "cuda")]
    #[error(transparent)]
    Cuda(#[from] CudaError),
    #[error(transparent)]
    Request(#[from] RequestError),
    #[error(
        "need a nonempty prompt and an output of 1 to 4096 tokens within {capacity} tokens (prompt {prompt}, output {limit})"
    )]
    Budget {
        capacity: usize,
        prompt: usize,
        limit: usize,
    },
    #[error("CUDA execution failed earlier, recreate this worker")]
    Unhealthy,
    #[error("stream output failed: {0}")]
    Output(#[source] io::Error),
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Finish {
    Eos,
    Length,
    Stop,
    Cancelled,
}

/// Committed IDs include a sampled EOS. The visible output excludes it.
#[derive(Debug)]
pub struct Generation {
    pub request: Request,
    pub finish: Finish,
    pub logprobs: Vec<crate::sampling::TokenLogprob>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stops {
    One(u32),
    Many(Vec<u32>),
}

#[derive(Deserialize)]
struct Settings {
    eos_token_id: Stops,
}

fn parse_stops(json: &[u8]) -> Result<Vec<u32>, ModelError> {
    Ok(
        match serde_json::from_slice::<Settings>(json)?.eos_token_id {
            Stops::One(id) => vec![id],
            Stops::Many(ids) => ids,
        },
    )
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn stop_ids(json: &[u8], primary: u32, legal: &[u8]) -> Result<Vec<u32>, ModelError> {
    validate_stops(parse_stops(json)?, primary, legal)
}

fn validate_stops(ids: Vec<u32>, primary: u32, legal: &[u8]) -> Result<Vec<u32>, ModelError> {
    if !ids.contains(&primary) || ids.iter().any(|&id| legal.get(id as usize) != Some(&1)) {
        return Err(ModelError::Config(
            "generation EOS IDs disagree with model/tokenizer",
        ));
    }
    Ok(ids)
}

fn read_stops(path: &Path, config: &Config) -> Result<Vec<u32>, ModelError> {
    match config.gguf_stops() {
        Some(ids) => Ok(ids.to_vec()),
        None => parse_stops(&fs::read(path.join("generation_config.json"))?),
    }
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn model_stops(
    path: &Path,
    config: &Config,
    legal: &[u8],
) -> Result<Vec<u32>, ModelError> {
    validate_stops(read_stops(path, config)?, config.eos_token_id(), legal)
}

struct Session {
    tokenizer: Tokenizer,
    legal: Vec<u8>,
    eos: Vec<u32>,
    capacity: usize,
    next_id: u64,
}

impl Session {
    fn load<M, E: Into<GenerationError>>(
        dir: &Path,
        config: Config,
        capacity: usize,
        open: impl FnOnce(Config) -> Result<M, E>,
    ) -> Result<(Self, M), GenerationError> {
        KvLayout::new(&config, capacity)?;
        let tokenizer = Tokenizer::load(dir, &config)?;
        let vocab = config.vocab_size();
        let primary = config.eos_token_id();
        let stops = read_stops(dir, &config)?;
        // Verify the checkpoint dimensions before allocating a model-sized mask.
        let model = open(config).map_err(Into::into)?;
        let legal = tokenizer.legal_ids(vocab);
        let eos = validate_stops(stops, primary, &legal)?;
        Ok((
            Self {
                tokenizer,
                legal,
                eos,
                capacity,
                next_id: 0,
            },
            model,
        ))
    }

    fn encode(&self, messages: &[Message]) -> Result<Vec<u32>, ModelError> {
        self.tokenizer
            .encode(&self.tokenizer.render_chat(messages)?)
    }

    fn request(&mut self, ids: Vec<u32>, limit: usize) -> Result<Request, GenerationError> {
        validate(&ids, limit, self.capacity, &self.legal)?;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or(RequestError::InvalidStep)?;
        Ok(Request::new(self.next_id, ids, 0)?)
    }
}

/// A generation worker exclusively borrows its model and cache for each call.
#[cfg(feature = "cuda")]
pub struct Generator<'gpu> {
    gpu: &'gpu Cuda,
    model: Qwen2<'gpu>,
    session: Session,
    picker: Greedy,
    healthy: bool,
}

/// Validate file metadata and storage options before creating a CUDA context.
/// A GGUF plan owns the handle that was used to validate the index.
#[cfg(feature = "cuda")]
pub struct GeneratorPlan<'a> {
    dir: &'a Path,
    config: Config,
    capacity: usize,
    precision: WeightPrecision,
    kv_precision: crate::model::KvPrecision,
}

#[cfg(feature = "cuda")]
impl<'a> GeneratorPlan<'a> {
    pub fn new(
        dir: &'a Path,
        capacity: usize,
        precision: WeightPrecision,
        kv_precision: crate::model::KvPrecision,
    ) -> Result<Self, GenerationError> {
        let config = Config::load(dir)?;
        config.check_storage(precision, kv_precision)?;
        KvLayout::with_precision(&config, capacity, kv_precision)?;
        Ok(Self {
            dir,
            config,
            capacity,
            precision,
            kv_precision,
        })
    }

    pub fn load(self, gpu: &Cuda) -> Result<Generator<'_>, GenerationError> {
        Generator::from_plan(gpu, self)
    }
}

#[cfg(feature = "cuda")]
impl<'gpu> Generator<'gpu> {
    pub fn load(gpu: &'gpu Cuda, dir: &Path, capacity: usize) -> Result<Self, GenerationError> {
        Self::load_with_precision(gpu, dir, capacity, WeightPrecision::Fp16)
    }

    pub fn load_with_precision(
        gpu: &'gpu Cuda,
        dir: &Path,
        capacity: usize,
        precision: WeightPrecision,
    ) -> Result<Self, GenerationError> {
        Self::load_with_kv(
            gpu,
            dir,
            capacity,
            precision,
            crate::model::KvPrecision::Fp16,
        )
    }

    pub fn load_with_kv(
        gpu: &'gpu Cuda,
        dir: &Path,
        capacity: usize,
        precision: WeightPrecision,
        kv_precision: crate::model::KvPrecision,
    ) -> Result<Self, GenerationError> {
        GeneratorPlan::new(dir, capacity, precision, kv_precision)?.load(gpu)
    }

    fn from_plan(gpu: &'gpu Cuda, plan: GeneratorPlan<'_>) -> Result<Self, GenerationError> {
        let GeneratorPlan {
            dir,
            config,
            capacity,
            precision,
            kv_precision,
        } = plan;
        let (session, model) = Session::load(dir, config, capacity, |config| {
            if kv_precision != crate::model::KvPrecision::Fp16 {
                let options = crate::engine::ExecutionOptions {
                    precision,
                    kv_precision,
                    ..Default::default()
                };
                let pages = capacity.div_ceil(crate::model::cache::BLOCK) as u32;
                return Qwen2::pooled(gpu, dir, config, capacity, (1, 1), Some(pages), options)
                    .map(|(model, _)| model);
            }
            Qwen2::open_with_precision(gpu, dir, config, Some(capacity), precision)
        })?;
        let picker = Greedy::new(gpu, &session.legal)?;
        Ok(Self {
            gpu,
            model,
            session,
            picker,
            healthy: true,
        })
    }

    /// Run one chat request. Cancellation is observed at step boundaries, including
    /// after device completion. The callback only receives committed, nonempty text.
    pub fn generate(
        &mut self,
        messages: &[Message],
        limit: usize,
        cancel: &AtomicBool,
        emit: impl FnMut(&str) -> io::Result<()>,
    ) -> Result<Generation, GenerationError> {
        self.generate_ids(self.session.encode(messages)?, limit, cancel, emit)
    }

    /// Lower-level entry point for an already formatted and tokenized prompt.
    pub fn generate_ids(
        &mut self,
        ids: Vec<u32>,
        limit: usize,
        cancel: &AtomicBool,
        emit: impl FnMut(&str) -> io::Result<()>,
    ) -> Result<Generation, GenerationError> {
        if !self.healthy {
            return Err(GenerationError::Unhealthy);
        }
        let mut request = self.session.request(ids, limit)?;
        let run = Run {
            tokenizer: &self.session.tokenizer,
            eos: &self.session.eos,
            limit,
            cancel,
            chunk: self.model.step_capacity(),
            stops: &[],
        };
        let finish = run.drive(
            &mut request,
            |input, r, score| {
                // A driver failure can be asynchronous. Do not reuse provisional
                // storage after a failed launch or synchronization.
                self.healthy = false;
                let next = match self.model.append(input, r.valid_kv(), score)? {
                    Some(logits) => Some(self.picker.select(self.gpu, logits)?),
                    None => {
                        self.gpu.stream().synchronize().map_err(CudaError::from)?;
                        None
                    }
                };
                self.healthy = true;
                Ok(next)
            },
            emit,
        )?;
        Ok(Generation {
            request,
            finish,
            logprobs: Vec::new(),
        })
    }
}

/// Sequential CPU decoding with request-local sampling and reusable KV storage.
pub struct CpuGenerator {
    session: Session,
    model: CpuModel,
}

impl CpuGenerator {
    pub fn load(
        dir: &Path,
        capacity: usize,
        precision: WeightPrecision,
    ) -> Result<Self, GenerationError> {
        Self::load_with_kv(dir, capacity, precision, crate::model::KvPrecision::Fp16)
    }

    /// Select cache storage independently of the projection weights.
    pub fn load_with_kv(
        dir: &Path,
        capacity: usize,
        precision: WeightPrecision,
        kv_precision: crate::model::KvPrecision,
    ) -> Result<Self, GenerationError> {
        let config = Config::load(dir)?;
        config.check_storage(precision, kv_precision)?;
        let (session, model) = Session::load(dir, config, capacity, |config| {
            CpuModel::open(dir, config, capacity, precision, kv_precision)
        })?;
        Ok(Self { session, model })
    }

    pub fn generate(
        &mut self,
        messages: &[Message],
        limit: usize,
        cancel: &AtomicBool,
        emit: impl FnMut(&str) -> io::Result<()>,
    ) -> Result<Generation, GenerationError> {
        self.generate_ids(self.session.encode(messages)?, limit, cancel, emit)
    }

    pub fn generate_ids(
        &mut self,
        ids: Vec<u32>,
        limit: usize,
        cancel: &AtomicBool,
        emit: impl FnMut(&str) -> io::Result<()>,
    ) -> Result<Generation, GenerationError> {
        self.generate_ids_with(
            ids,
            GenerationConfig {
                max_new_tokens: limit,
                ..Default::default()
            },
            cancel,
            emit,
        )
    }

    pub fn generate_with(
        &mut self,
        messages: &[Message],
        config: GenerationConfig,
        cancel: &AtomicBool,
        emit: impl FnMut(&str) -> io::Result<()>,
    ) -> Result<Generation, GenerationError> {
        self.generate_ids_with(self.session.encode(messages)?, config, cancel, emit)
    }

    pub fn generate_ids_with(
        &mut self,
        ids: Vec<u32>,
        config: GenerationConfig,
        cancel: &AtomicBool,
        emit: impl FnMut(&str) -> io::Result<()>,
    ) -> Result<Generation, GenerationError> {
        let limit = config.max_new_tokens;
        let mut request = self.session.request(ids, limit)?;
        let legal = &self.session.legal;
        config.validate(legal)?;
        let mut draws = Draws::new(&config)?;
        let mut logprobs = Vec::<TokenLogprob>::new();
        let run = Run {
            tokenizer: &self.session.tokenizer,
            eos: &self.session.eos,
            limit,
            cancel,
            chunk: 1,
            stops: &config.stop,
        };
        let finish = run.drive(
            &mut request,
            |input, r, score| {
                let logits = self.model.step(input[0], r.valid_kv(), score)?;
                if !score {
                    return Ok(None);
                }
                if config.fast() {
                    // First maximum wins ties, matching the CUDA greedy selector.
                    let mut best = None;
                    let mut peak = f32::NEG_INFINITY;
                    for (id, (&value, &allowed)) in logits.iter().zip(legal).enumerate() {
                        if allowed != 0 && value > peak {
                            peak = value;
                            best = Some(id as u32);
                        }
                    }
                    return Ok(best);
                }
                let row = sampling::reference(
                    &config,
                    logits,
                    legal,
                    r.prompt(),
                    r.output(),
                    draws.at(r.output().len()),
                )?;
                let id = row.id;
                if config.logprobs {
                    logprobs.push(row);
                }
                Ok(Some(id))
            },
            emit,
        )?;
        // A cancellation after execution discards the provisional sample.
        logprobs.truncate(request.output().len());
        Ok(Generation {
            request,
            finish,
            logprobs,
        })
    }
}

pub(crate) fn validate(
    ids: &[u32],
    limit: usize,
    capacity: usize,
    legal: &[u8],
) -> Result<(), GenerationError> {
    let prompt = ids.len();
    if prompt == 0
        || !(1..=KvLayout::MAX_GENERATED).contains(&limit)
        || prompt.checked_add(limit).is_none_or(|n| n > capacity)
    {
        return Err(GenerationError::Budget {
            capacity,
            prompt,
            limit,
        });
    }
    if ids.iter().any(|&id| legal.get(id as usize) != Some(&1)) {
        return Err(ModelError::Config("prompt ID absent from tokenizer").into());
    }
    Ok(())
}

pub(crate) fn stage(
    tokenizer: &Tokenizer,
    eos: &[u32],
    limit: usize,
    r: &Request,
    decoder: &mut tokenizers::DecodeStream,
    candidate: Option<u32>,
    staged: (&[u32], usize),
) -> Result<(Option<Finish>, String), ModelError> {
    let finish = candidate.and_then(|id| {
        if eos.contains(&id) {
            Some(Finish::Eos)
        } else if r.output().len() + staged.0.len() + 1 == limit {
            Some(Finish::Length)
        } else {
            None
        }
    });
    let text = match candidate {
        None => Ok(String::new()),
        Some(id) if finish.is_some() => {
            // Decode once at termination to reconcile an incomplete byte
            // sequence or a literal replacement character held by DecodeStream.
            let mut ids = r.output().to_vec();
            ids.extend_from_slice(staged.0);
            if finish != Some(Finish::Eos) {
                ids.push(id);
            }
            tokenizer.decode(&ids).and_then(|all| {
                all.get(r.visible_bytes() + staged.1..)
                    .map(str::to_owned)
                    .ok_or(ModelError::Config("invalid decoder prefix"))
            })
        }
        Some(id) => decoder
            .step(&[id])
            .map(Option::unwrap_or_default)
            .map_err(ModelError::Tokenizer),
    }?;
    Ok((finish, text))
}

struct Run<'a> {
    tokenizer: &'a Tokenizer,
    eos: &'a [u32],
    limit: usize,
    cancel: &'a AtomicBool,
    chunk: usize,
    stops: &'a [String],
}

impl Run<'_> {
    fn drive(
        &self,
        r: &mut Request,
        mut execute: impl FnMut(&[u32], &Request, bool) -> Result<Option<u32>, GenerationError>,
        mut emit: impl FnMut(&str) -> io::Result<()>,
    ) -> Result<Finish, GenerationError> {
        let mut decoder = self.tokenizer.stream();
        let mut matcher = StopMatcher::default();
        loop {
            if self.cancel.load(Ordering::Acquire) {
                r.cancel();
                return Ok(Finish::Cancelled);
            }
            let start = r.valid_kv();
            let remaining = r.remaining_prompt().len();
            let count = remaining.clamp(1, self.chunk);
            let score = remaining <= self.chunk;
            let ticket = r.begin(start as u64, count)?;
            let pending;
            let input = if remaining > 0 {
                &r.remaining_prompt()[..count]
            } else {
                pending = [r.pending_input().ok_or(RequestError::InvalidStep)?.1];
                &pending
            };
            let candidate = execute(input, r, score).inspect_err(|_| {
                r.fail(ticket);
            })?;
            if score != candidate.is_some() {
                r.fail(ticket);
                return Err(RequestError::InvalidResult.into());
            }
            let (finish, text) = stage(
                self.tokenizer,
                self.eos,
                self.limit,
                r,
                &mut decoder,
                candidate,
                (&[], 0),
            )
            .inspect_err(|_| {
                r.fail(ticket);
            })?;
            if self.cancel.load(Ordering::Acquire) {
                r.cancel();
                return Ok(Finish::Cancelled);
            }
            let (text, matched) = matcher.push(self.stops, text, finish.is_some());
            let finish = if matched { Some(Finish::Stop) } else { finish };
            if !r.commit(ticket, candidate.as_slice(), &text, finish.is_some())? {
                return Err(RequestError::InvalidStep.into());
            }
            if !text.is_empty() {
                emit(&text).map_err(|e| {
                    r.cancel();
                    GenerationError::Output(e)
                })?;
            }
            if let Some(reason) = finish {
                return Ok(reason);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::Status;

    #[test]
    #[ignore = "requires the pinned 0.5B tokenizer"]
    fn commit_only_completed_steps() -> Result<(), GenerationError> {
        let root = std::env::var_os("VULK_MODELS").expect("set VULK_MODELS");
        let path = Path::new(&root).join("0.5B");
        let tokenizer = Tokenizer::load(&path, &Config::load(&path)?)?;
        let cancel = AtomicBool::new(false);
        let run = Run {
            tokenizer: &tokenizer,
            eos: &[151643, 151645],
            limit: 2,
            cancel: &cancel,
            chunk: 256,
            stops: &[],
        };
        for &stop in run.eos {
            let mut request = Request::new(1, vec![7; 257], 0)?;
            let mut text = String::new();
            let finish = run.drive(
                &mut request,
                |input, r, score| match (r.valid_kv(), input, score) {
                    (0, first, false) if first == [7; 256] => Ok(None),
                    (256, [7], true) => Ok(Some(21)),
                    (257, [21], true) => Ok(Some(stop)),
                    _ => panic!("unexpected input at {}", r.valid_kv()),
                },
                |s| {
                    text.push_str(s);
                    Ok(())
                },
            )?;
            assert_eq!(finish, Finish::Eos);
            assert_eq!(text, "6");
            assert_eq!(request.valid_kv(), 258);
            assert_eq!(request.output(), [21, stop]);
        }

        let mut failed = Request::new(2, vec![7], 0)?;
        let result = run.drive(
            &mut failed,
            |_, r, _| match r.valid_kv() {
                0 => Ok(Some(21)),
                _ => Err(RequestError::InvalidStep.into()),
            },
            |_| Ok(()),
        );
        assert!(matches!(
            result,
            Err(GenerationError::Request(RequestError::InvalidStep))
        ));
        assert_eq!(failed.status(), Status::Failed);
        assert_eq!(failed.valid_kv(), 1);
        assert_eq!(failed.output(), [21]);

        let mut cancelled = Request::new(3, vec![7], 0)?;
        let finish = run.drive(
            &mut cancelled,
            |_, _, _| {
                cancel.store(true, Ordering::Release);
                Ok(Some(21))
            },
            |_| panic!("provisional result escaped"),
        )?;
        assert_eq!(finish, Finish::Cancelled);
        assert_eq!(cancelled.valid_kv(), 0);
        assert!(cancelled.output().is_empty());
        Ok(())
    }

    #[test]
    fn validate_terminal_ids() {
        let legal = [1, 0, 1];
        assert_eq!(stop_ids(br#"{"eos_token_id":2}"#, 2, &legal).unwrap(), [2]);
        assert_eq!(
            stop_ids(br#"{"eos_token_id":[0,2]}"#, 2, &legal).unwrap(),
            [0, 2]
        );
        for ids in ["[]", "[0]", "[1,2]", "[2,3]", "-1", "null"] {
            assert!(
                stop_ids(format!(r#"{{"eos_token_id":{ids}}}"#).as_bytes(), 2, &legal).is_err()
            );
        }
    }
}
