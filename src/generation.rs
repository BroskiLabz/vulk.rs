//! Single-owner greedy generation. GPU writes are provisional until Request::commit.
use crate::{
    cuda::{Cuda, CudaError, Greedy},
    model::{Config, ForwardError, KvLayout, Message, ModelError, Qwen2, Tokenizer, render_chat},
    request::{Request, RequestError},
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
    #[error(transparent)]
    Forward(#[from] ForwardError),
    #[error(transparent)]
    Cuda(#[from] CudaError),
    #[error(transparent)]
    Request(#[from] RequestError),
    #[error(
        "need a nonempty prompt and a positive output budget within {capacity} tokens (prompt {prompt}, output {limit})"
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

pub(crate) fn stop_ids(json: &[u8], primary: u32, legal: &[u8]) -> Result<Vec<u32>, ModelError> {
    let ids = match serde_json::from_slice::<Settings>(json)?.eos_token_id {
        Stops::One(id) => vec![id],
        Stops::Many(ids) => ids,
    };
    if !ids.contains(&primary) || ids.iter().any(|&id| legal.get(id as usize) != Some(&1)) {
        return Err(ModelError::Config(
            "generation EOS IDs disagree with model/tokenizer",
        ));
    }
    Ok(ids)
}

/// A generation worker exclusively borrows its model and cache for each call.
pub struct Generator<'gpu> {
    gpu: &'gpu Cuda,
    model: Qwen2<'gpu>,
    tokenizer: Tokenizer,
    legal: Vec<u8>,
    eos: Vec<u32>,
    picker: Greedy,
    capacity: usize,
    next_id: u64,
    healthy: bool,
}

impl<'gpu> Generator<'gpu> {
    pub fn load(gpu: &'gpu Cuda, dir: &Path, capacity: usize) -> Result<Self, GenerationError> {
        let config = Config::load(dir)?;
        KvLayout::new(&config, capacity)?;
        let tokenizer = Tokenizer::load(dir, &config)?;
        let eos_id = config.eos_token_id();
        let vocab = config.vocab_size();
        let settings = fs::read(dir.join("generation_config.json")).map_err(ModelError::Io)?;
        let model = Qwen2::open(gpu, dir, config, Some(capacity))?;
        let legal = tokenizer.legal_ids(vocab);
        let eos = stop_ids(&settings, eos_id, &legal)?;
        let picker = Greedy::new(gpu, &legal)?;
        Ok(Self {
            gpu,
            model,
            tokenizer,
            legal,
            eos,
            picker,
            capacity,
            next_id: 0,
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
        let ids = self.tokenizer.encode(&render_chat(messages)?)?;
        self.generate_ids(ids, limit, cancel, emit)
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
        validate(&ids, limit, self.capacity, &self.legal)?;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or(RequestError::InvalidStep)?;
        let mut request = Request::new(self.next_id, ids, 0)?;
        let run = Run {
            tokenizer: &self.tokenizer,
            eos: &self.eos,
            limit,
            cancel,
            chunk: self.model.step_capacity(),
        };
        let finish = run.drive(
            &mut request,
            |input, start, score| {
                // A driver failure can be asynchronous. Do not reuse provisional
                // storage after a failed launch or synchronization.
                self.healthy = false;
                let next = match self.model.append(input, start, score)? {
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

pub(crate) fn validate(
    ids: &[u32],
    limit: usize,
    capacity: usize,
    legal: &[u8],
) -> Result<(), GenerationError> {
    let prompt = ids.len();
    if prompt == 0 || limit == 0 || prompt.checked_add(limit).is_none_or(|n| n > capacity) {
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
}

impl Run<'_> {
    fn drive(
        &self,
        r: &mut Request,
        mut execute: impl FnMut(&[u32], usize, bool) -> Result<Option<u32>, GenerationError>,
        mut emit: impl FnMut(&str) -> io::Result<()>,
    ) -> Result<Finish, GenerationError> {
        let mut decoder = self.tokenizer.stream();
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
            let candidate = execute(input, start, score).inspect_err(|_| {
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
        };
        for &stop in run.eos {
            let mut request = Request::new(1, vec![7; 257], 0)?;
            let mut text = String::new();
            let finish = run.drive(
                &mut request,
                |input, pos, score| match (pos, input, score) {
                    (0, first, false) if first == [7; 256] => Ok(None),
                    (256, [7], true) => Ok(Some(21)),
                    (257, [21], true) => Ok(Some(stop)),
                    _ => panic!("unexpected input at {pos}"),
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
            |_, start, _| match start {
                0 => Ok(Some(21)),
                _ => Err(CudaError::Layout.into()),
            },
            |_| Ok(()),
        );
        assert!(matches!(
            result,
            Err(GenerationError::Cuda(CudaError::Layout))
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
