//! The scheduler owns every proposal. Only the target can commit it.
use super::*;
use std::path::PathBuf;

pub(super) const MAX_WIDTH: usize = 8;
pub(super) const LANES: usize = 8;

#[derive(Debug, Clone, Default)]
pub enum SpeculationConfig {
    #[default]
    Off,
    History {
        width: usize,
    },
    Model {
        width: usize,
        model: PathBuf,
    },
    Auto {
        width: usize,
        model: Option<PathBuf>,
    },
}

impl SpeculationConfig {
    pub(super) fn width(&self) -> usize {
        match self {
            Self::Off => 0,
            Self::History { width } | Self::Auto { width, .. } | Self::Model { width, .. } => {
                *width
            }
        }
    }
    pub(crate) fn model(&self) -> Option<&Path> {
        match self {
            Self::Model { model, .. }
            | Self::Auto {
                model: Some(model), ..
            } => Some(model),
            _ => None,
        }
    }
    pub fn check(&self) -> Result<(), ModelError> {
        if self.model().is_some_and(Path::is_file) {
            return Err(ModelError::Config("--draft-model requires a directory"));
        }
        if !matches!(self, Self::Off) && !matches!(self.width(), 1 | 2 | 4 | 8) {
            return Err(ModelError::Config("draft width must be 1, 2, 4 or 8"));
        }
        Ok(())
    }

    pub(crate) fn check_target(
        &self,
        config: &Config,
        options: ExecutionOptions,
        single_device: bool,
    ) -> Result<(), ModelError> {
        config.check_storage(options.precision, options.kv_precision)?;
        if config.is_gguf() {
            if !single_device {
                return Err(ModelError::Config("GGUF requires a single --device"));
            }
            if !matches!(self, Self::Off) {
                return Err(ModelError::Config("GGUF requires --speculation off"));
            }
        }
        Ok(())
    }
    pub(crate) fn draft_required(
        &self,
        cfg: EngineConfig,
        options: ExecutionOptions,
        config: &Config,
    ) -> Result<u64, GenerationError> {
        let path = self.model().ok_or(CudaError::Layout)?;
        let n = cfg.max_active.min(LANES);
        let pages = (n * cfg.context.div_ceil(BLOCK)) as u32;
        // Distributions, readback and the draft's extra allocator margin.
        Ok(Qwen2::required(
            path,
            config,
            cfg.context,
            (n, n),
            pages,
            options.for_draft(),
        )?
        .checked_add((8 * config.vocab_size() * n * self.width() + 4096) as u64 + (128 << 20))
        .ok_or(CudaError::Layout)?)
    }
    pub(crate) fn scores(&self, cfg: EngineConfig) -> usize {
        // Bound ranking scratch independently of the physical page budget.
        (cfg.max_active + (cfg.max_active * self.width()).min(64)).min(cfg.max_positions)
    }
}

#[derive(Debug, Clone, Default)]
pub struct SpeculationMetrics {
    pub proposed: u64,
    pub accepted: u64,
    pub corrections: u64,
    pub bonuses: u64,
    /// A stop accepted a proposal without retaining its KV input.
    pub terminal_accepts: u64,
    pub abandoned: u64,
    pub rolled_back: u64,
    pub fallbacks: u64,
    pub history: u64,
    pub model: u64,
    pub widths: [u64; MAX_WIDTH + 1],
    pub draft_time: Duration,
    pub verification_time: Duration,
    pub draft_pages: usize,
    pub draft_used: usize,
    pub draft_positions: u64,
    pub draft_disabled: bool,
}

#[derive(Default, Debug)]
pub(super) struct Proposal {
    pub input: [u32; MAX_WIDTH + 1],
    pub len: usize,
    pub lane: Option<usize>,
    pub limit: usize,
}

impl Proposal {
    // Prefer the longest suffix, then its most recent previous occurrence.
    // Index the two existing slices directly, including overlaps across the join.
    pub fn history(&mut self, prompt: &[u32], output: &[u32], width: usize, eos: &[u32]) {
        let n = prompt.len() + output.len();
        let at = |i: usize| {
            if i < prompt.len() {
                prompt[i]
            } else {
                output[i - prompt.len()]
            }
        };
        for size in (3..=MAX_WIDTH.min(n.saturating_sub(1))).rev() {
            let suffix = n - size;
            for prev in (0..suffix).rev() {
                if (0..size).all(|j| at(prev + j) == at(suffix + j)) {
                    for j in 0..width {
                        // Overlap repeats a known period, without reading past history.
                        let id = at(prev + size + j % (suffix - prev));
                        self.input[j + 1] = id;
                        self.len += 1;
                        if eos.contains(&id) {
                            break;
                        }
                    }
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn history_includes_prompt_boundary_and_overlapping_repeats() {
        for (prompt, output, expected) in [
            (&[1, 2, 3, 4, 5, 1][..], &[2, 3][..], &[4, 5, 1, 2][..]),
            (&[1, 2, 3, 4, 9, 1][..], &[2, 3][..], &[4, 9][..]),
            (&[1, 1, 1][..], &[1][..], &[1, 1, 1, 1][..]),
            (&[1, 2][..], &[1, 2][..], &[][..]),
            (
                &[1, 2, 3, 8, 1, 2, 3, 6][..],
                &[1, 2, 3][..],
                &[6, 1, 2, 3][..],
            ),
        ] {
            let mut p = Proposal::default();
            p.history(prompt, output, 4, &[9]);
            assert_eq!(&p.input[1..1 + p.len], expected);
        }
    }
    #[test]
    fn limits_leave_a_score_for_every_ordinary_decoder() {
        let cfg = EngineConfig::default();
        for width in [0, 1, 2, 3, 4, 8, 9, usize::MAX] {
            let s = SpeculationConfig::History { width };
            assert_eq!(s.check().is_ok(), matches!(width, 1 | 2 | 4 | 8));
            if s.check().is_ok() {
                assert!((32..=96).contains(&s.scores(cfg)));
            }
        }
        assert_eq!(SpeculationConfig::Off.scores(cfg), 32);
    }
}
