use super::*;
use crate::sampling::{Alternative, GenerationConfig, MAX_BANNED, MAX_TOP, TokenLogprob};
const PARAMS: usize = 12;
const WORDS: usize = 2 * (1 + MAX_TOP);
const HISTORY: usize = crate::model::KvLayout::MAX_CONTEXT + MAX_BANNED;

pub(super) struct Kernels {
    greedy_tiles: CudaFunction,
    greedy_finish: CudaFunction,
    counts: CudaFunction,
    rank: CudaFunction,
    merge: CudaFunction,
    sample: CudaFunction,
}
impl Kernels {
    pub fn load(m: &Arc<driver::CudaModule>) -> Result<Self, CudaError> {
        Ok(Self {
            greedy_tiles: m.load_function("greedy_tiles")?,
            greedy_finish: m.load_function("greedy_finish")?,
            counts: m.load_function("token_counts")?,
            rank: m.load_function("rank_tiles")?,
            merge: m.load_function("merge_ranks")?,
            sample: m.load_function("sample_ranked")?,
        })
    }
}

#[derive(Default)]
pub(crate) struct SamplingRows {
    params: Vec<u32>,
    history: Vec<u32>,
    general: bool,
    max_k: usize,
    pub details: Vec<Option<TokenLogprob>>,
}

impl SamplingRows {
    pub fn clear(&mut self) {
        self.params.clear();
        self.history.clear();
        self.details.clear();
        self.general = false;
        self.max_k = 0;
    }
    pub fn push(
        &mut self,
        c: &GenerationConfig,
        prompt: &[u32],
        output: &[u32],
        draw: f32,
        vocab: usize,
    ) {
        let k = c.rank_limit(vocab);
        self.max_k = self.max_k.max(k);
        self.general |= !c.fast();
        let prompt = if c.repetition_penalty != 1. {
            prompt
        } else {
            &[]
        };
        let output = if c.penalized() { output } else { &[] };
        let t = if c.temperature == 0. {
            1.
        } else {
            c.temperature
        };
        self.params.extend([
            t.to_bits(),
            k as u32,
            c.top_p.to_bits(),
            c.repetition_penalty.to_bits(),
            c.frequency_penalty.to_bits(),
            c.presence_penalty.to_bits(),
            draw.to_bits(),
            c.top_logprobs as u32,
            self.history.len() as u32,
            prompt.len() as u32,
            output.len() as u32,
            c.banned_tokens.len() as u32,
        ]);
        self.history.extend_from_slice(prompt);
        self.history.extend_from_slice(output);
        self.history.extend_from_slice(&c.banned_tokens);
        self.details.push(c.logprobs.then(|| TokenLogprob {
            id: 0,
            logprob: 0.,
            top: Vec::with_capacity(c.top_logprobs),
        }));
    }
}

pub(crate) struct Sampler {
    greedy: Greedy,
    input: timing::Upload,
    params: CudaSlice<u32>,
    history: CudaSlice<u32>,
    counts: CudaSlice<u32>,
    bad: CudaSlice<u32>,
    a: CudaSlice<u64>,
    b: CudaSlice<u64>,
    results: CudaSlice<u32>,
    compact: bool,
}
impl Sampler {
    pub fn bytes(vocab: usize, n: usize) -> u64 {
        (vocab + n * (20 * vocab.next_multiple_of(256) + 4 * (PARAMS + HISTORY + WORDS + 2))) as u64
    }
    pub fn new(gpu: &Cuda, legal: &[u8], n: usize) -> Result<Self, CudaError> {
        let greedy = Greedy::with_capacity(gpu, legal, n)?;
        let len = legal.len().next_multiple_of(256) * n;
        if len > u32::MAX as usize / 2 {
            return Err(CudaError::Layout);
        }
        let s = &gpu.stream;
        Ok(Self {
            greedy,
            input: timing::Upload::new(gpu, n * (HISTORY + PARAMS))?,
            params: s.alloc_zeros(n * PARAMS)?,
            history: s.alloc_zeros(n * HISTORY)?,
            counts: s.alloc_zeros(len)?,
            bad: s.alloc_zeros(n)?,
            a: s.alloc_zeros(len)?,
            b: s.alloc_zeros(len)?,
            results: s.alloc_zeros(n * WORDS)?,
            compact: false,
        })
    }
    pub fn pinned_bytes(&self) -> usize {
        self.input.bytes()
    }
    pub fn compact(&mut self, compact: bool) {
        self.compact = compact;
    }
    pub fn words(n: usize) -> usize {
        n * WORDS
    }

    #[cfg(test)]
    pub fn select(
        &mut self,
        gpu: &Cuda,
        logits: CudaView<'_, f16>,
        rows: &mut SamplingRows,
        out: &mut [u32],
    ) -> Result<(), CudaError> {
        let (src, stride) = self.enqueue(gpu, logits, rows, out.len())?;
        let host = gpu.stream.clone_dtoh(&src)?;
        gpu.stream.synchronize()?;
        rows.unpack(&host, stride, out)
    }

    pub fn enqueue(
        &mut self,
        gpu: &Cuda,
        logits: CudaView<'_, f16>,
        rows: &SamplingRows,
        n: usize,
    ) -> Result<(CudaView<'_, u32>, usize), CudaError> {
        if !rows.general && !self.compact {
            return Ok((self.greedy.enqueue(gpu, logits, n)?, 1));
        }
        let s = &gpu.stream;
        let stride = if self.compact { rows.stride() } else { WORDS };
        let v = self.greedy.legal.len();
        let pitch = v.next_multiple_of(256);
        if n == 0
            || n > self.bad.len()
            || rows.params.len() != n * PARAMS
            || rows.details.len() != n
            || logits.len() != v * n
            || !Arc::ptr_eq(s, logits.stream())
            || !Arc::ptr_eq(s, self.a.stream())
            || stride > WORDS
            || rows.history.len() > self.history.len()
            || rows.history.iter().any(|&id| id as usize >= v)
            || rows.params.as_chunks::<PARAMS>().0.iter().any(|p| {
                p[1] == 0
                    || (p[7] != 0 && 2 * (1 + p[7] as usize) > stride)
                    || p[1] as usize > v
                    || p[7] as usize > MAX_TOP
                    || p[8..].iter().map(|&x| x as usize).sum::<usize>() > rows.history.len()
            })
        {
            return Err(CudaError::Layout);
        }
        let k = &gpu.distribution;
        let pitch = pitch as u32;
        let grid = |x, y| LaunchConfig {
            grid_dim: (x, y, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        if !rows.general {
            let tiles = (pitch / 256).min(128);
            // SAFETY: each row has at least pitch words in a. The second
            // reduction reads at most 128 winners per row and emits one ID.
            unsafe {
                s.launch_builder(&k.greedy_tiles)
                    .arg(&logits)
                    .arg(&self.greedy.legal)
                    .arg(&(v as u32))
                    .arg(&mut self.a)
                    .launch(grid(tiles, n as u32))?;
                s.launch_builder(&k.greedy_finish)
                    .arg(&self.a)
                    .arg(&tiles)
                    .arg(&mut self.results)
                    .launch(grid(n as u32, 1))?;
            }
            return Ok((self.results.slice(..n), 1));
        }
        self.input.copy(
            gpu,
            [
                (&rows.params, &mut self.params),
                (&rows.history, &mut self.history),
            ],
        )?;
        s.memset_zeros(&mut self.bad.slice_mut(..n))?;
        s.memset_zeros(&mut self.counts.slice_mut(..n * pitch as usize))?;
        // SAFETY: all allocations share this stream. IDs and per-row offsets were
        // checked above. Padded tiles and both merge buffers have n*pitch entries.
        unsafe {
            if !rows.history.is_empty() {
                s.launch_builder(&k.counts)
                    .arg(&self.params)
                    .arg(&self.history)
                    .arg(&mut self.counts)
                    .arg(&pitch)
                    .launch(grid(n as u32, 1))?;
            }
            s.launch_builder(&k.rank)
                .arg(&logits)
                .arg(&self.greedy.legal)
                .arg(&self.params)
                .arg(&self.counts)
                .arg(&(v as u32))
                .arg(&pitch)
                .arg(&mut self.a)
                .arg(&mut self.bad)
                .launch(grid(pitch / 256, n as u32))?;
            let mut width = 256;
            while width < pitch {
                let stride = (width * 2).min(rows.max_k as u32);
                let tasks = pitch.div_ceil(2 * width) * stride;
                s.launch_builder(&k.merge)
                    .arg(&self.a)
                    .arg(&mut self.b)
                    .arg(&self.params)
                    .arg(&pitch)
                    .arg(&width)
                    .arg(&stride)
                    .launch(grid(tasks.div_ceil(256), n as u32))?;
                std::mem::swap(&mut self.a, &mut self.b);
                width *= 2;
            }
            s.launch_builder(&k.sample)
                .arg(&self.a)
                .arg(&self.params)
                .arg(&self.bad)
                .arg(&pitch)
                .arg(&mut self.results)
                .arg(&(stride as u32))
                .launch(grid(n as u32, 1))?;
        }
        Ok((self.results.slice(..n * stride), stride))
    }
}

impl SamplingRows {
    fn stride(&self) -> usize {
        self.params
            .as_chunks::<PARAMS>()
            .0
            .iter()
            .zip(&self.details)
            .filter(|(_, d)| d.is_some())
            .map(|(p, _)| 2 * (1 + p[7] as usize))
            .max()
            .unwrap_or(1)
    }

    pub fn unpack(
        &mut self,
        host: &[u32],
        stride: usize,
        out: &mut [u32],
    ) -> Result<(), CudaError> {
        if stride == 0
            || stride > WORDS
            || host.len() < out.len() * stride
            || self.details.len() != out.len()
            || self.params.len() != out.len() * PARAMS
            || self.stride() > stride
        {
            return Err(CudaError::Layout);
        }
        for (i, row) in host.chunks_exact(stride).take(out.len()).enumerate() {
            out[i] = row[0];
            if let Some(d) = &mut self.details[i] {
                d.id = row[0];
                d.logprob = f32::from_bits(row[1]);
                let count = self.params[i * PARAMS + 7] as usize;
                d.top.extend(
                    row[2..]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .take(count)
                        .take_while(|p| p[0] != u32::MAX)
                        .map(|p| Alternative {
                            id: p[0],
                            logprob: f32::from_bits(p[1]),
                        }),
                );
            }
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires CUDA"]
fn distribution_parity() -> Result<(), CudaError> {
    use crate::sampling::reference;
    let gpu = Cuda::new(0)?;
    for v in [3, 257, 151936] {
        let mut legal = vec![1; v];
        legal[0] = 0;
        let mut sampler = Sampler::new(&gpu, &legal, 6)?;
        sampler.compact(true);
        let mut rows = SamplingRows::default();
        let mut logits = Vec::new();
        let mut expected = Vec::new();
        for (i, (t, k, p, draw)) in [
            (0., None, 1., 0.),
            (1., Some(2), 0.5, 0.1),
            (0.7, Some(40), 0.93, 0.56),
            (2., None, 0.96, 0.88),
            (1., None, 1., 0.99999),
            (1., None, 1., 0.),
        ]
        .into_iter()
        .enumerate()
        {
            let mut c = GenerationConfig {
                temperature: t,
                top_k: k.filter(|&k| k <= v),
                top_p: p,
                logprobs: true,
                top_logprobs: 5,
                ..Default::default()
            };
            if i == 3 {
                c.frequency_penalty = 0.8;
                c.repetition_penalty = 1.2;
                c.presence_penalty = -0.1;
                c.banned_tokens = vec![1];
            }
            let scores: Vec<_> = (0..v)
                .map(|j| {
                    f16::from_f32(if j == 0 || i == 5 {
                        f32::NAN
                    } else if i == 1 {
                        0.
                    } else {
                        ((j * 439 + i) % 701) as f32 / 27. - 13.
                    })
                })
                .collect();
            rows.push(&c, &[1, 2], &[2, 2], draw, v);
            expected.push(
                reference(
                    &c,
                    &scores.iter().map(|x| x.to_f32()).collect::<Vec<_>>(),
                    &legal,
                    &[1, 2],
                    &[2, 2],
                    draw,
                )
                .ok(),
            );
            logits.extend(scores);
        }
        let device = gpu.stream.clone_htod(&logits)?;
        let mut out = [0; 6];
        sampler.select(&gpu, device.as_view(), &mut rows, &mut out)?;
        for (i, e) in expected.iter().enumerate() {
            let Some(e) = e else {
                assert_eq!(out[i], u32::MAX);
                continue;
            };
            let d = rows.details[i].as_ref().unwrap();
            assert_eq!(out[i], e.id, "vocab={v} row={i}");
            assert!((e.logprob - d.logprob).abs() < 1e-4);
            assert_eq!(d.top.len(), e.top.len());
            for (x, y) in d.top.iter().zip(&e.top) {
                assert_eq!(x.id, y.id);
                assert!((x.logprob - y.logprob).abs() < 1e-4);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires T4 and the independent PyTorch sampling fixture"]
fn torch_parity() -> Result<(), Box<dyn std::error::Error>> {
    #[derive(serde::Deserialize)]
    struct Fixture {
        logits: Vec<f32>,
        legal: Vec<u8>,
        prompt: Vec<u32>,
        output: Vec<u32>,
        options: GenerationConfig,
        draw: f32,
        selected: u32,
        logprob: f32,
        top: Vec<u32>,
        scores: Vec<f32>,
    }
    let path = std::path::PathBuf::from(std::env::var("VULK_REFERENCE")?).join("sampling.json");
    let f: Fixture = serde_json::from_slice(&std::fs::read(path)?)?;
    let check = |r: &TokenLogprob| {
        assert_eq!(r.id, f.selected);
        assert!((r.logprob - f.logprob).abs() < 1e-5);
        assert_eq!(r.top.len(), f.top.len());
        for (i, alt) in r.top.iter().enumerate() {
            assert_eq!(alt.id, f.top[i]);
            assert!((alt.logprob - f.scores[i]).abs() < 1e-5);
        }
    };
    check(&crate::sampling::reference(
        &f.options, &f.logits, &f.legal, &f.prompt, &f.output, f.draw,
    )?);
    let gpu = Cuda::new(0)?;
    let mut sampler = Sampler::new(&gpu, &f.legal, 1)?;
    let device = gpu
        .stream
        .clone_htod(&f.logits.into_iter().map(f16::from_f32).collect::<Vec<_>>())?;
    let mut rows = SamplingRows::default();
    rows.push(&f.options, &f.prompt, &f.output, f.draw, f.legal.len());
    let mut out = [0];
    sampler.select(&gpu, device.as_view(), &mut rows, &mut out)?;
    check(rows.details[0].as_ref().unwrap());
    assert_eq!(out[0], f.selected);
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn compact_selection_handles_tails_masks_ties_and_invalid_rows() -> Result<(), CudaError> {
    let gpu = Cuda::new(0)?;
    for v in [3, 255, 256, 257, 151936] {
        let mut legal = vec![1; v];
        legal[0] = 0;
        let mut sampler = Sampler::new(&gpu, &legal, 4)?;
        sampler.compact(true);
        let mut data = vec![f16::NEG_ONE; 4 * v];
        data[0] = f16::NAN;
        data[v - 1] = f16::ONE;
        data[v + 1] = f16::NEG_ZERO;
        data[2 * v - 1] = f16::ZERO;
        data[3 * v - 1] = f16::INFINITY;
        data[4 * v - 1] = f16::ONE;
        let device = gpu.stream.clone_htod(&data)?;
        for mixed in [false, true] {
            let mut rows = SamplingRows::default();
            for i in 0..4 {
                let mut c = GenerationConfig::default();
                if mixed && i == 3 {
                    c.banned_tokens.push((v - 1) as u32);
                }
                rows.push(&c, &[], &[], 0., v);
            }
            let (pending, stride) = sampler.enqueue(&gpu, device.as_view(), &rows, 4)?;
            assert_eq!((pending.len(), stride), (4, 1));
            let mut host = Readback::new(&gpu, Sampler::words(4))?;
            assert!(
                Readback::new(&gpu, 3)?
                    .submit(&gpu, Some(&pending))
                    .is_err()
            );
            host.submit(&gpu, Some(&pending))?;
            let mut ids = [0; 4];
            rows.unpack(host.wait()?, stride, &mut ids)?;
            assert_eq!(
                ids,
                [
                    (v - 1) as u32,
                    1,
                    u32::MAX,
                    if mixed { 1 } else { (v - 1) as u32 }
                ]
            );
        }
    }
    Ok(())
}

#[test]
fn malformed_scoring_metadata_is_rejected() {
    let mut rows = SamplingRows::default();
    rows.push(
        &GenerationConfig {
            logprobs: true,
            top_logprobs: 2,
            ..Default::default()
        },
        &[],
        &[],
        0.,
        4,
    );
    assert_eq!(rows.stride(), 6);
    for (host, stride) in [(&[0; 6][..], 1), (&[0; 5][..], 6), (&[0; 6][..], 0)] {
        assert!(rows.unpack(host, stride, &mut [0]).is_err());
    }
    rows.params.clear();
    assert!(rows.unpack(&[0; 6], 6, &mut [0]).is_err());
}
