use super::*;
use crate::model::KvLayout;
use crate::sampling::{
    Alternative, GenerationConfig, MAX_BANNED, MAX_TOP, TokenLogprob, history_fits,
};
const PARAMS: usize = 12;
const WORDS: usize = 2 * (1 + MAX_TOP);
// token_counts packs the prompt and banned flags above the generated count.
const _: () = assert!(KvLayout::MAX_GENERATED <= u16::MAX as usize);

pub(super) struct Kernels {
    greedy_tiles: CudaFunction,
    greedy_finish: CudaFunction,
    counts: CudaFunction,
    rank: CudaFunction,
    merge: CudaFunction,
    sample: CudaFunction,
    speculative: CudaFunction,
    #[cfg(test)]
    quality: CudaFunction,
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
            speculative: m.load_function("sample_speculative")?,
            #[cfg(test)]
            quality: m.load_function("quality_rows")?,
        })
    }
}

#[cfg(test)]
impl Cuda {
    pub(crate) fn quality_rows(
        &self,
        a: CudaView<'_, f16>,
        b: CudaView<'_, f16>,
        labels: &[u32],
        vocab: usize,
    ) -> Result<Vec<[f64; 5]>, CudaError> {
        let s = self.stream();
        let n = labels.len();
        if !(1..=128).contains(&n)
            || !(1..=i32::MAX as usize).contains(&vocab)
            || labels.iter().any(|&i| i as usize >= vocab)
            || a.len() != n * vocab
            || b.len() != a.len()
            || !Arc::ptr_eq(s, a.stream())
            || !Arc::ptr_eq(s, b.stream())
        {
            return Err(CudaError::Layout);
        }
        let ids = s.clone_htod(labels)?;
        let mut out = s.alloc_zeros::<f64>(5 * n)?;
        // SAFETY: one 256-thread block per validated pair of rows, with five outputs per label.
        unsafe {
            s.launch_builder(&self.distribution.quality)
                .arg(&a)
                .arg(&b)
                .arg(&ids)
                .arg(&(vocab as u32))
                .arg(&mut out)
                .launch(LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let rows = s.clone_dtoh(&out)?;
        s.synchronize()?;
        if rows.iter().any(|x| !x.is_finite()) {
            return Err(CudaError::InvalidLogits);
        }
        Ok(rows.as_chunks::<5>().0.to_vec())
    }
}

#[derive(Default)]
pub(crate) struct SamplingRows {
    params: Vec<u32>,
    verification: Vec<[u32; 4]>,
    history: Vec<u32>,
    general: bool,
    max_k: usize,
    pub details: Vec<Option<TokenLogprob>>,
}

impl SamplingRows {
    // Zero denotes ordinary sampling. Draft rows write their actual Q, and
    // target rows carry the candidate ID and independent acceptance/correction draws.
    pub fn record(&mut self, slot: usize) {
        self.verify(slot, u32::MAX, 0., 0.);
    }
    pub fn verify(&mut self, slot: usize, id: u32, accept: f32, correct: f32) {
        self.verification.resize(self.details.len() - 1, [0; 4]);
        self.verification
            .push([slot as u32 + 1, id, accept.to_bits(), correct.to_bits()]);
    }
    pub fn clear(&mut self) {
        self.params.clear();
        self.verification.clear();
        self.history.clear();
        self.details.clear();
        self.general = false;
        self.max_k = 0;
    }
    #[cfg(test)]
    pub fn push(
        &mut self,
        c: &GenerationConfig,
        prompt: &[u32],
        output: &[u32],
        draw: f32,
        vocab: usize,
    ) {
        self.push_prefix(c, prompt, output, &[], draw, vocab)
    }
    pub fn push_prefix(
        &mut self,
        c: &GenerationConfig,
        prompt: &[u32],
        output: &[u32],
        prefix: &[u32],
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
        let prefix = if c.penalized() { prefix } else { &[] };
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
            (output.len() + prefix.len()) as u32,
            c.banned_tokens.len() as u32,
        ]);
        self.history.extend_from_slice(prompt);
        self.history.extend_from_slice(output);
        self.history.extend_from_slice(prefix);
        self.history.extend_from_slice(&c.banned_tokens);
        self.details.push(c.logprobs.then(|| TokenLogprob {
            id: 0,
            logprob: 0.,
            top: Vec::with_capacity(c.top_logprobs),
        }));
    }
}

pub(crate) struct Distributions {
    vocab: usize,
    data: CudaSlice<f64>,
    metadata: CudaSlice<u32>,
    upload: timing::Upload,
}
impl Distributions {
    pub fn new(gpu: &Cuda, vocab: usize, slots: usize) -> Result<Self, CudaError> {
        if !(1..=64).contains(&slots) || vocab == 0 || vocab > i32::MAX as usize {
            return Err(CudaError::Layout);
        }
        Ok(Self {
            vocab,
            data: gpu.stream.alloc_zeros(vocab * slots)?,
            metadata: gpu.stream.alloc_zeros(4 * 256)?,
            upload: timing::Upload::new(gpu, 4 * 256)?,
        })
    }
    pub fn bytes(&self) -> (u64, usize) {
        (
            (self.data.len() * 8 + self.metadata.len() * 4) as u64,
            self.upload.bytes(),
        )
    }
    fn prepare(
        &mut self,
        gpu: &Cuda,
        rows: &SamplingRows,
        n: usize,
        vocab: usize,
    ) -> Result<(), CudaError> {
        if self.vocab != vocab
            || !Arc::ptr_eq(&gpu.stream, self.data.stream())
            || rows.verification.len() > n
            || n > 256
        {
            return Err(CudaError::Layout);
        }
        let mut used = 0u64;
        let mut packed = [[0; 4]; 256];
        for (dst, &row) in packed.iter_mut().zip(&rows.verification) {
            let [slot, id, accept, correct] = row;
            if slot == 0 {
                continue;
            }
            if slot as usize > self.data.len() / vocab
                || (id != u32::MAX && id as usize >= vocab)
                || used & (1 << (slot - 1)) != 0
                || [accept, correct]
                    .iter()
                    .any(|&x| !(0.0..1.).contains(&f32::from_bits(x)))
            {
                return Err(CudaError::Layout);
            }
            used |= 1 << (slot - 1);
            *dst = row;
        }
        self.upload
            .copy(gpu, [(packed[..n].as_flattened(), &mut self.metadata)])
    }
}

pub(crate) struct Sampler {
    greedy: Greedy,
    context: usize,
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
    pub fn bytes(vocab: usize, n: usize, context: usize) -> u64 {
        let words = PARAMS + context + MAX_BANNED + WORDS + 2;
        vocab as u64 + n as u64 * (20 * vocab.next_multiple_of(256) as u64 + 4 * words as u64)
    }
    pub fn workspace_bytes(&self) -> u64 {
        Self::bytes(self.greedy.legal.len(), self.bad.len(), self.context)
    }
    pub fn new(gpu: &Cuda, legal: &[u8], n: usize, context: usize) -> Result<Self, CudaError> {
        if !(1..=KvLayout::MAX_CONTEXT).contains(&context) {
            return Err(CudaError::Layout);
        }
        let greedy = Greedy::with_capacity(gpu, legal, n)?;
        let len = legal.len().next_multiple_of(256) * n;
        if len > u32::MAX as usize / 2 {
            return Err(CudaError::Layout);
        }
        let s = &gpu.stream;
        let history = n * (context + MAX_BANNED);
        Ok(Self {
            greedy,
            context,
            input: timing::Upload::new(gpu, history + n * PARAMS)?,
            params: s.alloc_zeros(n * PARAMS)?,
            history: s.alloc_zeros(history)?,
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
        let (src, stride) = self.enqueue(gpu, logits, rows, out.len(), None)?;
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
        distributions: Option<&mut Distributions>,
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
            || !rows.valid_params(v, stride, self.context)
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
            let spec = !rows.verification.is_empty();
            let mut launch = s.launch_builder(if spec { &k.speculative } else { &k.sample });
            let words = stride as u32;
            let vocab = v as u32;
            launch
                .arg(&self.a)
                .arg(&self.params)
                .arg(&self.bad)
                .arg(&pitch)
                .arg(&mut self.results)
                .arg(&words);
            if spec {
                let q = distributions.ok_or(CudaError::Layout)?;
                q.prepare(gpu, rows, n, v)?;
                launch.arg(&q.metadata).arg(&mut q.data).arg(&vocab);
            }
            launch.launch(grid(n as u32, 1))?;
        }
        Ok((self.results.slice(..n * stride), stride))
    }
}

impl SamplingRows {
    fn valid_params(&self, vocab: usize, stride: usize, context: usize) -> bool {
        self.params.as_chunks::<PARAMS>().0.iter().all(|p| {
            let top = p[7] as usize;
            (1..=vocab).contains(&(p[1] as usize))
                && top <= MAX_TOP
                && (top == 0 || 2 * (1 + top) <= stride)
                && history_fits(p[9] as usize, p[10] as usize, context)
                && p[11] as usize <= MAX_BANNED
                && p[8..].iter().map(|&x| u64::from(x)).sum::<u64>() <= self.history.len() as u64
        })
    }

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
        let mut sampler = Sampler::new(&gpu, &legal, 6, KvLayout::DEFAULT_CONTEXT)?;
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
    let mut sampler = Sampler::new(&gpu, &f.legal, 1, KvLayout::DEFAULT_CONTEXT)?;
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
        let mut sampler = Sampler::new(&gpu, &legal, 4, KvLayout::DEFAULT_CONTEXT)?;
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
            let (pending, stride) = sampler.enqueue(&gpu, device.as_view(), &rows, 4, None)?;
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
fn sampler_history_scales_with_context_per_score_row() {
    let bytes = |context| Sampler::bytes(257, 9, context);
    assert_eq!(bytes(32768) - bytes(4096), 9 * 4 * (32768 - 4096));
    assert_eq!(bytes(4097) - bytes(4096), 9 * 4);
}

#[cfg(test)]
fn speculative_penalty_rows() -> SamplingRows {
    let config = GenerationConfig {
        max_new_tokens: 4096,
        repetition_penalty: 2.,
        frequency_penalty: 1.,
        banned_tokens: vec![3; MAX_BANNED],
        ..Default::default()
    };
    let mut rows = SamplingRows::default();
    let prompt = vec![1; 32768 - 4096];
    let output = vec![0; 4096 - 8];
    for offset in 0..=8 {
        rows.push_prefix(&config, &prompt, &output, &[0; 8][..offset], 0., 4);
    }
    rows
}

#[test]
fn speculative_penalties_bound_each_row_including_the_prefix() {
    let mut rows = speculative_penalty_rows();
    assert!(rows.valid_params(4, WORDS, 32768));
    assert!(!rows.valid_params(4, WORDS, 32767));
    let config = GenerationConfig {
        frequency_penalty: 1.,
        ..Default::default()
    };
    rows.push_prefix(&config, &[1], &[0; 4096], &[0], 0., 4);
    assert!(!rows.valid_params(4, WORDS, 32768));
}

#[test]
#[ignore = "requires CUDA"]
fn long_history_penalties_keep_counts_separate_from_flags() -> Result<(), CudaError> {
    let gpu = Cuda::new(0)?;
    let mut sampler = Sampler::new(&gpu, &[1; 4], 9, 32768)?;
    assert_eq!(
        sampler.pinned_bytes(),
        4 * 9 * (PARAMS + 32768 + MAX_BANNED)
    );
    let mut rows = speculative_penalty_rows();
    let scores = [8192., 4., 3., 100.].map(f16::from_f32).repeat(9);
    let device = gpu.stream.clone_htod(&scores)?;
    let mut ids = [0; 9];
    sampler.select(&gpu, device.as_view(), &mut rows, &mut ids)?;
    assert_eq!(ids, [0, 0, 0, 0, 0, 0, 2, 2, 2]);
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

#[test]
#[ignore = "requires CUDA"]
fn sampled_correction_uses_the_target_score_and_residual_support() -> Result<(), CudaError> {
    let gpu = Cuda::new(0)?;
    let mut sampler = Sampler::new(&gpu, &[1, 1, 1], 3, KvLayout::DEFAULT_CONTEXT)?;
    sampler.compact(true);
    let mut q = Distributions::new(&gpu, 3, 3)?;
    let cfg = GenerationConfig {
        temperature: 1.,
        logprobs: true,
        top_logprobs: 3,
        ..Default::default()
    };
    let mut rows = SamplingRows::default();
    for i in 0..3 {
        rows.push(&cfg, &[], &[], 0., 3);
        rows.record(i);
    }
    let device = gpu.stream.clone_htod(&[f16::ZERO; 9])?;
    let _ = sampler.enqueue(&gpu, device.as_view(), &rows, 3, Some(&mut q))?;
    rows.clear();
    for (i, (accept, residual)) in [(0., 0.), (0.99, 0.), (0.99, 0.99)].into_iter().enumerate() {
        rows.push(&cfg, &[], &[], 0., 3);
        rows.verify(i, 0, accept, residual);
    }
    let x = [f16::NEG_ONE, f16::ZERO, f16::ZERO].repeat(3);
    let target = gpu.stream.clone_htod(&x)?;
    let (out, stride) = sampler.enqueue(&gpu, target.as_view(), &rows, 3, Some(&mut q))?;
    let data = gpu.stream.clone_dtoh(&out)?;
    gpu.stream.synchronize()?;
    let mut ids = [0; 3];
    rows.unpack(&data, stride, &mut ids)?;
    assert_eq!(ids, [0, 1, 2]);
    for (i, d) in rows.details.iter().enumerate() {
        let expected = -(2. + (-1f32).exp()).ln() - f32::from(i == 0);
        assert!((d.as_ref().unwrap().logprob - expected).abs() < 1e-5);
    }
    Ok(())
}

#[test]
#[ignore = "T4 statistical verification, 100032 trials"]
fn sampled_frequency_matches_filtered_target() -> Result<(), CudaError> {
    const N: usize = 64;
    let gpu = Cuda::new(0)?;
    let mut picker = Sampler::new(&gpu, &[1; 4], N, KvLayout::DEFAULT_CONTEXT)?;
    picker.compact(true);
    let mut q = Distributions::new(&gpu, 4, N)?;
    let config = GenerationConfig {
        temperature: 1.,
        top_k: Some(3),
        seed: Some(42),
        ..Default::default()
    };
    let mut draws = crate::sampling::Draws::new(&config).unwrap();
    let upload = |row: [f32; 4]| gpu.stream.clone_htod(&row.map(f16::from_f32).repeat(N));
    let draft = upload([0., 1., -1., -4.])?;
    let target = upload([1., -3., 0., -1.])?;
    let mut rows = SamplingRows::default();
    let mut counts = [0u32; 4];
    for round in 0..1563 {
        rows.clear();
        for lane in 0..N {
            rows.push(&config, &[], &[], draws.speculative(round, lane, 0), 4);
            rows.record(lane);
        }
        let (out, stride) = picker.enqueue(&gpu, draft.as_view(), &rows, N, Some(&mut q))?;
        assert_eq!(stride, 1);
        let candidates = gpu.stream.clone_dtoh(&out)?;
        gpu.stream.synchronize()?;
        rows.clear();
        for (lane, &id) in candidates.iter().enumerate() {
            assert_ne!(id, 3);
            rows.push(&config, &[], &[], draws.at(round * N + lane), 4);
            rows.verify(
                lane,
                id,
                draws.speculative(round, lane, 1),
                draws.speculative(round, lane, 2),
            );
        }
        let (out, _) = picker.enqueue(&gpu, target.as_view(), &rows, N, Some(&mut q))?;
        let output = gpu.stream.clone_dtoh(&out)?;
        gpu.stream.synchronize()?;
        for id in output {
            counts[id as usize] += 1;
        }
    }
    let z = 1f64.exp() + 1. + (-1f64).exp();
    let n = f64::from(counts.iter().sum::<u32>());
    println!("speculative top-k counts {counts:?}");
    for (count, p) in counts
        .into_iter()
        .zip([1f64.exp() / z, 0., 1. / z, (-1f64).exp() / z])
    {
        assert!((f64::from(count) - p * n).abs() <= 5. * (n * p * (1. - p)).sqrt());
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn distribution_slots_reject_aliases_invalid_draws_and_wrong_vocab() -> Result<(), CudaError> {
    let gpu = Cuda::new(0)?;
    let mut q = Distributions::new(&gpu, 4, 2)?;
    assert!(Distributions::new(&gpu, 4, 65).is_err());
    let mut rows = SamplingRows::default();
    for (slot, id, draw) in [
        (0, 1, 0.5),
        (1, 4, 0.),
        (2, 0, 0.),
        (1, 0, 1.),
        (1, 0, f32::NAN),
    ] {
        rows.clear();
        rows.push(&GenerationConfig::default(), &[], &[], 0., 4);
        rows.record(0);
        rows.push(&GenerationConfig::default(), &[], &[], 0., 4);
        rows.verify(slot, id, draw, 0.);
        assert!(q.prepare(&gpu, &rows, 2, 4).is_err());
    }
    assert!(q.prepare(&gpu, &rows, 1, 4).is_err());
    assert!(q.prepare(&gpu, &rows, 2, 3).is_err());
    Ok(())
}
