#[path = "fused.rs"]
mod fused;
use super::*;
use crate::{batch::Batch, model::cache::BLOCK};

pub(crate) struct DeviceBatch {
    pub plan: DeviceAttention,
    input: timing::Upload,
    slots: CudaSlice<u32>,
    scores: CudaSlice<u32>,
    pub angles: CudaSlice<f16>,
    pub keys: CudaSlice<f16>,
    pub values: CudaSlice<f16>,
    scored: usize,
    max_score: usize,
}

impl DeviceBatch {
    pub fn new(
        gpu: &Cuda,
        layout: Attention<'_>,
        table_entries: usize,
        capacity: usize,
        cache: usize,
        results: usize,
    ) -> Result<Self, CudaError> {
        let s = gpu.stream();
        if !matches!(layout.dim, 64 | 128)
            || !(1..=65535).contains(&layout.heads)
            || layout.kv_heads == 0
            || !layout.heads.is_multiple_of(layout.kv_heads)
            || !(1..=256).contains(&capacity)
            || cache > u32::MAX as usize
            || results == 0
            || results > capacity
        {
            return Err(CudaError::Layout);
        }
        let width = layout.kv_heads * layout.dim;
        Ok(Self {
            input: timing::Upload::new(
                gpu,
                table_entries
                    .checked_add(5 * capacity + results)
                    .ok_or(CudaError::Layout)?,
            )?,
            plan: DeviceAttention {
                pages: s.alloc_zeros(table_entries)?,
                rows: s.alloc_zeros(3 * capacity)?,
                block: BLOCK as u32,
                dim: layout.dim as u32,
                heads: layout.heads as u32,
                groups: layout.kv_heads as u32,
                active: 0,
                wide: false,
                flash: None,
                prefill: false,
                fast: false,
                tiles: 0,
                mlp_tiles: false,
                parts: 0,
                split: false,
                cache,
            },
            slots: s.alloc_zeros(capacity)?,
            scores: s.alloc_zeros(results)?,
            angles: s.alloc_zeros(capacity * layout.dim)?,
            keys: s.alloc_zeros(capacity * width)?,
            values: s.alloc_zeros(capacity * width)?,
            scored: 0,
            max_score: 0,
        })
    }

    pub fn pinned_bytes(&self) -> usize {
        self.input.bytes()
    }
    pub fn upload(
        &mut self,
        gpu: &Cuda,
        b: &Batch,
        table: &CudaSlice<f16>,
        ids: &mut CudaSlice<u32>,
    ) -> Result<(), CudaError> {
        let p = &mut self.plan;
        let n = b.ids.len();
        let dim = p.dim as usize;
        let width = dim * p.groups as usize;
        let pages = p.cache / (width * BLOCK);
        if n == 0
            || n > self.slots.len()
            || b.sequences > self.scores.len()
            || b.rows.len() != n * 2
            || b.slots.len() != n
            || b.pages.len() > p.pages.len()
            || b.pages.iter().any(|&i| i as usize >= pages)
            || b.scores.len() > self.scores.len()
            || b.scores.iter().any(|&i| i as usize >= n)
            || !Arc::ptr_eq(p.pages.stream(), &gpu.stream)
            || !Arc::ptr_eq(table.stream(), &gpu.stream)
        {
            return Err(CudaError::Layout);
        }
        for (row, &slot) in b.rows.as_chunks::<2>().0.iter().zip(&b.slots) {
            let pos = row[1] as usize;
            if pos >= table.len() / dim
                || b.pages
                    .get(row[0] as usize + pos / BLOCK)
                    .is_none_or(|&page| page as usize * BLOCK + pos % BLOCK != slot as usize)
            {
                return Err(CudaError::Layout);
            }
        }
        p.active = n;
        p.split = b.split_attention();
        let mut packed = [0; 3 * 256];
        p.parts = if p.fast { attention::partitions(b) } else { 0 };
        let rows_pairs = b.rows.as_chunks::<2>().0;
        let has_256 = attention::has_pos_256(rows_pairs);
        p.tiles = if p.fast {
            attention::tiles(rows_pairs, &mut packed[2 * n..], gpu.experiment.chunk2)
        } else {
            0
        };
        // Hold Qwen MLP projection selection constant at the original >=256 boundary
        // so enabling chunk2 isolates attention dispatch from GEMM overrides.
        p.mlp_tiles = p.tiles != 0 && has_256;
        p.flash = if p.fast {
            attention::flash(gpu.experiment, (p.heads, p.groups, p.dim), b, p.tiles)
        } else {
            None
        };
        p.wide = p.fast
            && p.flash.is_none()
            && attention::wide(gpu.experiment, (p.heads, p.groups, p.dim), b, p.parts);
        let rows = if p.tiles > 0 {
            // Append the work list to the existing row upload so no extra copy is launched.
            packed[..2 * n].copy_from_slice(&b.rows);
            &packed[..2 * n + p.tiles]
        } else {
            b.rows.as_slice()
        };
        // The INT8 prefill kernel requires one contiguous sequence.
        p.prefill = n >= 64
            && dim == 64
            && b.sequences == 1
            && attention::contiguous(b.rows.as_chunks::<2>().0);
        self.scored = b.scores.len();
        self.max_score = b.scores.iter().copied().max().unwrap_or(0) as usize;
        let stream = gpu.stream();
        self.input.copy(
            gpu,
            [
                (&b.pages, &mut p.pages),
                (rows, &mut p.rows),
                (&b.slots, &mut self.slots),
                (&b.scores, &mut self.scores),
                (&b.ids, ids),
            ],
        )?;
        // SAFETY: the second word of each checked row addresses a complete angle row.
        unsafe {
            stream
                .launch_builder(&gpu.ops.gather)
                .arg(table)
                .arg(&p.rows)
                .arg(&2u32)
                .arg(&p.dim)
                .arg(&mut self.angles)
                .launch(grid(n as u32, 1, 128))?;
        }
        Ok(())
    }

    pub fn gather(
        &self,
        gpu: &Cuda,
        hidden: &CudaSlice<f16>,
        out: &mut CudaSlice<f16>,
    ) -> Result<(), CudaError> {
        let width = self.plan.heads * self.plan.dim;
        if self.scored == 0
            || gpu.extent(hidden)? / width <= self.max_score as u32
            || gpu.extent(out)? / width < self.scored as u32
            || !Arc::ptr_eq(self.scores.stream(), &gpu.stream)
        {
            return Err(CudaError::Layout);
        }
        // SAFETY: upload bounds every score index and both buffers hold complete rows.
        unsafe {
            gpu.stream
                .launch_builder(&gpu.ops.gather)
                .arg(hidden)
                .arg(&self.scores)
                .arg(&1u32)
                .arg(&width)
                .arg(out)
                .launch(grid(self.scored as u32, 1, 256))?;
        }
        Ok(())
    }

    pub fn scatter(&self, gpu: &Cuda, cache: &mut LayerKv) -> Result<(), CudaError> {
        let p = &self.plan;
        cache.check(gpu, p)?;
        let width = p.groups * p.dim;
        if p.active == 0
            || gpu.extent(&self.slots)? < p.active as u32
            || gpu.extent(&self.keys)? / width < p.active as u32
            || gpu.extent(&self.values)? / width < p.active as u32
        {
            return Err(CudaError::Layout);
        }
        // SAFETY: upload verified every destination slot against this layer capacity.
        // Batch::push gives each writer an exclusive page and distinct positions.
        unsafe {
            let (kernel, cfg) = match cache {
                LayerKv::Fp16 { .. } => (&gpu.ops.scatter, grid(p.active as u32, 1, 256)),
                LayerKv::Int8 { .. } => (
                    &gpu.ops.quantize_scatter,
                    grid(p.active as u32, 2 * p.groups, p.dim / 2),
                ),
            };
            let mut launch = gpu.stream.launch_builder(kernel);
            launch
                .arg(&self.keys)
                .arg(&self.values)
                .arg(&self.slots)
                .arg(&width);
            match cache {
                LayerKv::Fp16 { k, v } => launch.arg(k).arg(v),
                LayerKv::Int8 { k, v, ks, vs } => launch.arg(k).arg(v).arg(ks).arg(vs),
            };
            launch.launch(cfg)?;
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires CUDA"]
fn physical_writes_and_batched_sampler() -> Result<(), CudaError> {
    let gpu = Cuda::new(0)?;
    let s = gpu.stream();
    let layout = Attention {
        dim: 64,
        heads: 2,
        kv_heads: 1,
        block: 16,
        tables: &[],
        rows: &[],
    };
    let mut device = DeviceBatch::new(&gpu, layout, 4, 4, 4 * 16 * 64, 2)?;
    let mut batch = Batch::default();
    batch.push(&[1, 2], 15, [2, 0], true)?;
    batch.push(&[1], 0, [3], true)?;
    let table = s.alloc_zeros::<f16>(64 * 17)?;
    let mut ids = s.alloc_zeros(4)?;
    device.upload(&gpu, &batch, &table, &mut ids)?;
    let mut cache = LayerKv::new(&gpu, crate::model::KvPrecision::Fp16, 64 * 64, 64)?;
    s.memcpy_htod(&[f16::ONE; 256], &mut device.keys)?;
    s.memcpy_htod(&[f16::NEG_ONE; 256], &mut device.values)?;
    device.scatter(&gpu, &mut cache)?;
    let LayerKv::Fp16 { k, v } = &cache else {
        unreachable!()
    };
    let keys = s.clone_dtoh(k)?;
    let values = s.clone_dtoh(v)?;
    s.synchronize()?;
    for i in 0..keys.len() {
        let live = matches!(i / 64, 47 | 0 | 48);
        assert_eq!(keys[i], if live { f16::ONE } else { f16::ZERO });
        assert_eq!(values[i], -keys[i]);
    }
    let mut g = Greedy::with_capacity(&gpu, &[1, 0, 1], 3)?;
    let logits = s.clone_htod(&[
        f16::ZERO,
        f16::NAN,
        f16::ONE,
        f16::NAN,
        f16::ONE,
        f16::ONE,
        f16::ONE,
        f16::ONE,
        f16::ONE,
    ])?;
    let mut ids = [0; 3];
    g.select_rows(&gpu, logits.as_view(), &mut ids)?;
    assert_eq!(ids, [2, 3, 0]);
    assert!(
        g.select_rows(&gpu, logits.as_view(), &mut ids[..2])
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn int8_kv_matches_cpu_and_reconstructed_attention() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Cuda::new(0)?;
    let s = gpu.stream();
    for (dim, n) in [(64, 17), (128, 17), (64, 64)] {
        let layout = Attention {
            dim,
            heads: 4,
            kv_heads: 2,
            block: BLOCK,
            tables: &[],
            rows: &[],
        };
        let width = 2 * dim;
        let len = 5 * BLOCK * width;
        let mut device = DeviceBatch::new(&gpu, layout, 5, n, len, 1)?;
        let mut batch = Batch::default();
        let table = [4, 0, 2, 1];
        batch.push(
            &vec![1; n],
            0,
            table.into_iter().take(n.div_ceil(BLOCK)),
            true,
        )?;
        let mut table = vec![f16::ZERO; dim * n];
        for row in table.chunks_exact_mut(dim) {
            row[..dim / 2].fill(f16::ONE);
        }
        let mut ids = s.alloc_zeros(n)?;
        device.upload(&gpu, &batch, &s.clone_htod(&table)?, &mut ids)?;
        assert_eq!(device.plan.prefill, n == 64);
        let mut keys: Vec<_> = (0..n * width)
            .map(|i| f16::from_f32((i as i32 % 257 - 128) as f32 / 19.))
            .collect();
        let values: Vec<_> = keys.iter().rev().copied().collect();
        keys[..dim].fill(f16::ZERO);
        keys[dim..2 * dim].fill(f16::from_bits(1));
        keys[width..width + 4].copy_from_slice(&[
            f16::from_f32(127.),
            f16::from_f32(0.5),
            f16::from_f32(-1.5),
            f16::from_f32(2.5),
        ]);
        keys[2 * width] = f16::MAX;
        let mut fused = Vec::new();
        let queries = vec![f16::from_f32(0.125); 2 * width * n];
        for row in 0..n {
            fused.extend_from_slice(&queries[row * 2 * width..(row + 1) * 2 * width]);
            fused.extend_from_slice(&keys[row * width..(row + 1) * width]);
            fused.extend_from_slice(&values[row * width..(row + 1) * width]);
        }
        let mut q = s.clone_htod(&queries)?;
        let mut actual = s.alloc_zeros::<f16>(queries.len())?;
        let mut reference = s.alloc_zeros::<f16>(queries.len())?;
        for combine in [false, true] {
            let mut cache = LayerKv::new(&gpu, crate::model::KvPrecision::Int8, len, dim)?;
            if combine {
                device.qkv_store(
                    &gpu,
                    s.clone_htod(&fused)?.as_view(),
                    &s.alloc_zeros(4 * width)?,
                    q.as_view_mut(),
                    &mut cache,
                )?;
            } else {
                s.memcpy_htod(&keys, &mut device.keys)?;
                s.memcpy_htod(&values, &mut device.values)?;
                device.scatter(&gpu, &mut cache)?;
            }
            let LayerKv::Int8 { k, v, ks, vs } = &cache else {
                unreachable!()
            };
            let restored = cache.reconstruct(&gpu, dim)?;
            let LayerKv::Fp16 { k: rk, v: rv } = &restored else {
                unreachable!()
            };
            for (original, codes, scales, dense) in [(&keys, k, ks, rk), (&values, v, vs, rv)] {
                let mut expected = vec![0i8; len];
                let mut factors = vec![f16::ZERO; len / dim];
                for (row, &slot) in batch.slots.iter().enumerate() {
                    for head in 0..2 {
                        let at = slot as usize * 2 + head;
                        let from = (row * 2 + head) * dim;
                        factors[at] = crate::cpu::quantize_head(
                            &original[from..from + dim],
                            &mut expected[at * dim..(at + 1) * dim],
                        )?;
                    }
                }
                let got = s.clone_dtoh(codes)?;
                let stored = s.clone_dtoh(scales)?;
                let decoded = s.clone_dtoh(dense)?;
                s.synchronize()?;
                assert_eq!(expected, got);
                assert_eq!(factors, stored);
                assert!(decoded.iter().enumerate().all(|(i,x)| *x==f16::from_f32(got[i] as f32 * stored[i/dim].to_f32())));
            }
            for split in [false, true] {
                device.plan.split = split;
                gpu.attention_into(
                    &device.plan,
                    0,
                    q.as_view(),
                    &cache,
                    actual.as_view_mut(),
                    None,
                )?;
                gpu.attention_into(
                    &device.plan,
                    0,
                    q.as_view(),
                    &restored,
                    reference.as_view_mut(),
                    None,
                )?;
                let a = s.clone_dtoh(&actual)?;
                let b = s.clone_dtoh(&reference)?;
                s.synchronize()?;
                assert_eq!(a, b);
            }
        }
        let mut short = LayerKv::new(&gpu, crate::model::KvPrecision::Int8, len - dim, dim)?;
        assert!(device.scatter(&gpu, &mut short).is_err());
        assert!(
            gpu.attention_into(
                &device.plan,
                0,
                q.as_view(),
                &short,
                actual.as_view_mut(),
                None
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
#[ignore = "T4 and kv_quality.py attention fixtures"]
fn phase9_compressed_attention_full_window() -> Result<(), Box<dyn std::error::Error>> {
    use safetensors::{Dtype, SafeTensors};
    let gpu = Cuda::new(0)?;
    let stream = gpu.stream();
    let root = std::path::PathBuf::from(std::env::var("VULK_REFERENCE")?);
    let length = crate::model::KvLayout::MAX_CONTEXT;
    let pages = length / BLOCK;
    let table: Vec<_> = (0..pages).map(|p| ((p * 17 + 7) % pages) as u32).collect();
    for dim in [64, 128] {
        let bytes = std::fs::read(root.join(format!("kv-attention-{dim}.safetensors")))?;
        let data = SafeTensors::deserialize(&bytes)?;
        let read = |key: &str| {
            let t = data.tensor(key).unwrap();
            assert_eq!(t.dtype(), Dtype::F16);
            t.data()
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(f16::from_le_bytes)
                .collect::<Vec<_>>()
        };
        let ends = data.tensor("ends")?;
        assert_eq!(ends.dtype(), Dtype::I32);
        let rows: Vec<_> = ends
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&n| (0, u32::from_le_bytes(n) - 1))
            .collect();
        assert_eq!(rows.last(), Some(&(0, (length - 1) as u32)));
        let layout = Attention {
            dim,
            heads: 4,
            kv_heads: 2,
            block: BLOCK,
            tables: &[&table],
            rows: &rows,
        };
        let keys = read("keys");
        let values = read("values");
        let len = length * 2 * dim;
        assert_eq!((keys.len(), values.len()), (len, len));
        let mut cache = LayerKv::new(&gpu, crate::model::KvPrecision::Int8, len, dim)?;
        let mut device = DeviceBatch::new(&gpu, layout, pages, 256, len, 1)?;
        let mut ids = stream.alloc_zeros(256)?;
        let angles = stream.alloc_zeros(length * dim)?;
        let mut batch = Batch::new(length);
        for start in (0..length).step_by(256) {
            let end = start + 256;
            batch.clear();
            batch.push(
                &[0; 256],
                start,
                table[..end / BLOCK].iter().copied(),
                false,
            )?;
            device.upload(&gpu, &batch, &angles, &mut ids)?;
            let span = start * 2 * dim..end * 2 * dim;
            stream.memcpy_htod(&keys[span.clone()], &mut device.keys)?;
            stream.memcpy_htod(&values[span], &mut device.values)?;
            device.scatter(&gpu, &mut cache)?;
        }
        // The final 128 queries include a partial logical page and a shuffled physical table.
        // Replaying the same causal rows independently must reproduce every half bit.
        if dim == 64 {
            let count = 128;
            let heads = 14;
            let size = count * heads * dim;
            let queries = stream.clone_htod(
                &(0..size)
                    .map(|i| f16::from_f32(((i * 19) % 137) as f32 / 71.0 - 1.))
                    .collect::<Vec<_>>(),
            )?;
            let mut tiled = stream.alloc_zeros::<f16>(size)?;
            let mut baseline = None;
            for paired in [false, true] {
                let packed = Attention { heads, ..layout };
                let mut dev = DeviceBatch::new(&gpu, packed, pages, 256, len, 1)?;
                batch.clear();
                batch.push(&[1; 128], length - count - 1, table.iter().copied(), false)?;
                dev.upload(&gpu, &batch, &angles, &mut ids)?;
                assert!(dev.plan.prefill);
                dev.plan.prefill = paired;
                let events =
                    crate::cuda::Timeline::new(&gpu, crate::engine::Profiling::Detailed, 1)?;
                let mut samples = Vec::new();
                for trial in 0..10 {
                    events.mark(&gpu, "start")?;
                    gpu.attention_into(
                        &dev.plan,
                        0,
                        queries.as_view(),
                        &cache,
                        tiled.as_view_mut(),
                        None,
                    )?;
                    events.mark(&gpu, "end")?;
                    let mut stats = crate::engine::ExecutionMetrics::default();
                    events.collect_stage(&mut stats, "total")?;
                    if trial > 0 {
                        samples.push(stats.device_ms["total"]);
                    }
                }
                samples.sort_by(f64::total_cmp);
                println!(
                    "INT8 prefill shared={paired} 128 rows over 32K median_ms={}",
                    samples[4]
                );
                let result = stream.clone_dtoh(&tiled)?;
                stream.synchronize()?;
                if let Some(expected) = baseline.take() {
                    assert_eq!(result, expected);
                } else {
                    baseline = Some(result);
                }
            }
        }
        let q = stream.clone_htod(&read("queries"))?;
        let expected = data.tensor("expected")?;
        assert_eq!(expected.dtype(), Dtype::F32);
        assert_eq!(expected.shape(), [rows.len(), 4, dim]);
        let mut plan = gpu.prepare_attention(layout, q.len(), len)?;
        let mut direct = stream.alloc_zeros::<f32>(q.len())?;
        let mut tiled = stream.alloc_zeros::<f16>(q.len())?;
        for split in [false, true] {
            plan.split = split;
            gpu.attention_into(&plan, 0, q.as_view(), &cache, direct.as_view_mut(), None)?;
            gpu.attention_into(&plan, 0, q.as_view(), &cache, tiled.as_view_mut(), None)?;
            let a = stream.clone_dtoh(&direct)?;
            let b = stream.clone_dtoh(&tiled)?;
            stream.synchronize()?;
            let mut peak = 0f32;
            for (i, &raw) in expected.data().as_chunks::<4>().0.iter().enumerate() {
                let want = f32::from_le_bytes(raw);
                let error = (a[i] - want).abs();
                assert!(
                    error < 2e-5,
                    "dim={dim} split={split} index={i} error={error}"
                );
                assert_eq!(b[i], f16::from_f32(a[i]));
                peak = peak.max(error);
            }
            println!("INT8 32K dim={dim} split={split} max={peak}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn long_attention_matches_independent_rows() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Cuda::new(0)?;
    let s = gpu.stream();
    for (heads, dim) in [(14, 64), (16, 128)] {
        let layout = Attention {
            heads,
            dim,
            kv_heads: 2,
            block: BLOCK,
            tables: &[],
            rows: &[],
        };
        let width = heads * dim;
        let pages = 1024usize;
        let len = pages * BLOCK * 2 * dim;
        let mut device = DeviceBatch::new(&gpu, layout, pages, 256, len, 5)?;
        let table = s.alloc_zeros::<f16>(dim * 8193)?;
        let mut ids = s.alloc_zeros(256)?;
        let mut tmp = s.alloc_zeros::<f16>(2 * 5 * 8 * heads * (dim + 2))?;
        let mut batch = Batch::new(8193);
        for spans in [
            &[(2048usize, 1usize), (0, 3), (253, 61), (509, 17)][..],
            &[(0, 127)],
            &[(0, 128)],
            &[(128, 1)],
            &[(128, 63)],
            &[(128, 64)],
            &[(128, 127)],
            &[(128, 128)],
            &[(128, 127), (10, 1)],
            &[(128, 127), (256, 1)],
            &[(128, 128), (10, 1)],
            &[(256, 63)],
            &[(256, 64)],
            &[(255, 65)],
            &[(256, 65)],
            &[(271, 65)],
            &[(272, 65)],
            &[(273, 65)],
            &[(3968, 127)],
            &[(3840, 128)],
            &[(257, 256)],
            &[(511, 1)],
            &[(512, 1)],
            &[(513, 1)],
            &[(512, 1), (1023, 1)],
            &[(512, 1), (513, 1), (1023, 1)],
            &[(512, 1), (1023, 1), (513, 1), (2048, 1)],
            &[(512, 1), (513, 1), (1023, 1), (2048, 1), (3968, 1)],
            &[(2062, 1)],
            &[(3968, 1), (3983, 1), (3998, 1)],
            &[(2049, 1), (4095, 1)],
            &[(2048, 128)],
            &[(2048, 1)],
            &[(3968, 1)],
            &[(3983, 1)],
            &[(4095, 1)],
            &[(8192, 1)],
        ] {
            batch.clear();
            let mut offset = 0;
            let data = |n: usize, step: usize| {
                (0..n)
                    .map(|i| f16::from_f32(((i * step) % 967) as f32 / 321. - 1.5))
                    .collect::<Vec<_>>()
            };
            let mut values = data(len, 163);
            let mut keys = data(len, 211);
            for &(start, n) in spans {
                let end = start + n;
                let count = end.div_ceil(BLOCK);
                let map = |i: usize| ((i * 17 + 7) % pages) as u32;
                batch.push(&vec![1; n], start, (offset..offset + count).map(map), true)?;
                offset += count;
                let tail = (map(offset - 1) as usize + 1) * BLOCK;
                let unused = (tail - (count * BLOCK - end)) * 2 * dim..tail * 2 * dim;
                keys[unused.clone()].fill(f16::NAN);
                values[unused].fill(f16::NAN);
            }
            let cache = LayerKv::Fp16 {
                k: s.clone_htod(&keys)?,
                v: s.clone_htod(&values)?,
            };
            let n = width * batch.ids.len();
            let q = s.clone_htod(&data(n, 97))?;
            let mut out = s.alloc_zeros::<f16>(n)?;
            let mut run = |fast| -> Result<_, CudaError> {
                s.memcpy_htod(&vec![f16::NAN; n], &mut out)?;
                device.plan.fast = fast;
                device.upload(&gpu, &batch, &table, &mut ids)?;
                let rows_pairs = batch.rows.as_chunks::<2>().0;
                let has_256 = attention::has_pos_256(rows_pairs);
                let expect_tiles = fast
                    && batch.ids.len() >= 64
                    && (has_256
                        || (gpu.chunk2_enabled() && attention::is_second_chunk(rows_pairs)));
                assert_eq!(device.plan.tiles != 0, expect_tiles, "{spans:?}");
                assert_eq!(
                    device.plan.mlp_tiles,
                    expect_tiles && has_256,
                    "mlp_tiles must stay pinned to >=256 for {spans:?}"
                );
                let expect_parts = fast
                    && batch.ids.len() <= 4
                    && batch.sequences == batch.ids.len()
                    && spans.iter().all(|&(s, _)| s >= 512);
                assert_eq!(device.plan.parts != 0, expect_parts);
                if device.plan.parts != 0 {
                    assert!(
                        gpu.attention_into(
                            &device.plan,
                            0,
                            q.as_view(),
                            &cache,
                            out.as_view_mut(),
                            Some((&mut s.alloc_zeros(1)?, &Timeline::default()))
                        )
                        .is_err()
                    );
                }
                gpu.attention_into(
                    &device.plan,
                    0,
                    q.as_view(),
                    &cache,
                    out.as_view_mut(),
                    Some((&mut tmp, &Timeline::default())),
                )?;
                let result = s.clone_dtoh(&out)?;
                s.synchronize()?;
                Ok(result)
            };
            let expected = run(false)?;
            let before_flash = gpu.direct_flash();
            let actual = run(true)?;
            let after_flash = gpu.direct_flash();
            let expect_flash = if (heads, dim) == (16, 128)
                && spans.len() == 1
                && device.plan.tiles != 0
                && attention::has_pos_256(batch.rows.as_chunks::<2>().0)
            {
                gpu.flash_mode()
            } else {
                None
            };
            assert_eq!(device.plan.flash, expect_flash, "flash flag for {spans:?}");
            let expected_delta = match expect_flash {
                None => [0, 0],
                Some(attention::Flash::Single) => [1, 0],
                Some(attention::Flash::Group4) => [0, 1],
            };
            assert_eq!(
                [
                    after_flash[0] - before_flash[0],
                    after_flash[1] - before_flash[1],
                ],
                expected_delta,
                "flash launch count for {spans:?}"
            );
            let approx = expect_flash.is_some() || (device.plan.wide && device.plan.parts != 0);
            assert!(
                expected.iter().zip(&actual).all(|(a, b)| {
                    a.is_finite()
                        && b.is_finite()
                        && if approx {
                            (a.to_f32() - b.to_f32()).abs() < 0.005
                        } else {
                            a == b
                        }
                }),
                "attention drift for {spans:?} D={dim} flash={expect_flash:?} wide={}",
                device.plan.wide
            );
        }
        if (heads, dim) == (16, 128) && gpu.decode_enabled() {
            // Unaligned page table offset (tables + 1, 4-byte aligned only) with partial final page (2063 tokens, 1 NaN slot).
            let end = 2062usize;
            let count = (end + 1).div_ceil(BLOCK);
            let map = |i: usize| ((i * 17 + 7) % pages) as u32;
            let mut tbl = vec![0u32; count + 1];
            for i in 0..count {
                tbl[i + 1] = map(i);
            }
            let data = |n: usize, step: usize| {
                (0..n)
                    .map(|i| f16::from_f32(((i * step) % 967) as f32 / 321. - 1.5))
                    .collect::<Vec<_>>()
            };
            let mut keys = data(len, 211);
            let mut values = data(len, 163);
            let tail = (map(count - 1) as usize + 1) * BLOCK;
            let unused = (tail - (count * BLOCK - (end + 1))) * 2 * dim..tail * 2 * dim;
            keys[unused.clone()].fill(f16::NAN);
            values[unused].fill(f16::NAN);
            let cache = LayerKv::Fp16 {
                k: s.clone_htod(&keys)?,
                v: s.clone_htod(&values)?,
            };
            let q = s.clone_htod(&data(width, 97))?;
            let mut out = s.alloc_zeros::<f16>(width)?;
            let mut tmp = s.alloc_zeros::<f16>(2 * 4 * 8 * heads * (dim + 2))?;
            batch.clear();
            batch.push(&[1], end, (0..count).map(map), true)?;
            device.plan.fast = false;
            device.upload(&gpu, &batch, &table, &mut ids)?;
            s.memcpy_htod(&vec![f16::NAN; width], &mut out)?;
            gpu.attention_into(
                &device.plan,
                0,
                q.as_view(),
                &cache,
                out.as_view_mut(),
                Some((&mut tmp, &Timeline::default())),
            )?;
            let expected = s.clone_dtoh(&out)?;
            device.plan.fast = true;
            device.upload(&gpu, &batch, &table, &mut ids)?;
            assert!(device.plan.wide && device.plan.parts == 8);
            s.memcpy_htod(&tbl, &mut device.plan.pages.slice_mut(..tbl.len()))?;
            s.memcpy_htod(&[1u32, end as u32], &mut device.plan.rows.slice_mut(..2))?;
            s.memcpy_htod(&vec![f16::NAN; width], &mut out)?;
            gpu.attention_into(
                &device.plan,
                0,
                q.as_view(),
                &cache,
                out.as_view_mut(),
                Some((&mut tmp, &Timeline::default())),
            )?;
            let actual = s.clone_dtoh(&out)?;
            s.synchronize()?;
            assert!(expected.iter().zip(&actual).all(|(a, b)| {
                a.is_finite() && b.is_finite() && (a.to_f32() - b.to_f32()).abs() < 0.005
            }));
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn assert_flash_parity(
    gpu: &Cuda,
    device: &mut DeviceBatch,
    batch: &Batch,
    table: &CudaSlice<f16>,
    ids: &mut CudaSlice<u32>,
    tmp: &mut CudaSlice<f16>,
    cache: &LayerKv,
    q: &CudaSlice<f16>,
    mode: attention::Flash,
    eligible: bool,
    label: &str,
) -> Result<(), CudaError> {
    let s = gpu.stream();
    let mut out = s.alloc_zeros::<f16>(q.len())?;
    let mut run = |fast| -> Result<Vec<f16>, CudaError> {
        s.memcpy_htod(&vec![f16::NAN; q.len()], &mut out)?;
        device.plan.fast = fast;
        device.upload(gpu, batch, table, ids)?;
        assert_eq!(
            device.plan.flash,
            (fast && eligible).then_some(mode),
            "{label}"
        );
        let before = gpu.direct_flash();
        let tiles_before = gpu.direct_tiles();
        gpu.attention_into(
            &device.plan,
            0,
            q.as_view(),
            cache,
            out.as_view_mut(),
            Some((tmp, &Timeline::default())),
        )?;
        let after = gpu.direct_flash();
        let mut want = [0, 0];
        want[mode.slot()] = usize::from(fast && eligible);
        assert_eq!(
            [after[0] - before[0], after[1] - before[1]],
            want,
            "{label} flash routes"
        );
        if fast && eligible {
            assert_eq!(gpu.direct_tiles(), tiles_before, "{label} tile routes");
        }
        let result = s.clone_dtoh(&out)?;
        s.synchronize()?;
        Ok(result)
    };
    let reference = run(false)?;
    let actual = run(true)?;
    let peak = reference
        .iter()
        .zip(&actual)
        .map(|(a, b)| {
            assert!(a.is_finite() && b.is_finite(), "nonfinite output: {label}");
            (a.to_f32() - b.to_f32()).abs()
        })
        .fold(0f32, f32::max);
    assert!(peak < 0.005, "flash error {peak} for {label}");
    Ok(())
}

#[test]
#[ignore = "requires CUDA and VULK_T4_EXPERIMENT=flash or flash4 on T4"]
fn flash_attention_matches_reference() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Cuda::new(0)?;
    let mode = gpu
        .flash_mode()
        .expect("build with VULK_T4_EXPERIMENT=flash or flash4");
    let s = gpu.stream();
    let layout = Attention {
        heads: 16,
        dim: 128,
        kv_heads: 2,
        block: BLOCK,
        tables: &[],
        rows: &[],
    };
    let width = layout.heads * layout.dim;
    let pages = 1024usize;
    let len = pages * BLOCK * layout.kv_heads * layout.dim;
    let mut device = DeviceBatch::new(&gpu, layout, pages, 256, len, 4)?;
    let table = s.alloc_zeros::<f16>(layout.dim * 8321)?;
    let mut ids = s.alloc_zeros(256)?;
    let mut tmp = s.alloc_zeros::<f16>(2 * 4 * 8 * layout.heads * (layout.dim + 2))?;
    let mut batch = Batch::new(8321);
    let kv_data = |seed: usize, sign: f32| {
        (0..len)
            .map(|i| {
                let d = i % layout.dim;
                let h = (i / layout.dim) % layout.kv_heads;
                let tok = i / (layout.kv_heads * layout.dim);
                let head_bias = if h == 0 { -0.35 } else { 0.45 };
                let v = ((tok * seed + d * 13 + h * 71) % 967) as f32 / 321. - 1.5;
                f16::from_f32(sign * v + head_bias)
            })
            .collect::<Vec<_>>()
    };
    let q_data = |n: usize| {
        (0..width * n)
            .map(|i| {
                let d = i % layout.dim;
                let h = (i / layout.dim) % layout.heads;
                let r = i / width;
                let head_bias = (h as f32 - 7.5) * 0.08;
                let v = ((r * 97 + d * 29 + h * 53) % 967) as f32 / 321. - 1.5;
                f16::from_f32(v + head_bias)
            })
            .collect::<Vec<_>>()
    };
    let poison_tail = |buf: &mut [f16], map: &dyn Fn(usize) -> u32, end: usize| {
        let count = end.div_ceil(BLOCK);
        let tail = (map(count - 1) as usize + 1) * BLOCK;
        let unused = (tail - (count * BLOCK - end)) * layout.kv_heads * layout.dim
            ..tail * layout.kv_heads * layout.dim;
        buf[unused].fill(f16::NAN);
    };
    for shuffled in [false, true] {
        for (start, n, eligible) in [
            (0usize, 128usize, false),
            (0, 256, false),
            (128, 128, false),
            (1, 256, true),
            (200, 128, true),
            (256, 63, false),
            (256, 64, true),
            (256, 65, true),
            (256, 127, true),
            (256, 128, true),
            (304, 17, false),
            (304, 79, true),
            (1920, 128, true),
            (2048, 128, true),
            (3840, 128, true),
            (257, 256, true),
            (4095, 128, true),
            (8192, 128, true),
        ] {
            batch.clear();
            let end = start + n;
            let count = end.div_ceil(BLOCK);
            let map = |i: usize| {
                if shuffled {
                    ((i * 17 + 7) % pages) as u32
                } else {
                    i as u32
                }
            };
            let mut keys = kv_data(211, 1.0);
            let mut values = kv_data(163, -1.0);
            poison_tail(&mut keys, &map, end);
            poison_tail(&mut values, &map, end);
            let cache = LayerKv::Fp16 {
                k: s.clone_htod(&keys)?,
                v: s.clone_htod(&values)?,
            };
            batch.push(&vec![1; n], start, (0..count).map(map), true)?;
            let q = s.clone_htod(&q_data(n))?;
            assert_flash_parity(
                &gpu,
                &mut device,
                &batch,
                &table,
                &mut ids,
                &mut tmp,
                &cache,
                &q,
                mode,
                eligible,
                &format!("{start}+{n} shuffled={shuffled}"),
            )?;
        }
    }
    // Prefix hit with a non-aligned trailing page and padded query row (304 + 127 = 431).
    batch.clear();
    let (prefix_len, suffix_len) = (304usize, 127usize);
    let end = prefix_len + suffix_len;
    let total_pages = end.div_ceil(BLOCK);
    let map = |i: usize| ((i * 17 + 7) % pages) as u32;
    let mut keys = kv_data(199, 1.0);
    let mut values = kv_data(151, 1.0);
    poison_tail(&mut keys, &map, end);
    poison_tail(&mut values, &map, end);
    let cache = LayerKv::Fp16 {
        k: s.clone_htod(&keys)?,
        v: s.clone_htod(&values)?,
    };
    batch.push(
        &vec![1; suffix_len],
        prefix_len,
        (0..total_pages).map(map),
        true,
    )?;
    let q = s.clone_htod(&q_data(suffix_len))?;
    assert_flash_parity(
        &gpu,
        &mut device,
        &batch,
        &table,
        &mut ids,
        &mut tmp,
        &cache,
        &q,
        mode,
        true,
        "prefix_hit 304+127",
    )?;
    // Varying outlier logits exercise split-P residuals, exp2 underflow, and head separation.
    batch.clear();
    let (start, n) = (2048usize, 128usize);
    let count = (start + n).div_ceil(BLOCK);
    let map = |i: usize| ((i * 17 + 7) % pages) as u32;
    batch.push(&vec![1; n], start, (0..count).map(map), true)?;
    let mut keys = vec![f16::ZERO; len];
    let mut values = vec![f16::ZERO; len];
    for p in 0..count * BLOCK {
        let slot = map(p / BLOCK) as usize * BLOCK + p % BLOCK;
        for h in 0..layout.kv_heads {
            let base = (slot * layout.kv_heads + h) * layout.dim;
            let alt = if p % 17 == 0 {
                1.0
            } else if p % 3 == 0 {
                -0.25
            } else {
                0.5
            };
            keys[base] = f16::from_f32(if h == 0 { 40.0 * alt } else { -40.0 * alt });
            keys[base + 1] = f16::from_f32(-keys[base].to_f32() + ((p % 7) as f32 - 3.0) * 0.1);
            keys[base + 2] = f16::from_f32(((p * 5 + h * 11) % 13) as f32 - 6.0);
            values[base] = f16::from_f32(((p * 13 + h * 3) % 17) as f32 - 8.0);
            values[base + 1] = f16::from_f32(((p * 7 + h * 5) % 11) as f32 - 5.0);
        }
    }
    let mut queries = vec![f16::ZERO; width * n];
    for row in 0..n {
        for h in 0..layout.heads {
            let base = (row * layout.heads + h) * layout.dim;
            let sign = if h < 8 { 1.0 } else { -1.0 };
            queries[base] = f16::from_f32(sign * (38.0 + (h % 8) as f32 * 0.5));
            queries[base + 1] = f16::from_f32(sign * (1.0 + (row % 5) as f32 * 0.25));
            queries[base + 2] = f16::from_f32((h as f32 - 7.5) * 0.15);
        }
    }
    let cache = LayerKv::Fp16 {
        k: s.clone_htod(&keys)?,
        v: s.clone_htod(&values)?,
    };
    let q = s.clone_htod(&queries)?;
    assert_flash_parity(
        &gpu,
        &mut device,
        &batch,
        &table,
        &mut ids,
        &mut tmp,
        &cache,
        &q,
        mode,
        true,
        "outlier_varying 2048+128",
    )?;
    // Mixed batches must not enter the single-sequence flash kernel.
    batch.clear();
    batch.push(&vec![1; 64], 256, 0..20, true)?;
    batch.push(&[1], 1024, 300..365, true)?;
    device.plan.fast = true;
    device.upload(&gpu, &batch, &table, &mut ids)?;
    assert_eq!(device.plan.flash, None);
    assert_ne!(device.plan.tiles, 0);
    Ok(())
}
