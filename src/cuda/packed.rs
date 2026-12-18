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
                    .checked_add(4 * capacity + results)
                    .ok_or(CudaError::Layout)?,
            )?,
            plan: DeviceAttention {
                pages: s.alloc_zeros(table_entries)?,
                rows: s.alloc_zeros(2 * capacity)?,
                block: BLOCK as u32,
                dim: layout.dim as u32,
                heads: layout.heads as u32,
                groups: layout.kv_heads as u32,
                active: 0,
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
        self.scored = b.scores.len();
        self.max_score = b.scores.iter().copied().max().unwrap_or(0) as usize;
        let stream = gpu.stream();
        self.input.copy(
            gpu,
            [
                (&b.pages, &mut p.pages),
                (&b.rows, &mut p.rows),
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

    pub fn scatter(
        &self,
        gpu: &Cuda,
        k: &mut CudaSlice<f16>,
        v: &mut CudaSlice<f16>,
    ) -> Result<(), CudaError> {
        let p = &self.plan;
        let width = p.groups * p.dim;
        if p.active == 0
            || gpu.extent(k)? as usize != p.cache
            || gpu.extent(v)? as usize != p.cache
            || gpu.extent(&self.keys)? / width < p.active as u32
            || gpu.extent(&self.values)? / width < p.active as u32
        {
            return Err(CudaError::Layout);
        }
        // SAFETY: upload verified every destination slot against this layer capacity.
        // Batch::push gives each writer an exclusive page and distinct positions.
        unsafe {
            gpu.stream
                .launch_builder(&gpu.ops.scatter)
                .arg(&self.keys)
                .arg(&self.values)
                .arg(&self.slots)
                .arg(&width)
                .arg(k)
                .arg(v)
                .launch(grid(p.active as u32, 1, 256))?;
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
    let mut k = s.alloc_zeros::<f16>(64 * 64)?;
    let mut v = s.alloc_zeros::<f16>(64 * 64)?;
    s.memcpy_htod(&[f16::ONE; 256], &mut device.keys)?;
    s.memcpy_htod(&[f16::NEG_ONE; 256], &mut device.values)?;
    device.scatter(&gpu, &mut k, &mut v)?;
    let keys = s.clone_dtoh(&k)?;
    let values = s.clone_dtoh(&v)?;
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
