//! Checked launches. All buffers belong to one stream and outputs are exclusive views.
use super::*;
#[path = "cache.rs"]
mod cache;
pub(crate) use cache::LayerKv;
#[path = "packed.rs"]
mod packed;
pub(crate) use packed::DeviceBatch;

kernel_set! {
    attention: "paged_gqa",
    square: "square",
    greedy: "greedy",
    dequantize: "dequantize",
    quantized_product: "quantized_product",
    quantized_gemm: "quantized_gemm",
    qkv_store: "qkv_store",
    qkv_store_int8: "qkv_store_int8",
    int8_prefill: "paged_gqa_int8_prefill",
    int8_attention: "paged_gqa_int8",
    int8_half_attention: "paged_gqa_int8_half",
    quantize_scatter: "quantize_scatter_kv",
    #[cfg(test)]
    reconstruct: "reconstruct_kv",
    gate_up: "gate_up",
    residual_norm: "residual_norm",
    tile_attention: "paged_gqa_tile",
    wide_tile: "paged_gqa_tile4",
    flash_tile: "paged_gqa_flash",
    flash4_tile: "paged_gqa_flash4",
    wide_scan: "paged_gqa_parts4",
    partial_attention: "paged_gqa_parts",
    merge_attention: "paged_gqa_merge",
    half_attention: "paged_gqa_half",
    embedding: "embedding",
    norm: "rms_norm",
    add: "add_rows",
    rotary: "rotary",
    swiglu: "swiglu",
    gather: "gather_rows",
    scatter: "scatter_kv",
    cast: "cast_half",
}

/// Validated once for a maximum number of rows. Each launch selects a contiguous row range.
pub(crate) struct DeviceAttention {
    pages: CudaSlice<u32>,
    rows: CudaSlice<u32>,
    cache: usize,
    active: usize,
    wide: bool,
    flash: Option<attention::Flash>,
    prefill: bool,
    pub(crate) fast: bool,
    pub(crate) tiles: usize,
    pub(crate) mlp_tiles: bool,
    parts: u32,
    split: bool,
    dim: u32,
    heads: u32,
    groups: u32,
    block: u32,
}

fn grid(rows: u32, heads: u32, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (rows, heads, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Cuda {
    fn extent<T>(&self, x: &impl DeviceSlice<T>) -> Result<u32, CudaError> {
        if x.is_empty() || !Arc::ptr_eq(x.stream(), &self.stream) {
            return Err(CudaError::Layout);
        }
        u32::try_from(x.len()).map_err(|_| CudaError::Layout)
    }

    pub(crate) fn prepare_attention(
        &self,
        layout: Attention<'_>,
        queries: usize,
        cache: usize,
    ) -> Result<DeviceAttention, CudaError> {
        let (pages, rows) = layout.pack(queries, cache)?;
        Ok(DeviceAttention {
            pages: self.stream.clone_htod(&pages)?,
            rows: self.stream.clone_htod(&rows)?,
            cache,
            active: rows.len() / 2,
            wide: false,
            flash: None,
            prefill: false,
            fast: false,
            tiles: 0,
            mlp_tiles: false,
            parts: 0,
            split: false,
            dim: layout.dim as u32,
            heads: layout.heads as u32,
            groups: layout.kv_heads as u32,
            block: layout.block as u32,
        })
    }

    pub(crate) fn attention_into<T: driver::DeviceRepr + 'static>(
        &self,
        plan: &DeviceAttention,
        start: usize,
        q: CudaView<'_, f16>,
        cache: &LayerKv,
        mut out: CudaViewMut<'_, T>,
        scratch: Option<(&mut CudaSlice<f16>, &Timeline)>,
    ) -> Result<(), CudaError> {
        cache.check(self, plan)?;
        let n = self.extent(&q)?;
        let width = plan.heads * plan.dim;
        if !n.is_multiple_of(width)
            || n != self.extent(&out)?
            || start
                .checked_add((n / width) as usize)
                .is_none_or(|end| end > plan.active)
            || !Arc::ptr_eq(plan.rows.stream(), &self.stream)
        {
            return Err(CudaError::Layout);
        }
        use std::any::TypeId;
        let half = TypeId::of::<T>() == TypeId::of::<f16>() && plan.block == 16;
        if !half && TypeId::of::<T>() != TypeId::of::<f32>() {
            return Err(CudaError::Layout);
        }
        if half
            && start == 0
            && (n / width) as usize == plan.active
            && let LayerKv::Fp16 { k, v } = cache
        {
            if let Some(kind) = plan.flash {
                let Some((blocks, heads, threads)) =
                    attention::flash_grid(kind, plan.active, plan.heads, plan.groups, plan.dim)
                else {
                    return Err(CudaError::Layout);
                };
                if !Arc::ptr_eq(plan.pages.stream(), &self.stream)
                    || plan.rows.len() < 2 * plan.active
                {
                    return Err(CudaError::Layout);
                }
                let kernel = match kind {
                    attention::Flash::Single => &self.ops.flash_tile,
                    attention::Flash::Group4 => &self.ops.flash4_tile,
                };
                // SAFETY: upload verified one contiguous sequence within MAX_CONTEXT,
                // valid page entries and cache bounds. Checks above enforce block == 16,
                // dim == 128, exact KV grouping (and 4-head alignment without crossing
                // KV heads for flash4), matching stream and row-table extent. Callers pass
                // offset-0 or width-aligned f16 slices (4-byte aligned for q/out,
                // 16-byte aligned for k/v). Both kernels clamp padded rows and partial
                // KV pages, launch 64 threads (flash, 8 KiB smem) or 256 threads
                // (flash4, 32 KiB smem <= SM75 48 KiB default) with uniform __syncthreads().
                unsafe {
                    self.stream
                        .launch_builder(kernel)
                        .arg(&q)
                        .arg(k)
                        .arg(v)
                        .arg(&plan.pages)
                        .arg(&plan.rows)
                        .arg(&(plan.active as u32))
                        .arg(&plan.groups)
                        .arg(&plan.dim)
                        .arg(&mut out)
                        .launch(grid(blocks, heads, threads))?;
                }
                #[cfg(test)]
                {
                    self.routes.lock().unwrap().flash[kind.slot()] += 1;
                }
                return Ok(());
            }
            if plan.tiles != 0 {
                let tasks = plan
                    .rows
                    .slice(2 * plan.active..2 * plan.active + plan.tiles);
                // SAFETY: upload built disjoint tiles from the checked absolute rows.
                unsafe {
                    self.stream
                        .launch_builder(if plan.wide {
                            &self.ops.wide_tile
                        } else {
                            &self.ops.tile_attention
                        })
                        .arg(&q)
                        .arg(k)
                        .arg(v)
                        .arg(&plan.pages)
                        .arg(&plan.rows)
                        .arg(&tasks)
                        .arg(&plan.groups)
                        .arg(&plan.dim)
                        .arg(&mut out)
                        .launch(grid(plan.tiles as u32, plan.heads, 256))?;
                }
                #[cfg(test)]
                {
                    self.routes.lock().unwrap().tiles[usize::from(plan.wide)] += 1;
                }
                return Ok(());
            }
            if plan.parts != 0 {
                let (scratch, timeline) = scratch.ok_or(CudaError::Layout)?;
                self.extent(scratch)?;
                let parts = plan.parts;
                let len =
                    plan.active * plan.heads as usize * parts as usize * (plan.dim as usize + 2);
                let cfg = if plan.wide {
                    let Some((heads_y, parts_z, threads)) =
                        attention::parts4_grid(plan.heads, plan.groups, plan.dim, parts)
                    else {
                        return Err(CudaError::Layout);
                    };
                    if plan.active != 1
                        || !Arc::ptr_eq(plan.pages.stream(), &self.stream)
                        || plan.rows.len() < 2
                    {
                        return Err(CudaError::Layout);
                    }
                    LaunchConfig {
                        grid_dim: (1, heads_y, parts_z),
                        block_dim: (threads, 1, 1),
                        shared_mem_bytes: 0,
                    }
                } else {
                    let mut c = grid(n / width, plan.heads, plan.dim);
                    c.grid_dim.2 = parts;
                    c
                };
                // SAFETY: the full CUDA allocation is aligned and exclusively borrowed.
                // The first launch initializes each FP32 record before the merge reads it.
                // For wide_scan (paged_gqa_parts4), upload validated page/row bounds and
                // checks above enforce single-row, dim == 128, parts == 8, 2-head alignment
                // without crossing KV heads, and matching stream/row extent; callers pass
                // width-aligned f16 slices (8-byte aligned for uint2 loads in q/k/v), and
                // smem is 8,320 B <= SM75 48 KiB default.
                unsafe {
                    let mut tmp = scratch.transmute_mut::<f32>(len).ok_or(CudaError::Layout)?;
                    self.stream
                        .launch_builder(if plan.wide {
                            &self.ops.wide_scan
                        } else {
                            &self.ops.partial_attention
                        })
                        .arg(&q)
                        .arg(k)
                        .arg(v)
                        .arg(&plan.pages)
                        .arg(&plan.rows)
                        .arg(&plan.groups)
                        .arg(&plan.dim)
                        .arg(&mut tmp)
                        .launch(cfg)?;
                    timeline.layer(self, "kv_scan")?;
                    self.stream
                        .launch_builder(&self.ops.merge_attention)
                        .arg(&tmp.slice(..))
                        .arg(&parts)
                        .arg(&plan.dim)
                        .arg(&mut out)
                        .launch(grid(n / width, plan.heads, 32))?;
                }
                #[cfg(test)]
                {
                    self.routes.lock().unwrap().scans[usize::from(plan.wide)] += 1;
                }
                return Ok(());
            }
        }
        let rows_per_block = if half
            && matches!(cache, LayerKv::Int8 { .. })
            && plan.prefill
            && !plan.split
            && plan.dim == 64
            && n / width >= 64
            && (n / width).is_multiple_of(4)
        {
            4
        } else {
            1
        };
        let kernel = match (cache, half) {
            (LayerKv::Fp16 { .. }, false) => &self.ops.attention,
            (LayerKv::Fp16 { .. }, true) => &self.ops.half_attention,
            (LayerKv::Int8 { .. }, false) => &self.ops.int8_attention,
            (LayerKv::Int8 { .. }, true) if rows_per_block == 4 => &self.ops.int8_prefill,
            (LayerKv::Int8 { .. }, true) => &self.ops.int8_half_attention,
        };
        // Each row is a pair of (table offset, inclusive absolute position).
        let rows = plan
            .rows
            .slice(2 * start..2 * (start + (n / width) as usize));
        // Parallelize a single decode across history. Prefill already has parallel rows.
        let threads = if (n == width && start >= 128) || plan.split {
            256
        } else {
            32
        };
        // SAFETY: pack validated these rows and cache extents. Each block has one
        // or eight whole warps, and dim is constrained to 64 or 128.
        unsafe {
            let mut launch = self.stream.launch_builder(kernel);
            launch.arg(&q);
            match cache {
                LayerKv::Fp16 { k, v } => launch.arg(k).arg(v),
                LayerKv::Int8 { k, v, ks, vs } => launch.arg(k).arg(v).arg(ks).arg(vs),
            };
            launch
                .arg(&plan.pages)
                .arg(&rows)
                .arg(&plan.block)
                .arg(&plan.groups)
                .arg(&plan.dim)
                .arg(&mut out)
                .launch(grid(n / width / rows_per_block, plan.heads, threads))?
        };
        Ok(())
    }

    pub(crate) fn embedding(
        &self,
        ids: &[u32],
        device_ids: &mut CudaSlice<u32>,
        weights: &CudaSlice<f16>,
        out: CudaViewMut<'_, f16>,
    ) -> Result<(), CudaError> {
        self.check_ids(ids, device_ids, weights, out.len())?;
        self.stream.memcpy_htod(ids, device_ids)?;
        self.embed_uploaded(ids.len(), device_ids, weights, out)
    }

    pub(crate) fn check_ids(
        &self,
        ids: &[u32],
        device_ids: &CudaSlice<u32>,
        weights: &CudaSlice<f16>,
        n: usize,
    ) -> Result<(), CudaError> {
        if ids.is_empty()
            || ids.len() > self.extent(device_ids)? as usize
            || n == 0
            || n > u32::MAX as usize
            || !n.is_multiple_of(ids.len())
            || !Arc::ptr_eq(weights.stream(), &self.stream)
        {
            return Err(CudaError::Layout);
        }
        let width = (n / ids.len()) as u32;
        if width > i32::MAX as u32 || !weights.len().is_multiple_of(width as usize) {
            return Err(CudaError::Layout);
        }
        let vocab = weights.len() / width as usize;
        if let Some(position) = ids.iter().position(|&id| id as usize >= vocab) {
            return Err(CudaError::Token {
                id: ids[position],
                position,
                vocab,
            });
        }
        Ok(())
    }
    pub(crate) fn embed_uploaded(
        &self,
        count: usize,
        device_ids: &CudaSlice<u32>,
        weights: &CudaSlice<f16>,
        mut out: CudaViewMut<'_, f16>,
    ) -> Result<(), CudaError> {
        let n = self.extent(&out)? as usize;
        if count == 0
            || count > self.extent(device_ids)? as usize
            || !n.is_multiple_of(count)
            || !Arc::ptr_eq(weights.stream(), &self.stream)
        {
            return Err(CudaError::Layout);
        }
        let width = (n / count) as u32;
        let vocab = u32::try_from(weights.len() / width as usize).map_err(|_| CudaError::Layout)?;
        if !weights.len().is_multiple_of(width as usize) || vocab == 0 || width > i32::MAX as u32 {
            return Err(CudaError::Layout);
        }
        // SAFETY: the kernel bounds device IDs and each block owns one complete row.
        unsafe {
            self.stream
                .launch_builder(&self.ops.embedding)
                .arg(device_ids)
                .arg(weights)
                .arg(&vocab)
                .arg(&width)
                .arg(&mut out)
                .launch(grid(count as u32, 1, 256))?
        };
        Ok(())
    }

    pub(crate) fn rms_norm(
        &self,
        x: CudaView<'_, f16>,
        w: &CudaSlice<f16>,
        epsilon: f32,
        mut out: CudaViewMut<'_, f16>,
    ) -> Result<(), CudaError> {
        let n = self.extent(&x)?;
        let width = self.extent(w)?;
        if !n.is_multiple_of(width) || n != self.extent(&out)? || width > i32::MAX as u32 {
            return Err(CudaError::Layout);
        }
        // SAFETY: one whole row per block, with one shared reduction slot for each of 256 threads.
        unsafe {
            self.stream
                .launch_builder(&self.ops.norm)
                .arg(&x)
                .arg(w)
                .arg(&width)
                .arg(&epsilon)
                .arg(&mut out)
                .launch(grid(n / width, 1, 256))?
        };
        Ok(())
    }

    pub(crate) fn add(
        &self,
        mut x: CudaViewMut<'_, f16>,
        y: CudaView<'_, f16>,
    ) -> Result<(), CudaError> {
        let n = self.extent(&x)?;
        let width = self.extent(&y)?;
        if !n.is_multiple_of(width) {
            return Err(CudaError::Layout);
        }
        // SAFETY: the kernel bounds-checks x and addresses y modulo its nonzero extent.
        unsafe {
            self.stream
                .launch_builder(&self.ops.add)
                .arg(&mut x)
                .arg(&y)
                .arg(&width)
                .arg(&n)
                .launch(grid(n.div_ceil(256), 1, 256))?
        };
        Ok(())
    }

    pub(crate) fn rotary(
        &self,
        mut x: CudaViewMut<'_, f16>,
        table: CudaView<'_, f16>,
        dim: usize,
    ) -> Result<(), CudaError> {
        let n = self.extent(&x)?;
        let angles = self.extent(&table)?;
        if !matches!(dim, 64 | 128)
            || !angles.is_multiple_of(dim as u32)
            || !n.is_multiple_of(angles)
            || n / angles > 65535
        {
            return Err(CudaError::Layout);
        }
        // SAFETY: each thread owns two elements within a full head and reads the matching row.
        unsafe {
            self.stream
                .launch_builder(&self.ops.rotary)
                .arg(&mut x)
                .arg(&table)
                .launch(grid(angles / dim as u32, n / angles, dim as u32 / 2))?
        };
        Ok(())
    }

    pub(crate) fn swiglu(
        &self,
        mut gate: CudaViewMut<'_, f16>,
        up: CudaView<'_, f16>,
    ) -> Result<(), CudaError> {
        let n = self.extent(&gate)?;
        if n != self.extent(&up)? {
            return Err(CudaError::Layout);
        }
        // SAFETY: both arrays have n elements and the kernel guards the final block.
        unsafe {
            self.stream
                .launch_builder(&self.ops.swiglu)
                .arg(&mut gate)
                .arg(&up)
                .arg(&n)
                .launch(grid(n.div_ceil(256), 1, 256))?
        };
        Ok(())
    }

    pub(crate) fn cast_half(
        &self,
        x: CudaView<'_, f32>,
        mut out: CudaViewMut<'_, f16>,
    ) -> Result<(), CudaError> {
        let n = self.extent(&x)?;
        if n != self.extent(&out)? {
            return Err(CudaError::Layout);
        }
        // SAFETY: both arrays have n elements and the kernel guards the final block.
        unsafe {
            self.stream
                .launch_builder(&self.ops.cast)
                .arg(&x)
                .arg(&mut out)
                .arg(&n)
                .launch(grid(n.div_ceil(256), 1, 256))?
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA device"]
    fn kernels_handle_tails_and_reject_invalid_views() -> Result<(), CudaError> {
        let gpu = Cuda::new(0)?;
        let s = gpu.stream();
        let input: Vec<_> = (0..257).map(|i| i as f32 / 8. - 16.).collect();
        let x = s.clone_htod(&input)?;
        let mut gate = s.alloc_zeros::<f16>(input.len())?;
        let up = s.clone_htod(&[f16::from_f32(2.); 257])?;
        gpu.cast_half(x.as_view(), gate.as_view_mut())?;
        gpu.swiglu(gate.as_view_mut(), up.as_view())?;
        let values = s.clone_dtoh(&gate)?;
        s.synchronize()?;
        for (i, (&g, &y)) in input.iter().zip(&values).enumerate() {
            let expected = f16::from_f32(g / (1. + (-g).exp())).to_f32() * 2.;
            assert!((y.to_f32() - expected).abs() <= 1e-5, "at {i}");
        }
        let mut ids = s.alloc_zeros::<u32>(2)?;
        let mut out = s.alloc_zeros::<f16>(257)?;
        let foreign = s.context().new_stream()?.alloc_zeros::<f16>(257)?;
        assert!(
            gpu.embedding(&[1], &mut ids, &up, out.as_view_mut())
                .is_err()
        );
        assert!(gpu.cast_half(x.as_view(), out.slice_mut(..256)).is_err());
        assert!(gpu.swiglu(out.as_view_mut(), foreign.as_view()).is_err());
        assert!(gpu.add(out.as_view_mut(), up.slice(..2)).is_err());
        assert!(gpu.rotary(out.as_view_mut(), up.as_view(), 64).is_err());
        assert!(
            gpu.rms_norm(gate.as_view(), &up, 1e-6, out.slice_mut(..256))
                .is_err()
        );
        assert!(
            gpu.linear_into(up.as_view(), &up, 257, out.as_view_mut())
                .is_err()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn split_decode_agrees_with_single_warp_and_ignores_future_rows() -> Result<(), CudaError> {
        let gpu = Cuda::new(0)?;
        let s = gpu.stream();
        for dim in [64, 128] {
            let width = dim * 2;
            let end = 256;
            let rows: Vec<_> = (0..=end as u32).map(|i| (0, i)).collect();
            let pages: Vec<_> = (0..17).rev().collect();
            let layout = Attention {
                dim,
                heads: 2,
                kv_heads: 1,
                block: 16,
                tables: &[&pages],
                rows: &rows,
            };
            let len = 17 * 16 * dim;
            let plan = gpu.prepare_attention(layout, rows.len() * width, len)?;
            let make = |n: usize| {
                (0..n)
                    .map(|i| f16::from_f32(((i * 37 % 103) as f32 - 51.) / 32.))
                    .collect::<Vec<_>>()
            };
            let q = s.clone_htod(&make(width))?;
            let mut data = make(len);
            // The last logical block maps to physical page zero. Only slot zero is live.
            data[dim..16 * dim].fill(f16::NAN);
            let kv = LayerKv::Fp16 {
                k: s.clone_htod(&data)?,
                v: s.clone_htod(&data)?,
            };
            let mut out = s.alloc_zeros::<f32>(width)?;
            gpu.attention_into(&plan, end, q.as_view(), &kv, out.as_view_mut(), None)?;
            let actual = s.clone_dtoh(&out)?;
            let mut tiled = s.alloc_zeros::<f16>(width)?;
            gpu.attention_into(&plan, end, q.as_view(), &kv, tiled.as_view_mut(), None)?;
            let halves = s.clone_dtoh(&tiled)?;
            s.synchronize()?;
            assert!(actual.iter().map(|&x| f16::from_f32(x)).eq(halves));
            let expected = gpu.attention(
                Attention {
                    rows: &rows[end..],
                    ..layout
                },
                &make(width),
                &data,
                &data,
            )?;
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 2e-5);
            }
            for start in [end + 1, usize::MAX] {
                assert!(
                    gpu.attention_into(&plan, start, q.as_view(), &kv, out.as_view_mut(), None)
                        .is_err()
                );
            }
        }
        Ok(())
    }
}
