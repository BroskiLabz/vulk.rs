//! Dispatch decisions are made once per packed step, before any layer launches.
use crate::batch::Batch;

// Select once per build, before NVRTC compilation and graph capture.
// An explicit list replaces the T4 default so each path can be measured alone.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct Experiment {
    pub prefill: bool,
    pub decode: bool,
    pub mlp: bool,
    pub flash: bool,
    pub flash4: bool,
    pub chunk2: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Flash {
    Single,
    Group4,
}

#[cfg(test)]
impl Flash {
    pub(crate) fn slot(self) -> usize {
        match self {
            Self::Single => 0,
            Self::Group4 => 1,
        }
    }
}

impl Experiment {
    pub fn flash_mode(self) -> Option<Flash> {
        if self.flash4 {
            Some(Flash::Group4)
        } else if self.flash {
            Some(Flash::Single)
        } else {
            None
        }
    }
    pub fn select(spec: Option<&str>, t4: bool) -> Result<Self, super::CudaError> {
        let mut selected = Self::default();
        let spec = spec.unwrap_or("prefill,chunk2");
        if spec != "baseline" {
            for name in spec.split(',') {
                match name {
                    "prefill" if !selected.prefill => selected.prefill = true,
                    "decode" if !selected.decode => selected.decode = true,
                    "mlp" if !selected.mlp => selected.mlp = true,
                    "flash" if !selected.flash => selected.flash = true,
                    "flash4" if !selected.flash4 => selected.flash4 = true,
                    "chunk2" if !selected.chunk2 => selected.chunk2 = true,
                    _ => return Err(super::CudaError::Devices("invalid VULK_T4_EXPERIMENT")),
                }
            }
        }
        Ok(if t4 { selected } else { Self::default() })
    }

    pub fn defines(self) -> &'static str {
        match (self.prefill, self.decode) {
            (false, false) => "",
            (true, false) => "#define VULK_PREFILL\n",
            (false, true) => "#define VULK_DECODE\n",
            (true, true) => "#define VULK_PREFILL\n#define VULK_DECODE\n",
        }
    }
}

#[cfg(test)]
#[derive(Default, Debug)]
pub(crate) struct Routes {
    // Count successful host launches. Replaying a captured graph does not
    // issue a second host launch for every layer.
    pub tiles: [usize; 2],
    // [single, group4]
    pub flash: [usize; 2],
    pub scans: [usize; 2],
    pub accepted: [usize; 2],
    pub fallback: [usize; 2],
}

pub(super) fn has_pos_256(rows: &[[u32; 2]]) -> bool {
    rows.iter().any(|row| row[1] >= 256)
}

pub(super) fn is_second_chunk(rows: &[[u32; 2]]) -> bool {
    rows.len() == 128 && rows[0][1] == 128 && contiguous(rows)
}

pub(super) fn tiles(rows: &[[u32; 2]], tasks: &mut [u32], allow_chunk2: bool) -> usize {
    if rows.len() < 64 || (!has_pos_256(rows) && !(allow_chunk2 && is_second_chunk(rows))) {
        return 0;
    }
    let mut first = 0;
    let mut count = 0;
    while first < rows.len() {
        let [table, pos] = rows[first];
        let mut len = 1;
        while len < 8 && rows.get(first + len) == Some(&[table, pos + len as u32]) {
            len += 1;
        }
        // Both fields fit since a packed step has at most 256 rows.
        tasks[count] = first as u32 | ((len as u32) << 16);
        count += 1;
        first += len;
    }
    if count == rows.len() { 0 } else { count }
}

pub(super) fn partitions(b: &Batch) -> u32 {
    let n = b.ids.len();
    if n > 4 || n != b.sequences || n != b.scores.len() {
        return 0;
    }
    match b.rows.as_chunks::<2>().0.iter().map(|r| r[1]).min() {
        Some(512..) => 8,
        _ => 0,
    }
}

// Only the two profiled Qwen 3B MLP shapes on T4. Keep decode, verification
// and ordinary short prompts on their existing cuBLAS algorithm.
pub(super) fn mlp_algorithm(
    rows: i32,
    width: i32,
    output: i32,
) -> Option<cudarc::cublas::sys::cublasGemmAlgo_t> {
    use cudarc::cublas::sys::cublasGemmAlgo_t::*;
    match (rows, width, output) {
        (128, 2048, 22016) => Some(CUBLAS_GEMM_ALGO14_TENSOR_OP),
        (128, 11008, 2048) => Some(CUBLAS_GEMM_ALGO7_TENSOR_OP),
        _ => None,
    }
}

pub(super) fn flash(
    experiment: Experiment,
    shape: (u32, u32, u32),
    batch: &Batch,
    tiles: usize,
) -> Option<Flash> {
    let rows = batch.rows.as_chunks::<2>().0;
    if !(shape == (16, 2, 128)
        && batch.sequences == 1
        && tiles != 0
        && has_pos_256(rows)
        && contiguous(rows))
    {
        return None;
    }
    experiment.flash_mode()
}

pub(super) fn flash_grid(
    kind: Flash,
    active: usize,
    heads: u32,
    groups: u32,
    dim: u32,
) -> Option<(u32, u32, u32)> {
    if dim != 128 || groups == 0 || !heads.is_multiple_of(groups) || heads > 65535 {
        return None;
    }
    let blocks = u32::try_from(active).ok()?.div_ceil(16);
    if blocks == 0 {
        return None;
    }
    match kind {
        Flash::Single => Some((blocks, heads, 64)),
        Flash::Group4 => {
            if !heads.is_multiple_of(4) || !(heads / groups).is_multiple_of(4) {
                return None;
            }
            Some((blocks, heads / 4, 256))
        }
    }
}

pub(super) fn parts4_grid(
    heads: u32,
    groups: u32,
    dim: u32,
    parts: u32,
) -> Option<(u32, u32, u32)> {
    if dim != 128
        || parts != 8
        || heads == 0
        || groups == 0
        || heads > 65535
        || !heads.is_multiple_of(groups)
        || !heads.is_multiple_of(2)
        || !(heads / groups).is_multiple_of(2)
    {
        return None;
    }
    Some((heads / 2, parts, 512))
}

pub(super) fn contiguous(rows: &[[u32; 2]]) -> bool {
    let Some(&[table, start]) = rows.first() else {
        return false;
    };
    rows.iter().enumerate().all(|(i, &[t, pos])| {
        t == table && u32::try_from(i).ok().and_then(|d| start.checked_add(d)) == Some(pos)
    })
}

// Only direct prefill can depend on an exact history length. For decode
// the eight-part shape is fixed at graph capture and shared across histories.
pub(super) fn wide(
    experiment: Experiment,
    shape: (u32, u32, u32),
    batch: &Batch,
    parts: u32,
) -> bool {
    shape == (16, 2, 128)
        && batch.sequences == 1
        && match batch.ids.len() {
            1 => experiment.decode && parts == 8,
            128 => experiment.prefill && batch.rows[1] >= 2048,
            _ => false,
        }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::Batch;

    #[test]
    fn tiles_stop_at_sequence_and_position_boundaries() {
        let mut rows = vec![[0, 2048], [131, 0]];
        rows.extend((256..318).map(|pos| [132, pos]));
        rows.extend((320..337).map(|pos| [132, pos]));
        let mut work = [0; 256];
        let count = tiles(&rows, &mut work, false);
        let mut covered = 0;
        for &task in &work[..count] {
            let first = task as usize & 0xffff;
            let len = (task >> 16) as usize;
            assert_eq!(first, covered);
            assert!((1..=8).contains(&len));
            for i in 0..len {
                assert_eq!(rows[first + i], [rows[first][0], rows[first][1] + i as u32]);
            }
            covered += len;
        }
        assert_eq!(covered, rows.len());
        assert_eq!(tiles(&[[0, 301]; 64], &mut work, false), 0);
        let rows: Vec<_> = (0..256).map(|i| [0, 256 + i]).collect();
        assert_eq!(tiles(&rows, &mut work, false), 32);
        assert_eq!(tiles(&rows[..63], &mut work, false), 0);
        assert_eq!(
            tiles(
                &(0..128).map(|i| [0, i]).collect::<Vec<_>>(),
                &mut work,
                false
            ),
            0
        );
    }

    #[test]
    fn t4_chunk2_only_tiles_full_contiguous_second_chunk() {
        let mut work = [0; 256];
        let range = |table: u32, start: u32, len: usize| -> Vec<[u32; 2]> {
            (0..len).map(|i| [table, start + i as u32]).collect()
        };
        // 63/64-row boundary checks (chunk 2 requires a full 128-row contiguous chunk).
        for (start, len, want_base, want_c2) in [
            (0u32, 63usize, 0, 0),
            (0, 64, 0, 0),
            (128, 63, 0, 0),
            (128, 64, 0, 0),
            (192, 64, 0, 0),
            (193, 64, 8, 8),
            (256, 63, 0, 0),
            (256, 64, 8, 8),
        ] {
            let rows = range(0, start, len);
            assert_eq!(tiles(&rows, &mut work, false), want_base, "{start}+{len}");
            assert_eq!(tiles(&rows, &mut work, true), want_c2, "{start}+{len}");
        }
        // Fresh prompt lengths 127, 128, 129, 255, 256, 257 chunked by 128.
        for (prompt, want_base, want_c2) in [
            (127usize, vec![0usize], vec![0usize]),
            (128, vec![0], vec![0]),
            (129, vec![0, 0], vec![0, 0]),
            (255, vec![0, 0], vec![0, 0]),
            (256, vec![0, 0], vec![0, 16]),
            (257, vec![0, 0, 0], vec![0, 16, 0]),
        ] {
            let all = range(0, 0, prompt);
            let got_base: Vec<_> = all
                .chunks(128)
                .map(|c| tiles(c, &mut work, false))
                .collect();
            let got_c2: Vec<_> = all.chunks(128).map(|c| tiles(c, &mut work, true)).collect();
            assert_eq!(got_base, want_base, "prompt={prompt} base");
            assert_eq!(got_c2, want_c2, "prompt={prompt} chunk2");
        }
        // Cached prefix hits and partial/mixed second chunks.
        assert_eq!(tiles(&range(0, 128, 64), &mut work, true), 0);
        assert_eq!(tiles(&range(0, 128, 127), &mut work, true), 0);
        assert_eq!(tiles(&range(0, 128, 128), &mut work, false), 0);
        assert_eq!(tiles(&range(0, 128, 128), &mut work, true), 16);
        assert_eq!(tiles(&range(132, 128, 128), &mut work, true), 16);
        let mut two_tables = range(0, 128, 64);
        two_tables.extend(range(1, 192, 64));
        assert_eq!(tiles(&two_tables, &mut work, true), 0);
        assert_eq!(tiles(&[[0, 128]; 128], &mut work, true), 0);
        assert!(is_second_chunk(&range(0, 128, 128)));
        assert!(!has_pos_256(&range(0, 128, 128)));
        assert!(!is_second_chunk(&range(0, 127, 128)));
        assert!(!is_second_chunk(&range(0, 129, 128)));
        assert!(!is_second_chunk(&range(0, 128, 127)));
        // Mixed: 127 rows of 128..=254 + 1 decode row at 10 (128 total, non-contiguous).
        let mut mixed_lo = range(0, 128, 127);
        mixed_lo.push([1, 10]);
        assert_eq!(tiles(&mixed_lo, &mut work, true), 0);
        // Mixed: 127 rows of 128..=254 + 1 decode row at 256 (hits existing pos >= 256 rule).
        let mut mixed_hi = range(0, 128, 127);
        mixed_hi.push([1, 256]);
        assert_eq!(tiles(&mixed_hi, &mut work, false), 17);
        assert_eq!(tiles(&mixed_hi, &mut work, true), 17);
        // Mixed: full 128-row chunk 128..=255 + 1 decode row at 10 (129 total, non-contiguous).
        let mut mixed_129 = range(0, 128, 128);
        mixed_129.push([1, 10]);
        assert_eq!(tiles(&mixed_129, &mut work, true), 0);
        // Non-T4 ignores chunk2, while the T4 default enables chunk2.
        assert!(Experiment::select(None, true).unwrap().chunk2);
        assert!(!Experiment::select(Some("prefill"), true).unwrap().chunk2);
        assert!(
            Experiment::select(Some("prefill,chunk2"), true)
                .unwrap()
                .chunk2
        );
        assert!(!Experiment::select(Some("chunk2"), false).unwrap().chunk2);
    }

    #[test]
    fn partitions_require_small_independent_long_decodes() {
        for (start, expected) in [(127, 0), (511, 0), (512, 8), (2048, 8), (8192, 8)] {
            let mut b = Batch::new(32768);
            b.push(&[42], start, 0..=(start / 16) as u32, true).unwrap();
            assert_eq!(partitions(&b), expected);
            b.push(&[43], 1, [3000], true).unwrap();
            assert_eq!(partitions(&b), 0);
        }
        let mut b = Batch::new(4096);
        b.verify(&[1, 2], 1024, 0..65).unwrap();
        assert_eq!(partitions(&b), 0);
        b.clear();
        b.push(&[1], 1024, 0..65, false).unwrap();
        assert_eq!(partitions(&b), 0);
        b.clear();
        for row in 0..5 {
            let page = row * 33;
            b.push(&[42], 512, page..page + 33, true).unwrap();
            assert_eq!(partitions(&b), if row < 4 { 8 } else { 0 });
        }
    }

    #[test]
    fn t4_mlp_selection_excludes_decode_and_unrelated_shapes() {
        assert!(mlp_algorithm(128, 2048, 22016).is_some());
        assert!(mlp_algorithm(128, 11008, 2048).is_some());
        for (rows, width, output) in [
            (1, 2048, 22016),
            (127, 11008, 2048),
            (128, 2048, 2048),
            (128, 896, 9728),
            (256, 2048, 22016),
        ] {
            assert!(mlp_algorithm(rows, width, output).is_none());
        }
    }
    #[test]
    fn only_t4_defaults_to_prefill_and_chunk2() {
        let off = Experiment::default();
        let default_t4 = Experiment {
            prefill: true,
            chunk2: true,
            ..off
        };
        assert_eq!(Experiment::select(None, true).unwrap(), default_t4);
        assert_eq!(Experiment::select(None, false).unwrap(), off);
        assert_eq!(default_t4.defines(), "#define VULK_PREFILL\n");
        assert_eq!(off.defines(), "");
        for t4 in [false, true] {
            assert_eq!(Experiment::select(Some("baseline"), t4).unwrap(), off);
        }
    }

    #[test]
    fn explicit_experiments_replace_the_default() {
        let off = Experiment::default();
        for bad in [
            "",
            "prefill,",
            "decode,decode",
            "other",
            "baseline,mlp",
            "prefill,baseline",
            " prefill",
        ] {
            for t4 in [false, true] {
                assert!(Experiment::select(Some(bad), t4).is_err());
            }
        }
        for mask in 1..64 {
            let names = ["prefill", "decode", "mlp", "flash", "flash4", "chunk2"];
            let list = (0..6)
                .filter(|&i| mask & (1 << i) != 0)
                .map(|i| names[i])
                .collect::<Vec<_>>()
                .join(",");
            let spec = Some(list.as_str());
            assert_eq!(Experiment::select(spec, false).unwrap(), off);
            let selected = Experiment::select(spec, true).unwrap();
            assert_eq!(selected.prefill, mask & 1 != 0);
            assert_eq!(selected.decode, mask & 2 != 0);
            assert_eq!(selected.mlp, mask & 4 != 0);
            assert_eq!(selected.flash, mask & 8 != 0);
            assert_eq!(selected.flash4, mask & 16 != 0);
            assert_eq!(selected.chunk2, mask & 32 != 0);
            assert_eq!(
                selected.defines().contains("VULK_PREFILL"),
                selected.prefill
            );
            assert_eq!(selected.defines().contains("VULK_DECODE"), selected.decode);
        }
    }

    #[test]
    fn t4_flash_attention_requires_single_contiguous_tiled_sequence() {
        let on = Experiment::select(Some("flash"), true).unwrap();
        let g4 = Experiment::select(Some("flash4"), true).unwrap();
        let both = Experiment::select(Some("flash,flash4"), true).unwrap();
        let both_rev = Experiment::select(Some("flash4,flash"), true).unwrap();
        let off = Experiment::select(None, true).unwrap();
        let non_t4_f = Experiment::select(Some("flash"), false).unwrap();
        let non_t4 = Experiment::select(Some("flash4"), false).unwrap();
        let shape = (16, 2, 128);
        let mut work = [0; 256];
        let mut b = Batch::new(8192);
        for (start, n, eligible) in [
            (0, 128, false),
            (0, 256, false),
            (128, 128, false),
            (200, 128, true),
            (256, 63, false),
            (256, 64, true),
            (256, 127, true),
            (256, 128, true),
            (1920, 128, true),
            (2048, 128, true),
            (3840, 128, true),
            (2048, 1, false),
        ] {
            b.clear();
            b.push(&vec![1; n], start, 0..(start + n).div_ceil(16) as u32, true)
                .unwrap();
            let count = tiles(b.rows.as_chunks::<2>().0, &mut work, false);
            assert_eq!(
                flash(on, shape, &b, count),
                eligible.then_some(Flash::Single)
            );
            assert_eq!(
                flash(g4, shape, &b, count),
                eligible.then_some(Flash::Group4)
            );
            assert_eq!(
                flash(both, shape, &b, count),
                eligible.then_some(Flash::Group4)
            );
            assert_eq!(
                flash(both_rev, shape, &b, count),
                eligible.then_some(Flash::Group4)
            );
            assert_eq!(flash(off, shape, &b, count), None);
            assert_eq!(flash(non_t4_f, shape, &b, count), None);
            assert_eq!(flash(non_t4, shape, &b, count), None);
            assert_eq!(flash(on, (14, 2, 64), &b, count), None);
            assert_eq!(flash(g4, (14, 2, 64), &b, count), None);
        }
        assert_eq!(
            flash_grid(Flash::Single, 128, 16, 2, 128),
            Some((8, 16, 64))
        );
        assert_eq!(
            flash_grid(Flash::Group4, 128, 16, 2, 128),
            Some((8, 4, 256))
        );
        assert_eq!(flash_grid(Flash::Group4, 128, 12, 6, 128), None);
        assert_eq!(flash_grid(Flash::Group4, 128, 14, 2, 128), None);
        assert_eq!(flash_grid(Flash::Single, 128, 16, 0, 128), None);
        assert_eq!(flash_grid(Flash::Single, 128, 16, 2, 64), None);
        assert_eq!(flash_grid(Flash::Group4, 0, 16, 2, 128), None);
        assert_eq!(parts4_grid(16, 2, 128, 8), Some((8, 8, 512)));
        assert_eq!(parts4_grid(0, 2, 128, 8), None);
        assert_eq!(parts4_grid(14, 2, 128, 8), None);
        assert_eq!(parts4_grid(15, 3, 128, 8), None);
        assert_eq!(parts4_grid(6, 6, 128, 8), None);
        assert_eq!(parts4_grid(16, 3, 128, 8), None);
        assert_eq!(parts4_grid(65536, 2, 128, 8), None);
        assert_eq!(parts4_grid(16, 0, 128, 8), None);
        assert_eq!(parts4_grid(16, 2, 64, 8), None);
        assert_eq!(parts4_grid(16, 2, 128, 4), None);
        let chunk2_flash = Experiment::select(Some("chunk2,flash"), true).unwrap();
        let chunk2_flash4 = Experiment::select(Some("chunk2,flash4"), true).unwrap();
        b.clear();
        b.push(&vec![1; 128], 128, 0..16, true).unwrap();
        let c2_count = tiles(b.rows.as_chunks::<2>().0, &mut work, true);
        assert_eq!(c2_count, 16);
        assert_eq!(flash(on, shape, &b, c2_count), None);
        assert_eq!(flash(g4, shape, &b, c2_count), None);
        assert_eq!(flash(chunk2_flash, shape, &b, c2_count), None);
        assert_eq!(flash(chunk2_flash4, shape, &b, c2_count), None);
        b.clear();
        b.push(&vec![1; 64], 256, 0..20, true).unwrap();
        b.push(&[1], 1024, 300..365, true).unwrap();
        let count = tiles(b.rows.as_chunks::<2>().0, &mut work, false);
        assert_eq!(flash(on, shape, &b, count), None);
        assert_eq!(flash(g4, shape, &b, count), None);
        assert!(contiguous(&[[0, 10], [0, 11], [0, 12]]));
        assert!(!contiguous(&[[0, 10], [0, 12]]));
        assert!(!contiguous(&[[0, 10], [1, 11]]));
        assert!(!contiguous(&[[0, u32::MAX], [0, 0]]));
        assert!(!contiguous(&[]));
    }

    #[test]
    fn t4_wide_attention_requires_one_long_sequence() {
        let both = Experiment::select(Some("prefill,decode"), true).unwrap();
        let mut b = Batch::new(8192);
        let shape = (16, 2, 128);
        for (start, n, eligible) in [
            (0, 128, false),
            (1920, 128, false),
            (2048, 128, true),
            (2048, 127, false),
            (511, 1, false),
            (512, 1, true),
            (4096, 1, true),
        ] {
            b.clear();
            b.push(&vec![1; n], start, 0..(start + n).div_ceil(16) as u32, true)
                .unwrap();
            for spec in [
                None,
                Some("baseline"),
                Some("prefill"),
                Some("decode"),
                Some("prefill,decode"),
            ] {
                let mode = Experiment::select(spec, true).unwrap();
                let enabled = if n == 1 { mode.decode } else { mode.prefill };
                assert_eq!(wide(mode, shape, &b, partitions(&b)), eligible && enabled);
            }
            assert!(!wide(both, (14, 2, 64), &b, partitions(&b)));
        }
        b.push(&[1], 1024, 300..365, true).unwrap();
        assert!(!wide(both, shape, &b, partitions(&b)));
    }
}
