//! Dispatch decisions are made once per packed step, before any layer launches.
use crate::batch::Batch;

pub(super) fn tiles(rows: &[[u32; 2]], tasks: &mut [u32]) -> usize {
    if rows.len() < 64 || !rows.iter().any(|row| row[1] >= 256) {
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

// Only direct prefill can depend on an exact history length. For decode
// the eight-part shape is fixed at graph capture and shared across histories.
pub(super) fn wide(t4: bool, shape: (u32, u32, u32), batch: &Batch, parts: u32) -> bool {
    t4 && shape == (16, 2, 128)
        && batch.sequences == 1
        && match batch.ids.len() {
            1 => parts == 8,
            128 => batch.rows[1] >= 2048,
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
        let count = tiles(&rows, &mut work);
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
        assert_eq!(tiles(&[[0, 301]; 64], &mut work), 0);
        let rows: Vec<_> = (0..256).map(|i| [0, 256 + i]).collect();
        assert_eq!(tiles(&rows, &mut work), 32);
        assert_eq!(tiles(&rows[..63], &mut work), 0);
        assert_eq!(
            tiles(&(0..128).map(|i| [0, i]).collect::<Vec<_>>(), &mut work),
            0
        );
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
    fn t4_wide_attention_requires_one_long_sequence() {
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
            assert_eq!(wide(true, shape, &b, partitions(&b)), eligible);
            assert!(!wide(false, shape, &b, partitions(&b)));
            assert!(!wide(true, (14, 2, 64), &b, partitions(&b)));
        }
        b.push(&[1], 1024, 300..365, true).unwrap();
        assert!(!wide(true, shape, &b, partitions(&b)));
    }
}
