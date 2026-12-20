use super::ModelError;
use half::f16;

// Store cos and sin once per absolute position and split-half pair.
pub(crate) fn angles(dim: usize, positions: usize, theta: f32) -> Result<Vec<f16>, ModelError> {
    let mut table = vec![f16::ZERO; dim * positions];
    for i in 0..dim / 2 {
        let frequency = 1.0 / theta.powf((2 * i) as f32 / dim as f32);
        if !(frequency * (positions - 1) as f32).is_finite() {
            return Err(ModelError::Config("nonfinite rotary angle"));
        }
        for (position, row) in table.chunks_exact_mut(dim).enumerate() {
            let (s, c) = (position as f32 * frequency).sin_cos();
            row[i] = f16::from_f32(c);
            row[i + dim / 2] = f16::from_f32(s);
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_half_frequencies_use_absolute_positions() {
        for dim in [64, 128] {
            assert!(angles(dim, 256, f32::from_bits(1)).is_err());
            let t = angles(dim, 32768, 1e6).unwrap();
            for p in [
                15, 16, 17, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 8191, 8192, 8193,
                16383, 16384, 16385, 32767,
            ] {
                assert_eq!(t[p * dim], f16::from_f32((p as f32).cos()));
                assert_eq!(t[p * dim + dim / 2], f16::from_f32((p as f32).sin()));
            }
            assert!(t[..dim / 2].iter().all(|v| *v == f16::ONE));
            assert!(t[dim / 2..dim].iter().all(|v| *v == f16::ZERO));
            assert_eq!(t[17 * dim], f16::from_f32(17f32.cos()));
            assert_eq!(t[17 * dim + 3 * dim / 4], f16::from_f32(0.017f32.sin()));
        }
    }
}
