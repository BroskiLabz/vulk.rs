use half::f16;
use safetensors::{Dtype, SafeTensors};

/// Compare every element, bounding isolated spikes and drift over the whole tensor.
pub fn compare(
    data: &SafeTensors<'_>,
    name: &str,
    actual: &[f16],
    rows: usize,
    max_abs: f32,
    max_relative_l2: f64,
) -> Vec<f32> {
    let (expected, peak, relative) = measure(data, name, actual, rows);
    assert!(
        peak <= max_abs && relative <= max_relative_l2,
        "{name} max={peak} rel={relative}"
    );
    expected
}

pub fn measure(
    data: &SafeTensors<'_>,
    name: &str,
    actual: &[f16],
    rows: usize,
) -> (Vec<f32>, f32, f64) {
    let t = data.tensor(name).unwrap();
    assert_eq!(t.dtype(), Dtype::F32);
    assert_eq!(t.shape(), [rows, actual.len() / rows], "{name}");
    let expected: Vec<_> = t
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    assert_eq!(actual.len(), expected.len());
    let (mut peak, mut error, mut energy) = (0.0_f32, 0.0_f64, 0.0_f64);
    for (i, (x, &y)) in actual.iter().zip(&expected).enumerate() {
        let diff = (x.to_f32() - y).abs();
        assert!(diff.is_finite(), "{name}[{i}] nonfinite");
        peak = peak.max(diff);
        error += f64::from(diff).powi(2);
        energy += f64::from(y).powi(2);
    }
    let relative = (error / energy.max(f64::MIN_POSITIVE)).sqrt();
    println!("{name} max={peak:.6} rel={relative:.7}");
    (expected, peak, relative)
}

pub fn top<T: PartialOrd>(scores: &[T]) -> usize {
    (1..scores.len()).fold(0, |best, i| if scores[i] > scores[best] { i } else { best })
}

pub fn compare_logits(
    data: &SafeTensors<'_>,
    name: &str,
    logits: &[f16],
    max_abs: f32,
    max_relative_l2: f64,
) -> u32 {
    assert_eq!(logits.len(), 151936);
    let reference = compare(data, name, logits, 1, max_abs, max_relative_l2);
    let best = top(logits);
    assert_eq!(best, top(&reference), "{name} top token");
    best as u32
}
