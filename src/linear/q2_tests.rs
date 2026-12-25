//! Q2/G128 integration tests. Each handle selects its own pipeline so tests
//! can run concurrently without changing the environment of the process.
use super::*;
use half::{bf16, f16};

fn params(format: Dtype, n: usize, seed: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    for i in 0..n {
        let v = ((i * 13 + seed) % 29) as f32 * 0.0037 - 0.049;
        match format {
            Dtype::F16 => bytes.extend(f16::from_f32(v).to_le_bytes()),
            Dtype::BF16 => bytes.extend(bf16::from_f32(v).to_le_bytes()),
            Dtype::F32 => bytes.extend(v.to_le_bytes()),
            _ => unreachable!(),
        }
    }
    bytes
}

#[test]
fn mode_is_opt_in() {
    assert_eq!(Q2Mode::parse("").unwrap(), Q2Mode::Off);
    assert_eq!(Q2Mode::parse("0").unwrap(), Q2Mode::Off);
    assert_eq!(Q2Mode::parse("1").unwrap(), Q2Mode::Ordered);
    assert_eq!(Q2Mode::parse("ordered").unwrap(), Q2Mode::Ordered);
    assert_eq!(Q2Mode::parse("quads").unwrap(), Q2Mode::Quads);
    assert!(Q2Mode::parse("other").is_err());
}

#[test]
fn ordered_and_quads_match_generic_on_staged_and_packed_inputs() {
    let reference = Linear::new_with_q2(Q2Mode::Off).unwrap();
    let ordered = Linear::new_with_q2(Q2Mode::Ordered).unwrap();
    let quads = Linear::new_with_q2(Q2Mode::Quads).unwrap();
    // Includes non-quad widths, partial threadgroups, odd rows, and Bonsai widths.
    for (cols, rows) in [(128, 1), (384, 4), (1024, 9), (1024, 12), (5120, 48), (17408, 8)] {
        let codes: Vec<u8> = (0..rows * cols / 4).map(|i| (i * 157 + i / 7) as u8).collect();
        let inputs: Vec<Vec<f32>> = (0..8).map(|i| (0..cols)
            .map(|j| ((j + i * 19) as f32 * 0.117).cos()).collect()).collect();
        let xs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        for dtype in [Dtype::BF16, Dtype::F16] {
            let scales = params(dtype, rows * cols / 128, 3);
            let biases = params(dtype, rows * cols / 128, 9);
            let affine = Some(Affine { bits: 2, group: 128, dtype, scales: &scales, biases: &biases });
            let expected = reference.apply_batch(&xs, None, rows, Dtype::U32, &codes, affine).unwrap();
            for (gpu, use_quads) in [(&ordered, false), (&quads, cols % 1024 == 0 && rows % 4 == 0)] {
                let packed = gpu.pack(cols, &codes, affine, 4 << 20).unwrap();
                for binding in [None, Some(&packed)] {
                    for n in [1, 3, 8] {
                        let before = gpu.q2_grids();
                        let y = gpu.apply_batch(&xs[..n], binding, rows, Dtype::U32, &codes, affine).unwrap();
                        let after = gpu.q2_grids();
                        let delta = (after.0 - before.0, after.1 - before.1);
                        assert_eq!(delta, if use_quads { (0, 1) } else { (1, 0) });
                        if !use_quads {
                            assert_eq!(y, expected[..n], "ordered {dtype:?} {rows}x{cols} n={n}");
                        } else {
                            for (a, b) in y.iter().flatten().zip(expected[..n].iter().flatten()) {
                                assert!((a - b).abs() <= 2e-4 * b.abs().max(1.0),
                                    "quads {dtype:?} {rows}x{cols} n={n}: {a} vs {b}");
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(reference.q2_grids(), (0, 0));
}

#[test]
fn incompatible_parameters_keep_the_generic_path() {
    let gpu = Linear::new_with_q2(Q2Mode::Quads).unwrap();
    for (dtype, group) in [(Dtype::F32, 128), (Dtype::BF16, 64), (Dtype::F16, 32)] {
        let p = params(dtype, 4096 / group, 1);
        let a = Some(Affine { bits: 2, group, dtype, scales: &p, biases: &p });
        gpu.apply(&[1.; 1024], 4, Dtype::U32, &[0x55; 1024], a).unwrap();
    }
    assert_eq!(gpu.q2_grids(), (0, 0));
}

#[test]
fn fused_silu_on_quad_sized_matrix_keeps_activation() {
    let gpu = Linear::new_with_q2(Q2Mode::Quads).unwrap();
    let one = f16::from_f32(1.).to_le_bytes().repeat(32);
    let zero = [0u8; 64];
    let a = Affine { bits: 2, group: 128, dtype: Dtype::F16, scales: &one, biases: &zero };
    let down = 1.0f32.to_le_bytes().repeat(4);
    let y = gpu.apply_many(&[
        Projection { x: Input::Host(&[1. / 1024.; 1024]), packed: None, rows: 4,
            dtype: Dtype::U32, data: &[0x55; 1024], affine: Some(a) },
        Projection { x: Input::ScaledSilu { width: 4, scale: 0.5 }, packed: None,
            rows: 1, dtype: Dtype::F32, data: &down, affine: None },
    ]).unwrap();
    assert_eq!(gpu.q2_grids(), (1, 0));
    assert!((y[1][0] - 2. / (1. + (-0.5f32).exp())).abs() < 1e-5);
}

#[test]
fn fragment_stride_and_last_row_survive_staging_split() {
    let gpu = Linear::new_with_q2(Q2Mode::Quads).unwrap();
    let (cols, rows) = (4096, 32771);
    // Weights alone exceed the staging arena. Alternate codes on successive
    // rows so a wrong fragment offset cannot pass as a repeated constant row.
    let mut codes = vec![0u8; rows * cols / 4];
    for (row, chunk) in codes.chunks_exact_mut(cols / 4).enumerate() {
        chunk[cols / 4 - 1] = ((row % 4) as u8) << 6;
    }
    let scales = bf16::from_f32(1.).to_le_bytes().repeat(rows * cols / 128);
    let biases = vec![0u8; scales.len()];
    let a = Affine { bits: 2, group: 128, dtype: Dtype::BF16, scales: &scales, biases: &biases };
    let mut x = vec![0.; cols];
    x[cols - 1] = 1.;
    let mut z = x.clone();
    z[cols - 1] = -2.;
    let y = gpu.apply_batch(&[&x, &z], None, rows, Dtype::U32, &codes, Some(a)).unwrap();
    let (ordered, quad) = gpu.q2_grids();
    assert!(ordered + quad > 1);
    for i in 0..rows {
        assert_eq!(y[0][i], (i % 4) as f32);
        assert_eq!(y[1][i], -2. * (i % 4) as f32);
    }
}
