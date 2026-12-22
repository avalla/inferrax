use inferrax::{Shape, Weights};

// A fixed xorshift32 stream keeps fixtures reproducible without a dependency.
fn next_bits(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn sample(state: &mut u32) -> f32 {
    (next_bits(state) >> 21) as f32 * (1.0 / 1024.0) - 1.0
}

pub fn fixture(shape: Shape) -> (Weights, Vec<f32>) {
    let width = shape.width as usize;
    let hidden = shape.hidden as usize;
    let experts = shape.experts as usize;
    let matrix_len = width * hidden;
    let mut state = 0xcafe_f00d;
    let input = (0..width).map(|_| sample(&mut state)).collect();
    let router_norm = 1.0 / (width as f32).sqrt();
    let router = (0..experts * width)
        .map(|_| sample(&mut state) * router_norm)
        .collect();

    let packed_len = experts * 3 * matrix_len / 2;
    let mut packed = Vec::with_capacity(packed_len);
    for _ in 0..packed_len / 4 {
        packed.extend_from_slice(&next_bits(&mut state).to_le_bytes());
    }

    let groups_per_matrix = matrix_len / 32;
    let mut scales = Vec::with_capacity(experts * 3 * groups_per_matrix);
    // Scale each projection by its fan-in so larger fixtures stay well conditioned.
    let down_norm = 1.0 / (hidden as f32).sqrt();
    for _ in 0..experts {
        for norm in [router_norm, router_norm, down_norm] {
            scales.extend((0..groups_per_matrix).map(|_| (0.18 + 0.04 * sample(&mut state)) * norm));
        }
    }

    (
        Weights {
            router,
            packed,
            scales,
        },
        input,
    )
}

fn quantized_dot(weights: &Weights, start: usize, input: &[f32]) -> f32 {
    input.iter().enumerate().fold(0.0, |sum, (column, &x)| {
        let index = start + column;
        let byte = weights.packed[index / 2];
        let nibble = (byte >> (4 * (index % 2))) & 0x0f;
        let weight = (f32::from(nibble) - 8.0) * weights.scales[index / 32];
        sum + weight * x
    })
}

pub fn reference(shape: Shape, weights: &Weights, input: &[f32]) -> Vec<f32> {
    let (width, hidden) = (shape.width as usize, shape.hidden as usize);
    let matrix_len = width * hidden;
    let mut ranked: Vec<_> = weights
        .router
        .chunks_exact(width)
        .enumerate()
        .map(|(expert, row)| {
            let logit = row.iter().zip(input).map(|(&w, &x)| w * x).sum::<f32>();
            (expert, logit)
        })
        .collect();
    ranked.sort_unstable_by(|&(a, a_logit), &(b, b_logit)| {
        if a_logit == b_logit {
            a.cmp(&b)
        } else {
            b_logit.total_cmp(&a_logit)
        }
    });
    let selected = &mut ranked[..shape.top_k as usize];
    let max_logit = selected[0].1;
    let mut denominator = 0.0;
    for (_, logit) in selected.iter_mut() {
        *logit = (*logit - max_logit).exp();
        denominator += *logit;
    }

    let mut output = vec![0.0; width];
    for &(expert, numerator) in selected.iter() {
        let gate_base = expert * 3 * matrix_len;
        let up_base = gate_base + matrix_len;
        let down_base = up_base + matrix_len;
        let active: Vec<_> = (0..hidden)
            .map(|h| {
                let gate = quantized_dot(weights, gate_base + h * width, input);
                let up = quantized_dot(weights, up_base + h * width, input);
                let silu = gate / (1.0 + (-gate).exp());
                silu * up
            })
            .collect();
        let route_weight = numerator / denominator;
        for (row, value) in output.iter_mut().enumerate() {
            *value += route_weight * quantized_dot(weights, down_base + row * hidden, &active);
        }
    }
    output
}

pub fn max_error(output: &[f32], expected: &[f32]) -> Result<f32, String> {
    if output.len() != expected.len() {
        return Err(format!(
            "output length {}, expected {}",
            output.len(),
            expected.len()
        ));
    }
    let mut maximum = 0.0_f32;
    for (index, (&actual, &want)) in output.iter().zip(expected).enumerate() {
        if !actual.is_finite() || !want.is_finite() {
            return Err(format!(
                "output[{index}] is nonfinite: got {actual}, expected {want}"
            ));
        }
        let error = (actual - want).abs();
        let tolerance = 2e-4 + 1e-3 * want.abs();
        if error > tolerance {
            return Err(format!(
                "output[{index}]: got {actual}, expected {want}, error {error} exceeds {tolerance}"
            ));
        }
        maximum = maximum.max(error);
    }
    Ok(maximum)
}
