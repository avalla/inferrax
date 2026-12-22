use inferrax::{MetalMoe, Shape, Weights};

#[path = "../src/fixture.rs"]
mod fixture;
use fixture::{fixture, max_error, reference};

fn blank_weights(shape: Shape) -> Weights {
    let width = shape.width as usize;
    let hidden = shape.hidden as usize;
    let experts = shape.experts as usize;
    let elements = 3 * width * hidden * experts;
    Weights {
        router: vec![0.0; experts * width],
        packed: vec![0x88; elements / 2],
        scales: vec![1.0; elements / 32],
    }
}

fn set_weight(weights: &mut Weights, index: usize, value: i8) {
    let shift = 4 * (index % 2);
    let byte = &mut weights.packed[index / 2];
    *byte = (*byte & !(0x0f << shift)) | (((value + 8) as u8) << shift);
}

#[test]
fn oracle_decodes_offset_binary_and_applies_row_major_matrices() {
    let shape = Shape {
        width: 32,
        hidden: 32,
        experts: 1,
        top_k: 1,
    };
    let mut weights = blank_weights(shape);
    // Gate rows 0 and 31 give 1 and -1; up rows 0 and 31 give 6 and 1.75.
    weights.packed[0] = 0x6a; // Low nibble +2, high nibble -2.
    weights.scales[0] = 0.5;
    set_weight(&mut weights, 1023, -8);
    weights.scales[31] = 0.25;
    set_weight(&mut weights, 1025, 3);
    weights.scales[32] = 2.0;
    set_weight(&mut weights, 2047, 7);
    weights.scales[63] = 0.5;
    // Down row 0 uses both activations, row 31 uses just the last one.
    set_weight(&mut weights, 2048, -3);
    set_weight(&mut weights, 2079, 4);
    weights.scales[64] = 0.25;
    set_weight(&mut weights, 3071, -8);
    let mut input = [0.0; 32];
    input[0] = 2.0;
    input[1] = 1.0;
    input[31] = 0.5;

    let actual = reference(shape, &weights, &input);
    assert_eq!(actual.len(), 32);
    assert!((actual[0] - (-3.760_411)).abs() < 1e-6, "{actual:?}");
    assert!(actual[1..31].iter().all(|&value| value == 0.0));
    assert!((actual[31] - 3.765_18).abs() < 1e-6, "{actual:?}");
}

fn routing_case() -> (Shape, Weights, [f32; 32]) {
    let shape = Shape {
        width: 32,
        hidden: 32,
        experts: 4,
        top_k: 2,
    };
    let mut weights = blank_weights(shape);
    for (expert, (logit, down)) in [(1000.0, 1), (1002.0, 3), (1000.0, 7), (-1000.0, -2)]
        .into_iter()
        .enumerate()
    {
        weights.router[expert * 32] = logit;
        let base = expert * 3 * 1024;
        set_weight(&mut weights, base + 1, 1);
        set_weight(&mut weights, base + 1024 + 1, 1);
        set_weight(&mut weights, base + 2048, down);
    }
    let mut input = [0.0; 32];
    input[0] = 1.0;
    input[1] = 1.0;
    (shape, weights, input)
}

#[test]
fn oracle_selects_nonuniform_top_k_with_stable_softmax_and_ties() {
    let (shape, weights, mut input) = routing_case();
    let silu_one = 0.731_058_6;

    // Experts 1 and 0, not 2. Their normalized down multiplier is 3 - 2/(e^2 + 1).
    let actual = reference(shape, &weights, &input);
    assert!((actual[0] - 2.761_594_2 * silu_one).abs() < 1e-6, "{actual:?}");
    assert!(actual[1..].iter().all(|&value| value == 0.0));

    // All four logits tie; only the lowest two expert IDs count.
    input[0] = 0.0;
    let actual = reference(shape, &weights, &input);
    assert!((actual[0] - 2.0 * silu_one).abs() < 1e-6, "{actual:?}");

    // Expert 3 gets all the mass after subtracting the max and underflowing exp(-2000).
    input[0] = -1.0;
    let actual = reference(shape, &weights, &input);
    assert!((actual[0] - (-2.0 * silu_one)).abs() < 1e-6, "{actual:?}");
}

#[test]
fn comparator_checks_length_finiteness_and_each_elements_tolerance() {
    assert!(max_error(&[0.0], &[]).is_err());
    assert!(max_error(&[f32::NAN], &[0.0]).is_err());
    assert!(max_error(&[0.0], &[f32::INFINITY]).is_err());
    assert!(max_error(&[f32::NEG_INFINITY], &[f32::NEG_INFINITY]).is_err());
    assert!(max_error(&[100.0, 0.000_21], &[100.0, 0.0]).is_err());
    let error = max_error(&[0.000_19, -1.001], &[0.0, -1.0]).unwrap();
    assert_eq!(error, (-1.001_f32 + 1.0).abs());
}

#[test]
fn fixture_is_repeatable_and_produces_a_nonzero_signal() {
    let shape = Shape {
        width: 64,
        hidden: 32,
        experts: 3,
        top_k: 2,
    };
    let (weights, input) = fixture(shape);
    let (repeat, repeat_input) = fixture(shape);
    assert_eq!(input.len(), 64);
    assert_eq!(weights.router.len(), 3 * 64);
    assert_eq!(weights.packed.len(), 3 * 3 * 64 * 32 / 2);
    assert_eq!(weights.scales.len(), 3 * 3 * 64 * 32 / 32);
    assert_eq!(weights.router, repeat.router);
    assert_eq!(weights.packed, repeat.packed);
    assert_eq!(weights.scales, repeat.scales);
    assert_eq!(input, repeat_input);
    let output = reference(shape, &weights, &input);
    assert!(output.iter().all(|value| value.is_finite()));
    assert!(output.iter().any(|value| value.abs() > 0.01));
}

#[test]
fn metal_scales_codes_before_multiplying_large_inputs() {
    let shape = Shape {
        width: 32,
        hidden: 32,
        experts: 1,
        top_k: 1,
    };
    let mut weights = blank_weights(shape);
    // Both 7*x and 7*activation overflow, but both scaled products are finite.
    set_weight(&mut weights, 0, 7);
    weights.scales[0] = 0.125;
    set_weight(&mut weights, 1025, 1);
    set_weight(&mut weights, 2048, 7);
    weights.scales[64] = 0.125;
    let mut input = [0.0; 32];
    input[0] = 2.0_f32.powi(126);
    input[1] = 1.0;
    let expected = reference(shape, &weights, &input);
    assert_eq!(expected[0], input[0] * 0.875 * 0.875);
    let mut output = [0.0; 32];
    MetalMoe::new(shape, &weights)
        .unwrap()
        .forward(&input, &mut output)
        .unwrap();
    max_error(&output, &expected).unwrap();
}

#[test]
fn metal_matches_oracle_for_nonuniform_tied_and_extreme_routes() {
    let (shape, weights, mut input) = routing_case();
    let mut block = MetalMoe::new(shape, &weights).unwrap();
    let mut output = [f32::NAN; 32];

    for router_input in [1.0, 0.0, -1.0] {
        input[0] = router_input;
        let expected = reference(shape, &weights, &input);
        block.forward(&input, &mut output).unwrap();
        max_error(&output, &expected)
            .unwrap_or_else(|error| panic!("router input {router_input}: {error}"));
    }
}

#[test]
fn metal_matches_oracle_across_groups_at_top_k_eight() {
    // Both projection axes extend past 256, and the router has more than 32 experts.
    let shape = Shape {
        width: 320,
        hidden: 288,
        experts: 37,
        top_k: 8,
    };
    let (weights, mut input) = fixture(shape);
    let mut block = MetalMoe::new(shape, &weights).unwrap();
    let mut output = vec![f32::NAN; shape.width as usize];

    for pass in 0..2 {
        let expected = reference(shape, &weights, &input);
        assert!(expected[256..].iter().any(|value| value.abs() > 0.01));
        block.forward(&input, &mut output).unwrap();
        max_error(&output, &expected).unwrap_or_else(|error| panic!("pass {pass}: {error}"));
        input.reverse();
    }
}
