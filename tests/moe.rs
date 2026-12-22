use inferrax::{MetalMoe, Shape, Weights};

const SMALL: Shape = Shape {
    width: 32,
    hidden: 32,
    experts: 2,
    top_k: 1,
};

fn sparse() -> Weights {
    let mut weights = Weights {
        router: vec![0.0; 64],
        packed: vec![0x88; 2 * 3 * 32 * 16],
        scales: vec![1.0; 2 * 3 * 32],
    };
    // At x[0] = 1, select expert 1, not the all-zero expert 0.
    weights.router[32] = 1.0;
    weights.packed[3 * 512] = 0x89;
    weights.packed[4 * 512] = 0x8a;
    weights.packed[5 * 512] = 0x85;
    weights.scales[5 * 32] = 0.5;
    weights
}

#[test]
fn runs_selected_swiglu_on_metal_and_reuses_buffers() {
    let mut block = MetalMoe::new(SMALL, &sparse()).unwrap();
    assert!(!block.device_name().is_empty());
    let mut input = [0.0; 32];
    input[0] = 1.0;
    let mut output = [f32::NAN; 32];
    block.forward(&input, &mut output).unwrap();
    let expected = -3.0 / (1.0 + (-1.0_f32).exp());
    assert!((output[0] - expected).abs() < 1e-5, "{output:?}");
    assert_eq!(output[1..], [0.0; 31]);
    input[0] = -1.0;
    block.forward(&input, &mut output).unwrap();
    assert_eq!(output, [0.0; 32]);
}

#[test]
fn rejects_malformed_model_before_dispatch() {
    for (width, hidden, experts, top_k) in [
        (0, 32, 2, 1),
        (33, 32, 2, 1),
        (32, 16, 2, 1),
        (32, 32, 0, 1),
        (32, 32, 2, 3),
        (32, 32, 2, 0),
        (32, 32, 129, 1),
        (32, 32, 10, 9),
        (65536, 65536, 2, 1),
        (u32::MAX - 31, u32::MAX - 31, 128, 8),
    ] {
        let shape = Shape {
            width,
            hidden,
            experts,
            top_k,
        };
        assert!(MetalMoe::new(shape, &sparse()).is_err(), "{shape:?}");
    }
    let mut bad = sparse();
    bad.router.pop();
    assert!(MetalMoe::new(SMALL, &bad).is_err());
    let mut bad = sparse();
    bad.scales.pop();
    assert!(MetalMoe::new(SMALL, &bad).is_err());
    let mut bad = sparse();
    bad.packed.pop();
    assert!(MetalMoe::new(SMALL, &bad).is_err());
    let mut bad = sparse();
    bad.router[2] = f32::NAN;
    assert!(MetalMoe::new(SMALL, &bad).is_err());
    let mut bad = sparse();
    bad.scales[4] = f32::INFINITY;
    assert!(MetalMoe::new(SMALL, &bad).is_err());
}

#[test]
fn recovers_after_finite_router_inputs_overflow() {
    let mut weights = sparse();
    weights.router[32] = 4.0;
    let mut block = MetalMoe::new(SMALL, &weights).unwrap();
    let mut input = [0.0; 32];
    let mut output = [0.0; 32];
    input[0] = f32::MAX;
    assert!(block.forward(&input, &mut output).is_err());
    input[0] = 1.0;
    block.forward(&input, &mut output).unwrap();
    assert!((output[0] + 3.0 / (1.0 + (-1.0_f32).exp())).abs() < 1e-5);
}

#[test]
fn rejects_incompatible_or_nonfinite_input_without_writing_output() {
    let mut block = MetalMoe::new(SMALL, &sparse()).unwrap();
    let mut output = [17.0; 32];
    assert!(block.forward(&[0.0; 31], &mut output).is_err());
    assert!(block.forward(&[0.0; 32], &mut output[..31]).is_err());
    assert!(block.forward(&[f32::NAN; 32], &mut output).is_err());
    assert_eq!(output, [17.0; 32]);
}
