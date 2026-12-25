use inferrax::{Checkpoint, greedy_token, scheduler::{Event, Scheduler}};
use serde_json::{Value, json};
use std::{fs, path::PathBuf, sync::atomic::{AtomicUsize, Ordering}};

// A real, tiny Qwen4 checkpoint, not a scheduler mock. Uniform causal attention
// makes [0,0,0,1] predict differently from [1], despite the same final token.
// The gated attention shape selects the existing Metal-resident KV-state path.
// Four residual streams, nonzero hyperconnection projections and a dense SwiGLU
// exercise the trunk without needing any expert shards or external checkpoint.
struct Fixture(PathBuf);

#[derive(Clone, Copy)]
enum PackedPlanes { Standard, GateOverflow, Distinct, DownOverflow, AttentionOverflow, Mixer, MixerOverflow }

#[derive(Default)]
struct Shard {
    header: serde_json::Map<String, Value>,
    data: Vec<u8>,
    extra_layers: usize,
}

impl Shard {
    fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        // Identical weights but independent causal histories.
        if let Some(suffix) = name.strip_prefix("model.layers.0.") {
            for i in 1..2 + self.extra_layers {
                self.add(&format!("model.layers.{i}.{suffix}"), dtype, shape, bytes);
            }
        }
        let start = self.data.len();
        self.data.extend_from_slice(bytes);
        self.header.insert(format!("language_model.{name}"), json!({
            "dtype":dtype, "shape":shape, "data_offsets":[start,self.data.len()]
        }));
    }

    fn floats(&mut self, name: &str, shape: &[usize], values: &[f32]) {
        assert_eq!(shape.iter().product::<usize>(), values.len(), "{name}");
        self.add(name, "F32", shape, &values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    }

    fn integers(&mut self, name: &str, values: &[i64]) {
        self.add(name, "I64", &[values.len()], &values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    }

    fn distinct_planes(&mut self, base: &str, n: usize, projection: usize, overflow: bool) {
        // Rectangular SwiGLU also exposes a swapped input/output stride on down.
        let (rows, cols) = if projection == 2 { (256, 512) } else { (512, 256) };
        let shape = |width| if n == 4 { vec![n, rows, width] } else { vec![rows, width] };
        let mut codes = Vec::new();
        let mut scales = Vec::new();
        let mut biases = Vec::new();
        for plane in 0..n {
            // Shared is a fifth expert, not a copy of switch_mlp[0].
            let id = if n == 1 { 4 } else { plane };
            let tag = 5 * projection + id;
            codes.extend((0..rows * cols / 2).map(|i| (i * 13 + i / 27 + tag * 37) as u8));
            for group in 0..rows * cols / 64 {
                let mut scale = 0x3b00 + 24 * projection + 4 * id + group % 4;
                let bias = 0xbc50 + 34 * projection + 6 * id + group % 5;
                if overflow && projection == 2 && id == 0 {
                    // Even 15 * 2^123 is finite; only the down dot product overflows.
                    scale = 0x7d00;
                }
                scales.extend((scale as u16).to_le_bytes());
                biases.extend((bias as u16).to_le_bytes());
            }
        }
        self.add(&format!("{base}.weight"), "U32", &shape(cols / 8), &codes);
        self.add(&format!("{base}.scales"), "BF16", &shape(cols / 64), &scales);
        self.add(&format!("{base}.biases"), "BF16", &shape(cols / 64), &biases);
    }

    fn bytes(self) -> Vec<u8> {
        let mut header = Value::Object(self.header).to_string();
        while !header.len().is_multiple_of(8) { header.push(' '); }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend(self.data);
        bytes
    }
}

impl Fixture {
    // Two 256-wide layers use actual affine packed expert buffers. Opposite
    // embeddings reverse the route; expert 3 must never be touched.
    fn packed(recurrent: bool, overflow: bool) -> Self {
        let planes = if overflow { PackedPlanes::GateOverflow } else { PackedPlanes::Standard };
        Self::packed_depth(recurrent, planes, 2)
    }

    fn packed_depth(recurrent: bool, planes: PackedPlanes, depth: usize) -> Self {
        let f = Self::build(false, true);
        let mut cfg: Value = serde_json::from_slice(&fs::read(f.0.join("config.json")).unwrap()).unwrap();
        let t = &mut cfg["text_config"];
        t["hidden_size"] = json!(256);
        t["num_experts"] = json!(4);
        t["num_experts_per_tok"] = json!(2);
        t["num_hidden_layers"] = json!(depth);
        t["layer_types"] = json!(vec!["indexed_attention"; depth]);
        if recurrent {
            t["layer_types"][1] = json!("linear_attention");
            t["linear_num_key_heads"] = json!(1);
            t["linear_num_value_heads"] = json!(1);
            t["linear_key_head_dim"] = json!(2);
            t["linear_value_head_dim"] = json!(2);
            t["linear_conv_kernel_dim"] = json!(2);
        }
        cfg["quantization"] = json!({"bits":4,"group_size":64,"mode":"affine"});
        fs::write(f.0.join("config.json"), cfg.to_string()).unwrap();
        let mut s = Shard { extra_layers: depth - 2, ..Shard::default() };
        let row: Vec<_> = (0..256).map(|i| (i % 7 + 1) as f32 * 0.2).collect();
        let opposite: Vec<_> = row.iter().map(|x| -x).collect();
        let weights = [row.clone(), opposite.clone(), vec![0.1;256], vec![0.;256]].concat();
        for base in ["model.embed_tokens", "lm_head"] {
            s.floats(&format!("{base}.weight"), &[4,256], &weights);
        }
        let layer = "model.layers.0";
        for base in ["model.layers.0.attn_hyper_connection", "model.layers.0.mlp_hyper_connection",
                     "model.hyper_connection_mixer"] {
            s.floats(&format!("{base}.hc_norm.weight"), &[1024], &[0.;1024]);
            if matches!(planes, PackedPlanes::Mixer | PackedPlanes::MixerOverflow) && base != "model.hyper_connection_mixer" {
                // Different weights in each stream expose wrong up-row strides.
                let down: Vec<_> = (0..256 * 1024).map(|i| (i % 13 + 1) as f32 * 0.00005).collect();
                s.floats(&format!("{base}.input_mix_weight_down.weight"), &[256,1024], &down);
                let up = format!("{base}.input_mix_weight_up");
                let codes: Vec<_> = (0..1024 * 128).map(|i| (i * 3 + i / 47) as u8).collect();
                let mut scales = 0x3c00_u16.to_le_bytes().repeat(4096);
                if matches!(planes, PackedPlanes::MixerOverflow) {
                    scales[8190..].copy_from_slice(&0x7f7f_u16.to_le_bytes());
                }
                s.add(&format!("{up}.weight"), "U32", &[1024,32], &codes);
                s.add(&format!("{up}.scales"), "BF16", &[1024,4], &scales);
                s.add(&format!("{up}.biases"), "BF16", &[1024,4], &0xbd60_u16.to_le_bytes().repeat(4096));
            } else {
                s.floats(&format!("{base}.input_mix_weight_down.weight"), &[2,1024], &[0.;2048]);
                s.floats(&format!("{base}.input_mix_weight_up.weight"), &[1024,2], &[0.;2048]);
            }
            if base != "model.hyper_connection_mixer" {
                s.floats(&format!("{base}.block_inject_weight.weight"), &[4,1024], &[0.0002;4096]);
            }
        }
        for name in ["q", "k"] {
            s.floats(&format!("{layer}.self_attn.{name}_norm.weight"), &[2], &[0.;2]);
        }
        for (name, rows, cols) in [("q",4,256), ("k",2,256), ("v",2,256), ("o",256,2)] {
            let mut values = vec![0.01; rows * cols];
            if !recurrent && matches!(planes, PackedPlanes::AttentionOverflow) && name == "q" {
                values[2 * cols..].fill(f32::MAX); // query gate, not the query itself
            }
            s.floats(&format!("{layer}.self_attn.{name}_proj.weight"), &[rows,cols], &values);
        }
        let gates = [vec![0.02;256], vec![-0.02;256], vec![0.;256], vec![0.;256]].concat();
        if recurrent {
            let b = "model.layers.1.linear_attn";
            s.floats(&format!("{b}.conv1d.weight"), &[6,2,1], &[0.3,0.5].repeat(6));
            s.floats(&format!("{b}.norm.weight"), &[2], &[1.,1.]);
            s.floats(&format!("{b}.dt_bias"), &[1], &[0.]);
            s.floats(&format!("{b}.A_log"), &[1], &[0.]);
            for (p, r, k) in [("in_proj_qkv",6,256), ("in_proj_z",2,256), ("in_proj_b",1,256),
                              ("in_proj_a",1,256), ("out_proj",256,2)] {
                let mut values: Vec<_> = (0..r*k).map(|i| (i % 5 + 1) as f32 * 0.002).collect();
                if matches!(planes, PackedPlanes::AttentionOverflow) && p == "in_proj_b" {
                    values.fill(f32::MAX);
                }
                s.floats(&format!("{b}.{p}.weight"), &[r,k], &values);
            }
        }
        s.floats(&format!("{layer}.mlp.gate.weight"), &[4,256], &gates);
        s.floats(&format!("{layer}.mlp.shared_expert_gate.weight"), &[1,256], &[0.002;256]);
        for (prefix, n) in [("switch_mlp", 4), ("shared_expert", 1)] {
            for (projection, name) in ["gate", "up", "down"].into_iter().enumerate() {
                let base = format!("{layer}.mlp.{prefix}.{name}_proj");
                if matches!(planes, PackedPlanes::Distinct | PackedPlanes::DownOverflow) {
                    s.distinct_planes(&base, n, projection, matches!(planes, PackedPlanes::DownOverflow));
                    continue;
                }
                let shape = |cols| if n == 4 { vec![n,256,cols] } else { vec![256,cols] };
                let offset = match name { "gate" => 0, "up" => 13, _ => 41 };
                let codes: Vec<_> = (0..n*32768).map(|i| (i * 13 + i / 27 + offset) as u8).collect();
                s.add(&format!("{base}.weight"), "U32", &shape(32), &codes);
                let mut scales = 0x3b80_u16.to_le_bytes().repeat(n*1024);
                if matches!(planes, PackedPlanes::GateOverflow) && prefix == "switch_mlp" && name == "gate" {
                    // Only positive embeddings select the overflowing expert 0.
                    scales[..2048].copy_from_slice(&0x7f7f_u16.to_le_bytes().repeat(1024));
                }
                s.add(&format!("{base}.scales"), "BF16", &shape(4), &scales);
                s.add(&format!("{base}.biases"), "BF16", &shape(4), &0xbcc0_u16.to_le_bytes().repeat(n*1024));
            }
        }
        fs::write(f.0.join("model.safetensors"), s.bytes()).unwrap();
        f
    }

    fn new(ple: bool) -> Self {
        Self::build(ple, false)
    }

    fn build(ple: bool, routed: bool) -> Self {
        Self::with_bad_token(ple, routed, f32::NAN)
    }

    fn with_bad_token(ple: bool, routed: bool, bad: f32) -> Self {
        Self::with_router(ple, routed, bad, false)
    }

    fn with_router(ple: bool, routed: bool, bad: f32, overflow: bool) -> Self {
        Self::tiny(ple, routed, bad, overflow, false)
    }

    fn tiny(ple: bool, routed: bool, bad: f32, overflow: bool, stop: bool) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!("emlx-qwen4-batch-{}-{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&dir).unwrap();
        let fixture = Self(dir);
        fs::write(fixture.0.join("config.json"), json!({
            "model_type":"qwen4_moe", "text_config":{
                "model_type":"qwen4_moe_text", "num_hidden_layers":2,
                "hidden_size":2, "vocab_size":4, "hc_count":4,
                "num_experts":2, "num_experts_per_tok":1,
                "layer_types":["indexed_attention","indexed_attention"], "num_attention_heads":1,
                "num_key_value_heads":1, "head_dim":2, "attn_output_gate":true,
                "partial_rotary_factor":0., "rms_norm_eps":1e-6,
                "indexer_budget":32, "indexer_compress_ratio":1,
                "max_position_embeddings":32, "tie_word_embeddings":false,
                "ple_layer_ids":if ple { vec![1,2] } else { vec![] },
                "ngram_size":2, "heads_per_ngram":1, "ple_embed_dim":4,
                "split_ngram_parts":1, "ple_conv_kernel_size":2, "eos_token_id":3
            }
        }).to_string()).unwrap();
        // PLE uses the text EOS as its history sentinel. Ordinarily disable
        // generation EOS so the reference and scheduler do the same work.
        if !stop {
            fs::write(fixture.0.join("generation_config.json"), json!({"eos_token_id":[]}).to_string()).unwrap();
        }
        let mut s = Shard::default();
        if stop {
            // With the attention output disabled, 3 → 0 → 1 → EOS while
            // 2 → 2 keeps the independent peer running past that boundary.
            s.floats("model.embed_tokens.weight", &[4,2], &[1.,0., 0.,1., -1.,0., 0.,-1.]);
            s.floats("lm_head.weight", &[4,2], &[0.,-1., 1.,0., -1.,0., 0.,1.]);
        } else {
            s.floats("model.embed_tokens.weight", &[4,2], &[1.,0., 0.,1., bad,0., -1.,-1.]);
            s.floats("lm_head.weight", &[4,2], &[1.,0., 0.,1., -2.,-2., -3.,-3.]);
        }
        for base in ["model.layers.0.attn_hyper_connection", "model.layers.0.mlp_hyper_connection",
                     "model.hyper_connection_mixer"] {
            let offset = if overflow && base.ends_with("mlp_hyper_connection") { 4. } else { 0. };
            s.floats(&format!("{base}.hc_norm.weight"), &[8], &[offset;8]);
            s.floats(&format!("{base}.input_mix_weight_down.weight"), &[2,8],
                &[0.03,-0.01, 0.02,0.01, -0.02,0.03, 0.01,0.02,
                  -0.01,0.02, 0.03,-0.01, 0.01,0.02, 0.02,0.01]);
            s.floats(&format!("{base}.input_mix_weight_up.weight"), &[8,2],
                &[0.04,-0.02, 0.01,0.03, 0.02,0.01, -0.01,0.04,
                  0.03,0.02, 0.01,-0.02, -0.02,0.01, 0.02,0.03]);
            if base != "model.hyper_connection_mixer" {
                let weights: Vec<f32> = (0..32).map(|i| (i % 5) as f32 * 0.01 - 0.02).collect();
                s.floats(&format!("{base}.block_inject_weight.weight"), &[4,8], &weights);
            }
        }
        let layer = "model.layers.0";
        s.floats(&format!("{layer}.self_attn.q_proj.weight"), &[4,2], &[0.;8]);
        s.floats(&format!("{layer}.self_attn.k_proj.weight"), &[2,2], &[0.;4]);
        s.floats(&format!("{layer}.self_attn.v_proj.weight"), &[2,2], &[1.,0.,0.,1.]);
        let gain = if stop { 0. } else { 16. };
        s.floats(&format!("{layer}.self_attn.o_proj.weight"), &[2,2], &[gain,0.,0.,gain]);
        for name in ["q", "k"] {
            s.floats(&format!("{layer}.self_attn.{name}_norm.weight"), &[2], &[0.;2]);
        }
        for name in ["gate", "up"] {
            s.floats(&format!("{layer}.mlp.{name}_proj.weight"), &[2,2], &[0.25,0.,0.,0.25]);
        }
        s.floats(&format!("{layer}.mlp.down_proj.weight"), &[2,2], &[0.05,0.,0.,0.05]);
        if routed {
            // Positive embeddings select plane zero. Token 3 is finite, but its
            // negative embedding selects the bad down projection AFTER attention.
            let base = format!("{layer}.mlp");
            s.floats(&format!("{base}.gate.weight"), &[2,2], &[1.,1.,-1.,-1.]);
            let shared = if overflow { [0., f32::MAX] } else { [0.;2] };
            s.floats(&format!("{base}.shared_expert_gate.weight"), &[1,2], &shared);
            for name in ["gate", "up", "down"] {
                let mut weights = [0.1,0.,0.,0.1, 0.1,0.,0.,0.1];
                if name == "down" { weights[4] = f32::NAN; }
                s.floats(&format!("{base}.switch_mlp.{name}_proj.weight"), &[2,2,2], &weights);
                s.floats(&format!("{base}.shared_expert.{name}_proj.weight"), &[2,2], &[0.;4]);
            }
        }
        if ple {
            let base = format!("{layer}.ple");
            s.integers(&format!("{base}.ple_embedding.layer_multipliers"), &[1,3]);
            s.integers(&format!("{base}.ple_embedding.ngram_heads_vocab_sizes"), &[7]);
            s.integers(&format!("{base}.ple_embedding.ngram_heads_offsets"), &[0]);
            let table: Vec<f32> = (0..28).map(|i| ((i * 3 + 1) % 11) as f32 * 0.02 - 0.1).collect();
            s.floats(&format!("{base}.ple_embedding.ngram_embedding.shards.0.weight"), &[7,4], &table);
            s.floats(&format!("{base}.key_proj.weight"), &[8,4], &[0.1;32]);
            s.floats(&format!("{base}.value_proj.weight"), &[2,4], &[0.02,-0.01,0.01,0.02, -0.01,0.02,0.02,0.01]);
            for name in ["key", "query", "conv"] {
                s.floats(&format!("{base}.norm_{name}.weight"), &[8], &[0.;8]);
            }
            s.floats(&format!("{base}.conv1d.weight"), &[8,2,1], &[0.005,0.01].repeat(8));
        }
        fs::write(fixture.0.join("model.safetensors"), s.bytes()).unwrap();
        fixture
    }

    fn open(&self) -> Checkpoint {
        // SAFETY: this fixture owns its shard and never modifies it while mapped.
        unsafe { Checkpoint::open(&self.0) }.unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) { fs::remove_dir_all(&self.0).unwrap(); }
}

// Match prefill's single vocabulary projection without using its batched trunk.
fn serial_prompt(decoder: &mut inferrax::Decoder<'_>, prompt: &[u32]) -> Vec<f32> {
    let (&last, prefix) = prompt.split_last().unwrap();
    for token in prefix { decoder.advance(std::slice::from_ref(token)).unwrap(); }
    decoder.step(last).unwrap()
}

fn reference(c: &Checkpoint, prompt: &[u32], count: usize) -> Vec<u32> {
    let mut decoder = c.decoder().unwrap();
    let mut logits = serial_prompt(&mut decoder, prompt);
    let mut result = Vec::new();
    for i in 0..count {
        let token = greedy_token(&logits).unwrap();
        result.push(token);
        // No extra final step: compare the waits for exactly the scheduler's work.
        if i + 1 < count { logits = decoder.step(token).unwrap(); }
    }
    result
}

// Rewrite a fixture in the layout of mlx-lm#2141: injection rows appended to the
// mix-down, `1 + w` norms and one n-gram table per head without hash constants.
fn to_mlx_lm_layout(dir: &std::path::Path) {
    let path = dir.join("model.safetensors");
    let bytes = fs::read(&path).unwrap();
    let source = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let raw = |name: &str| source.tensor(name).unwrap().data().to_vec();
    let mut shard = Shard { extra_layers: 0, ..Shard::default() };
    for (name, tensor) in source.tensors() {
        let (mut name, mut data, mut shape) = (name, tensor.data().to_vec(), tensor.shape().to_vec());
        if name.contains("block_inject_weight") || name.contains("layer_multipliers") || name.contains("ngram_heads_") {
            continue;
        }
        let inject = name.replace("input_mix_weight_down", "block_inject_weight");
        if inject != name && source.tensor(&inject).is_ok() {
            data.extend(raw(&inject));
            shape[0] += 4;
        }
        if ["q_norm.", "k_norm.", "hc_norm.", "norm_key.", "norm_query.", "norm_conv."].iter().any(|n| name.contains(n)) {
            data = data.chunks_exact(4).flat_map(|b| (1. + f32::from_le_bytes(b.try_into().unwrap())).to_le_bytes()).collect();
        }
        name = name.replace("ngram_embedding.shards.0.", "ngram_embedding.0.");
        // `add` restores the common prefix. Avoid its layer duplication.
        let start = shard.data.len();
        shard.data.extend_from_slice(&data);
        shard.header.insert(name, json!({
            "dtype":format!("{:?}", tensor.dtype()), "shape":shape, "data_offsets":[start,shard.data.len()]
        }));
    }
    fs::write(path, shard.bytes()).unwrap();
}

#[test]
fn qwen4_mlx_lm_layout_matches_the_original_tensors_exactly() {
    // Rebuilt for vocab 4, seed 1234 and the first PLE layer.
    let constants = [1121187866477644379i64, 539857774922714043];
    let build = |converted: bool| {
        let fixture = Fixture::new(true);
        let config = fixture.0.join("config.json");
        let mut json: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
        let text = json["text_config"].as_object_mut().unwrap();
        text.insert("ple_layer_ids".into(), json!([1]));
        text.insert("ngram_vocab_size_base".into(), json!(7));
        text.insert("hc_lowrank".into(), json!(2));
        fs::write(&config, json.to_string()).unwrap();
        let path = fixture.0.join("model.safetensors");
        let mut bytes = fs::read(&path).unwrap();
        let old: Vec<u8> = [1i64, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
        let new: Vec<u8> = constants.iter().flat_map(|v| v.to_le_bytes()).collect();
        let at = bytes.windows(old.len()).position(|w| w == old).unwrap();
        for at in std::iter::successors(Some(at), |&p| bytes[p + 1..].windows(old.len())
            .position(|w| w == old).map(|q| p + 1 + q)).collect::<Vec<_>>() {
            bytes[at..at + new.len()].copy_from_slice(&new);
        }
        fs::write(&path, bytes).unwrap();
        if converted { to_mlx_lm_layout(&fixture.0); }
        fixture
    };
    let (original, converted) = (build(false), build(true));
    let (a, b) = (original.open(), converted.open());
    assert!(!b.has("language_model.model.layers.0.ple.ple_embedding.layer_multipliers"));
    assert_eq!(b.shape("language_model.model.layers.0.attn_hyper_connection.block_inject_weight.weight").unwrap(), [4, 8]);
    let (mut x, mut y) = (a.decoder().unwrap(), b.decoder().unwrap());
    let prompt = [0, 1, 1, 0, 3, 1, 0, 1, 1];
    assert_eq!(x.prefill(&prompt).unwrap(), y.prefill(&prompt).unwrap());
    for token in [1, 0, 3, 0, 1] { assert_eq!(x.step(token).unwrap(), y.step(token).unwrap()); }
}

#[test]
fn qwen4_single_prompt_batches_across_tiles_with_exact_continuation() {
    let prompt = [0,1,1,0,0,1,0,1, 1,0,0,1,1,0,1,0, 0];
    for (ple, routed) in [(false, false), (true, false), (true, true)] {
        let fixture = Fixture::build(ple, routed);
        let c = fixture.open();
        let mut scalar = c.decoder().unwrap();
        let mut expected = Vec::new();
        for token in prompt { expected = scalar.step(token).unwrap(); }

        let before = c.metal_waits();
        assert_eq!(serial_prompt(&mut c.decoder().unwrap(), &prompt), expected);
        let serial_waits = c.metal_waits() - before;

        let mut batched = c.decoder().unwrap();
        let before = c.metal_waits();
        let dispatches = c.batched_dispatches();
        assert_eq!(batched.prefill(&prompt).unwrap(), expected);
        let waits = c.metal_waits() - before;
        let batches = c.batched_dispatches() - dispatches;
        assert!(batches >= 2, "single prompt needs shared trunk projections, got {batches}");
        assert!(waits > 0 && waits < serial_waits, "prefill waits {waits}, serial {serial_waits}");

        let mut chunked = c.decoder().unwrap();
        chunked.advance(&prompt[..10]).unwrap();
        assert_eq!(chunked.prefill(&prompt[10..]).unwrap(), expected);
        for token in [1,0,1] {
            let next = scalar.step(token).unwrap();
            assert_eq!(batched.step(token).unwrap(), next);
            assert_eq!(chunked.step(token).unwrap(), next);
        }
    }
}

#[test]
fn qwen4_cached_routes_group_layers_and_recover_on_miss() {
    for recurrent in [false, true] { check_cached_routes(recurrent); }
}

#[test]
fn qwen4_packed_mixer_matches_longer_grid_and_rejects_raw_overflow() {
    for kind in [PackedPlanes::Mixer, PackedPlanes::MixerOverflow] {
        let f = Fixture::packed_depth(true, kind, 2);
        let mut c = f.open();
        c.set_shared_cache_bytes(16 << 20);
        c.set_expert_cache_bytes(2 << 20).unwrap();
        let tokens = [0, 1, 0, 0, 1, 0, 1, 1];
        if matches!(kind, PackedPlanes::MixerOverflow) {
            for n in [1, 2, 8] {
                let err = c.decoder().unwrap().prefill(&tokens[..n]).unwrap_err();
                assert!(err.contains("non-finite") && err.contains("mixer"), "{err}");
            }
            continue;
        }
        let expected = c.decoder().unwrap().prefill(&tokens).unwrap();
        let reads = c.expert_stats().unwrap().bytes_read;
        for n in [1, 2, 4, 8] {
            let mut d = c.decoder().unwrap();
            let mut got = Vec::new();
            for span in tokens.chunks(n) { got = d.prefill(span).unwrap(); }
            assert_eq!(got, expected, "mixer tile {n}");
            assert_eq!(c.expert_stats().unwrap().bytes_read, reads);
        }
    }
}

#[test]
fn qwen4_batch_cli_opts_into_verified_generation_for_user_prompts() {
    let f = Fixture::new(true);
    fs::write(f.0.join("tokenizer.json"), json!({
        "version":"1.0", "model":{"type":"WordLevel","vocab":{"A":0,"B":1},"unk_token":"A"},
        "pre_tokenizer":{"type":"Whitespace"}
    }).to_string()).unwrap();
    let run = |cmd, options: &[&str]| std::process::Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .arg(cmd).arg(&f.0).args(["5", "2", "16", "A A A", "B B B"]).args(options).output().unwrap();
    let bench = |options: &[&str]| {
        let out = run("bench-batch", options);
        assert!(out.status.success(), "{out:?}");
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    let ordinary = bench(&[]);
    let options = ["--shared-cache-mib", "1", "--lookahead", "3", "--expert-cache-mib", "1"];
    let fast = bench(&options);
    assert_eq!(fast["requests"], ordinary["requests"]);
    assert_eq!(fast["drafts"], json!({"verified":6,"accepted":6,"replayed":0}));
    assert!(ordinary.get("drafts").is_none());
    let out = run("batch", &options);
    assert!(out.status.success(), "{out:?}");
    let rows: Vec<Value> = String::from_utf8(out.stdout).unwrap().lines()
        .map(|s| serde_json::from_str(s).unwrap()).collect();
    assert_eq!(json!(rows), ordinary["requests"]);
    for opts in [&["--lookahead", "16"][..], &["--lookahead", "-1"], &["--lookahead", "0", "--lookahead", "3"]] {
        assert!(!run("batch", opts).status.success());
    }
}

#[test]
fn qwen4_verified_scheduler_clips_windows_and_preserves_each_history() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    assert!(Scheduler::with_lookahead(&c, 2, 16, 16).is_err());
    let prompts = [vec![0; 6], vec![1; 6], vec![1,1,1,1,1,1,0,1,0,1,0]];
    let refs: Vec<_> = prompts.iter().map(|p| reference(&c, p, 10)).collect();
    assert_eq!(refs[2][..2], [1,1], "alternating suffix must provoke rejection");
    for budget in [1, 3, 5, 7, 16] {
        let mut s = Scheduler::with_lookahead(&c, 2, budget, 7).unwrap();
        for (i, p) in prompts.iter().enumerate() {
            s.submit(&i.to_string(), p.clone(), 10).unwrap();
        }
        let mut events = Vec::new();
        let mut multi = false;
        for _ in 0..100 {
            if s.is_empty() { break; }
            let tick = s.tick().unwrap();
            assert!(tick.len() <= budget);
            multi |= tick.iter().filter(|e| e.id == "0").count() > 1;
            events.extend(tick);
        }
        for (i, expected) in refs.iter().enumerate() {
            assert_sequence(&events, &i.to_string(), expected);
        }
        assert_eq!(multi, budget > 1);
        let stats = s.draft_stats();
        if budget > 1 {
            assert!(stats.verified > stats.accepted && stats.accepted > 0, "{budget}: {stats:?}");
            assert_eq!(stats.replayed, 0, "a mismatch should repair state without another trunk pass");
        } else { assert_eq!(stats.verified, 0); }
    }
}

#[test]
fn qwen4_verified_scheduler_stops_on_bonus_or_correction_not_proposed_eos() {
    let f = Fixture::tiny(false, false, 0., false, true);
    let c = f.open();
    for (prompt, window, verified, replayed) in [
        (vec![3,0,1,3,0,1,3], 3, 1, 0), // [1, EOS, 0]: truncate before EOS
        (vec![3,0,1,0,3,0,1,0,3], 3, 2, 0), // [1, 0, EOS]: accept 1, correct 0 to EOS
        (vec![3,0,1,0,3,0,1,0,3], 1, 1, 0), // accept 1, emit bonus EOS
    ] {
        let mut s = Scheduler::with_lookahead(&c, 2, 16, window).unwrap();
        s.submit("stop", prompt, 7).unwrap();
        s.submit("peer", vec![2], 7).unwrap();
        let mut events = s.tick().unwrap();
        events.extend(s.tick().unwrap());
        assert_sequence(&events, "stop", &[0, 1, 3]);
        assert_eq!(s.draft_stats().verified, verified);
        assert_eq!(s.draft_stats().accepted, 1);
        assert_eq!(s.draft_stats().replayed, replayed);
        events.extend(drain(&mut s));
        assert_sequence(&events, "stop", &[0, 1, 3]);
        assert_sequence(&events, "peer", &[2; 7]);
    }
}

#[test]
fn qwen4_verified_scheduler_stops_at_context_and_drops_cancelled_proposals() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    let mut s = Scheduler::with_lookahead(&c, 2, 32, 7).unwrap();
    s.submit("near", vec![0; 29], 14).unwrap();
    s.submit("reuse", vec![1; 3], 12).unwrap();
    let mut events = s.tick().unwrap();
    assert_eq!(events.len(), 2);
    s.cancel("reuse").unwrap();
    events.extend(s.tick().unwrap());
    assert_sequence(&events, "near", &[0; 4]);
    assert!(events.iter().any(|e| e.id == "reuse" && e.error.as_deref() == Some("cancelled")));
    assert_eq!(s.draft_stats().accepted, 2);
    s.submit("reuse", vec![0; 4], 5).unwrap();
    assert_sequence(&drain(&mut s), "reuse", &[0; 5]);
}

#[test]
fn qwen4_verified_delta_peers_do_not_wait_for_snapshot_copies() {
    let f = Fixture::packed_depth(true, PackedPlanes::Distinct, 2);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(2 << 20).unwrap();
    let a = reference(&c, &[0; 5], 10);
    let b = reference(&c, &[1; 5], 10);
    assert_eq!(a, [0; 10]);
    assert_eq!(b, [1; 10]);
    let mut s = Scheduler::with_lookahead(&c, 2, 16, 3).unwrap();
    s.submit("a", vec![0; 5], 10).unwrap();
    s.submit("b", vec![1; 5], 10).unwrap();
    let mut events = s.tick().unwrap();
    for _ in 0..2 {
        let before = c.metal_waits();
        let tick = s.tick().unwrap();
        assert_eq!(tick.len(), 8);
        assert_eq!(c.metal_waits() - before, 1, "fused trunk, final mixer and head");
        events.extend(tick);
    }
    events.extend(drain(&mut s));
    assert_sequence(&events, "a", &a);
    assert_sequence(&events, "b", &b);
}

#[test]
fn qwen4_repair_prefix_uses_no_second_trunk_even_at_position_zero() {
    for recurrent in [false, true] {
        let fixture = Fixture::packed_depth(recurrent, PackedPlanes::Distinct, 2);
        let mut c = fixture.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(2 << 20).unwrap();
        c.decoder().unwrap().advance(&[0, 1, 0, 1]).unwrap();
        let mut d = c.decoder().unwrap();
        let mut serial = c.decoder().unwrap();
        for (len, keep) in [(16, 3), (6, 1), (12, 4), (5, 5), (4, 3)] {
            let input = u32::from(keep % 2 == 0);
            let mut ids = Vec::new();
            let mut next = input;
            for _ in 0..keep {
                next = serial.greedy(&[next]).unwrap();
                ids.push(next);
            }
            let mut drafts = ids[..keep - 1].to_vec();
            drafts.resize(len - 1, u32::from(next == 0));
            let before = c.metal_waits();
            assert_eq!(d.verify_greedy(input, &drafts).unwrap(), ids);
            let waits = c.metal_waits() - before;
            assert_eq!(waits, 1, "len={len} keep={keep}");
            assert_eq!(d.step(next).unwrap(), serial.step(next).unwrap());
        }
    }
}

#[test]
fn qwen4_full_verification_span_preserves_accepted_and_rejected_histories() {
    for recurrent in [false, true] {
        let f = Fixture::packed_depth(recurrent, PackedPlanes::Distinct, 2);
        let mut c = f.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(2 << 20).unwrap();
        for (len, accepted) in [(9, 8), (11, 10), (13, 9), (16, 0), (16, 14), (16, 15)] {
            let mut serial = c.decoder().unwrap();
            let mut test = c.decoder().unwrap();
            let prefix = [0, 1, 0, 1, 0];
            let input = serial.greedy(&prefix).unwrap();
            assert_eq!(test.greedy(&prefix).unwrap(), input);
            let mut expected = Vec::new();
            let mut next = input;
            for _ in 0..=accepted {
                next = serial.greedy(&[next]).unwrap();
                expected.push(next);
            }
            let mut drafts = expected[..accepted].to_vec();
            drafts.resize(len - 1, u32::from(next == 0));
            assert_eq!(test.verify_greedy(input, &drafts).unwrap(), expected);
            assert_eq!(test.step(next).unwrap(), serial.step(next).unwrap());
        }
        let mut s = Scheduler::with_lookahead(&c, 1, 16, 15).unwrap();
        s.submit("long", vec![1; 4], 17).unwrap();
        let mut events = s.tick().unwrap();
        assert_eq!(events.len(), 1);
        events.extend(s.tick().unwrap());
        assert_sequence(&events, "long", &[1; 17]);
        assert_eq!(s.draft_stats().accepted, 15);
    }
}

#[test]
fn qwen4_verify_rejects_at_every_offset_and_restores_exact_history() {
    for fixture in [Fixture::new(true), Fixture::packed_depth(true, PackedPlanes::Distinct, 2)] {
        let mut c = fixture.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(2 << 20).unwrap();
        for matched in 0..=7 {
            let prefix = [0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1];
            let mut reference = c.decoder().unwrap();
            let mut verified = c.decoder().unwrap();
            let input = reference.greedy(&prefix).unwrap();
            assert_eq!(verified.greedy(&prefix).unwrap(), input);
            let mut next = input;
            let mut expected = Vec::new();
            for _ in 0..=matched {
                next = reference.greedy(&[next]).unwrap();
                expected.push(next);
            }
            let mut draft = expected[..matched].to_vec();
            if matched < 7 {
                draft.push(u32::from(next == 0));
                draft.resize(7, 0);
            }
            assert_eq!(verified.verify_greedy(input, &draft).unwrap(), expected);
            for id in [next, 1, 0, 1] {
                assert_eq!(verified.step(id).unwrap(), reference.step(id).unwrap(), "accepted {matched} then {id}");
            }
        }
    }
}

#[test]
fn qwen4_verify_does_not_publish_a_failed_suffix_or_overrun_context() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    let mut verified = c.decoder().unwrap();
    let mut reference = c.decoder().unwrap();
    let x = reference.greedy(&[0; 16]).unwrap();
    assert_eq!(verified.greedy(&[0; 16]).unwrap(), x);
    assert!(verified.verify_greedy(x, &[4]).is_err());
    assert!(verified.verify_greedy(x, &[0; 16]).is_err());
    // Token 2's invalid embedding belongs to an uncommitted draft only.
    for _ in 0..2 {
        let next = reference.greedy(&[x]).unwrap();
        assert_eq!(verified.verify_greedy(x, &[2, 0]).unwrap(), [next]);
    }
    assert_eq!(verified.prefill(&[0; 13]).unwrap(), reference.prefill(&[0; 13]).unwrap());
    assert!(verified.verify_greedy(1, &[0]).is_err());
    assert_eq!(verified.step(1).unwrap(), reference.step(1).unwrap());
    assert!(verified.verify_greedy(0, &[]).is_err());
}

#[test]
fn qwen4_greedy_matches_logits_and_preserves_continuation_across_cache_modes() {
    let f = Fixture::packed_depth(true, PackedPlanes::Distinct, 2);
    let mut c = f.open();
    for shared in [0, 4 << 20] {
        c.set_shared_cache_bytes(shared);
        c.set_expert_cache_bytes(2 << 20).unwrap();
        let mut reference = c.decoder().unwrap();
        let mut sampled = c.decoder().unwrap();
        for input in [&[0, 1, 0, 1][..], &[0], &[1], &[0, 1]] {
            let expected = inferrax::greedy_token(&reference.prefill(input).unwrap()).unwrap();
            assert_eq!(sampled.greedy(input).unwrap(), expected);
        }
        assert_eq!(sampled.step(0).unwrap(), reference.step(0).unwrap());
    }
}

#[test]
fn qwen4_resident_distinct_expert_planes_match_cold_tiles_and_singletons() {
    let f = Fixture::packed_depth(false, PackedPlanes::Distinct, 2);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    let plane_bytes = 256 * 512 * 9 / 16;
    // Both signs in the final slot: [shared, 0, 2] vs [shared, 1, 2].
    for tokens in [&[0][..], &[1], &[0, 1, 1], &[1, 0, 0, 1, 0, 1, 1, 0]] {
        // Reset the expert table so every reference takes the miss path.
        c.set_expert_cache_bytes(2 << 20).unwrap();
        let cold = c.decoder().unwrap().prefill(tokens).unwrap();
        let reads = c.expert_stats().unwrap().bytes_read;
        let selected = if tokens.len() == 1 { 2 } else { 3 };
        assert_eq!(reads, 2 * selected * 3 * plane_bytes, "tokens={tokens:?}");

        let before = c.metal_waits();
        let warm = c.decoder().unwrap().prefill(tokens).unwrap();
        assert_eq!(c.metal_waits() - before, 2, "fused resident trunk/final mixer and head");
        assert_eq!(warm, cold, "resident tile changed logits: {tokens:?}");
        assert_eq!(serial_prompt(&mut c.decoder().unwrap(), tokens), cold, "singletons: {tokens:?}");
        assert_eq!(c.expert_stats().unwrap().bytes_read, reads, "tokens={tokens:?}");
    }
}

#[test]
fn qwen4_repeated_experts_keep_nonadjacent_rows_and_odd_tails_in_order() {
    let f = Fixture::packed_depth(true, PackedPlanes::Distinct, 2);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(2 << 20).unwrap();
    // Both signs use shared and expert 2, but only slots 0, 3 and 7
    // select expert 0. Changing the span also changes the final unpaired row.
    let tokens = [0, 1, 1, 0, 1, 1, 1, 0];
    let mut reference = c.decoder().unwrap();
    let expected: Vec<_> = tokens.iter().map(|&id| reference.step(id).unwrap()).collect();
    let reads = c.expert_stats().unwrap().bytes_read;
    for n in 2..=tokens.len() {
        let mut d = c.decoder().unwrap();
        let before = c.metal_waits();
        assert_eq!(d.prefill(&tokens[..n]).unwrap(), expected[n - 1], "span {n}");
        assert_eq!(c.metal_waits() - before, 2, "span {n} did not stay resident");
        for i in n..tokens.len() {
            assert_eq!(d.step(tokens[i]).unwrap(), expected[i], "continuation {i} after {n}");
        }
        assert_eq!(c.expert_stats().unwrap().bytes_read, reads);
    }
}

#[test]
fn qwen4_resident_down_only_overflow_rejects_the_warm_tile_without_rereading() {
    let f = Fixture::packed_depth(false, PackedPlanes::DownOverflow, 2);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(2 << 20).unwrap();
    let healthy = c.decoder().unwrap().step(1).unwrap();
    let cold = c.decoder().unwrap().step(0).unwrap_err();
    assert!(cold.contains("non-finite"), "{cold}");
    let reads = c.expert_stats().unwrap().bytes_read;

    // Only the second row routes to expert 0. Its failed down projection must
    // invalidate this history, but not the cache or an independent decoder.
    let mut d = c.decoder().unwrap();
    let err = d.prefill(&[1, 0]).unwrap_err();
    assert!(err.contains("non-finite resident expert"), "{err}");
    assert!(d.step(1).unwrap_err().contains("invalid after failed step"));
    assert_eq!(c.decoder().unwrap().step(1).unwrap(), healthy);
    assert_eq!(c.expert_stats().unwrap().bytes_read, reads);
}

#[test]
fn qwen4_prompt_attention_runs_as_causal_grids_and_matches_serial_continuation() {
    for recurrent in [false, true] {
        let f = Fixture::packed(recurrent, false);
        let mut c = f.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(1 << 20).unwrap();
        let mut serial = c.decoder().unwrap();
        let mut tiled = c.decoder().unwrap();
        for tokens in [&[0, 1, 0, 0, 1, 1, 0, 1][..], &[1, 1, 0], &[1, 0, 1, 0, 0, 1, 0, 1], &[0]] {
            let expected = serial_prompt(&mut serial, tokens);
            let before = c.metal_waits();
            assert_eq!(tiled.prefill(tokens).unwrap(), expected, "recurrent={recurrent} tokens={tokens:?}");
            assert_eq!(c.metal_waits() - before, 2, "fused causal tile/final mixer and head");
        }
    }
}

#[test]
fn qwen4_deep_prompt_reuses_layer_scratch_without_replaying_state() {
    let f = Fixture::packed_depth(true, PackedPlanes::Distinct, 18);
    let mut c = f.open();
    c.set_shared_cache_bytes(16 << 20);
    c.set_expert_cache_bytes(16 << 20).unwrap();
    let mut serial = c.decoder().unwrap();
    let mut tiled = c.decoder().unwrap();
    for tokens in [&[0, 1, 0, 1, 0, 1, 0, 0][..], &[1, 0, 1, 1, 0, 1, 0, 1], &[0]] {
        let expected = serial_prompt(&mut serial, tokens);
        let before = c.metal_waits();
        let reads = c.expert_stats().unwrap().bytes_read;
        assert_eq!(tiled.prefill(tokens).unwrap(), expected);
        assert_eq!(c.expert_stats().unwrap().bytes_read, reads);
        assert_eq!(c.metal_waits() - before, 2, "one deep prompt submission/final mixer and head");
    }
}

#[test]
fn qwen4_deep_warm_prefix_shares_a_wait_and_recovers_a_cold_suffix() {
    let f = Fixture::packed_depth(true, PackedPlanes::Standard, 12);
    let mut c = f.open();
    c.set_shared_cache_bytes(8 << 20);
    c.set_expert_cache_bytes(8 << 20).unwrap();
    let mut cold = c.decoder().unwrap();
    let mut warm = c.decoder().unwrap();
    for token in [0, 1, 0] {
        let expected = cold.step(token).unwrap();
        let before = c.metal_waits();
        assert_eq!(warm.step(token).unwrap(), expected);
        assert_eq!(c.metal_waits() - before, 2, "one resident wait/final mixer and head");
    }
}

#[test]
fn qwen4_resident_requests_share_projections_but_not_histories() {
    for recurrent in [false, true] {
        let f = Fixture::packed(recurrent, false);
        let mut c = f.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(1 << 20).unwrap();
        let a = reference(&c, &[0], 4);
        let b = reference(&c, &[1], 4);
        assert_ne!(a, b);
        let reads = c.expert_stats().unwrap().bytes_read;
        let mut s = Scheduler::new(&c, 2, 8).unwrap();
        s.submit("a", vec![0], 4).unwrap();
        s.submit("b", vec![1], 4).unwrap();
        let before = c.metal_waits();
        let batches = c.batched_dispatches();
        let events = drain(&mut s);
        assert_sequence(&events, "a", &a);
        assert_sequence(&events, "b", &b);
        assert_eq!(reads, c.expert_stats().unwrap().bytes_read);
        let waits = c.metal_waits() - before;
        assert!(waits <= 4 * 4, "expected one routed submission per tick, got {waits} total waits");
        assert!(c.batched_dispatches() - batches >= 4 * 2 * 12, "trunk projections not shared");
    }
}

#[test]
fn qwen4_full_peer_prompts_share_one_trunk_and_recover_cold_routes() {
    let a = [0, 1, 0, 1, 1, 0, 1, 0];
    let b = [1, 0, 1, 0, 0, 1, 0, 1];
    for recurrent in [false, true] {
        let f = Fixture::packed_depth(recurrent, PackedPlanes::Distinct, 2);
        let mut c = f.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(2 << 20).unwrap();
        let mut reference_model = f.open();
        reference_model.set_shared_cache_bytes(4 << 20);
        reference_model.set_expert_cache_bytes(2 << 20).unwrap();
        let expected = [reference(&reference_model, &a, 3), reference(&reference_model, &b, 3)];
        for warm in [false, true] {
            let mut s = Scheduler::new(&c, 2, 16).unwrap();
            s.submit("a", a.to_vec(), 3).unwrap();
            s.submit("b", b.to_vec(), 3).unwrap();
            let before = c.metal_waits();
            let reads = c.expert_stats().unwrap().bytes_read;
            let mut events = s.tick().unwrap();
            if warm {
                assert_eq!(c.expert_stats().unwrap().bytes_read, reads);
                assert_eq!(c.metal_waits() - before, 1, "shared fused trunk, final mixer and head");
            }
            events.extend(drain(&mut s));
            assert_sequence(&events, "a", &expected[0]);
            assert_sequence(&events, "b", &expected[1]);
        }
    }
}

#[test]
fn qwen4_raw_attention_gate_overflow_isolated_in_peer_spans() {
    // Both sigmoid gates could hide infinity. Only the last token of the
    // bad history should trip a bit, including bit 15 in the second span.
    for recurrent in [false, true] {
        let f = Fixture::packed_depth(recurrent, PackedPlanes::AttentionOverflow, 2);
        let mut c = f.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(1 << 20).unwrap();
        let healthy = reference(&c, &[3; 8], 1);
        for order in [[0, 3], [3, 0]] {
            let mut s = Scheduler::new(&c, 2, 16).unwrap();
            for token in order {
                let mut prompt = vec![3; 8];
                prompt[7] = token;
                s.submit(&token.to_string(), prompt, 1).unwrap();
            }
            let events = drain(&mut s);
            assert_sequence(&events, "3", &healthy);
            let bad: Vec<_> = events.iter().filter(|e| e.id == "0").collect();
            assert_eq!(bad.len(), 1);
            assert!(bad[0].error.as_deref().is_some_and(|e| e.contains("non-finite attention")), "{bad:?}");
        }
    }
}

#[test]
fn qwen4_resident_overflow_does_not_abort_a_healthy_peer() {
    let f = Fixture::packed(true, true);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(1 << 20).unwrap();
    let healthy = reference(&c, &[1], 4);
    assert!(c.decoder().unwrap().step(0).is_err());
    for order in [[0, 1], [1, 0]] {
        let mut s = Scheduler::new(&c, 2, 8).unwrap();
        for token in order { s.submit(&token.to_string(), vec![token], 4).unwrap(); }
        let events = drain(&mut s);
        assert_sequence(&events, "1", &healthy);
        let bad: Vec<_> = events.iter().filter(|e| e.id == "0").collect();
        assert_eq!(bad.len(), 1);
        assert!(bad[0].error.as_deref().is_some_and(|e| e.contains("non-finite")), "{bad:?}");
    }
}

#[test]
fn qwen4_nonfinite_expert_is_fatal_on_cold_load_and_resident_reuse() {
    let f = Fixture::packed(true, true);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(1 << 20).unwrap();
    let mut reads = 0;
    for warm in [false, true] {
        let mut d = c.decoder().unwrap();
        let err = d.step(0).unwrap_err();
        assert!(err.contains("non-finite"), "{err}");
        assert!(d.step(0).unwrap_err().contains("invalid after failed step"));
        let current = c.expert_stats().unwrap().bytes_read;
        if warm {
            assert!(err.contains("resident expert"), "{err}");
            assert_eq!(current, reads);
        } else {
            assert!(current > 0);
            reads = current;
        }
    }
}

fn check_cached_routes(recurrent: bool) {
    let f = Fixture::packed(recurrent, false);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(1 << 20).unwrap();
    let mut reference = f.open();
    reference.set_shared_cache_bytes(4 << 20);
    let mut baseline = reference.decoder().unwrap();
    let mut cold = c.decoder().unwrap();
    let mut warm = c.decoder().unwrap();
    let plane = 256 * 256 * 9 / 16;
    for (i, tokens) in [&[0][..], &[0,1,1,0,1,0,0,1], &[1], &[0,1,0]].into_iter().enumerate() {
        let expected = baseline.prefill(tokens).unwrap();
        let first = cold.prefill(tokens).unwrap();
        let reads = c.expert_stats().unwrap().bytes_read;
        assert_eq!(reads, 2 * 3 * plane * if i == 0 { 2 } else { 3 });
        let before = c.metal_waits();
        let hit = warm.prefill(tokens).unwrap();
        let waits = c.metal_waits() - before;
        for (a, b) in hit.iter().zip(&expected) {
            assert!((a - b).abs() <= 2e-5 * (1. + b.abs()), "{a} vs {b}");
        }
        assert_eq!(hit, first, "cache hit changed logits: recurrent={recurrent} tile={i} reference={expected:?}");
        assert_eq!(reads, c.expert_stats().unwrap().bytes_read);
        assert_eq!(waits, 2, "expected fused grouped layers/final mixer and head only");
    }
}

#[test]
fn qwen4_late_router_overflow_discards_the_whole_fallback_span() {
    // Width two uses the native attention chain but host expert selection.
    let f = Fixture::with_router(false, true, f32::NAN, true);
    let mut c = f.open();
    c.set_shared_cache_bytes(1 << 20);
    c.decoder().unwrap().step(0).unwrap();
    let mut d = c.decoder().unwrap();
    let error = d.prefill(&[0, 1]).unwrap_err();
    assert!(error.contains("non-finite"), "{error}");
    assert!(d.step(0).unwrap_err().contains("invalid after failed step"));
}

#[test]
fn qwen4_ple_projects_a_whole_prompt_once_per_layer() {
    let mut waits = [0; 2];
    for ple in [false, true] {
        let f = Fixture::new(ple);
        let c = f.open();
        let mut d = c.decoder().unwrap();
        let mut serial = c.decoder().unwrap();
        let prompt = [0, 1, 0, 0, 1, 1, 1, 0];
        let expected = serial_prompt(&mut serial, &prompt);
        let before = c.metal_waits();
        assert_eq!(d.prefill(&prompt).unwrap(), expected);
        waits[ple as usize] = c.metal_waits() - before;
        assert_eq!(d.step(1).unwrap(), serial.step(1).unwrap());
    }
    assert_eq!(waits[1] - waits[0], 2, "one shared key/value submission per PLE layer");
}

#[test]
fn qwen4_decoder_reuses_only_budgeted_auxiliaries_across_requests() {
    // GQA q/k norms: 16 bytes per layer. Delta: 48 bytes of convolution
    // taps and 16 of dt/log/norm. PLE: 64 bytes of taps per layer.
    for (f, full) in [(Fixture::packed(true, false), 80), (Fixture::new(true), 160)] {
        let mut c = f.open();
        for budget in [16, full, full + 1, 0] {
            c.set_shared_cache_bytes(budget);
            let retained = budget.min(full);
            assert_eq!(c.shared_cache_bytes(), 0);
            let mut a = c.decoder().unwrap();
            assert_eq!(c.shared_cache_bytes(), retained);
            let mut b = c.decoder().unwrap();
            assert_eq!(c.shared_cache_bytes(), retained);
            let y = a.prefill(&[0, 1, 0]).unwrap();
            a.advance(&[1, 1]).unwrap();
            assert_eq!(b.prefill(&[0, 1, 0]).unwrap(), y);
        }
    }
}

#[test]
fn qwen4_shared_norms_charge_decoded_bytes_once_and_reset() {
    // Fail during normalization, before a projection can claim cache space.
    let f = Fixture::with_bad_token(false, false, 1e20);
    let mut c = f.open();
    // Two pairs of q/k norms claim up to 32 bytes before the mixer.
    for (budget, retained) in [(31, 24), (32, 32), (63, 32), (64, 64), (0, 0)] {
        c.set_shared_cache_bytes(budget);
        assert_eq!(c.shared_cache_bytes(), 0);
        for _ in 0..2 {
            assert!(c.decoder().unwrap().step(2).unwrap_err().contains("non-finite"));
            assert_eq!(c.shared_cache_bytes(), retained);
        }
    }
}

#[test]
fn qwen4_mixer_rejects_overflow_before_it_can_be_normalized_to_zero() {
    let f = Fixture::with_bad_token(false, true, 1e20);
    for cache in [1 << 20, 0] {
        let mut c = f.open();
        c.set_shared_cache_bytes(cache);
        let mut d = c.decoder().unwrap();
        let err = d.prefill(&[0,2,1]).unwrap_err();
        assert!(err.contains("non-finite"), "{err}");
        assert!(d.step(0).unwrap_err().contains("invalid after failed step"));
        assert!(c.decoder().unwrap().step(1).is_ok());
    }
}

#[test]
fn qwen4_resident_route_chain_matches_reference_and_waits_only_for_routes_and_experts() {
    let f = Fixture::build(false, true);
    let reference = f.open();
    let mut baseline = reference.decoder().unwrap();
    let mut c = f.open();
    c.set_shared_cache_bytes(1 << 20);
    c.set_expert_cache_bytes(512).unwrap();
    let mut d = c.decoder().unwrap();
    let mut serial = c.decoder().unwrap();
    for tokens in [&[0,1,1,0,1,0,0,1][..], &[0], &[1,0,0], &[1]] {
        let expected = baseline.prefill(tokens).unwrap();
        let before = c.metal_waits();
        let got = d.prefill(tokens).unwrap();
        let waits = c.metal_waits() - before;
        assert_eq!(got.len(), expected.len());
        for (&a, b) in got.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        assert!(waits <= 2 * 2 + tokens.len() as u64 + 1, "unfused layer: {waits} waits");
        assert_eq!(got, serial_prompt(&mut serial, tokens));
    }
    assert_eq!(c.expert_stats().unwrap().bytes_read, 2 * 3 * 2 * 2 * 4);
    // Not enough room for both mixers: stay with the ordinary attention path.
    let mut partial = f.open();
    partial.set_shared_cache_bytes(128);
    let prompt = [0,1,0,1];
    assert_eq!(partial.decoder().unwrap().prefill(&prompt).unwrap(),
               reference.decoder().unwrap().prefill(&prompt).unwrap());
}

#[test]
fn qwen4_prompt_shares_both_mixers_without_replaying_attention() {
    let fixture = Fixture::new(false);
    let c = fixture.open();
    let prompt = [0,1,1,0,1,1,1,0];
    let expected = serial_prompt(&mut c.decoder().unwrap(), &prompt);
    let before = c.metal_waits();
    let mut d = c.decoder().unwrap();
    assert_eq!(d.prefill(&prompt).unwrap(), expected);
    // Two layers: one ordered attention span, two grouped mixers and one
    // dense MLP each. Allow the final mixer on every token and one head.
    let waits = c.metal_waits() - before;
    assert!(waits <= 2 * (1 + 2 + 1) + 8 + 1, "unshared attention: {waits} waits");
}

#[test]
fn qwen4_prefill_validates_before_mutation_and_poisons_on_runtime_failure() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    let mut decoder = c.decoder().unwrap();
    decoder.step(1).unwrap();
    let before = c.metal_waits();
    assert!(decoder.prefill(&[]).unwrap_err().contains("empty prompt"));
    assert!(decoder.prefill(&[0,0,0,0,0,0,0,0,4]).unwrap_err().contains("outside vocabulary"));
    assert!(decoder.prefill(&[0;32]).unwrap_err().contains("context limit"));
    assert_eq!(c.metal_waits(), before);
    assert_eq!(decoder.prefill(&[0,1]).unwrap(), serial_prompt(&mut c.decoder().unwrap(), &[1,0,1]));
    let error = decoder.advance(&[0,1,1,0,0,0,1,0,1,2,0]).unwrap_err();
    assert!(error.starts_with("position 12:"), "{error}");
    assert!(decoder.step(0).unwrap_err().contains("cache invalid"));
}

fn drain(s: &mut Scheduler<'_>) -> Vec<Event> {
    let mut events = Vec::new();
    for _ in 0..100 {
        if s.is_empty() { return events; }
        events.extend(s.tick().unwrap());
    }
    panic!("Qwen4 scheduler failed to drain");
}

fn assert_sequence(events: &[Event], id: &str, expected: &[u32]) {
    let own: Vec<_> = events.iter().filter(|e| e.id == id).collect();
    assert!(own.iter().all(|e| e.error.is_none()), "{id}: {own:?}");
    assert_eq!(own.iter().filter_map(|e| e.token).collect::<Vec<_>>(), expected, "{id}");
    assert_eq!(own.iter().filter(|e| e.finished).count(), 1, "{id}: {own:?}");
    assert!(own.last().unwrap().finished, "{id}: {own:?}");
}

fn layer_batching(ple: bool) {
    let fixture = Fixture::new(ple);
    let c = fixture.open();
    let prompts = [vec![0,0,0,1], vec![1]];
    let before = c.metal_waits();
    let expected: Vec<_> = prompts.iter().map(|p| reference(&c, p, 4)).collect();
    let scalar_waits = c.metal_waits() - before;
    assert_ne!(expected[0], expected[1], "fixture must expose per-sequence attention history");
    assert_eq!(expected[0][0], 0);
    assert_eq!(expected[1][0], 1);
    let mut s = Scheduler::new(&c, 2, 8).unwrap();
    for (i, prompt) in prompts.iter().enumerate() {
        s.submit(&i.to_string(), prompt.clone(), 4).unwrap();
    }
    let before_waits = c.metal_waits();
    let before_batches = c.batched_dispatches();
    let events = drain(&mut s);
    let waits = c.metal_waits() - before_waits;
    let batches = c.batched_dispatches() - before_batches;
    for (i, expected) in expected.iter().enumerate() {
        assert_sequence(&events, &i.to_string(), expected);
    }
    assert!(waits > 0 && scalar_waits > 0, "fixture must execute real Metal work");
    assert!(waits < scalar_waits, "batched waits {waits} must be fewer than scalar waits {scalar_waits}");
    // Both rows emit on four ticks: vocabulary projection alone produces four
    // batched dispatches. This must remain red for the old serial-trunk path.
    assert!(batches > 4,
        "Qwen4 trunk must batch beyond four vocabulary dispatches: batches={batches}, waits={waits}, scalar_waits={scalar_waits}, ple={ple}");
}

#[test]
fn qwen4_batches_layers_not_just_vocabulary_with_fewer_waits() {
    layer_batching(false);
}

#[test]
fn qwen4_ple_batches_layers_not_just_vocabulary_with_fewer_waits() {
    layer_batching(true);
}

#[test]
fn qwen4_unequal_prompt_chunks_preserve_kv_and_ple_histories() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    let prompts = [vec![0,0,0,1], vec![1], vec![1,0,1,1,0,1,0,1,1,0,1,0,0]];
    let expected: Vec<_> = prompts.iter().map(|p| reference(&c, p, 4)).collect();
    assert_ne!(expected[0], expected[1]);
    for budget in [1,2,3,8,18] {
        let mut s = Scheduler::new(&c, 3, budget).unwrap();
        for (i, prompt) in prompts.iter().enumerate() {
            s.submit(&i.to_string(), prompt.clone(), 4).unwrap();
        }
        let events = drain(&mut s);
        assert_eq!(events.len(), 12, "budget={budget}: {events:?}");
        for (i, expected) in expected.iter().enumerate() {
            assert_sequence(&events, &i.to_string(), expected);
        }
    }
}

#[test]
fn qwen4_cancel_partial_prompt_and_admit_late_row_without_reusing_state() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    let short = reference(&c, &[1], 3);
    let late = reference(&c, &[0,0,0,1], 3);
    let mut s = Scheduler::new(&c, 2, 2).unwrap();
    s.submit("cancel", vec![0,0,0,0,1], 3).unwrap();
    s.submit("short", vec![1], 3).unwrap();
    assert!(s.tick().unwrap().is_empty());
    s.submit("late", vec![0,0,0,1], 3).unwrap();
    assert!(s.tick().unwrap().is_empty());
    s.cancel("cancel").unwrap();
    let events = drain(&mut s);
    let cancelled: Vec<_> = events.iter().filter(|e| e.id == "cancel").collect();
    assert_eq!(cancelled.len(), 1);
    assert!(cancelled[0].finished && cancelled[0].token.is_none());
    assert_eq!(cancelled[0].error.as_deref(), Some("cancelled"));
    assert_sequence(&events, "short", &short);
    assert_sequence(&events, "late", &late);
    // Reusing the cancelled ID must allocate fresh KV, n-gram and conv history.
    s.submit("cancel", vec![1], 3).unwrap();
    assert_sequence(&drain(&mut s), "cancel", &short);
}

#[test]
fn qwen4_failed_expert_does_not_replay_attention_for_healthy_rows() {
    let fixture = Fixture::build(true, true);
    let mut c = fixture.open();
    c.set_shared_cache_bytes(1 << 20);
    let expected_a = reference(&c, &[0,0,0,1], 4);
    let expected_b = reference(&c, &[1], 4);
    assert_ne!(expected_a, expected_b);
    let mut s = Scheduler::new(&c, 3, 8).unwrap();
    s.submit("a", vec![0,0,0,1], 4).unwrap();
    s.submit("bad", vec![3], 4).unwrap();
    s.submit("b", vec![1], 4).unwrap();
    let before = c.batched_dispatches();
    let mut events = s.tick().unwrap();
    assert!(c.batched_dispatches() - before > 1, "must reach shared MLP projections");
    let bad = events.iter().find(|e| e.id == "bad").unwrap();
    assert!(bad.finished && bad.token.is_none());
    let error = bad.error.as_deref().unwrap();
    assert!(error.contains("switch_mlp.down_proj") && error.contains("expert 1")
        && error.contains("non-finite"), "{error}");
    events.extend(drain(&mut s));
    assert_sequence(&events, "a", &expected_a);
    assert_sequence(&events, "b", &expected_b);
}

#[test]
fn qwen4_nonfinite_row_isolated_at_every_batch_position() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    let prompts = [vec![0,0,0,1], vec![1]];
    let expected: Vec<_> = prompts.iter().map(|p| reference(&c, p, 3)).collect();
    for bad_index in 0..3 {
        let mut s = Scheduler::new(&c, 3, 8).unwrap();
        let mut healthy = 0;
        for i in 0..3 {
            let prompt = if i == bad_index { vec![0,2,1,0,0,0,0,0,1] } else {
                let prompt = prompts[healthy].clone();
                healthy += 1;
                prompt
            };
            s.submit(&i.to_string(), prompt, 3).unwrap();
        }
        let events = drain(&mut s);
        let bad_id = bad_index.to_string();
        let bad: Vec<_> = events.iter().filter(|e| e.id == bad_id).collect();
        assert_eq!(bad.len(), 1, "{events:?}");
        assert!(bad[0].finished && bad[0].token.is_none() && bad[0].error.is_some(), "{bad:?}");
        let mut healthy = 0;
        for i in 0..3 {
            if i != bad_index {
                assert_sequence(&events, &i.to_string(), &expected[healthy]);
                healthy += 1;
            }
        }
        s.submit(&bad_id, prompts[1].clone(), 3).unwrap();
        assert_sequence(&drain(&mut s), &bad_id, &expected[1]);
    }
}

#[test]
fn qwen4_resident_moe_oq4e_8bit_g128_and_unsloth_5bit_down_match_host_oracle() {
    #[derive(Clone, Copy)]
    enum Variant { Oq4eG128Shared, Unsloth5BitDown }

    for variant in [Variant::Oq4eG128Shared, Variant::Unsloth5BitDown] {
        let f = Fixture::build(false, true);
        let mut cfg: Value = serde_json::from_slice(&fs::read(f.0.join("config.json")).unwrap()).unwrap();
        let t = &mut cfg["text_config"];
        t["hidden_size"] = json!(256);
        t["num_experts"] = json!(4);
        t["num_experts_per_tok"] = json!(2);
        t["num_hidden_layers"] = json!(2);
        t["layer_types"] = json!(["indexed_attention", "linear_attention"]);
        t["linear_num_key_heads"] = json!(1);
        t["linear_num_value_heads"] = json!(1);
        t["linear_key_head_dim"] = json!(2);
        t["linear_value_head_dim"] = json!(2);
        t["linear_conv_kernel_dim"] = json!(2);

        let mut qcfg = serde_json::Map::new();
        qcfg.insert("bits".into(), json!(4));
        qcfg.insert("group_size".into(), json!(64));
        qcfg.insert("mode".into(), json!("affine"));
        match variant {
            Variant::Oq4eG128Shared => {
                for l in 0..2 {
                    for p in ["gate", "up", "down"] {
                        qcfg.insert(
                            format!("language_model.model.layers.{l}.mlp.shared_expert.{p}_proj"),
                            json!({"bits": 8, "group_size": 128, "mode": "affine"}),
                        );
                    }
                }
                qcfg.insert(
                    "language_model.lm_head".into(),
                    json!({"bits": 6, "group_size": 64, "mode": "affine"}),
                );
            }
            Variant::Unsloth5BitDown => {
                // Deliberately omit `language_model.` prefix just like Unsloth checkpoints.
                for l in 0..2 {
                    for p in ["gate", "up", "down"] {
                        qcfg.insert(
                            format!("model.layers.{l}.mlp.shared_expert.{p}_proj"),
                            json!({"bits": 8, "group_size": 64, "mode": "affine"}),
                        );
                    }
                    qcfg.insert(
                        format!("model.layers.{l}.mlp.switch_mlp.down_proj"),
                        json!({"bits": 5, "group_size": 64, "mode": "affine"}),
                    );
                }
            }
        }
        cfg["quantization"] = Value::Object(qcfg);
        fs::write(f.0.join("config.json"), cfg.to_string()).unwrap();

        let mut s = Shard::default();
        let row: Vec<f32> = (0..256).map(|i| (i % 7 + 1) as f32 * 0.2).collect();
        let opposite: Vec<f32> = row.iter().map(|x| -x).collect();
        let weights = [row.clone(), opposite.clone(), vec![0.1; 256], vec![0.05; 256]].concat();
        s.floats("model.embed_tokens.weight", &[4, 256], &weights);
        match variant {
            Variant::Oq4eG128Shared => {
                // 6-bit group-64 BF16 lm_head: [4, 48] U32 weights, [4, 4] BF16 scales/biases.
                let codes: Vec<u8> = (0..4 * 48 * 4).map(|i| (i * 19 + 7) as u8).collect();
                let scales = 0x3b80_u16.to_le_bytes().repeat(16);
                let biases = 0xbcc0_u16.to_le_bytes().repeat(16);
                s.add("lm_head.weight", "U32", &[4, 48], &codes);
                s.add("lm_head.scales", "BF16", &[4, 4], &scales);
                s.add("lm_head.biases", "BF16", &[4, 4], &biases);
            }
            Variant::Unsloth5BitDown => {
                s.floats("lm_head.weight", &[4, 256], &weights);
            }
        }
        let layer = "model.layers.0";
        for base in [
            "model.layers.0.attn_hyper_connection",
            "model.layers.0.mlp_hyper_connection",
            "model.hyper_connection_mixer",
        ] {
            s.floats(&format!("{base}.hc_norm.weight"), &[1024], &[0.0; 1024]);
            s.floats(&format!("{base}.input_mix_weight_down.weight"), &[2, 1024], &[0.0; 2048]);
            s.floats(&format!("{base}.input_mix_weight_up.weight"), &[1024, 2], &[0.0; 2048]);
            if base != "model.hyper_connection_mixer" {
                s.floats(&format!("{base}.block_inject_weight.weight"), &[4, 1024], &[0.0002; 4096]);
            }
        }
        for name in ["q", "k"] {
            s.floats(&format!("{layer}.self_attn.{name}_norm.weight"), &[2], &[0.0; 2]);
        }
        for (name, rows, cols) in [("q", 4, 256), ("k", 2, 256), ("v", 2, 256), ("o", 256, 2)] {
            s.floats(&format!("{layer}.self_attn.{name}_proj.weight"), &[rows, cols], &vec![0.01; rows * cols]);
        }
        let b = "model.layers.1.linear_attn";
        s.floats(&format!("{b}.conv1d.weight"), &[6, 2, 1], &[0.3, 0.5].repeat(6));
        s.floats(&format!("{b}.norm.weight"), &[2], &[1.0, 1.0]);
        s.floats(&format!("{b}.dt_bias"), &[1], &[0.0]);
        s.floats(&format!("{b}.A_log"), &[1], &[0.0]);
        for (p, r, k) in [
            ("in_proj_qkv", 6, 256),
            ("in_proj_z", 2, 256),
            ("in_proj_b", 1, 256),
            ("in_proj_a", 1, 256),
            ("out_proj", 256, 2),
        ] {
            let values: Vec<_> = (0..r * k).map(|i| (i % 5 + 1) as f32 * 0.002).collect();
            s.floats(&format!("{b}.{p}.weight"), &[r, k], &values);
        }
        let gates = [vec![0.02; 256], vec![-0.02; 256], vec![0.005; 256], vec![-0.005; 256]].concat();
        s.floats(&format!("{layer}.mlp.gate.weight"), &[4, 256], &gates);
        s.floats(&format!("{layer}.mlp.shared_expert_gate.weight"), &[1, 256], &[0.002; 256]);

        // Shared expert weights
        for (pi, name) in ["gate", "up", "down"].into_iter().enumerate() {
            let base = format!("{layer}.mlp.shared_expert.{name}_proj");
            let codes: Vec<u8> = (0..256 * 256).map(|i| (i * 17 + i / 31 + pi * 29) as u8).collect();
            s.add(&format!("{base}.weight"), "U32", &[256, 64], &codes);
            match variant {
                Variant::Oq4eG128Shared => {
                    let scales: Vec<u8> = (0..256 * 2)
                        .flat_map(|g| ((0x3a80u16 + (g % 7) as u16 * 8) as u16).to_le_bytes())
                        .collect();
                    let biases: Vec<u8> = (0..256 * 2)
                        .flat_map(|g| ((0xbc40u16 + (g % 5) as u16 * 8) as u16).to_le_bytes())
                        .collect();
                    s.add(&format!("{base}.scales"), "BF16", &[256, 2], &scales);
                    s.add(&format!("{base}.biases"), "BF16", &[256, 2], &biases);
                }
                Variant::Unsloth5BitDown => {
                    let scales: Vec<u8> = (0..256 * 4)
                        .flat_map(|g| ((0x3a80u16 + (g % 7) as u16 * 8) as u16).to_le_bytes())
                        .collect();
                    let biases: Vec<u8> = (0..256 * 4)
                        .flat_map(|g| ((0xbc40u16 + (g % 5) as u16 * 8) as u16).to_le_bytes())
                        .collect();
                    s.add(&format!("{base}.scales"), "BF16", &[256, 4], &scales);
                    s.add(&format!("{base}.biases"), "BF16", &[256, 4], &biases);
                }
            }
        }
        // Routed experts
        for (pi, name) in ["gate", "up", "down"].into_iter().enumerate() {
            let base = format!("{layer}.mlp.switch_mlp.{name}_proj");
            let is_q5 = matches!(variant, Variant::Unsloth5BitDown) && name == "down";
            if is_q5 {
                // 5-bit g64: 256 cols -> 40 U32 words/row (160 bytes/row).
                let codes: Vec<u8> = (0..4 * 256 * 160).map(|i| (i * 23 + i / 19 + 53) as u8).collect();
                let scales: Vec<u8> = (0..4 * 256 * 4)
                    .flat_map(|g| ((0x3b00u16 + (g % 9) as u16 * 8) as u16).to_le_bytes())
                    .collect();
                let biases: Vec<u8> = (0..4 * 256 * 4)
                    .flat_map(|g| ((0xbc80u16 + (g % 7) as u16 * 8) as u16).to_le_bytes())
                    .collect();
                s.add(&format!("{base}.weight"), "U32", &[4, 256, 40], &codes);
                s.add(&format!("{base}.scales"), "BF16", &[4, 256, 4], &scales);
                s.add(&format!("{base}.biases"), "BF16", &[4, 256, 4], &biases);
            } else {
                let codes: Vec<u8> = (0..4 * 32768).map(|i| (i * 13 + i / 27 + pi * 41) as u8).collect();
                let scales = 0x3b80_u16.to_le_bytes().repeat(4 * 1024);
                let biases = 0xbcc0_u16.to_le_bytes().repeat(4 * 1024);
                s.add(&format!("{base}.weight"), "U32", &[4, 256, 32], &codes);
                s.add(&format!("{base}.scales"), "BF16", &[4, 256, 4], &scales);
                s.add(&format!("{base}.biases"), "BF16", &[4, 256, 4], &biases);
            }
        }
        fs::write(f.0.join("model.safetensors"), s.bytes()).unwrap();

        // 1) Uncached host fallback oracle (uses scalar affine_gemv for 8b/g128 and 5b/g64).
        let cold = f.open();
        let ref_a = reference(&cold, &[0, 0, 1], 4);
        let ref_b = reference(&cold, &[1, 0], 4);

        // 2) Warm Resident GPU MoE path (shared_cache + slabbed expert_cache).
        let mut warm = f.open();
        warm.set_shared_cache_bytes(64 << 20);
        warm.set_expert_cache_bytes(64 << 20).unwrap();
        // Warm up selected experts once, then run fresh requests and verify resident waits + parity.
        let mut sched = Scheduler::new(&warm, 2, 16).unwrap();
        sched.submit("warm_a", vec![0, 0, 1], 4).unwrap();
        sched.submit("warm_b", vec![1, 0], 4).unwrap();
        let evs = drain(&mut sched);
        assert_sequence(&evs, "warm_a", &ref_a);
        assert_sequence(&evs, "warm_b", &ref_b);

        // Now all needed experts are resident in GPU slabs -> single-CB resident decode!
        let before_waits = warm.metal_waits();
        let mut sched2 = Scheduler::new(&warm, 2, 16).unwrap();
        sched2.submit("a", vec![0, 0, 1], 4).unwrap();
        sched2.submit("b", vec![1, 0], 4).unwrap();
        let evs2 = drain(&mut sched2);
        let warm_waits = warm.metal_waits() - before_waits;
        assert_sequence(&evs2, "a", &ref_a);
        assert_sequence(&evs2, "b", &ref_b);
        // Without resident MoE, 2 layers x (attn + swiglu) x 6 ticks would exceed 24 waits.
        assert!(
            warm_waits <= 10,
            "expected resident GPU MoE execution (<= 10 waits), got {warm_waits}"
        );
    }
}

#[test]
fn qwen4_batched_prefill_oq4e_8bit_g128_and_unsloth_5bit_down_match_serial() {
    #[derive(Clone, Copy)]
    enum Variant { Oq4eG128Shared, Unsloth5BitDown }

    for variant in [Variant::Oq4eG128Shared, Variant::Unsloth5BitDown] {
        let f = Fixture::build(false, true);
        let mut cfg: Value = serde_json::from_slice(&fs::read(f.0.join("config.json")).unwrap()).unwrap();
        let t = &mut cfg["text_config"];
        t["hidden_size"] = json!(2048);
        t["num_attention_heads"] = json!(4);
        t["num_key_value_heads"] = json!(2);
        t["head_dim"] = json!(64);
        t["num_experts"] = json!(256);
        t["num_experts_per_tok"] = json!(2);
        t["num_hidden_layers"] = json!(1);
        t["indexer_budget"] = json!(128);
        t["max_position_embeddings"] = json!(128);
        t["layer_types"] = json!(["indexed_attention"]);
        t["rope_parameters"] = json!({"rope_theta": 10000.0, "partial_rotary_factor": 1.0});

        let mut qcfg = serde_json::Map::new();
        qcfg.insert("bits".into(), json!(4));
        qcfg.insert("group_size".into(), json!(64));
        qcfg.insert("mode".into(), json!("affine"));
        match variant {
            Variant::Oq4eG128Shared => {
                for p in ["gate", "up", "down"] {
                    qcfg.insert(
                        format!("language_model.model.layers.0.mlp.shared_expert.{p}_proj"),
                        json!({"bits": 8, "group_size": 128, "mode": "affine"}),
                    );
                }
            }
            Variant::Unsloth5BitDown => {
                for p in ["gate", "up", "down"] {
                    qcfg.insert(
                        format!("model.layers.0.mlp.shared_expert.{p}_proj"),
                        json!({"bits": 8, "group_size": 64, "mode": "affine"}),
                    );
                }
                qcfg.insert(
                    "model.layers.0.mlp.switch_mlp.down_proj".into(),
                    json!({"bits": 5, "group_size": 64, "mode": "affine"}),
                );
            }
        }
        cfg["quantization"] = Value::Object(qcfg);
        fs::write(f.0.join("config.json"), cfg.to_string()).unwrap();

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
            let start = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                format!("language_model.{name}"),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
            );
        };
        let add_f32 = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), name: &str, shape: &[usize], vals: &[f32]| {
            assert_eq!(shape.iter().product::<usize>(), vals.len(), "{name}");
            let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
            add(name, "F32", shape, &bytes);
        };

        let mut emb = Vec::with_capacity(4 * 2048);
        for tok in 0..4usize {
            for c in 0..2048usize {
                let sgn = if ((tok + c) % 3) == 0 { -1.0 } else { 1.0 };
                emb.push(sgn * (((tok * 17 + c) % 11 + 1) as f32) * 0.04);
            }
        }
        add_f32(&mut add, "model.embed_tokens.weight", &[4, 2048], &emb);
        add_f32(&mut add, "lm_head.weight", &[4, 2048], &emb);

        let layer = "model.layers.0";
        for base in [
            "model.layers.0.attn_hyper_connection",
            "model.layers.0.mlp_hyper_connection",
            "model.hyper_connection_mixer",
        ] {
            add_f32(&mut add, &format!("{base}.hc_norm.weight"), &[8192], &[0.0; 8192]);
            let down: Vec<f32> = (0..64 * 8192).map(|i| (((i * 7) % 11) as f32 - 5.0) * 0.0002).collect();
            let up: Vec<f32> = (0..8192 * 64).map(|i| (((i * 5) % 9) as f32 - 4.0) * 0.0005).collect();
            add_f32(&mut add, &format!("{base}.input_mix_weight_down.weight"), &[64, 8192], &down);
            add_f32(&mut add, &format!("{base}.input_mix_weight_up.weight"), &[8192, 64], &up);
            if base != "model.hyper_connection_mixer" {
                add_f32(&mut add, &format!("{base}.block_inject_weight.weight"), &[4, 8192], &[0.0003; 32768]);
            }
        }
        for name in ["q", "k"] {
            add_f32(&mut add, &format!("{layer}.self_attn.{name}_norm.weight"), &[64], &[0.0; 64]);
        }
        for (name, rows, cols) in [("q", 512, 2048), ("k", 128, 2048), ("v", 128, 2048), ("o", 2048, 256)] {
            let vals: Vec<f32> = (0..rows * cols).map(|i| (((i * 13) % 17) as f32 - 8.0) * 0.001).collect();
            add_f32(&mut add, &format!("{layer}.self_attn.{name}_proj.weight"), &[rows, cols], &vals);
        }
        // Router selects distinct experts across tokens.
        let router: Vec<f32> = (0..256 * 2048)
            .map(|i| {
                let e = i / 2048;
                let c = i % 2048;
                ((((e * 31 + c * 7) % 19) as f32) - 9.0) * 0.002
            })
            .collect();
        add_f32(&mut add, &format!("{layer}.mlp.gate.weight"), &[256, 2048], &router);
        add_f32(&mut add, &format!("{layer}.mlp.shared_expert_gate.weight"), &[1, 2048], &[0.002; 2048]);

        // Shared expert (width=2048, hidden=128): 8-bit/g128 on all 3 projections for oQ4e,
        // 8-bit/g64 for Unsloth. hidden=128 also exercises the multi-K-tile double-buffer loop
        // (k=0, 64) in prefill_moe_down_u5 / prefill_moe_down_u4!
        let hidden = 128usize;
        for (pi, (name, rows, cols)) in [("gate", hidden, 2048usize), ("up", hidden, 2048), ("down", 2048, hidden)].into_iter().enumerate() {
            let base = format!("{layer}.mlp.shared_expert.{name}_proj");
            let codes: Vec<u8> = (0..rows * cols).map(|i| (i * 17 + i / 29 + pi * 31) as u8).collect();
            add(&format!("{base}.weight"), "U32", &[rows, cols / 4], &codes);
            let groups = cols / if matches!(variant, Variant::Oq4eG128Shared) { 128 } else { 64 };
            let scales: Vec<u8> = (0..rows * groups)
                .flat_map(|g| ((0x3a00u16 + (g % 7) as u16 * 8) as u16).to_le_bytes())
                .collect();
            let biases: Vec<u8> = (0..rows * groups)
                .flat_map(|g| ((0xbc00u16 + (g % 5) as u16 * 8) as u16).to_le_bytes())
                .collect();
            add(&format!("{base}.scales"), "BF16", &[rows, groups], &scales);
            add(&format!("{base}.biases"), "BF16", &[rows, groups], &biases);
        }

        // Routed experts: 256 experts x (gate/up 4-bit g64, down 4-bit g64 or 5-bit g64).
        for (pi, (name, rows, cols)) in [("gate", hidden, 2048usize), ("up", hidden, 2048), ("down", 2048, hidden)].into_iter().enumerate() {
            let base = format!("{layer}.mlp.switch_mlp.{name}_proj");
            let is_q5 = matches!(variant, Variant::Unsloth5BitDown) && name == "down";
            let groups = cols / 64;
            if is_q5 {
                // 5-bit g64: 64 cols -> 10 U32 words/row (40 bytes/row).
                let row_words = (cols / 32) * 5;
                let row_bytes = row_words * 4;
                let mut codes = vec![0u8; 256 * rows * row_bytes];
                for e in 0..256usize {
                    let seed = (e * 37 + 11) as u8;
                    for (j, b) in codes[e * rows * row_bytes..(e + 1) * rows * row_bytes].iter_mut().enumerate() {
                        *b = seed.wrapping_add((j * 13 + j / 17) as u8);
                    }
                }
                let scales = 0x3a80_u16.to_le_bytes().repeat(256 * rows * groups);
                let biases = 0xbc40_u16.to_le_bytes().repeat(256 * rows * groups);
                add(&format!("{base}.weight"), "U32", &[256, rows, row_words], &codes);
                add(&format!("{base}.scales"), "BF16", &[256, rows, groups], &scales);
                add(&format!("{base}.biases"), "BF16", &[256, rows, groups], &biases);
            } else {
                let row_words = cols / 8;
                let row_bytes = row_words * 4;
                let mut codes = vec![0u8; 256 * rows * row_bytes];
                for e in 0..256usize {
                    let seed = (e * 29 + pi * 41 + 3) as u8;
                    for (j, b) in codes[e * rows * row_bytes..(e + 1) * rows * row_bytes].iter_mut().enumerate() {
                        *b = seed.wrapping_add((j * 11 + j / 23) as u8);
                    }
                }
                let scales = 0x3a80_u16.to_le_bytes().repeat(256 * rows * groups);
                let biases = 0xbc40_u16.to_le_bytes().repeat(256 * rows * groups);
                add(&format!("{base}.weight"), "U32", &[256, rows, row_words], &codes);
                add(&format!("{base}.scales"), "BF16", &[256, rows, groups], &scales);
                add(&format!("{base}.biases"), "BF16", &[256, rows, groups], &biases);
            }
        }

        let mut hdr = Value::Object(header).to_string();
        while !hdr.len().is_multiple_of(8) { hdr.push(' '); }
        let mut st_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
        st_bytes.extend_from_slice(hdr.as_bytes());
        st_bytes.extend_from_slice(&data);
        fs::write(f.0.join("model.safetensors"), st_bytes).unwrap();

        let prompt: Vec<u32> = (0..64).map(|i| ((i * 3 + i / 5) % 4) as u32).collect();

        // 1) Serial single-token reference (cold cache -> never enters try_prefill).
        let cold = f.open();
        let ref_tokens = reference(&cold, &prompt, 3);

        // 2) Batched prefill path via Scheduler (budget >= 64, warm shared + slabbed expert cache).
        let mut warm = f.open();
        warm.set_shared_cache_bytes(256 << 20);
        warm.set_expert_cache_bytes(256 << 20).unwrap();
        let before_waits = warm.metal_waits();
        let mut sched = Scheduler::new(&warm, 1, 128).unwrap();
        sched.submit("p", prompt.clone(), 3).unwrap();
        let evs = drain(&mut sched);
        let prefill_waits = warm.metal_waits() - before_waits;
        assert_sequence(&evs, "p", &ref_tokens);

        // Metal 3.2 (simdgroup_matrix), 4.0, and 4.1 must ALL take the layer-major batched prefill
        // path (<= 25 waits for 64-token prompt + 2 decode steps, vs > 100 waits if prefill were skipped!).
        assert!(
            prefill_waits <= 25,
            "expected layer-major batched prefill (<= 25 waits), got {prefill_waits}"
        );
    }
}

#[test]
fn qwen4_sparse_qsa_matches_host_oracle_across_decode_and_batched_prefill() {
    let f = Fixture::build(false, true);
    let mut cfg: Value = serde_json::from_slice(&fs::read(f.0.join("config.json")).unwrap()).unwrap();
    let t = &mut cfg["text_config"];
    t["hidden_size"] = json!(2048);
    t["num_attention_heads"] = json!(4);
    t["num_key_value_heads"] = json!(2);
    t["head_dim"] = json!(64);
    t["num_experts"] = json!(256);
    t["num_experts_per_tok"] = json!(2);
    t["num_hidden_layers"] = json!(1);
    t["indexer_n_heads"] = json!(4);
    t["indexer_kv_heads"] = json!(1);
    t["indexer_head_dim"] = json!(128);
    t["indexer_budget"] = json!(16);
    t["indexer_compress_ratio"] = json!(4);
    t["max_position_embeddings"] = json!(128);
    t["layer_types"] = json!(["indexed_attention"]);
    t["rope_parameters"] = json!({"rope_theta": 10000.0, "partial_rotary_factor": 1.0});
    cfg["quantization"] = json!({"bits": 4, "group_size": 64, "mode": "affine"});
    fs::write(f.0.join("config.json"), cfg.to_string()).unwrap();

    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            format!("language_model.{name}"),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    };
    let add_f32 = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), name: &str, shape: &[usize], vals: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), vals.len(), "{name}");
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        add(name, "F32", shape, &bytes);
    };

    let mut emb = Vec::with_capacity(4 * 2048);
    for tok in 0..4usize {
        for c in 0..2048usize {
            let sgn = if ((tok * 5 + c) % 3) == 0 { -1.0 } else { 1.0 };
            emb.push(sgn * (((tok * 19 + c * 7) % 13 + 1) as f32) * 0.04);
        }
    }
    add_f32(&mut add, "model.embed_tokens.weight", &[4, 2048], &emb);
    add_f32(&mut add, "lm_head.weight", &[4, 2048], &emb);

    let layer = "model.layers.0";
    for base in [
        "model.layers.0.attn_hyper_connection",
        "model.layers.0.mlp_hyper_connection",
        "model.hyper_connection_mixer",
    ] {
        add_f32(&mut add, &format!("{base}.hc_norm.weight"), &[8192], &[0.0; 8192]);
        let down: Vec<f32> = (0..64 * 8192).map(|i| (((i * 7) % 11) as f32 - 5.0) * 0.0002).collect();
        let up: Vec<f32> = (0..8192 * 64).map(|i| (((i * 5) % 9) as f32 - 4.0) * 0.0005).collect();
        add_f32(&mut add, &format!("{base}.input_mix_weight_down.weight"), &[64, 8192], &down);
        add_f32(&mut add, &format!("{base}.input_mix_weight_up.weight"), &[8192, 64], &up);
        if base != "model.hyper_connection_mixer" {
            add_f32(&mut add, &format!("{base}.block_inject_weight.weight"), &[4, 8192], &[0.0003; 32768]);
        }
    }
    for name in ["q", "k"] {
        add_f32(&mut add, &format!("{layer}.self_attn.{name}_norm.weight"), &[64], &[0.0; 64]);
    }
    for (name, rows, cols) in [("q", 512, 2048), ("k", 128, 2048), ("v", 128, 2048), ("o", 2048, 256)] {
        let vals: Vec<f32> = (0..rows * cols).map(|i| (((i * 13) % 17) as f32 - 8.0) * 0.002).collect();
        add_f32(&mut add, &format!("{layer}.self_attn.{name}_proj.weight"), &[rows, cols], &vals);
    }
    // QSA indexer weights: (4 + 1) * 128 = 640 rows x 2048 cols, plus q/k layernorm weights (zero-centered).
    let idx_w: Vec<f32> = (0..640 * 2048)
        .map(|i| ((((i * 29 + i / 17) % 23) as f32) - 11.0) * 0.003)
        .collect();
    add_f32(&mut add, &format!("{layer}.self_attn.indexer.index_qk_proj.weight"), &[640, 2048], &idx_w);
    let qnw: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.002).collect();
    let knw: Vec<f32> = (0..128).map(|i| (64.0 - i as f32) * 0.002).collect();
    add_f32(&mut add, &format!("{layer}.self_attn.indexer.q_layernorm.weight"), &[128], &qnw);
    add_f32(&mut add, &format!("{layer}.self_attn.indexer.k_layernorm.weight"), &[128], &knw);

    let router: Vec<f32> = (0..256 * 2048)
        .map(|i| ((((i / 2048 * 31 + (i % 2048) * 7) % 19) as f32) - 9.0) * 0.002)
        .collect();
    add_f32(&mut add, &format!("{layer}.mlp.gate.weight"), &[256, 2048], &router);
    add_f32(&mut add, &format!("{layer}.mlp.shared_expert_gate.weight"), &[1, 2048], &[0.002; 2048]);

    let hidden = 128usize;
    for (pi, (name, rows, cols)) in [("gate", hidden, 2048usize), ("up", hidden, 2048), ("down", 2048, hidden)].into_iter().enumerate() {
        let base = format!("{layer}.mlp.shared_expert.{name}_proj");
        let row_words = cols / 8;
        let codes: Vec<u8> = (0..rows * row_words * 4).map(|i| (i * 17 + i / 29 + pi * 31) as u8).collect();
        let groups = cols / 64;
        let scales = 0x3a80_u16.to_le_bytes().repeat(rows * groups);
        let biases = 0xbc40_u16.to_le_bytes().repeat(rows * groups);
        add(&format!("{base}.weight"), "U32", &[rows, row_words], &codes);
        add(&format!("{base}.scales"), "BF16", &[rows, groups], &scales);
        add(&format!("{base}.biases"), "BF16", &[rows, groups], &biases);
    }
    for (pi, (name, rows, cols)) in [("gate", hidden, 2048usize), ("up", hidden, 2048), ("down", 2048, hidden)].into_iter().enumerate() {
        let base = format!("{layer}.mlp.switch_mlp.{name}_proj");
        let row_words = cols / 8;
        let row_bytes = row_words * 4;
        let groups = cols / 64;
        let mut codes = vec![0u8; 256 * rows * row_bytes];
        for e in 0..256usize {
            let seed = (e * 29 + pi * 41 + 3) as u8;
            for (j, b) in codes[e * rows * row_bytes..(e + 1) * rows * row_bytes].iter_mut().enumerate() {
                *b = seed.wrapping_add((j * 11 + j / 23) as u8);
            }
        }
        let scales = 0x3a80_u16.to_le_bytes().repeat(256 * rows * groups);
        let biases = 0xbc40_u16.to_le_bytes().repeat(256 * rows * groups);
        add(&format!("{base}.weight"), "U32", &[256, rows, row_words], &codes);
        add(&format!("{base}.scales"), "BF16", &[256, rows, groups], &scales);
        add(&format!("{base}.biases"), "BF16", &[256, rows, groups], &biases);
    }

    // Add zero bias tensors so a second config with `attention_bias: true` executes the
    // independent host CPU QSA oracle in `src/qwen.rs` on the exact same weights.
    for (name, len) in [("q", 512), ("k", 128), ("v", 128), ("o", 2048)] {
        add_f32(&mut add, &format!("{layer}.self_attn.{name}_proj.bias"), &[len], &vec![0.0; len]);
    }

    let mut hdr = Value::Object(header).to_string();
    while !hdr.len().is_multiple_of(8) { hdr.push(' '); }
    let mut st_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    st_bytes.extend_from_slice(hdr.as_bytes());
    st_bytes.extend_from_slice(&data);
    fs::write(f.0.join("model.safetensors"), &st_bytes).unwrap();

    // 67 tokens = 4x past the 16-token QSA sparse boundary, ending on partial tail length 3!
    let prompt: Vec<u32> = (0..67).map(|i| ((i * 5 + i / 3 + (i % 7)) % 4) as u32).collect();

    // 1) Pure host CPU QSA oracle (attention_bias: true bypasses resident GPU attention).
    let oracle_dir = f.0.with_extension("oracle");
    fs::create_dir_all(&oracle_dir).unwrap();
    let mut oracle_cfg = cfg.clone();
    oracle_cfg["text_config"]["attention_bias"] = json!(true);
    fs::write(oracle_dir.join("config.json"), oracle_cfg.to_string()).unwrap();
    for entry in fs::read_dir(&f.0).unwrap() {
        let p = entry.unwrap().path();
        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
            if name != "config.json" && name != "model.safetensors" {
                let _ = fs::copy(&p, oracle_dir.join(name));
            }
        }
    }
    fs::write(oracle_dir.join("model.safetensors"), &st_bytes).unwrap();
    let oracle_ckpt = unsafe { Checkpoint::open(&oracle_dir) }.unwrap();
    let mut oracle_dec = oracle_ckpt.decoder().unwrap();
    let oracle_logits_prompt = serial_prompt(&mut oracle_dec, &prompt);
    let mut oracle_tokens = Vec::new();
    let mut oracle_logits = vec![oracle_logits_prompt];
    for step in 0..8 {
        let tok = greedy_token(oracle_logits.last().unwrap()).unwrap();
        oracle_tokens.push(tok);
        if step + 1 < 8 {
            oracle_logits.push(oracle_dec.step(tok).unwrap());
        }
    }
    let _ = fs::remove_dir_all(&oracle_dir);

    // 2) Resident GPU QSA decode (step-by-step via Decoder, both FP32 KV and FP16 KV).
    for kv_fp16 in [false, true] {
        let mut ckpt = f.open();
        ckpt.set_kv_fp16(kv_fp16);
        ckpt.set_shared_cache_bytes(256 << 20);
        ckpt.set_expert_cache_bytes(256 << 20).unwrap();
        let mut dec = ckpt.decoder().unwrap();
        let mut cur_logits = serial_prompt(&mut dec, &prompt);
        let max_err = cur_logits.iter().zip(&oracle_logits[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            max_err < 2e-2,
            "GPU QSA decode prompt logit mismatch (kv_fp16={kv_fp16}): max_err={max_err}, got={cur_logits:?}, want={:?}",
            oracle_logits[0]
        );
        for step in 0..8 {
            let tok = greedy_token(&cur_logits).unwrap();
            assert_eq!(tok, oracle_tokens[step], "GPU QSA decode token mismatch at step {step} (kv_fp16={kv_fp16})");
            if step + 1 < 8 {
                cur_logits = dec.step(tok).unwrap();
                let err = cur_logits.iter().zip(&oracle_logits[step + 1]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 2e-2, "GPU QSA decode step {step} logit mismatch (kv_fp16={kv_fp16}): err={err}");
            }
        }
    }

    // 3) Layer-major batched GPU QSA prefill + decode continuation (FP16 KV & FP32 KV).
    for kv_fp16 in [false, true] {
        let mut warm = f.open();
        warm.set_kv_fp16(kv_fp16);
        warm.set_shared_cache_bytes(256 << 20);
        warm.set_expert_cache_bytes(256 << 20).unwrap();
        let before_waits = warm.metal_waits();
        let mut sched = Scheduler::new(&warm, 1, 128).unwrap();
        sched.submit("qsa", prompt.clone(), 8).unwrap();
        let evs = drain(&mut sched);
        let prefill_waits = warm.metal_waits() - before_waits;
        assert_sequence(&evs, "qsa", &oracle_tokens);
        assert!(
            prefill_waits <= 45,
            "expected batched GPU QSA prefill (<= 45 waits, kv_fp16={kv_fp16}), got {prefill_waits}"
        );
    }

    // 4) Multi-sequence concurrent batched GPU QSA decoding (2 sequences past sparse boundary).
    let mut warm2 = f.open();
    warm2.set_shared_cache_bytes(256 << 20);
    warm2.set_expert_cache_bytes(256 << 20).unwrap();
    let mut sched2 = Scheduler::new(&warm2, 2, 128).unwrap();
    sched2.submit("seq_a", prompt.clone(), 8).unwrap();
    sched2.submit("seq_b", prompt.clone(), 8).unwrap();
    let evs2 = drain(&mut sched2);
    assert_sequence(&evs2, "seq_a", &oracle_tokens);
    assert_sequence(&evs2, "seq_b", &oracle_tokens);
}
