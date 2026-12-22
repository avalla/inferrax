//! Signed Hadamard transforms for the Prism Bonsai Qwen3.5 MLX pack.

use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

const BLOCK: &str = "prism.hadamard.block_size";
const WIDTHS: &str = "prism.hadamard.sign_widths";
const SIGNS: &str = "prism.hadamard.sign_values";
const FORWARD: &str = "prism.hadamard.weight_names";
const INVERSE: &str = "prism.hadamard.inverse_weight_names";
const GROUPED: &str = "prism.hadamard.gdn_v_grouped";

const EMBED: &str = "language_model.model.embed_tokens.weight";
const HEAD: &str = "language_model.lm_head.weight";

pub(crate) struct Prism {
    block: usize,
    signs: HashMap<usize, Vec<f32>>,
    transforms: HashMap<String, Transform>,
}

struct Transform {
    width: usize,
    inverse: bool,
}

impl Prism {
    pub(crate) fn load(dir: &Path) -> Result<Self, String> {
        let config = read_json(&dir.join("config.json"))?;
        let metadata = read_json(&dir.join("hadamard.json"))?;
        Self::from_metadata(&config, &metadata)
    }

    fn from_metadata(config: &Value, metadata: &Value) -> Result<Self, String> {
        expect(config, "schema_version", 2)?;
        expect(config, "model_type", "prism_hadamard_qwen35")?;
        expect(config, "base_model_type", "qwen3_5")?;
        expect(config, "tensor_namespace", "mlx-vlm-qwen3_5")?;
        expect(config, "hadamard_config", "hadamard.json")?;
        expect(config, "gdn_activation_layout", "grouped")?;
        expect(config, "tie_word_embeddings", false)?;
        let quantization = &config["quantization"];
        expect(quantization, "bits", 2)?;
        expect(quantization, "group_size", 128)?;
        expect(quantization, "mode", "affine")?;

        expect(metadata, "prism.hadamard.version", 1)?;
        expect(
            metadata,
            "prism.hadamard.transform",
            "normalized-sylvester-walsh-hadamard",
        )?;
        expect(metadata, "prism.hadamard.axis", "input-last-dimension")?;
        expect(metadata, "prism.hadamard.sign_mode", "explicit")?;
        expect(metadata, GROUPED, true)?;
        let block = positive(&metadata[BLOCK], BLOCK)?;
        if !matches!(block, 512 | 1024 | 2048 | 4096) {
            return Err(format!("unsupported {BLOCK}: {block}"));
        }

        // The metadata concatenates sign vectors in the declared width order,
        // not name order or sorted width order. All tensors of one width share it.
        let mut signs = HashMap::new();
        let mut values = array(metadata, SIGNS)?;
        for width in array(metadata, WIDTHS)? {
            let width = positive(width, WIDTHS)?;
            if width % block != 0 || signs.contains_key(&width) {
                return Err(format!("invalid or repeated Hadamard sign width {width}"));
            }
            let (vector, rest) = values
                .split_at_checked(width)
                .ok_or_else(|| format!("truncated Hadamard signs at width {width}"))?;
            let vector = vector
                .iter()
                .enumerate()
                .map(|(i, sign)| match sign.as_f64() {
                    Some(-1.0) => Ok(-1.0),
                    Some(1.0) => Ok(1.0),
                    _ => Err(format!("invalid Hadamard sign at width {width}, lane {i}")),
                })
                .collect::<Result<Vec<_>, _>>()?;
            signs.insert(width, vector);
            values = rest;
        }
        if !values.is_empty() {
            return Err("trailing Hadamard sign values".into());
        }

        let text = &config["text_config"];
        expect(text, "model_type", "qwen3_5_text")?;
        expect(text, "tie_word_embeddings", false)?;
        let hidden = positive(&text["hidden_size"], "hidden_size")?;
        let intermediate = positive(&text["intermediate_size"], "intermediate_size")?;
        let attention = head_width(text, "num_attention_heads", "head_dim")?;
        let gdn = head_width(text, "linear_num_value_heads", "linear_value_head_dim")?;
        let key_heads = positive(&text["linear_num_key_heads"], "linear_num_key_heads")?;
        let value_heads = positive(&text["linear_num_value_heads"], "linear_num_value_heads")?;
        if value_heads % key_heads != 0 {
            return Err("invalid grouped GDN head counts".into());
        }

        let mut transforms = HashMap::new();
        let mut used_widths = HashSet::new();
        for module in array(config, "modules")? {
            let path = module["path"].as_str().ok_or("invalid Prism module path")?;
            let name = format!("language_model.{path}.weight");
            let inverse = name == EMBED;
            expect(module, "embedding", inverse).map_err(|e| format!("{name}: {e}"))?;
            expect(module, "dtype", "float16").map_err(|e| format!("{name}: {e}"))?;
            expect(module, "block", block).map_err(|e| format!("{name}: {e}"))?;
            let width = match path {
                "model.embed_tokens" | "lm_head" => Some(hidden),
                _ => layer_projection(path).and_then(|projection| match projection {
                    "mlp.down_proj" => Some(intermediate),
                    "self_attn.o_proj" => Some(attention),
                    "linear_attn.out_proj" => Some(gdn),
                    "mlp.gate_proj"
                    | "mlp.up_proj"
                    | "self_attn.q_proj"
                    | "self_attn.k_proj"
                    | "self_attn.v_proj"
                    | "linear_attn.in_proj_qkv"
                    | "linear_attn.in_proj_z" => Some(hidden),
                    _ => None,
                }),
            }
            .ok_or_else(|| format!("unsupported Prism transform target {name}"))?;
            if !signs.contains_key(&width) {
                return Err(format!("missing Hadamard signs for {name} at width {width}"));
            }
            used_widths.insert(width);
            if transforms
                .insert(name, Transform { width, inverse })
                .is_some()
            {
                return Err(format!("duplicate Prism module {path}"));
            }
        }
        if used_widths.len() != signs.len() {
            return Err("unused Hadamard sign widths".into());
        }
        if !transforms.contains_key(EMBED) || !transforms.contains_key(HEAD) {
            return Err("Prism pack requires separate folded embedding and output weights".into());
        }

        let mut seen = HashSet::new();
        for (field, inverse) in [(FORWARD, false), (INVERSE, true)] {
            for name in array(metadata, field)? {
                let name = name
                    .as_str()
                    .ok_or_else(|| format!("invalid tensor name in {field}"))?;
                if !transforms.get(name).is_some_and(|t| t.inverse == inverse) {
                    return Err(format!("{name} in {field} does not match the Prism modules"));
                }
                if !seen.insert(name) {
                    return Err(format!("duplicate Hadamard transform for {name}"));
                }
            }
        }
        if let Some(name) = transforms.keys().find(|name| !seen.contains(name.as_str())) {
            return Err(format!("missing Hadamard transform for {name}"));
        }
        Ok(Self {
            block,
            signs,
            transforms,
        })
    }

    /// Rotate one activation row before projection. For GDN `out_proj`, the
    /// caller must flatten values in grouped head order (key head, then value
    /// head within that key group, then lane). No head permutation occurs here.
    pub(crate) fn input(&self, name: &str, x: &mut [f32]) -> Result<(), String> {
        self.apply(name, x, false)
    }

    /// Undo the weight rotation on one fetched embedding row.
    pub(crate) fn embedding(&self, name: &str, x: &mut [f32]) -> Result<(), String> {
        self.apply(name, x, true)
    }

    pub(crate) fn applies(&self, name: &str) -> bool {
        self.transforms.contains_key(name)
    }

    pub(crate) fn block_size(&self) -> usize {
        self.block
    }

    pub(crate) fn signs_for(&self, width: usize) -> Option<&[f32]> {
        self.signs.get(&width).map(Vec::as_slice)
    }

    fn apply(&self, name: &str, x: &mut [f32], inverse: bool) -> Result<(), String> {
        let Some(transform) = self.transforms.get(name).filter(|t| t.inverse == inverse) else {
            return Ok(());
        };
        if x.len() != transform.width {
            return Err(format!(
                "Hadamard activation width for {name}: expected {}, got {}",
                transform.width,
                x.len()
            ));
        }
        let signs = self
            .signs
            .get(&transform.width)
            .ok_or_else(|| format!("missing Hadamard signs for {name}"))?;
        signed_hadamard(x, signs, self.block, inverse);
        Ok(())
    }
}

fn read_json(path: &Path) -> Result<Value, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_reader(BufReader::new(file)).map_err(|e| format!("{}: {e}", path.display()))
}

fn expect(value: &Value, field: &str, expected: impl Into<Value>) -> Result<(), String> {
    let expected = expected.into();
    if value[field] == expected {
        Ok(())
    } else {
        Err(format!("unsupported {field}: expected {expected}"))
    }
}

fn array<'a>(value: &'a Value, field: &str) -> Result<&'a [Value], String> {
    value[field]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| format!("expected array for {field}"))
}

fn positive(value: &Value, field: &str) -> Result<usize, String> {
    value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n != 0)
        .ok_or_else(|| format!("expected positive integer for {field}"))
}

fn head_width(config: &Value, heads: &str, lanes: &str) -> Result<usize, String> {
    positive(&config[heads], heads)?
        .checked_mul(positive(&config[lanes], lanes)?)
        .ok_or_else(|| format!("overflow in {heads} * {lanes}"))
}

fn layer_projection(path: &str) -> Option<&str> {
    let (layer, projection) = path.strip_prefix("model.layers.")?.split_once('.')?;
    let index = layer.parse::<usize>().ok()?;
    (layer == index.to_string()).then_some(projection)
}

fn signed_hadamard(x: &mut [f32], signs: &[f32], block: usize, inverse: bool) {
    let scale = 1.0 / (block as f32).sqrt();
    for (chunk, signs) in x.chunks_exact_mut(block).zip(signs.chunks_exact(block)) {
        if !inverse {
            for (lane, sign) in chunk.iter_mut().zip(signs) {
                *lane *= sign;
            }
        }
        let mut stride = 1;
        while stride < block {
            for pair in chunk.chunks_exact_mut(stride * 2) {
                let (lo, hi) = pair.split_at_mut(stride);
                for (a, b) in lo.iter_mut().zip(hi) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
            stride *= 2;
        }
        for (lane, sign) in chunk.iter_mut().zip(signs) {
            *lane *= scale;
            if inverse {
                *lane *= sign;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const DOWN: &str = "language_model.model.layers.1.mlp.down_proj.weight";
    const GDN_OUT: &str = "language_model.model.layers.0.linear_attn.out_proj.weight";
    const ATTN_OUT: &str = "language_model.model.layers.1.self_attn.o_proj.weight";

    fn metadata() -> (Value, Value) {
        let config = json!({
            "model_type": "prism_hadamard_qwen35",
            "base_model_type": "qwen3_5",
            "schema_version": 2,
            "hadamard_config": "hadamard.json",
            "tensor_namespace": "mlx-vlm-qwen3_5",
            "gdn_activation_layout": "grouped",
            "tie_word_embeddings": false,
            "quantization": { "bits": 2, "group_size": 128, "mode": "affine" },
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 512,
                "intermediate_size": 1536,
                "num_attention_heads": 4,
                "head_dim": 256,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 8,
                "linear_value_head_dim": 128,
                "tie_word_embeddings": false,
            },
            "modules": [
                { "path": "model.embed_tokens", "block": 512, "embedding": true, "dtype": "float16" },
                { "path": "lm_head", "block": 512, "embedding": false, "dtype": "float16" },
                { "path": "model.layers.1.mlp.down_proj", "block": 512, "embedding": false, "dtype": "float16" },
                { "path": "model.layers.0.linear_attn.out_proj", "block": 512, "embedding": false, "dtype": "float16" },
                { "path": "model.layers.1.self_attn.o_proj", "block": 512, "embedding": false, "dtype": "float16" },
            ]
        });
        let mut values = vec![1; 1024 + 512 + 1536];
        values[512] = -1;
        values[1024] = -1;
        values[1024 + 512 + 1024] = -1;
        let metadata = json!({
            "prism.hadamard.version": 1,
            (BLOCK): 512,
            "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
            "prism.hadamard.axis": "input-last-dimension",
            "prism.hadamard.sign_mode": "explicit",
            (FORWARD): [HEAD, DOWN, GDN_OUT, ATTN_OUT],
            (INVERSE): [EMBED],
            (WIDTHS): [1024, 512, 1536],
            (SIGNS): values,
            (GROUPED): true,
        });
        (config, metadata)
    }

    #[test]
    fn signs_match_dense_forward_and_inverse_matrices() {
        let h = [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0, 1.0],
        ];
        let x = [2.0, -4.0, 6.0, -8.0, 10.0, 12.0, -14.0, -16.0];
        let signs = [-1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0];
        for inverse in [false, true] {
            let mut expected = [0.0; 8];
            for offset in [0, 4] {
                for i in 0..4 {
                    for j in 0..4 {
                        let sign = signs[offset + if inverse { i } else { j }];
                        expected[offset + i] += 0.5 * sign * h[i][j] * x[offset + j];
                    }
                }
            }
            let mut actual = x;
            signed_hadamard(&mut actual, &signs, 4, inverse);
            assert_eq!(actual, expected);
        }
        let mut round_trip = x;
        signed_hadamard(&mut round_trip, &signs, 4, false);
        signed_hadamard(&mut round_trip, &signs, 4, true);
        assert_eq!(round_trip, x);
    }

    #[test]
    fn dispatches_by_exact_name_and_partitions_signs_in_manifest_order() {
        let (config, metadata) = metadata();
        let prism = Prism::from_metadata(&config, &metadata).expect("valid metadata");
        assert!(prism.applies(HEAD));
        assert!(prism.applies(EMBED));
        for name in ["lm_head.weight", "language_model.lm_head", "other.lm_head.weight"] {
            let mut x = [1.0];
            assert!(!prism.applies(name));
            prism.input(name, &mut x).unwrap();
            prism.embedding(name, &mut x).unwrap();
            assert_eq!(x, [1.0]);
        }
        let mut untouched = [2.0];
        prism.input(EMBED, &mut untouched).unwrap();
        prism.embedding(HEAD, &mut untouched).unwrap();
        assert_eq!(untouched, [2.0]);

        let mut wrong_width = [1.0; 1024];
        assert!(prism.input(HEAD, &mut wrong_width).is_err());
        assert_eq!(wrong_width, [1.0; 1024]);
        for (name, width, lane) in [
            (HEAD, 512, 0),
            (GDN_OUT, 1024, 512),
            (ATTN_OUT, 1024, 512),
            (DOWN, 1536, 1024),
        ] {
            let mut x = vec![0.0; width];
            x[lane] = 4.0;
            prism.input(name, &mut x).unwrap();
            assert_eq!(x[..lane], vec![0.0; lane]);
            assert_eq!(x[lane..lane + 512], vec![-4.0 / 512.0_f32.sqrt(); 512]);
            assert_eq!(x[lane + 512..], vec![0.0; width - lane - 512]);
        }
        let mut x = vec![0.0; 512];
        x[0] = 4.0;
        prism.embedding(EMBED, &mut x).unwrap();
        assert_eq!(x[0], -4.0 / 512.0_f32.sqrt());
        assert_eq!(x[1..], vec![4.0 / 512.0_f32.sqrt(); 511]);
    }

    #[test]
    fn rejects_invalid_hadamard_metadata() {
        let (config, valid) = metadata();
        let cases = [
            ("prism.hadamard.version", json!(2)),
            ("prism.hadamard.transform", json!("other")),
            ("prism.hadamard.axis", json!("output")),
            ("prism.hadamard.sign_mode", json!("seed")),
            (BLOCK, json!(0)),
            (BLOCK, json!(513)),
            (WIDTHS, json!([1024, 512, 512])),
            (WIDTHS, json!([1024, 512, 1535])),
            (WIDTHS, json!([1024, 512, 0])),
            (WIDTHS, json!([1024, 512])),
            (WIDTHS, json!([1024, 512, 1536, 512])),
            (FORWARD, json!([HEAD, DOWN, GDN_OUT, ATTN_OUT, HEAD])),
            (FORWARD, json!([HEAD, DOWN, GDN_OUT, ATTN_OUT, EMBED])),
            (FORWARD, json!([HEAD, DOWN, GDN_OUT])),
            (FORWARD, json!([HEAD, DOWN, GDN_OUT, "model.layers.1.self_attn.o_proj.weight"])),
            (INVERSE, json!([EMBED, EMBED])),
            (GROUPED, json!(false)),
            (SIGNS, json!([1, -1])),
        ];
        for (key, wrong) in cases {
            let mut malformed = valid.clone();
            malformed[key] = wrong;
            assert!(Prism::from_metadata(&config, &malformed).is_err(), "{key}");
        }
        let mut malformed = valid;
        malformed[SIGNS][7] = json!(0.9);
        assert!(Prism::from_metadata(&config, &malformed).is_err());
    }

    #[test]
    fn rejects_unsupported_or_mismatched_pack_config() {
        let (valid, metadata) = metadata();
        for (key, wrong) in [
            ("schema_version", json!(1)),
            ("model_type", json!("qwen3_5")),
            ("hadamard_config", json!("../hadamard.json")),
            ("gdn_activation_layout", json!("ungrouped")),
            ("tensor_namespace", json!("mlx-lm")),
            ("tie_word_embeddings", json!(true)),
        ] {
            let mut config = valid.clone();
            config[key] = wrong;
            assert!(Prism::from_metadata(&config, &metadata).is_err(), "{key}");
        }
        for (field, wrong) in [
            ("dtype", json!("bfloat16")),
            ("block", json!(1024)),
            ("embedding", json!(false)),
            ("path", json!("lm_head")),
        ] {
            let mut config = valid.clone();
            config["modules"][0][field] = wrong;
            assert!(Prism::from_metadata(&config, &metadata).is_err(), "{field}");
        }
        let mut config = valid.clone();
        config["text_config"]["hidden_size"] = json!(1024);
        assert!(Prism::from_metadata(&config, &metadata).is_err());
        let mut config = valid;
        config["text_config"]["linear_num_key_heads"] = json!(3);
        assert!(Prism::from_metadata(&config, &metadata).is_err());
    }
}
