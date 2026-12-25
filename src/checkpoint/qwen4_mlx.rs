//! Qwen4 checkpoints converted by mlx-lm (ml-explore/mlx-lm#2141) append each
//! `block_inject_weight` to the output rows of `input_mix_weight_down` and store
//! `1 + w` in most norms. Expose the original tensors as views of the same bytes.
//! Its per-head n-gram tables are handled in `qwen4::Ple`.
use super::Entry;
use serde_json::Value;
use std::cell::OnceCell;
use std::collections::HashMap;

const DOWN: &str = "input_mix_weight_down";
const INJECT: &str = "block_inject_weight";

// `linear_attn.norm` is a plain scale in both layouts.
const FOLDED: [&str; 8] = [
    ".q_layernorm.weight", ".k_layernorm.weight", ".q_norm.weight", ".k_norm.weight",
    ".hc_norm.weight", ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight",
];

pub(super) fn adapt(config: &Value, entries: &mut Vec<Entry>, index: &mut HashMap<String, usize>,
    names: &mut Vec<String>) -> Result<(), String>
{
    let text = config.get("text_config").filter(|v| v.is_object()).unwrap_or(config);
    if text["model_type"] != "qwen4_moe_text" { return Ok(()); }
    let size = |key: &str| text[key].as_u64().and_then(|v| usize::try_from(v).ok());
    let (Some(rank), Some(streams)) = (size("hc_lowrank"), size("hc_count")) else { return Ok(()) };
    let Some(merged_rows) = rank.checked_add(streams).filter(|_| rank > 0 && streams > 0) else { return Ok(()) };

    let suffix = format!(".{DOWN}.weight");
    let (mut merged, mut separate) = (Vec::new(), 0);
    for name in names.iter() {
        // The final mixer has no injection, so it is never merged.
        let Some(base) = name.strip_suffix(&suffix).filter(|b| b.contains(".layers.")) else { continue };
        if index.contains_key(&format!("{base}.{INJECT}.weight")) {
            separate += 1;
        } else if entries[index[name]].shape.first() == Some(&merged_rows) {
            merged.push(base.to_owned());
        }
    }
    if merged.is_empty() { return Ok(()); }
    if separate != 0 { return Err("mixed Qwen4 hyper-connection layouts".into()); }

    for base in merged {
        for part in ["weight", "scales", "biases"] {
            let name = format!("{base}.{DOWN}.{part}");
            let Some(&id) = index.get(&name) else { continue };
            let down = &mut entries[id];
            if down.shape.len() != 2 || down.shape[0] != merged_rows || !down.range.len().is_multiple_of(merged_rows) {
                return Err(format!("invalid merged {name} shape {:?}", down.shape));
            }
            let split = down.range.start + down.range.len() / merged_rows * rank;
            let inject = Entry {
                shard: down.shard, range: split..down.range.end, dtype: down.dtype,
                shape: vec![streams, down.shape[1]], affine: OnceCell::new(), native_quant: OnceCell::new(),
                packed: OnceCell::new(), quant_meta: OnceCell::new(), decoded: OnceCell::new(), folded: false,
            };
            down.range.end = split;
            down.shape[0] = rank;
            let alias = format!("{base}.{INJECT}.{part}");
            index.insert(alias.clone(), entries.len());
            names.push(alias);
            entries.push(inject);
        }
    }
    for (name, entry) in names.iter().zip(entries) {
        entry.folded = FOLDED.iter().any(|suffix| name.ends_with(suffix));
    }
    Ok(())
}
