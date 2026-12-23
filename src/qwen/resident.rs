//! Select a fixed Metal chain before decoding. Unsupported checkpoint layouts
//! keep the existing Rust attention path and its own per-sequence state.
use super::{Attention, Checkpoint, DeltaDims, width};
use crate::linear::attention::{QsaShape, Shape, State};
use std::rc::Rc;

pub(super) struct BlockTemplate {
    pub(super) names: Vec<String>,
    pub(super) weight_ids: Vec<Option<usize>>,
    pub(super) weights_key: String,
    pub(super) shape: Shape,
    pub(super) qsa: QsaShape,
    pub(super) weights: Rc<Vec<f32>>,
    pub(super) span: usize,
}

pub(super) struct Block {
    pub(super) tpl: Rc<BlockTemplate>,
    pub(super) state: State,
}

impl Block {
    pub(super) fn from_template(_c: &Checkpoint, tpl: Rc<BlockTemplate>) -> Result<Self, String> {
        let state = State::from_validated(tpl.shape, tpl.qsa, tpl.weights.clone(), None);
        Ok(Self { tpl, state })
    }

    pub(super) fn template(&self) -> Rc<BlockTemplate> { self.tpl.clone() }

    pub(super) fn new(c: &Checkpoint, layer: &str, attention: &Attention) -> Result<Option<Self>, String> {
        let cfg = c.text();
        if cfg["model_type"] != "qwen4_moe_text" || !cfg["indexer_budget"].as_u64().is_some_and(|n| n <= 2048) {
            return Ok(None);
        }
        let mut weights = Vec::new();
        let append = |weights: &mut Vec<f32>, name: String, len| -> Result<(), String> {
            let values = c.cached_values(&name)?;
            width(&name, &values, len)?;
            weights.extend_from_slice(&values);
            Ok(())
        };
        let (names, shape, qsa) = match attention {
            Attention::Linear { config, .. } => {
                let base = format!("{layer}.linear_attn");
                let DeltaDims { nk, nv, dk, dv } = config.dims;
                if nv > 64 || dk > 256 || dv > 256 || config.kernel > 8
                    || c.has(&format!("{base}.in_proj_qkvz.weight")) { return Ok(None); }
                let channels = 2 * nk * dk + nv * dv;
                let conv = format!("{base}.conv1d.weight");
                let dims = c.shape(&conv)?;
                if dims != [channels, config.kernel, 1] && dims != [channels, 1, config.kernel] {
                    return Err(format!("{conv}: invalid depthwise filter shape {dims:?}"));
                }
                let taps = c.cached_values(&conv)?;
                width(&conv, &taps, channels * config.kernel)?;
                weights.reserve_exact(taps.len() + 2 * nv + dv);
                weights.extend_from_slice(&taps);
                append(&mut weights, format!("{base}.dt_bias"), nv)?;
                append(&mut weights, format!("{base}.A_log"), nv)?;
                append(&mut weights, format!("{base}.norm.weight"), dv)?;
                let names = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]
                    .map(|p| format!("{base}.{p}")).to_vec();
                (names, Shape {
                    nk: nk as u32, heads: nv as u32, dk: dk as u32, dv: dv as u32,
                    conv: config.kernel as u32, gate: u32::from(config.sigmoid_gate),
                    rotary: 0, pos: 0, eps: config.eps, theta: 1., offset: 0., rope_delta: 0,
                }, QsaShape::default())
            }
            Attention::Full { config, .. } => {
                if config.attention_bias || config.nq > 64 || config.d > 256 || config.stride != 2 * config.d {
                    return Ok(None);
                }
                let base = format!("{layer}.self_attn");
                for name in ["q", "k"] { append(&mut weights, format!("{base}.{name}_norm.weight"), config.d)?; }
                let mut names = ["q", "k", "v", "o"].map(|p| format!("{base}.{p}_proj")).to_vec();
                let qsa = if let Some(qc) = config.qsa {
                    if c.has(&format!("{base}.indexer.index_qk_proj.weight")) {
                        append(&mut weights, format!("{base}.indexer.q_layernorm.weight"), qc.head_dim)?;
                        append(&mut weights, format!("{base}.indexer.k_layernorm.weight"), qc.head_dim)?;
                        names.push(format!("{base}.indexer.index_qk_proj"));
                        QsaShape {
                            n_heads: qc.n_heads as u32,
                            head_dim: qc.head_dim as u32,
                            compress_ratio: qc.compress_ratio as u32,
                            block_topk: qc.block_topk as u32,
                        }
                    } else {
                        QsaShape::default()
                    }
                } else {
                    QsaShape::default()
                };
                (names, Shape {
                    nk: config.nk as u32, heads: config.nq as u32, dk: config.d as u32, dv: config.d as u32,
                    conv: 0, gate: if c.kv_fp16() { 2 } else { 1 }, rotary: config.rotary as u32, pos: 0,
                    eps: config.eps, theta: config.theta, offset: 0., rope_delta: 0,
                }, qsa)
            }
            Attention::Resident(_) => return Err("attention already initialized".into()),
        };
        // Conservative bound for a single submission, including 256-byte
        // alignment of all input, output, parameter and scratch regions.
        // When a large resident shared budget is active, whole attention matrices
        // bind directly from Metal buffers without occupying the 32 MiB staging arena.
        let resident_weights = c.supports_resident_projections() && c.shared_budget() >= (256 << 20);
        let mut bytes = 8192 + weights.len() * 4;
        let mut per_token = if shape.conv == 0 { 2048 * shape.heads as usize * 4 } else { 0 };
        for name in &names {
            let m = c.attention_matrix(name)?;
            per_token += (m.width + m.rows) * 4;
            if !resident_weights {
                bytes += m.data.len();
                if let Some(q) = m.affine { bytes += q.scales.len() + q.biases.len(); }
            }
            if bytes + per_token > 32 << 20 { return Ok(None); }
        }
        let span = (((32 << 20) - bytes) / per_token).min(8);
        let weight_ids = names.iter().map(|n| c.entry_id(&format!("{n}.weight"))).collect();
        let weights_key = format!("{layer}.__attn_weights");
        let state = State::new_with_qsa(shape, qsa, weights)?;
        let weights_rc = state.weights_rc();
        let tpl = Rc::new(BlockTemplate { names, weight_ids, weights_key, shape, qsa, weights: weights_rc, span });
        Ok(Some(Self { tpl, state }))
    }

    pub(super) fn is_linear(&self) -> bool { self.tpl.shape.conv != 0 }

    pub(super) fn steps(&mut self, c: &Checkpoint, xs: &[&[f32]], pos: usize, offset: f32)
        -> Result<Vec<Vec<f32>>, String>
    {
        let matrices = self.tpl.names.iter().map(|name| c.projection_matrix(name, None)).collect::<Result<Vec<_>, _>>()?;
        let mut output = Vec::with_capacity(xs.len());
        for chunk in xs.chunks(self.tpl.span) {
            let start = pos + output.len();
            output.extend(self.state.steps(c.gpu()?, &matrices, chunk, start, offset)
                .map_err(|e| format!("{} at positions {start}..{}: {e}", self.tpl.names[0], start + chunk.len()))?);
        }
        Ok(output)
    }

    pub(super) fn step(&mut self, c: &Checkpoint, x: &[f32], pos: usize, offset: f32) -> Result<Vec<f32>, String> {
        let matrices = self.tpl.names.iter().map(|name| c.projection_matrix(name, None)).collect::<Result<Vec<_>, _>>()?;
        self.state.step(c.gpu()?, &matrices, x, pos, offset)
            .map_err(|e| format!("{}: {e}", self.tpl.names[0]))
    }
}
