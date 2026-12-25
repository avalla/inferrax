//! Text-only Qwen4-MoE, targeting the MLX-VLM `language_model` checkpoint layout.
//! QSA reduces to causal attention while every visible token fits in the budget.

mod math;
mod prefill;

use crate::checkpoint::Checkpoint;
use crate::linear::NativeProjection;
use crate::linear::attention::{CachedFinalBindings, CachedPleBindings, CachedRouteBindings, FinalOut, FinalSpec, LogPool, MAX_ROUTED_ROWS, MropeChunk, PleBinding, PleRoute, PleState, Route, RoutedInput, State};
use crate::qwen::{self, dim};
use crate::vision::PromptMultimodal;
use math::{NGrams, STREAMS, ShortConv, gate, inject, mix, norm};
use serde_json::Value;
use std::rc::Rc;

pub(crate) struct BatchOut {
    pub hidden: Vec<Vec<f32>>,
    pub captured: Vec<Vec<f32>>,
    pub greedy: Option<Vec<u32>>,
}

pub(crate) struct Qwen4Template {
    layers: Vec<Layer>,
    embed_base: &'static str,
    final_base: &'static str,
    head: &'static str,
    embed_id: Option<usize>,
    final_ids: [Option<usize>; 3],
    lm_head_id: Option<usize>,
    cached_final: Rc<std::cell::Cell<Option<(u64, u64, bool, CachedFinalBindings)>>>,
    width: usize,
    eps: f32,
    limit: usize,
}

pub(crate) struct Qwen4 {
    layers: Vec<Layer>,
    embed_base: &'static str,
    pub(crate) final_base: &'static str,
    pub(crate) head: &'static str,
    embed_id: Option<usize>,
    final_ids: [Option<usize>; 3],
    lm_head_id: Option<usize>,
    cached_final: Rc<std::cell::Cell<Option<(u64, u64, bool, CachedFinalBindings)>>>,
    log_pool: LogPool,
    embed_buf: Vec<f32>,
    width: usize,
    eps: f32,
    limit: usize,
    rope_delta: i32,
}

struct LayerMeta {
    route_names: [String; 8],
    route_ids: [Option<usize>; 8],
    norm_names: [String; 2],
    norm_ids: [Option<usize>; 2],
    cached_binding: std::cell::RefCell<Option<(u64, u64, Rc<CachedRouteBindings>)>>,
}

struct Layer {
    block: qwen::Layer,
    ple: Option<Ple>,
    meta: Rc<LayerMeta>,
}

pub(crate) struct Snapshot {
    pos: usize,
    span: usize,
    pub(crate) recorded: bool,
    ple: Vec<(NGrams, ShortConv, u32)>,
}

pub(crate) struct Qwen4PromptSnap {
    pub(crate) pos: usize,
    rope_delta: i32,
    delta_bufs: Option<crate::linear::BufferSnapshot>,
    qk_slots: Vec<u32>,
    ple_bufs: Option<crate::linear::BufferSnapshot>,
    ple_meta: Vec<(NGrams, ShortConv, u32)>,
}

// A PLE layer owns its shard list. The key is the global row, never the
// shard-local offset. Store only completed lookups, not n-gram history.
// Direct mapping bounds memory and avoids allocator traffic on replacement.
struct PleRows {
    tags: Vec<Option<usize>>,
    counts: [u64; 3],
    data: Vec<f32>,
    width: usize,
}

impl PleRows {
    fn new(width: usize, budget: usize) -> Option<Self> {
        if width == 0 { return None; }
        let stride = width.checked_mul(size_of::<f32>())?.checked_add(size_of::<Option<usize>>())?;
        let slots = budget / stride;
        if slots == 0 { return None; }
        Some(Self { counts: [0; 3], tags: vec![None; slots], data: vec![0.; slots * width], width })
    }

    fn contains(&self, row: usize) -> bool {
        self.tags[row % self.tags.len()] == Some(row)
    }

    fn append(&mut self, row: usize, dst: &mut Vec<f32>) -> bool {
        let slot = row % self.tags.len();
        if self.tags[slot] != Some(row) {
            self.counts[1] += 1;
            return false;
        }
        self.counts[0] += 1;
        let start = slot * self.width;
        dst.extend_from_slice(&self.data[start..start + self.width]);
        true
    }

    fn insert(&mut self, row: usize, values: &[f32]) {
        let slot = row % self.tags.len();
        let start = slot * self.width;
        self.data[start..start + self.width].copy_from_slice(values);
        if self.tags[slot].is_some_and(|tag| tag != row) { self.counts[2] += 1; }
        self.tags[slot] = Some(row);
    }
}

struct PleMeta {
    // Shared only by decoders cloned from this immutable checkpoint template.
    rows: Option<std::cell::RefCell<PleRows>>,
    shard_names: Vec<String>,
    shard_ids: Vec<Option<usize>>,
    key_name: String,
    key_id: Option<usize>,
    value_name: String,
    value_id: Option<usize>,
    norm_key_name: String,
    norm_key_id: Option<usize>,
    norm_query_name: String,
    norm_query_id: Option<usize>,
    norm_conv_name: String,
    norm_conv_id: Option<usize>,
    conv_w_name: String,
    conv_w_id: Option<usize>,
    shard_starts: Vec<usize>,
    head_dim: usize,
    embed_dim: usize,
    kernel: usize,
    dilation: usize,
    ring_cap: usize,
    cached_binding: std::cell::Cell<Option<(u64, u64, CachedPleBindings)>>,
}

impl PleMeta {
    /// Shard index and shard-local row of a global table row.
    fn locate(&self, row: usize) -> (usize, usize) {
        let shard = self.shard_starts.partition_point(|&start| start <= row) - 1;
        (shard, row - self.shard_starts[shard])
    }
}

struct Ple {
    meta: Rc<PleMeta>,
    ngrams: NGrams,
    conv: ShortConv,
    gpu_state: PleState,
    gpu_pos: u32,
}

fn dense_limit(cfg: &Value) -> Result<usize, String> {
    let budget = dim(cfg, "indexer_budget")?;
    if !budget.is_multiple_of(dim(cfg, "indexer_compress_ratio")?) {
        return Err("Qwen4 indexer_budget must be divisible by indexer_compress_ratio".into());
    }
    Ok(budget.min(dim(cfg, "max_position_embeddings")?))
}

fn check_position(pos: usize, limit: usize) -> Result<(), String> {
    if pos >= limit {
        return Err(format!("Qwen4 dense context limit is {limit} tokens; sparse QSA is not implemented"));
    }
    Ok(())
}

fn ple_layers(cfg: &Value, count: usize) -> Result<Vec<bool>, String> {
    let ids = cfg["ple_layer_ids"].as_array().ok_or("invalid Qwen4 ple_layer_ids")?;
    let mut enabled = vec![false; count];
    for id in ids {
        let index = id.as_u64().and_then(|v| v.checked_sub(1)).and_then(|i| usize::try_from(i).ok());
        let slot = index.and_then(|i| enabled.get_mut(i)).ok_or_else(|| format!("invalid Qwen4 PLE layer {id}"))?;
        if *slot { return Err(format!("duplicate Qwen4 PLE layer {id}")); }
        *slot = true;
    }
    Ok(enabled)
}

impl Qwen4 {
    pub(crate) fn ple_stats(&self) -> [u64; 3] {
        let mut total = [0; 3];
        for layer in &self.layers {
            if let Some(rows) = layer.ple.as_ref().and_then(|ple| ple.meta.rows.as_ref()) {
                for (sum, n) in total.iter_mut().zip(rows.borrow().counts) { *sum += n; }
            }
        }
        total
    }

    pub(crate) const BATCH_TOKENS: usize = 8;
    pub(crate) const BATCH_ROWS: usize = crate::linear::attention::MAX_ROUTED_ROWS;

    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        if let Some(tpl) = c.qwen4_template() {
            let mut layers = Vec::with_capacity(tpl.layers.len());
            let mut ok = true;
            for l in &tpl.layers {
                let Some(mut block) = l.block.clone_fresh(c)? else { ok = false; break };
                if let Some(st) = block.resident_state() {
                    st.set_max_pos(tpl.limit);
                }
                let ple = l.ple.as_ref().map(Ple::clone_fresh);
                layers.push(Layer { block, ple, meta: l.meta.clone() });
            }
            if ok {
                return Ok(Self {
                    layers,
                    embed_base: tpl.embed_base,
                    final_base: tpl.final_base,
                    head: tpl.head,
                    embed_id: tpl.embed_id,
                    final_ids: tpl.final_ids,
                    lm_head_id: tpl.lm_head_id,
                    cached_final: tpl.cached_final.clone(),
                    log_pool: LogPool::new(),
                    embed_buf: Vec::new(),
                    width: tpl.width,
                    eps: tpl.eps,
                    limit: tpl.limit,
                    rope_delta: 0,
                });
            }
        }
        let cfg = c.text();
        if cfg["model_type"] != "qwen4_moe_text" || dim(cfg, "hc_count")? != STREAMS {
            return Err("expected a four-stream qwen4_moe_text checkpoint".into());
        }
        let limit = dense_limit(cfg)?;
        let width = dim(cfg, "hidden_size")?;
        let channels = width.checked_mul(STREAMS).ok_or("Qwen4 stream width overflow")?;
        let vocab = u32::try_from(dim(cfg, "vocab_size")?).map_err(|_| "invalid Qwen4 vocabulary")?;
        let eps = cfg["rms_norm_eps"].as_f64().ok_or("missing Qwen4 rms_norm_eps")? as f32;
        let count = dim(cfg, "num_hidden_layers")?;
        if !eps.is_finite() || eps <= 0. || count > 4096 || cfg["layer_types"].as_array().map(Vec::len) != Some(count) {
            return Err("invalid Qwen4 epsilon or layer configuration".into());
        }
        let (model_prefix, embed_base, final_base, head) =
            if c.has("language_model.model.embed_tokens.weight") {
                (
                    "language_model.model",
                    "language_model.model.embed_tokens",
                    "language_model.model.hyper_connection_mixer",
                    if c.has("language_model.lm_head.weight") { "language_model.lm_head" } else { "lm_head" },
                )
            } else {
                (
                    "model",
                    "model.embed_tokens",
                    "model.hyper_connection_mixer",
                    if c.has("lm_head.weight") { "lm_head" } else { "language_model.lm_head" },
                )
            };
        let mut layers = Vec::with_capacity(count);
        let mut has_qsa_indexer = false;
        let mut has_gqa = false;
        let ple_ids = cfg["ple_layer_ids"].as_array();
        for (i, enabled) in ple_layers(cfg, count)?.into_iter().enumerate() {
            let block = qwen::Layer::new(c, model_prefix, i)?;
            if !block.is_linear() {
                has_gqa = true;
                if c.has(&format!("{}.self_attn.indexer.index_qk_proj.weight", block.base)) {
                    has_qsa_indexer = true;
                }
            }
            let ple = if enabled {
                // `ple_layers` validated the one-based ids. Their order seeds the hashes.
                let order = ple_ids.and_then(|ids| ids.iter().position(|id| id.as_u64() == Some(i as u64 + 1)))
                    .ok_or("invalid Qwen4 ple_layer_ids")?;
                Some(Ple::new(c, &format!("{}.ple", block.base), channels, vocab, order)?)
            } else { None };
            let base = &block.base;
            let route_names = [
                format!("{base}.attn_hyper_connection.block_inject_weight"),
                format!("{base}.attn_hyper_connection.input_mix_weight_down"),
                format!("{base}.attn_hyper_connection.input_mix_weight_up"),
                format!("{base}.mlp_hyper_connection.block_inject_weight"),
                format!("{base}.mlp_hyper_connection.input_mix_weight_down"),
                format!("{base}.mlp_hyper_connection.input_mix_weight_up"),
                format!("{base}.mlp.gate"),
                format!("{base}.mlp.shared_expert_gate"),
            ];
            let norm_names = [
                format!("{base}.attn_hyper_connection.hc_norm.weight"),
                format!("{base}.mlp_hyper_connection.hc_norm.weight"),
            ];
            let route_ids = route_names.each_ref().map(|n| c.entry_id(&format!("{n}.weight")));
            let norm_ids = norm_names.each_ref().map(|n| c.entry_id(n));
            let meta = Rc::new(LayerMeta {
                route_names, route_ids, norm_names, norm_ids,
                cached_binding: std::cell::RefCell::new(None),
            });
            layers.push(Layer { block, ple, meta });
        }
        let limit = if has_gqa && has_qsa_indexer {
            dim(cfg, "max_position_embeddings")?
        } else {
            limit
        };
        for l in &mut layers {
            if let Some(st) = l.block.resident_state() {
                st.set_max_pos(limit);
            }
        }
        let embed_id = c.entry_id(&format!("{embed_base}.weight"));
        let final_ids = [
            c.entry_id(&format!("{final_base}.input_mix_weight_down.weight")),
            c.entry_id(&format!("{final_base}.input_mix_weight_up.weight")),
            c.entry_id(&format!("{final_base}.hc_norm.weight")),
        ];
        let lm_head_id = c.entry_id(&format!("{head}.weight"));
        let cached_final = Rc::new(std::cell::Cell::new(None));
        if layers.iter_mut().all(|l| l.block.resident_state().is_some()) {
            let mut tpl_layers = Vec::with_capacity(layers.len());
            let mut all_ok = true;
            for l in &layers {
                let Some(block) = l.block.clone_fresh(c)? else { all_ok = false; break };
                let ple = l.ple.as_ref().map(Ple::clone_fresh);
                tpl_layers.push(Layer { block, ple, meta: l.meta.clone() });
            }
            if all_ok {
                c.set_qwen4_template(Rc::new(Qwen4Template {
                    layers: tpl_layers, embed_base, final_base, head, embed_id, final_ids, lm_head_id,
                    cached_final: cached_final.clone(), width, eps, limit,
                }));
            }
        }
        Ok(Self { layers, embed_base, final_base, head, embed_id, final_ids, lm_head_id, cached_final, log_pool: LogPool::new(), embed_buf: Vec::new(), width, eps, limit, rope_delta: 0 })
    }

    pub(crate) fn context_limit(&self) -> usize { self.limit }

    pub(crate) fn set_rope_delta(&mut self, delta: i32) {
        self.rope_delta = delta;
        for l in &mut self.layers {
            if let Some(st) = l.block.resident_state() {
                st.set_rope_delta(delta);
            }
        }
    }

    pub(crate) fn set_context_limit(&mut self, limit: usize) {
        self.limit = limit;
        for l in &mut self.layers {
            if let Some(st) = l.block.resident_state() {
                st.set_max_pos(limit);
            }
        }
    }

    pub(crate) fn can_verify(&mut self) -> bool {
        self.layers.iter_mut().all(|l| l.block.resident_state().is_some())
    }

    pub(crate) fn snapshot_prompt(&mut self, c: &Checkpoint, pos: usize) -> Option<Qwen4PromptSnap> {
        if !self.can_verify() {
            return None;
        }
        let gpu = c.gpu().ok()?;
        let mut delta_ptrs = Vec::new();
        let mut qk_slots = Vec::new();
        for l in &mut self.layers {
            let st = l.block.resident_state()?;
            if !st.is_clean_for_prefill(pos, 0) {
                return None;
            }
            qk_slots.push(st.qk_slot());
            if st.shape_val().conv != 0 {
                let p = st.memory_ptr();
                if p.is_null() {
                    return None;
                }
                delta_ptrs.push(p);
            }
        }
        let delta_bufs = if delta_ptrs.is_empty() {
            None
        } else {
            Some(gpu.clone_buffers(&delta_ptrs)?)
        };
        let mut ple_ptrs = Vec::new();
        let mut ple_meta = Vec::new();
        for l in &self.layers {
            if let Some(p) = &l.ple {
                ple_meta.push((p.ngrams.clone(), p.conv.clone(), p.gpu_pos));
                let rp = p.gpu_state.ring_ptr();
                if !rp.is_null() {
                    ple_ptrs.push(rp);
                }
            }
        }
        let ple_bufs = if ple_ptrs.is_empty() {
            None
        } else {
            Some(gpu.clone_buffers(&ple_ptrs)?)
        };
        Some(Qwen4PromptSnap { pos, rope_delta: self.rope_delta, delta_bufs, qk_slots, ple_bufs, ple_meta })
    }

    pub(crate) fn restore_prompt_snapshot(&mut self, c: &Checkpoint, snap: &Qwen4PromptSnap) -> bool {
        let Ok(gpu) = c.gpu() else { return false };
        if snap.qk_slots.len() != self.layers.len() {
            return false;
        }
        if let Some(db) = &snap.delta_bufs {
            let mut delta_ptrs = Vec::new();
            for l in &mut self.layers {
                let Some(st) = l.block.resident_state() else { return false };
                if st.shape_val().conv != 0 {
                    delta_ptrs.push(st.memory_ptr());
                }
            }
            if !gpu.restore_buffers(db, &delta_ptrs) {
                return false;
            }
        }
        if let Some(pb) = &snap.ple_bufs {
            let mut ple_ptrs = Vec::new();
            for l in &self.layers {
                if let Some(p) = &l.ple {
                    let rp = p.gpu_state.ring_ptr();
                    if !rp.is_null() {
                        ple_ptrs.push(rp);
                    }
                }
            }
            if !gpu.restore_buffers(pb, &ple_ptrs) {
                return false;
            }
        }
        for (l, &qk) in self.layers.iter_mut().zip(&snap.qk_slots) {
            let Some(st) = l.block.resident_state() else { return false };
            st.restore_prompt_meta(snap.pos, qk);
            st.set_rope_delta(snap.rope_delta);
        }
        self.rope_delta = snap.rope_delta;
        let mut ple_i = 0;
        for l in &mut self.layers {
            if let Some(p) = &mut l.ple {
                if let Some((ng, cv, gp)) = snap.ple_meta.get(ple_i) {
                    p.ngrams = ng.clone();
                    p.conv = cv.clone();
                    p.gpu_pos = *gp;
                }
                ple_i += 1;
            }
        }
        true
    }

    pub(crate) fn save(&mut self, c: &Checkpoint, pos: usize, span: usize) -> Result<Option<Snapshot>, String> {
        if !self.can_verify() { return Err("verification requires resident Qwen4 attention".into()); }
        let gpu = c.gpu()?;
        if !State::save(gpu, self.layers.iter_mut().filter_map(|l| l.block.resident_state()), pos)? {
            return Ok(None);
        }
        let ple: Vec<_> = self.layers.iter().filter_map(|l| l.ple.as_ref())
            .map(|p| (p.ngrams.clone(), p.conv.clone(), p.gpu_pos)).collect();
        // Share at most 64 MiB of extra operand/tap storage across a 16-row
        // tile. A budget or allocation miss keeps the ordinary replay path.
        let budget = (64 << 20) / Self::BATCH_ROWS * span;
        let taps = ple.len().saturating_mul(self.width).saturating_mul(STREAMS * span * size_of::<f32>());
        let recorded = taps <= budget && State::record(gpu,
            self.layers.iter_mut().filter_map(|l| l.block.resident_state()), pos, span, budget - taps,
            Some(&mut self.log_pool));
        if recorded {
            for p in self.layers.iter_mut().filter_map(|l| l.ple.as_mut()) { p.conv.begin_window(span); }
        }
        Ok(Some(Snapshot { pos, span, recorded, ple }))
    }

    /// Only successful full-window evaluation reaches here. A rejected suffix
    /// is unobservable in KV; Delta and PLE must explicitly restore the prefix.
    pub(crate) fn accept(&mut self, c: &Checkpoint, saved: Snapshot, tokens: &[u32]) -> Result<(), String> {
        let rejected = saved.span - tokens.len();
        if !saved.recorded {
            debug_assert_eq!(rejected, 0);
            return Ok(());
        }
        State::accept(c.gpu()?, self.layers.iter_mut().filter_map(|l| l.block.resident_state()),
            saved.pos, saved.span, tokens.len())?;
        for (p, (ngrams, _, saved_pos)) in self.layers.iter_mut().filter_map(|l| l.ple.as_mut()).zip(saved.ple) {
            p.gpu_pos = saved_pos + tokens.len() as u32;
            p.conv.finish_window(rejected);
            if rejected != 0 {
                p.ngrams = ngrams;
                for &token in tokens { p.ngrams.rows(token); }
            }
        }
        Ok(())
    }

    pub(crate) fn restore(&mut self, snapshot: Snapshot) {
        let mut saved = snapshot.ple.into_iter();
        for layer in &mut self.layers {
            layer.block.resident_state().expect("only resident layers can be saved").restore(snapshot.pos);
            if let Some(ple) = &mut layer.ple {
                (ple.ngrams, ple.conv, ple.gpu_pos) = saved.next().expect("saved one history per PLE");
            }
        }
    }

    pub(crate) fn check_position(&self, pos: usize) -> Result<(), String> {
        check_position(pos, self.limit)
    }

    fn embed_into_at(
        &self,
        c: &Checkpoint,
        token: u32,
        pos: usize,
        mm: Option<&PromptMultimodal>,
        dst: &mut Vec<f32>,
    ) -> Result<(), String> {
        if let Some(vis) = mm.and_then(|m| m.embed_at(pos)) {
            if vis.len() != self.width {
                return Err(format!("invalid vision embedding width {} != {}", vis.len(), self.width));
            }
            dst.clear();
            let target_cap = STREAMS * self.width;
            if dst.capacity() < target_cap { dst.reserve(target_cap); }
            for _ in 0..STREAMS {
                dst.extend_from_slice(vis);
            }
            return Ok(());
        }
        self.embed_into(c, token, dst)
    }

    fn embed_at(&self, c: &Checkpoint, token: u32, pos: usize, mm: Option<&PromptMultimodal>) -> Result<Vec<f32>, String> {
        let mut embed = Vec::with_capacity(STREAMS * self.width);
        self.embed_into_at(c, token, pos, mm, &mut embed)?;
        Ok(embed)
    }

    fn embed_into(&self, c: &Checkpoint, token: u32, dst: &mut Vec<f32>) -> Result<(), String> {
        dst.clear();
        let target_cap = STREAMS * self.width;
        if dst.capacity() < target_cap { dst.reserve(target_cap); }
        let len = match self.embed_id {
            Some(id) => c.row_into_by_id(id, self.embed_base, token as usize, dst)?,
            None => c.row_into(self.embed_base, token as usize, dst)?,
        };
        if len != self.width { return Err("invalid Qwen4 embedding width".into()); }
        for _ in 1..STREAMS {
            dst.extend_from_within(0..self.width);
        }
        Ok(())
    }

    /// Optional DFlash2 target feature capture: for each target layer ID `L` in
    /// `capture_layers`, captures the next layer's (`L + 1`) `attn_hyper_connection`
    /// mixed output (or the final `hyper_connection_mixer` output if `L + 1 == num_layers`),
    /// concatenated per token into `[capture_layers.len() * width]`.
    /// When `greedy_head` is `Some((name, last_only))`, attempts to fuse the final
    /// `hyper_connection_mixer` and greedy vocabulary reduction into the last routed
    /// GPU command, returning precomputed token IDs when available.
    pub(crate) fn forward_batch_capturing(
        c: &Checkpoint,
        rows: &mut [(&mut Self, &[u32], usize, Option<&PromptMultimodal>)],
        capture_layers: Option<&[usize]>,
        greedy_head: Option<(&str, bool)>,
    ) -> Vec<Result<BatchOut, String>>
    {
        let count = match rows {
            [] => return Vec::new(),
            _ => rows[0].0.layers.len(),
        };
        let width = rows[0].0.width;
        let cap_ids = capture_layers.unwrap_or(&[]);
        let cap_k = cap_ids.len();
        let final_base = rows[0].0.final_base;
        let final_cap_slot = cap_ids.iter().position(|&id| id + 1 == count);

        // Zero-alloc single-token warm fast path: avoids 32 KiB large-allocator
        // churn and per-token Vec scaffolding when all layers + fused final tail
        // complete in one GPU submission; preserves exact cold-miss fallback.
        let mut pre_advanced: Option<(usize, RoutedInput, Vec<(usize, Vec<f32>)>)> = None;
        if rows.len() == 1 && rows[0].1.len() == 1 && count <= State::MAX_DEPTH
            && c.supports_resident_projections() && rows[0].0.layers[0].block.mlp.is_routed()
        {
            let (state, tokens, start, mm) = &mut rows[0];
            let mut embed_buf = std::mem::take(&mut state.embed_buf);
            let embed_res = state.embed_into_at(c, tokens[0], *start, *mm, &mut embed_buf);
            if let Ok(()) = embed_res {
                let eps = state.eps;
                let final_spec = build_final_spec(
                    c, final_base, state.final_ids, state.lm_head_id,
                    Some(&state.cached_final), greedy_head, final_cap_slot.is_some(),
                ).ok().flatten();
                let mrope_buf = mm.and_then(|m| {
                    m.chunk_needs_mrope(*start, 1)
                        .then(|| (m.chunk_mrope_flat(*start, 1), m.axis_bits))
                });
                let qsa_blk_buf = mm.and_then(|m| {
                    mrope_buf.as_ref()?;
                    let r = state.layers.iter_mut()
                        .find_map(|l| l.block.resident_state().filter(|s| s.qsa_val().block_topk > 0).map(|s| s.qsa_val().compress_ratio as usize))?;
                    let b0 = *start / r;
                    let b1 = (*start + 1) / r;
                    (b1 > b0).then(|| {
                        let mut v = Vec::with_capacity((b1 - b0) * 3);
                        for b in b0..b1 { v.extend_from_slice(&m.mrope_at(b * r)); }
                        v
                    })
                });
                let mrope = mrope_buf.as_ref().map(|(pos, bits)| MropeChunk {
                    pos,
                    qsa_blk_pos: qsa_blk_buf.as_deref(),
                    axis_bits: *bits,
                });
                let res = {
                    let mut seq = [(&mut state.layers[..], *tokens)];
                    let xs = [embed_buf.as_slice()];
                    routed_span(c, &mut seq, &xs, *start, eps, 0, cap_ids, final_spec, mrope)
                };
                state.embed_buf = embed_buf;
                match res {
                    Ok((advanced, batch, layer_caps, Some(out)))
                        if advanced == count && batch.len() == 1 && batch[0].failure.is_none() =>
                    {
                        if let Some(m) = *mm {
                            if !m.is_empty() {
                                let end = *start + 1;
                                let next_p = m.mrope_at(end)[0] as i64;
                                state.set_rope_delta((next_p - end as i64) as i32);
                            }
                        }
                        let mut captured = if cap_k == 0 { Vec::new() } else { vec![vec![0.0f32; cap_k * width]] };
                        for (slot, data) in layer_caps {
                            captured[0][slot * width..(slot + 1) * width].copy_from_slice(&data[..width]);
                        }
                        if let Some(slot) = final_cap_slot {
                            if let Some(h0) = out.hidden.first() {
                                captured[0][slot * width..(slot + 1) * width].copy_from_slice(h0);
                            }
                        }
                        return vec![Ok(BatchOut { hidden: out.hidden, captured, greedy: out.tokens })];
                    }
                    Ok((advanced, mut batch, layer_caps, None)) if advanced > 0 && batch.len() == 1 => {
                        let row = batch.pop().unwrap();
                        if let Some(error) = row.failure {
                            return vec![Err(format!("Qwen4 at positions {}..{}: {error}", *start, *start + 1))];
                        }
                        pre_advanced = Some((advanced, row, layer_caps));
                    }
                    Ok(_) => {}
                    Err(error) => return vec![Err(error)],
                }
            } else {
                state.embed_buf = embed_buf;
                return vec![Err(embed_res.unwrap_err())];
            }
        }

        let mut captures: Vec<Vec<Vec<f32>>> = rows.iter().map(|(_, tokens, _, _)| {
            if cap_k == 0 { Vec::new() }
            else { vec![vec![0.0f32; cap_k * width]; tokens.len()] }
        }).collect();
        let mut streams: Vec<Vec<_>>;
        let mut next = vec![0; rows.len()];
        let max_depth = State::MAX_DEPTH;
        let mut depth = vec![max_depth; rows.len()];
        if let Some((advanced, mut row, layer_caps)) = pre_advanced {
            for (slot, data) in layer_caps {
                captures[0][0][slot * width..(slot + 1) * width].copy_from_slice(&data[..width]);
            }
            next[0] = advanced;
            depth[0] = if row.complete { max_depth } else { 1 };
            let resolved = if row.complete {
                Ok(row.residual)
            } else {
                let mlp = &rows[0].0.layers[advanced - 1].block.mlp;
                mlp.selected(c, &[&row]).and_then(|mut v| {
                    let x = v.pop().ok_or("missing expert result")?;
                    if row.selection.is_some() {
                        math::inject_scaled(&mut row.residual, &x, &row.inject)?;
                    } else {
                        inject(&mut row.residual, &x, &row.inject)?;
                    }
                    Ok(row.residual)
                })
            };
            streams = vec![vec![resolved]];
        } else {
            streams = rows.iter().map(|(state, tokens, start, mm)| {
                tokens.iter().enumerate().map(|(j, &token)| state.embed_at(c, token, *start + j, *mm)).collect()
            }).collect();
        }
        let mut span_errors = vec![None; rows.len()];
        let mut fused_hidden: Vec<Option<Vec<Vec<f32>>>> = vec![None; rows.len()];
        let mut fused_greedy: Vec<Option<Vec<u32>>> = vec![None; rows.len()];
        for i in 0..count {
            if crate::interrupted() {
                return rows.iter().map(|_| Err("interrupted".into())).collect();
            }
            if next.iter().all(|&n| n > i) { continue; }
            let mut handled: Vec<_> = next.iter().map(|&n| n > i).collect();
            let eps = rows[0].0.eps;
            let has_ple = rows[0].0.layers[i].ple.is_some();
            let can_routed = c.supports_resident_projections() && rows[0].0.layers[i].block.mlp.is_routed();
            let defer_ple = has_ple && can_routed
                && rows[0].0.layers[i].ple.as_ref().is_some_and(|p| p.gpu_ready(c));
            if has_ple && !defer_ple {
                let ple_base = format!("{}.ple", rows[0].0.layers[i].block.base);
                Ple::apply_batch(c, &ple_base, i, rows, &mut streams, eps, &handled);
            }
            if can_routed {
                let mut routed = Vec::new();
                // Equal-length spans at the same position share the stateless
                // grids. No padding, cross-request attention or replay on miss.
                let ready: Vec<_> = rows.iter().zip(&streams).enumerate().filter_map(|(r, ((state, _, start, mm), span))| {
                    let len = span.iter().take_while(|x| x.is_ok()).count();
                    let needs_mrope = mm.is_some_and(|m| m.chunk_needs_mrope(*start, len));
                    (!handled[r] && len != 0).then_some((r, *start, len, state.rope_delta, needs_mrope))
                }).collect();
                for group in ready.chunk_by(|a, b| a.1 == b.1 && a.2 == b.2 && a.3 == b.3 && !a.4 && !b.4) {
                    let (r0, start, len, _, needs_mrope) = group[0];
                    let final_ids = rows[0].0.final_ids;
                    let lm_head_id = rows[0].0.lm_head_id;
                    let cached_final = rows[0].0.cached_final.clone();
                    let end = count.min(i + group.iter().map(|&(r, _, _, _, _)| depth[r]).min().unwrap_or(1));
                    let mrope_buf = if needs_mrope {
                        rows[r0].3.map(|m| (m.chunk_mrope_flat(start, len), m.axis_bits))
                    } else {
                        None
                    };
                    let qsa_blk_buf = if needs_mrope {
                        rows[r0].3.and_then(|m| {
                            let r = rows[r0].0.layers[i..end].iter_mut()
                                .find_map(|l| l.block.resident_state().filter(|s| s.qsa_val().block_topk > 0).map(|s| s.qsa_val().compress_ratio as usize))?;
                            let b0 = start / r;
                            let b1 = (start + len) / r;
                            (b1 > b0).then(|| {
                                let mut v = Vec::with_capacity((b1 - b0) * 3);
                                for b in b0..b1 { v.extend_from_slice(&m.mrope_at(b * r)); }
                                v
                            })
                        })
                    } else {
                        None
                    };
                    let mrope = mrope_buf.as_ref().map(|(pos, bits)| MropeChunk {
                        pos,
                        qsa_blk_pos: qsa_blk_buf.as_deref(),
                        axis_bits: *bits,
                    });
                    let mut layers: Vec<_> = rows.iter_mut().enumerate()
                        .filter(|(r, _)| group.iter().any(|g| g.0 == *r))
                        .map(|(_, (state, tokens, _, _))| (&mut state.layers[i..end], &tokens[..len])).collect();
                    let xs: Vec<_> = group.iter().flat_map(|&(r, _, _, _, _)| streams[r][..len].iter().filter_map(|x| x.as_deref().ok())).collect();
                    let final_spec = if end == count {
                        build_final_spec(c, final_base, final_ids, lm_head_id, Some(&cached_final), greedy_head, final_cap_slot.is_some()).ok().flatten()
                    } else { None };
                    match routed_span(c, &mut layers, &xs, start, eps, i, cap_ids, final_spec, mrope) {
                        Ok((0, _, _, _)) => continue, // no submission, eligible for the ordinary path
                        Ok((advanced, batch, layer_caps, final_out)) => {
                            for (slot, data) in layer_caps {
                                for (gi, &(r, _, _, _, _)) in group.iter().enumerate() {
                                    for t in 0..len {
                                        let src = &data[(gi * len + t) * width..][..width];
                                        captures[r][t][slot * width..(slot + 1) * width].copy_from_slice(src);
                                    }
                                }
                            }
                            let mut batch = batch.into_iter();
                            for &(r, _, _, _, _) in group {
                                next[r] = i + advanced;
                                for (t, row) in batch.by_ref().take(len).enumerate() {
                                    if let Some(error) = row.failure {
                                        streams[r].clear();
                                        span_errors[r] = Some(format!("Qwen4 at positions {start}..{}: {error}", start + len));
                                        continue;
                                    }
                                    if span_errors[r].is_some() { continue; }
                                    // Back off on a cold miss, regrow after a hit.
                                    if t == 0 { depth[r] = if row.complete { (depth[r] * 2).min(max_depth) } else { 1 }; }
                                    if row.complete { streams[r][t] = Ok(row.residual); }
                                    else { routed.push((next[r] - 1, r, t, row)); }
                                }
                            }
                            if let Some(out) = final_out {
                                let hidden_empty = out.hidden.is_empty();
                                let mut hidden_it = out.hidden.into_iter();
                                let last_only = greedy_head.is_some_and(|(_, lo)| lo);
                                let mut tok_it = out.tokens.map(Vec::into_iter);
                                for &(r, _, _, _, _) in group {
                                    let h: Vec<Vec<f32>> = if hidden_empty {
                                        Vec::new()
                                    } else {
                                        hidden_it.by_ref().take(len).collect()
                                    };
                                    if let Some(slot) = final_cap_slot {
                                        for (t, v) in h.iter().enumerate() {
                                            captures[r][t][slot * width..(slot + 1) * width].copy_from_slice(v);
                                        }
                                    }
                                    fused_hidden[r] = Some(h);
                                    if let Some(it) = tok_it.as_mut() {
                                        let take = if last_only { 1 } else { len };
                                        fused_greedy[r] = Some(it.by_ref().take(take).collect());
                                    }
                                }
                            }
                        },
                        Err(error) => for &(r, _, _, _, _) in group {
                            streams[r].clear();
                            span_errors[r] = Some(error.clone());
                        },
                    }
                    for &(r, _, _, _, _) in group { handled[r] = true; }
                }
                routed.sort_by_key(|entry| entry.0);
                // The fallback SwiGLU grids still take at most eight inputs per expert.
                for group in routed.chunk_by_mut(|a, b| a.0 == b.0).flat_map(|g| g.chunks_mut(Self::BATCH_TOKENS)) {
                    let mlp = &rows[0].0.layers[group[0].0].block.mlp;
                    let inputs: Vec<_> = group.iter().map(|(_, _, _, row)| row).collect();
                    // Retry only stateless expert work on a group failure.
                    let outputs: Vec<_> = match mlp.selected(c, &inputs) {
                        Ok(values) => values.into_iter().map(Ok).collect(),
                        Err(e) if inputs.len() == 1 => vec![Err(e)],
                        Err(_) => inputs.iter().map(|&row| mlp.selected(c, &[row])
                            .and_then(|mut v| v.pop().ok_or("missing expert result".into()))).collect(),
                    };
                    for ((_, r, t, row), output) in group.iter_mut().zip(outputs) {
                        streams[*r][*t] = output.and_then(|x| {
                            if row.selection.is_some() {
                                math::inject_scaled(&mut row.residual, &x, &row.inject)?;
                            } else {
                                inject(&mut row.residual, &x, &row.inject)?;
                            }
                            Ok(std::mem::take(&mut row.residual))
                        });
                    }
                }
                if handled.iter().all(|&b| b) { continue; }
            }
            if defer_ple {
                let ple_base = format!("{}.ple", rows[0].0.layers[i].block.base);
                Ple::apply_batch(c, &ple_base, i, rows, &mut streams, eps, &handled);
            }
            let base = rows[0].0.layers[i].block.base.clone();
            let attn_mix = format!("{base}.attn_hyper_connection");
            let mlp_mix = format!("{base}.mlp_hyper_connection");
            let attention = mix_active(c, &attn_mix, &mut streams, eps, &handled);
            if let Some(slot) = (i > 0).then(|| cap_ids.iter().position(|&id| id + 1 == i)).flatten() {
                for (r, t, x, _) in &attention {
                    captures[*r][*t][slot * width..(slot + 1) * width].copy_from_slice(x);
                }
            }
            for span in attention.chunk_by(|a, b| a.0 == b.0) {
                let r = span[0].0;
                let (state, _, start, _) = &mut rows[r];
                let xs: Vec<_> = span.iter().map(|(_, _, x, _)| x.as_slice()).collect();
                match state.layers[i].block.attend_span(c, &xs, *start, 1.) {
                    Err(error) => {
                        // The failed submission may cover several positions.
                        // Discard the whole span without blaming its first token.
                        streams[r].clear();
                        span_errors[r] = Some(error);
                    }
                    Ok(outputs) => for ((_, t, _, logits), y) in span.iter().zip(outputs) {
                        let row = &mut streams[r][*t];
                        if let Ok(residual) = row {
                            if let Err(error) = inject(residual, &y, logits) { *row = Err(error); }
                        }
                    },
                }
            }
            let mixed = mix_active(c, &mlp_mix, &mut streams, eps, &handled);
            if mixed.is_empty() { continue; }
            let mlp = &rows[0].0.layers[i].block.mlp;
            let inputs: Vec<_> = mixed.iter().map(|(_, _, x, _)| x.as_slice()).collect();
            let outputs: Vec<_> = match mlp.forward_batch(c, &inputs) {
                Ok(values) if values.len() == inputs.len() => values.into_iter().map(Ok).collect(),
                _ => inputs.iter().map(|x| mlp.forward(c, x)).collect(),
            };
            for ((r, t, _, logits), output) in mixed.into_iter().zip(outputs) {
                let row = &mut streams[r][t];
                let Ok(residual) = row else { continue };
                if let Err(error) = output.and_then(|x| inject(residual, &x, &logits)) {
                    *row = Err(error);
                }
            }
        }
        for (r, (state, tokens, start, mm)) in rows.iter_mut().enumerate() {
            if span_errors[r].is_none() {
                if let Some(m) = *mm {
                    if !m.is_empty() {
                        let end = *start + tokens.len();
                        let next_p = m.mrope_at(end)[0] as i64;
                        state.set_rope_delta((next_p - end as i64) as i32);
                    }
                }
            }
        }
        // The last mixer is stateless too. When all rows completed the fused
        // GPU tail, return directly without another wait.
        if fused_hidden.iter().all(Option::is_some) && span_errors.iter().all(Option::is_none) {
            return fused_hidden.into_iter().zip(captures).zip(fused_greedy)
                .map(|((hidden, captured), greedy)| Ok(BatchOut {
                    hidden: hidden.unwrap(), captured, greedy,
                })).collect();
        }
        let base = final_base;
        if span_errors.iter().all(Option::is_none) && streams.iter().flatten().all(Result::is_ok)
            && fused_hidden.iter().all(Option::is_none)
        {
            let xs: Vec<_> = streams.iter().flatten().filter_map(|x| x.as_deref().ok()).collect();
            if let Ok(outputs) = mixers(c, base, &xs, rows[0].0.eps, false) {
                let mut outputs = outputs.into_iter().map(|(x, _)| x);
                return streams.iter().zip(captures).map(|(span, mut cap)| {
                    let out: Vec<Vec<f32>> = outputs.by_ref().take(span.len()).collect();
                    if let Some(slot) = final_cap_slot {
                        for (t, h) in out.iter().enumerate() {
                            cap[t][slot * width..(slot + 1) * width].copy_from_slice(h);
                        }
                    }
                    Ok(BatchOut { hidden: out, captured: cap, greedy: None })
                }).collect();
            }
        }
        rows.iter().zip(streams).zip(span_errors).zip(captures).zip(fused_hidden).zip(fused_greedy)
            .map(|((((((state, _, start, _), span), error), mut cap), fh), fg)| {
                if let Some(error) = error { return Err(error); }
                if let Some(hidden) = fh {
                    return Ok(BatchOut { hidden, captured: cap, greedy: fg });
                }
                // Attribute failures to the original position, not the whole tile.
                let out = (*start..).zip(span).enumerate().map(|(t, (pos, row))| {
                    let h = row.and_then(|residual| mixer(c, base, &residual, state.eps, false).map(|(x, _)| x))
                        .map_err(|e| format!("position {pos}: {e}"))?;
                    if let Some(slot) = final_cap_slot {
                        cap[t][slot * width..(slot + 1) * width].copy_from_slice(&h);
                    }
                    Ok(h)
                }).collect::<Result<Vec<_>, String>>()?;
                Ok(BatchOut { hidden: out, captured: cap, greedy: None })
            }).collect()
    }
}

fn build_final_spec<'a>(c: &'a Checkpoint, base: &str, ids: [Option<usize>; 3],
                        lm_head_id: Option<usize>,
                        cache_slot: Option<&std::cell::Cell<Option<(u64, u64, bool, CachedFinalBindings)>>>,
                        greedy_head: Option<(&str, bool)>,
                        need_hidden: bool)
    -> Result<Option<FinalSpec<'a>>, String>
{
    let want_std_head = greedy_head.is_some_and(|(h, _)| h == "language_model.lm_head" || h == "lm_head");
    let cacheable = cache_slot.is_some()
        && (base == "language_model.model.hyper_connection_mixer" || base == "model.hyper_connection_mixer")
        && (greedy_head.is_none() || want_std_head);
    let (sid, sgen) = c.shared_identity();
    if cacheable {
        if let Some((cid, cgen, has_head, bindings)) = cache_slot.unwrap().get() {
            if cid == sid && cgen == sgen && has_head == want_std_head {
                let head_last_only = greedy_head.is_some_and(|(_, lo)| lo);
                return Ok(Some(FinalSpec::Cached { bindings, head_last_only, need_hidden }));
            }
        }
    }
    let down_name = format!("{base}.input_mix_weight_down");
    let up_name = format!("{base}.input_mix_weight_up");
    let norm_name = format!("{base}.hc_norm.weight");
    let down = match ids[0] {
        Some(id) => c.projection_matrix_by_id(id, &down_name)?,
        None => c.projection_matrix(&down_name, None)?,
    };
    let up = match ids[1] {
        Some(id) => c.projection_matrix_by_id(id, &up_name)?,
        None => c.projection_matrix(&up_name, None)?,
    };
    if down.packed.is_none() || up.packed.is_none() { return Ok(None); }
    let norm = match ids[2] {
        Some(id) => c.cached_values_by_id(id, &norm_name)?,
        None => c.cached_values(&norm_name)?,
    };
    let norm_buf = match ids[2] {
        Some(id) => c.cached_f32_buffer_by_id(id, &norm_name)?,
        None => c.cached_f32_buffer(&norm_name)?,
    };
    let (lm_head, head_last_only) = match greedy_head {
        Some((head, last_only)) => {
            let m = match lm_head_id {
                Some(id) if head == "language_model.lm_head" || head == "lm_head" => c.projection_matrix_by_id(id, head)?,
                _ => c.projection_matrix(head, None)?,
            };
            (m.packed.is_some().then_some(m), last_only)
        }
        None => (None, false),
    };
    if cacheable {
        if let Some(nb) = norm_buf {
            let channels = down.width;
            if channels > 0 && channels % 4 == 0 && norm.len() == channels && up.rows == channels && up.width == down.rows {
                let width = channels / 4;
                let head_np = match lm_head.as_ref() {
                    Some(m) if m.width == width && m.rows > 0 && m.rows <= 4_194_304 => Some(NativeProjection::matrix(m)?),
                    _ => None,
                };
                if !want_std_head || head_np.is_some() {
                    let bindings = CachedFinalBindings {
                        down: NativeProjection::matrix(&down)?,
                        up: NativeProjection::matrix(&up)?,
                        norm_buf: nb.handle.as_ptr(),
                        lm_head: head_np,
                        channels,
                        width,
                    };
                    cache_slot.unwrap().set(Some((sid, sgen, want_std_head, bindings)));
                    return Ok(Some(FinalSpec::Cached { bindings, head_last_only, need_hidden }));
                }
            }
        }
    }
    Ok(Some(FinalSpec::Dynamic { down, up, norm, norm_buf, lm_head, head_last_only, need_hidden }))
}

fn mixer(c: &Checkpoint, base: &str, streams: &[f32], eps: f32, inject: bool)
    -> Result<(Vec<f32>, Option<Vec<f32>>), String>
{
    mixers(c, base, &[streams], eps, inject)?.pop().ok_or("missing hyperconnection output".into())
}

fn mixers(c: &Checkpoint, base: &str, streams: &[&[f32]], eps: f32, inject: bool)
    -> Result<Vec<(Vec<f32>, Option<Vec<f32>>)>, String>
{
    if !inject && c.supports_resident_projections() {
        if let Ok(Some(spec)) = build_final_spec(c, base, [None; 3], None, None, None, true) {
            if let Ok(gpu) = c.gpu() {
                if let Some(outputs) = crate::linear::attention::final_mixer(gpu, &spec, streams, eps)? {
                    return Ok(outputs.into_iter().map(|x| (x, None)).collect());
                }
            }
        }
    }
    let weights = c.cached_values(&format!("{base}.hc_norm.weight"))?;
    let normalized = streams.iter().map(|x| norm(x, &weights, eps)).collect::<Result<Vec<_>, _>>()?;
    let logits = format!("{base}.block_inject_weight");
    let down = format!("{base}.input_mix_weight_down");
    let up = format!("{base}.input_mix_weight_up");
    let mut jobs = Vec::with_capacity(2 * streams.len());
    if inject {
        for h in &normalized { jobs.push((logits.as_str(), None, h.as_slice())); }
    }
    for h in &normalized { jobs.push((down.as_str(), None, h.as_slice())); }
    let mut results = c.project(&jobs, Some((&up, 1. / STREAMS as f32, streams.len())))?;
    let ups = results.split_off(results.len() - streams.len());
    let mut logits = results.into_iter();
    normalized.iter().zip(ups).map(|(h, up)| Ok((mix(h, &up)?, logits.next()))).collect()
}

// Only live prefixes can advance. Preserve (request, token) across compaction
// so a bad mixer row cannot shift the next request's attention position.
fn mix_active(c: &Checkpoint, base: &str, spans: &mut [Vec<Result<Vec<f32>, String>>], eps: f32, handled: &[bool])
    -> Vec<(usize, usize, Vec<f32>, Vec<f32>)>
{
    let mut keys = Vec::new();
    let mut inputs = Vec::new();
    for (r, span) in spans.iter().enumerate() {
        if handled[r] { continue; }
        for (t, row) in span.iter().enumerate() {
            let Ok(x) = row else { break };
            keys.push((r, t));
            inputs.push(x.as_slice());
        }
    }
    if inputs.is_empty() { return Vec::new(); }
    let outputs: Vec<_> = match mixers(c, base, &inputs, eps, true) {
        Ok(values) => values.into_iter().map(Ok).collect(),
        Err(_) => inputs.iter().map(|x| mixer(c, base, x, eps, true)).collect(),
    };
    let mut active = Vec::with_capacity(keys.len());
    let mut failed = None;
    for ((r, t), result) in keys.into_iter().zip(outputs) {
        if failed == Some(r) { continue; }
        match result {
            Ok((x, Some(logits))) => active.push((r, t, x, logits)),
            other => {
                spans[r][t] = Err(other.err().unwrap_or_else(|| "missing hyperconnection injection".into()));
                failed = Some(r);
            }
        }
    }
    active
}

fn routed_span(c: &Checkpoint, sequences: &mut [(&mut [Layer], &[u32])], streams: &[&[f32]], pos: usize, eps: f32,
               first_layer: usize, capture_layers: &[usize], final_spec: Option<FinalSpec<'_>>,
               mrope: Option<MropeChunk<'_>>)
    -> Result<(usize, Vec<RoutedInput>, Vec<(usize, Vec<f32>)>, Option<FinalOut>), String>
{
    let batch_size = sequences.len();
    let span = streams.len() / batch_size;
    let total_layers = sequences[0].0.len().min(State::MAX_DEPTH);
    let cache = c.expert_cache();
    let shared_id = c.shared_identity();
    // Pre-compute GPU PLE embeddings and speculative next NGrams before
    // mutably borrowing layers into Route slices.
    let mut ple_embeds: [Option<(Vec<f32>, Vec<NGrams>)>; State::MAX_DEPTH] = [const { None }; State::MAX_DEPTH];
    let mut eligible = 0usize;
    for j in 0..total_layers {
        let has_ple = sequences[0].0[j].ple.is_some();
        let can_gpu = sequences[0].0[j].ple.as_ref().is_some_and(|p| p.gpu_ready(c));
        if j > 0 && ((has_ple && !can_gpu) || !sequences[0].0[j].block.mlp.is_routed()) { break; }
        if has_ple && !can_gpu { break; }
        if can_gpu {
            if batch_size == 1 {
                let (layers, tokens) = &sequences[0];
                let ple = layers[j].ple.as_ref().ok_or("inconsistent PLE layer across batch")?;
                let (embeds, ng) = ple.peek_embeddings(c, tokens)?;
                ple_embeds[j] = Some((embeds, vec![ng]));
            } else {
                let mut embeds = Vec::new();
                let mut next_ngrams = Vec::with_capacity(batch_size);
                for (layers, tokens) in sequences.iter() {
                    let ple = layers[j].ple.as_ref().ok_or("inconsistent PLE layer across batch")?;
                    let (e, ng) = ple.peek_embeddings(c, tokens)?;
                    embeds.extend_from_slice(&e);
                    next_ngrams.push(ng);
                }
                ple_embeds[j] = Some((embeds, next_ngrams));
            }
        }
        eligible += 1;
    }
    if eligible == 0 { return Ok((0, Vec::new(), Vec::new(), None)); }

    let ((layers, _), peers) = sequences.split_first_mut().ok_or("empty routed batch")?;
    let mut routes = Vec::with_capacity(eligible);
    let mut cap_slots = [None; State::MAX_DEPTH];
    let mut ple_commits: Vec<(usize, Vec<NGrams>)> = Vec::new();
    for (j, (layer, ple_data)) in layers[..eligible].iter_mut().zip(ple_embeds[..eligible].iter_mut()).enumerate() {
        let ple_vec = ple_data.take().map(|(e, ng)| { ple_commits.push((j, ng)); e });
        let Some(mut route) = layer.route(c, shared_id, cache.as_deref(), ple_vec)? else { break };
        let layer_idx = first_layer + j;
        let slot = (!capture_layers.is_empty() && layer_idx > 0)
            .then(|| capture_layers.iter().position(|&id| id + 1 == layer_idx)).flatten();
        if slot.is_some() { route.capture = Some(Vec::new()); }
        let stop = route.cache.is_none();
        cap_slots[routes.len()] = slot;
        routes.push(route);
        if stop { break; }
    }
    if routes.is_empty() { return Ok((0, Vec::new(), Vec::new(), None)); }
    for (peer, _) in peers.iter_mut() {
        for (route, layer) in routes.iter_mut().zip(peer.iter_mut()) {
            let Some(state) = layer.block.resident_state() else { return Ok((0, Vec::new(), Vec::new(), None)) };
            route.states.push(state);
            if let Some(ple_route) = &mut route.ple {
                let ple = layer.ple.as_mut().ok_or("inconsistent peer PLE layer")?;
                ple_route.pos.push(ple.gpu_pos);
                ple_route.states.push(&mut ple.gpu_state);
            }
        }
    }
    let slabs = cache.as_deref().map_or(&[][..], |c| c.slab_handles());
    let tail = (routes.len() == total_layers).then_some(final_spec).flatten();
    let (advanced, rows, final_out) = State::routed(c.gpu()?, &mut routes, streams, pos, eps, slabs, tail, mrope)
        .map_err(|e| format!("Qwen4 at positions {pos}..{}: {e}", pos + span))?;
    drop(cache);
    let any_selected = routes[..advanced].iter().any(|r| {
        r.cache.as_ref().is_some_and(|(_, t)| t.has_selected())
    });
    if any_selected {
        c.touch_experts_routes(&routes[..advanced])?;
    }
    let mut captured = Vec::new();
    if !capture_layers.is_empty() {
        for (route, &slot) in routes.into_iter().zip(&cap_slots).take(advanced) {
            if let (Some(slot), Some(buf)) = (slot, route.capture) {
                captured.push((slot, buf));
            }
        }
    }
    // Commit NGrams and GPU conv_pos ONLY for PLE layers that actually advanced
    // on GPU and only for sequences without errors.
    for (j, next_ngrams) in ple_commits {
        if j >= advanced { break; }
        for ((layers, _), (ng, group_rows)) in sequences.iter_mut().zip(next_ngrams.into_iter().zip(rows.chunks(span))) {
            if group_rows[0].failure.is_some() { continue; }
            if let Some(ple) = &mut layers[j].ple {
                ple.ngrams = ng;
                ple.gpu_pos += span as u32;
            }
        }
    }
    Ok((advanced, rows, captured, final_out))
}

impl Layer {
    fn route<'a>(&'a mut self, c: &'a Checkpoint, shared_id: (u64, u64), cache: Option<&crate::experts::ExpertCache>,
                 ple_embeds: Option<Vec<f32>>)
        -> Result<Option<Route<'a>>, String>
    {
        let (sid, sgen) = shared_id;
        let cached = self.meta.cached_binding.borrow().as_ref()
            .and_then(|(cid, cgen, b)| (*cid == sid && *cgen == sgen).then(|| b.clone()));
        if let Some(binding) = cached {
            let Layer { block, ple, .. } = self;
            let Some(mut route) = block.route_cached(c, binding, cache)? else { return Ok(None) };
            if let (Some(p), Some(embeds)) = (ple.as_mut(), ple_embeds) {
                let Some(ple_route) = p.route_ple(c, embeds)? else { return Ok(None) };
                route.ple = Some(ple_route);
            }
            return Ok(Some(route));
        }
        let mut jobs = [None; 8];
        for (dst, (name, &id)) in jobs.iter_mut().zip(self.meta.route_names.iter().zip(&self.meta.route_ids)) {
            let m = match id {
                Some(id) => c.projection_matrix_by_id(id, name)?,
                None => c.projection_matrix(name, None)?,
            };
            if m.packed.is_none() { return Ok(None); }
            *dst = Some(m);
        }
        let jobs = jobs.map(Option::unwrap);
        let norm_val = |idx: usize| match self.meta.norm_ids[idx] {
            Some(id) => c.cached_values_by_id(id, &self.meta.norm_names[idx]),
            None => c.cached_values(&self.meta.norm_names[idx]),
        };
        let norm_buf = |idx: usize| match self.meta.norm_ids[idx] {
            Some(id) => c.cached_f32_buffer_by_id(id, &self.meta.norm_names[idx]),
            None => c.cached_f32_buffer(&self.meta.norm_names[idx]),
        };
        let [a, b] = [norm_val(0), norm_val(1)];
        let [ba, bb] = [norm_buf(0), norm_buf(1)];
        let Layer { block, ple, meta } = self;
        let Some((mut route, cached)) = block.route(c, jobs, [a?, b?], [ba?, bb?], cache)? else { return Ok(None) };
        if let Some(binding) = cached {
            *meta.cached_binding.borrow_mut() = Some((sid, sgen, binding));
        }
        if let (Some(p), Some(embeds)) = (ple.as_mut(), ple_embeds) {
            let Some(ple_route) = p.route_ple(c, embeds)? else { return Ok(None) };
            route.ple = Some(ple_route);
        }
        Ok(Some(route))
    }
}

impl Ple {
    fn new(c: &Checkpoint, base: &str, channels: usize, vocab: u32, order: usize) -> Result<Self, String> {
        let cfg = c.text();
        let eos = &cfg["eos_token_id"];
        let eos = eos.get(0).unwrap_or(eos).as_u64().and_then(|v| u32::try_from(v).ok())
            .ok_or("invalid Qwen4 text eos_token_id")?;
        let n = dim(cfg, "ngram_size")?;
        let heads = dim(cfg, "heads_per_ngram")?;
        let embed = dim(cfg, "ple_embed_dim")?;
        let read = |key| c.integers(&format!("{base}.ple_embedding.{key}"));
        // mlx-lm drops the derived hash constants and keeps one table per head.
        let per_head = !c.has(&format!("{base}.ple_embedding.layer_multipliers"));
        let (mults, sizes, offsets) = if per_head {
            let seed = if cfg["seed"].is_null() { 1234 } else {
                cfg["seed"].as_u64().ok_or("invalid Qwen4 n-gram seed")?
            };
            math::ngram_constants(vocab, n, heads, dim(cfg, "ngram_vocab_size_base")?, order, seed)?
        } else {
            (read("layer_multipliers")?, read("ngram_heads_vocab_sizes")?, read("ngram_heads_offsets")?)
        };
        if mults.len() != n || sizes.is_empty() || !embed.is_multiple_of(sizes.len()) {
            return Err(format!("invalid {base} n-gram dimensions"));
        }
        let head_dim = embed / sizes.len();
        let ngrams = NGrams::new(vocab, eos, heads, mults, sizes.clone(), offsets.clone())?;

        // The original table is padded at its end, then split into equal row
        // shards, not by head. Fetch just the selected rows at decode time.
        let shards_table = format!("{base}.ple_embedding.ngram_embedding.shards");
        let table = if c.has(&format!("{shards_table}.0.weight")) {
            shards_table
        } else {
            format!("{base}.ple_embedding.ngram_embedding")
        };
        let parts = if per_head { sizes.len() } else { dim(cfg, "split_ngram_parts")? };
        let shape = c.shape(&format!("{table}.0.weight"))?;
        if shape.len() != 2 || shape[0] == 0
            || !per_head && shape[0].checked_mul(parts).is_none_or(|rows| rows < ngrams.total_rows())
        {
            return Err(format!("invalid {table} dimensions"));
        }
        let mut shard_names = Vec::with_capacity(parts);
        for i in 0..parts {
            // The exact prime row counts also validate the rebuilt constants.
            let rows = if per_head { sizes[i] as usize } else { shape[0] };
            if c.shape(&format!("{table}.{i}.weight"))? != [rows, shape[1]] {
                return Err(format!("inconsistent {table}.{i} dimensions"));
            }
            shard_names.push(format!("{table}.{i}"));
        }
        let shard_starts = if per_head {
            offsets.iter().map(|&o| o as usize).collect()
        } else {
            (0..parts).map(|i| i * shape[0]).collect()
        };
        let kernel = dim(cfg, "ple_conv_kernel_size")?;
        let conv_w_name = format!("{base}.conv1d.weight");
        if c.shape(&conv_w_name)? != [channels, kernel, 1] || (kernel - 1).checked_mul(n).is_none() {
            return Err(format!("invalid {conv_w_name} dimensions"));
        }
        let conv = ShortConv::new(&c.cached_values(&conv_w_name)?, kernel, n);
        let ring_cap = (kernel - 1) * n + MAX_ROUTED_ROWS;
        let shard_ids = shard_names.iter().map(|s| c.entry_id(&format!("{s}.weight"))).collect();
        let key_name = format!("{base}.key_proj");
        let value_name = format!("{base}.value_proj");
        let norm_key_name = format!("{base}.norm_key.weight");
        let norm_query_name = format!("{base}.norm_query.weight");
        let norm_conv_name = format!("{base}.norm_conv.weight");
        Ok(Self {
            meta: Rc::new(PleMeta {
                rows: {
                    let default = if std::env::var("INFERRAX_M3").as_deref() == Ok("1") { 2048 } else { 0 };
                    let kib = crate::env_count("INFERRAX_PLE_KIB", default, 0..=8192)?;
                    PleRows::new(head_dim, kib << 10).map(std::cell::RefCell::new)
                },
                shard_names,
                shard_ids,
                key_id: c.entry_id(&format!("{key_name}.weight")),
                key_name,
                value_id: c.entry_id(&format!("{value_name}.weight")),
                value_name,
                norm_key_id: c.entry_id(&norm_key_name),
                norm_key_name,
                norm_query_id: c.entry_id(&norm_query_name),
                norm_query_name,
                norm_conv_id: c.entry_id(&norm_conv_name),
                norm_conv_name,
                conv_w_id: c.entry_id(&conv_w_name),
                conv_w_name,
                shard_starts,
                head_dim,
                embed_dim: embed,
                kernel,
                dilation: n,
                ring_cap,
                cached_binding: std::cell::Cell::new(None),
            }),
            ngrams,
            conv,
            gpu_state: PleState::new(),
            gpu_pos: 0,
        })
    }

    fn clone_fresh(&self) -> Self {
        Self {
            meta: self.meta.clone(),
            ngrams: self.ngrams.clone(),
            conv: self.conv.clone(),
            gpu_state: PleState::new(),
            gpu_pos: 0,
        }
    }

    fn cached_gpu_binding(&self, c: &Checkpoint) -> Option<CachedPleBindings> {
        if !c.supports_resident_projections() { return None; }
        let m = &self.meta;
        let (sid, sgen) = c.shared_identity();
        if let Some((cid, cgen, b)) = m.cached_binding.get() {
            if cid == sid && cgen == sgen { return Some(b); }
        }
        let key_proj = match m.key_id {
            Some(id) => c.projection_matrix_by_id(id, &m.key_name).ok()?,
            None => c.projection_matrix(&m.key_name, None).ok()?,
        };
        let value_proj = match m.value_id {
            Some(id) => c.projection_matrix_by_id(id, &m.value_name).ok()?,
            None => c.projection_matrix(&m.value_name, None).ok()?,
        };
        if key_proj.packed.is_none() || value_proj.packed.is_none()
            || key_proj.width != m.embed_dim || value_proj.width != m.embed_dim
            || key_proj.rows != 4 * value_proj.rows { return None; }
        let buf = |id: Option<usize>, name: &str| match id {
            Some(id) => c.cached_f32_buffer_by_id(id, name).ok().flatten(),
            None => c.cached_f32_buffer(name).ok().flatten(),
        };
        let norm_key_buf = buf(m.norm_key_id, &m.norm_key_name)?;
        let norm_query_buf = buf(m.norm_query_id, &m.norm_query_name)?;
        let norm_conv_buf = buf(m.norm_conv_id, &m.norm_conv_name)?;
        let conv_w_buf = buf(m.conv_w_id, &m.conv_w_name)?;
        let b = CachedPleBindings {
            key_proj: NativeProjection::matrix(&key_proj).ok()?,
            value_proj: NativeProjection::matrix(&value_proj).ok()?,
            norm_key_buf: norm_key_buf.handle.as_ptr(),
            norm_query_buf: norm_query_buf.handle.as_ptr(),
            norm_conv_buf: norm_conv_buf.handle.as_ptr(),
            conv_w_buf: conv_w_buf.handle.as_ptr(),
        };
        m.cached_binding.set(Some((sid, sgen, b)));
        Some(b)
    }

    fn gpu_ready(&self, c: &Checkpoint) -> bool {
        self.cached_gpu_binding(c).is_some()
    }

    // Only immutable row data is shared. Each sequence advances its own
    // n-gram state, including speculative branches and rollback.
    fn append_rows(m: &PleMeta, c: &Checkpoint, rows: Vec<usize>, embeds: &mut Vec<f32>) -> Result<(), String> {
        let mut cache = m.rows.as_ref().map(|r| r.borrow_mut());
        c.warm_rows(rows.iter().filter(|&&row| !cache.as_ref().is_some_and(|r| r.contains(row))).filter_map(|&row| {
            let (s_idx, local) = m.locate(row);
            m.shard_ids[s_idx].map(|id| (id, m.shard_names[s_idx].as_str(), local))
        }));
        for row in rows {
            if cache.as_mut().is_some_and(|r| r.append(row, embeds)) {
                continue;
            }
            let (s_idx, local) = m.locate(row);
            let shard = &m.shard_names[s_idx];
            let len = match m.shard_ids[s_idx] {
                Some(id) => c.row_into_by_id(id, shard, local, embeds)?,
                None => c.row_into(shard, local, embeds)?,
            };
            if len != m.head_dim { return Err(format!("invalid {shard} head width")); }
            if let Some(r) = &mut cache {
                r.insert(row, &embeds[embeds.len() - len..]);
            }
        }
        Ok(())
    }

    fn peek_embeddings(&self, c: &Checkpoint, tokens: &[u32]) -> Result<(Vec<f32>, NGrams), String> {
        let m = &self.meta;
        let mut ng = self.ngrams.clone();
        let mut embeds = Vec::with_capacity(tokens.len() * m.embed_dim);
        // One batch for the whole span, so a prefill also overlaps its reads.
        let rows = tokens.iter().flat_map(|&token| ng.rows(token)).collect();
        Self::append_rows(m, c, rows, &mut embeds)?;
        Ok((embeds, ng))
    }

    fn route_ple<'a>(&'a mut self, c: &'a Checkpoint, embeds: Vec<f32>) -> Result<Option<PleRoute<'a>>, String> {
        let m = &self.meta;
        if let Some(b) = self.cached_gpu_binding(c) {
            return Ok(Some(PleRoute {
                states: vec![&mut self.gpu_state],
                pos: vec![self.gpu_pos],
                binding: PleBinding::Cached(b),
                embeds,
                embed_dim: m.embed_dim,
                kernel: m.kernel,
                dilation: m.dilation,
                ring_cap: m.ring_cap,
            }));
        }
        let key_proj = match m.key_id {
            Some(id) => c.projection_matrix_by_id(id, &m.key_name)?,
            None => c.projection_matrix(&m.key_name, None)?,
        };
        let value_proj = match m.value_id {
            Some(id) => c.projection_matrix_by_id(id, &m.value_name)?,
            None => c.projection_matrix(&m.value_name, None)?,
        };
        if key_proj.packed.is_none() || value_proj.packed.is_none() { return Ok(None); }
        let buf = |id: Option<usize>, name: &str| match id {
            Some(id) => c.cached_f32_buffer_by_id(id, name),
            None => c.cached_f32_buffer(name),
        };
        let (Some(norm_key_buf), Some(norm_query_buf), Some(norm_conv_buf), Some(conv_w_buf)) = (
            buf(m.norm_key_id, &m.norm_key_name)?,
            buf(m.norm_query_id, &m.norm_query_name)?,
            buf(m.norm_conv_id, &m.norm_conv_name)?,
            buf(m.conv_w_id, &m.conv_w_name)?,
        ) else { return Ok(None); };
        Ok(Some(PleRoute {
            states: vec![&mut self.gpu_state],
            pos: vec![self.gpu_pos],
            binding: PleBinding::Dynamic { key_proj, value_proj, norm_key_buf, norm_query_buf, norm_conv_buf, conv_w_buf },
            embeds,
            embed_dim: m.embed_dim,
            kernel: m.kernel,
            dilation: m.dilation,
            ring_cap: m.ring_cap,
        }))
    }

    fn embedding(&mut self, c: &Checkpoint, token: u32) -> Result<Vec<f32>, String> {
        let m = &self.meta;
        let mut embedding = Vec::with_capacity(m.embed_dim);
        Self::append_rows(m, c, self.ngrams.rows(token), &mut embedding)?;
        Ok(embedding)
    }

    // Hash and convolve in sequence order. Only the key/value projections
    // are stateless and can be shared or retried on individual embeddings.
    fn apply_batch(c: &Checkpoint, base: &str, layer: usize, rows: &mut [(&mut Qwen4, &[u32], usize, Option<&PromptMultimodal>)],
                   streams: &mut [Vec<Result<Vec<f32>, String>>], eps: f32, handled: &[bool]) {
        let mut inputs = Vec::new();
        for (r, ((state, tokens, _, _), span)) in rows.iter_mut().zip(&mut *streams).enumerate() {
            if handled[r] { continue; }
            let Some(ple) = &mut state.layers[layer].ple else { continue };
            for (t, (&token, row)) in tokens.iter().zip(span).enumerate() {
                if row.is_err() { break; }
                match ple.embedding(c, token) {
                    Ok(x) => inputs.push((r, t, x)),
                    Err(error) => { *row = Err(error); break; }
                }
            }
        }
        if inputs.is_empty() { return; }
        let names = ["key", "value"].map(|p| format!("{base}.{p}_proj"));
        let jobs: Vec<_> = names.iter().flat_map(|name| inputs.iter().map(move |(_, _, x)|
            (name.as_str(), None, x.as_slice()))).collect();
        let outputs: Vec<_> = match c.project_many(&jobs) {
            Ok(mut keys) => {
                let values = keys.split_off(inputs.len());
                keys.into_iter().zip(values).map(|(k, v)| Ok([k, v])).collect()
            }
            Err(error) if inputs.len() == 1 => vec![Err(error)],
            Err(_) => inputs.iter().map(|(_, _, x)| c.linears(names.clone(), x)).collect(),
        };
        let mut failed = None;
        for ((r, t, _), result) in inputs.into_iter().zip(outputs) {
            if failed == Some(r) { continue; }
            let Some(ple) = &mut rows[r].0.layers[layer].ple else { continue };
            let row = &mut streams[r][t];
            let Ok(residual) = row else { continue };
            if let Err(error) = result.and_then(|[key, value]| ple.inject(c, base, residual, &key, &value, eps)) {
                *row = Err(error);
                failed = Some(r);
            }
        }
    }

    fn inject(&mut self, c: &Checkpoint, base: &str, streams: &mut [f32], key: &[f32], value: &[f32], eps: f32) -> Result<(), String> {
        let normalize = |name, x: &[f32]| norm(x, &c.cached_values(&format!("{base}.norm_{name}.weight"))?, eps);
        let key = normalize("key", key)?;
        let query = normalize("query", streams)?;
        let gated = gate(&key, &query, value)?;
        let local = self.conv.push(normalize("conv", &gated)?);
        for ((x, v), y) in streams.iter_mut().zip(gated).zip(local) { *x += v + y; }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn indexer_budget_is_in_tokens_and_never_rounded_up() {
        let mut cfg = json!({"indexer_budget": 2048, "indexer_compress_ratio": 4, "max_position_embeddings": 1048576});
        let limit = dense_limit(&cfg).unwrap();
        assert_eq!(limit, 2048);
        assert!(check_position(2047, limit).is_ok());
        assert!(check_position(2048, limit).unwrap_err().contains("2048"));
        cfg["max_position_embeddings"] = json!(16);
        assert_eq!(dense_limit(&cfg).unwrap(), 16);
        cfg["indexer_budget"] = json!(23);
        assert!(dense_limit(&cfg).is_err());
        cfg["indexer_compress_ratio"] = json!(0);
        assert!(dense_limit(&cfg).is_err());
    }

    #[test]
    fn ple_rows_are_bounded_and_collisions_are_misses() {
        assert!(PleRows::new(0, 100).is_none());
        assert!(PleRows::new(3, 1).is_none());
        assert!(PleRows::new(usize::MAX, 64).is_none());
        let mut cache = PleRows::new(3, 128).unwrap();
        let mut dst = vec![1.];
        assert!(!cache.append(0, &mut dst));
        cache.insert(0, &[2., 3., 4.]);
        assert!(cache.append(0, &mut dst));
        let other = cache.tags.len();
        cache.insert(other, &[5., 6., 7.]);
        assert!(!cache.append(0, &mut dst));
        assert!(cache.append(other, &mut dst));
        assert_eq!(cache.counts, [2, 2, 1]);
        assert_eq!(dst, vec![1., 2., 3., 4., 5., 6., 7.]);
    }

    #[test]
    fn ple_layer_numbers_are_one_based() {
        assert_eq!(ple_layers(&json!({"ple_layer_ids": [2]}), 4).unwrap(), [false, true, false, false]);
        for ids in [json!([0]), json!([5]), json!([2, 2]), json!([-1])] {
            assert!(ple_layers(&json!({"ple_layer_ids": ids}), 4).is_err());
        }
    }
}
