//! Layer-major GPU-resident Metal 4.1 NAX prefill engine for Qwen4.
//!
//! Processes prompts in outer slabs of up to 4,096 tokens, running all layers
//! sequentially over each slab so every MoE expert is loaded from storage at
//! most once per 4,096 tokens (eliminating LRU thrashing and 10,000+ wait
//! cascades) while executing projections, GQA FlashAttention, and grouped MoE
//! on hardware Metal 4.1 NAX tensor cores.

use super::{Layer, Qwen4, STREAMS, build_final_spec};
use crate::checkpoint::Checkpoint;
use crate::linear::NativeProjection;
use crate::linear::attention::{CachedRouteBindings, FinalSpec, build_cached_bindings};
use crate::linear::prefill::{
    PREFILL_MAX_SLOTS, PREFILL_OUTER_MAX, PrefillFinalDesc, PrefillMoeDesc, PrefillMoeTile,
    PrefillMoeWave, PrefillPleDesc, PrefillPreMoeDesc,
};
use crate::vision::PromptMultimodal;
use std::ptr;
use std::rc::Rc;

const DEFAULT_PREFILL_MIN: usize = 64;
const DFLASH_CAPTURE_WINDOW: usize = 2048;

fn prefill_min_tokens() -> usize {
    static MIN_TOK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_TOK.get_or_init(|| {
        std::env::var("EMLX_PREFILL_MIN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_PREFILL_MIN)
    })
}

fn ensure_layer_binding(c: &Checkpoint, layer: &mut Layer) -> Option<Rc<CachedRouteBindings>> {
    let (sid, sgen) = c.shared_identity();
    if let Some((cid, cgen, b)) = layer.meta.cached_binding.borrow().as_ref() {
        if *cid == sid && *cgen == sgen {
            return Some(b.clone());
        }
    }
    let m = &layer.meta;
    let mut mixers = Vec::with_capacity(8);
    for (name, &id) in m.route_names.iter().zip(&m.route_ids) {
        let mat = match id {
            Some(id) => c.projection_matrix_by_id(id, name).ok()?,
            None => c.projection_matrix(name, None).ok()?,
        };
        if mat.packed.is_none() {
            return None;
        }
        mixers.push(mat);
    }
    let mixers: [crate::checkpoint::Matrix<'_>; 8] = mixers.try_into().ok()?;
    let norm0 = match m.norm_ids[0] {
        Some(id) => c.cached_values_by_id(id, &m.norm_names[0]).ok()?,
        None => c.cached_values(&m.norm_names[0]).ok()?,
    };
    let norm1 = match m.norm_ids[1] {
        Some(id) => c.cached_values_by_id(id, &m.norm_names[1]).ok()?,
        None => c.cached_values(&m.norm_names[1]).ok()?,
    };
    let nb0 = match m.norm_ids[0] {
        Some(id) => c.cached_f32_buffer_by_id(id, &m.norm_names[0]).ok()??,
        None => c.cached_f32_buffer(&m.norm_names[0]).ok()??,
    };
    let nb1 = match m.norm_ids[1] {
        Some(id) => c.cached_f32_buffer_by_id(id, &m.norm_names[1]).ok()??,
        None => c.cached_f32_buffer(&m.norm_names[1]).ok()??,
    };
    let attn_mats = layer.block.resident_matrices(c)?;
    let selector = layer.block.mlp.selector(mixers[6].width, mixers[6].rows);
    let state = layer.block.resident_state()?;
    let cached = build_cached_bindings(
        state,
        &attn_mats,
        &mixers,
        &[norm0, norm1],
        [Some(nb0), Some(nb1)],
        selector,
    )
    .ok()??;
    let rc = Rc::new(cached);
    *layer.meta.cached_binding.borrow_mut() = Some((sid, sgen, rc.clone()));
    Some(rc)
}

pub(crate) struct PrefillOut {
    pub hidden: Vec<f32>,
    pub captured: Vec<Vec<f32>>,
}

impl Qwen4 {
    /// Attempt fast layer-major Metal 4.1 NAX batched prefill for a single long prompt chunk.
    /// Returns `Ok(None)` cleanly if the prompt is short or any model/cache prerequisite
    /// isn't satisfied, letting callers fall back to the existing `routed_span` path.
    pub(crate) fn try_prefill(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start: usize,
        capture_layers: Option<&[usize]>,
        _emit: bool,
        mm: Option<&PromptMultimodal>,
    ) -> Result<Option<PrefillOut>, String> {
        let prof = std::env::var_os("EMLX_PREFILL_PROF").is_some();
        let skip = |why: &str| {
            if prof {
                eprintln!("PREFILL_SKIP n={} start={} why={why}", tokens.len(), start);
            }
            Ok(None)
        };
        let min_tok = prefill_min_tokens();
        if min_tok == 0 || tokens.len() < min_tok || self.width != 2048 || !c.supports_resident_projections() {
            return skip("min_tok_or_width");
        }
        let gpu = match c.gpu() {
            Ok(g) if g.prefill_supported() => g,
            _ => return skip("gpu_unsupported"),
        };
        let Some(cache_budget) = c.prefill_expert_budget() else {
            return skip("expert_cache");
        };
        let num_layers = self.layers.len();
        if num_layers == 0 {
            return skip("no_layers");
        }
        // Validate every layer has resident state, stacked 4-bit g64 MoE, resident
        // shared projections, and GPU-ready PLE (if present) before mutating any state.
        let mut layer_bindings = Vec::with_capacity(num_layers);
        for (li, layer) in self.layers.iter_mut().enumerate() {
            let Some(st) = layer.block.resident_state() else {
                return skip(&format!("layer{li}_no_state"));
            };
            if !st.is_clean_for_prefill(start, tokens.len()) {
                return skip(&format!("layer{li}_not_clean(pos={},want={},span={})", st.shape_val().pos, start, tokens.len()));
            }
            let shape = st.shape_val();
            if shape.conv == 0 && (shape.dk == 0 || shape.dk > 256 || !shape.dk.is_multiple_of(64)) {
                return skip(&format!("layer{li}_bad_dk"));
            }
            if layer.block.mlp.prefill_meta(c, self.width).is_none() {
                return skip(&format!("layer{li}_no_prefill_meta"));
            }
            if let Some(ple) = &layer.ple {
                if !ple.gpu_ready(c) {
                    return skip(&format!("layer{li}_ple_not_ready"));
                }
            }
            let Some(b) = ensure_layer_binding(c, layer) else {
                return skip(&format!("layer{li}_no_binding"));
            };
            layer_bindings.push(b);
        }

        // Validate final hyperconnection mixer is resident.
        let final_base = self.final_base;
        let final_spec = match build_final_spec(
            c,
            final_base,
            self.final_ids,
            self.lm_head_id,
            Some(&self.cached_final),
            None,
            true,
        )? {
            Some(spec) => spec,
            None => return skip("no_final_spec"),
        };
        let (final_norm_buf, final_down, final_up) = match &final_spec {
            FinalSpec::Cached { bindings: b, .. } => (b.norm_buf, b.down, b.up),
            FinalSpec::Dynamic { down, up, norm_buf, .. } => {
                let Some(nb) = norm_buf else { return skip("no_final_norm_buf"); };
                if down.packed.is_none() || up.packed.is_none() {
                    return skip("final_not_packed");
                }
                (
                    nb.handle.as_ptr(),
                    NativeProjection::matrix(down)?,
                    NativeProjection::matrix(up)?,
                )
            }
        };

        // Pre-resolve shared expert NativeProjections per layer.
        let mut shared_projs: Vec<[NativeProjection; 3]> = Vec::with_capacity(num_layers);
        for (li, layer) in self.layers.iter().enumerate() {
            let (_, shared_names, _, _, _, _, _) = layer
                .block
                .mlp
                .prefill_meta(c, self.width)
                .ok_or("missing prefill MoE metadata")?;
            let mut arr = [NativeProjection::zeroed(); 3];
            for j in 0..3 {
                let m = c.projection_matrix(&shared_names[j], None)?;
                if m.packed.is_none() {
                    return skip(&format!("layer{li}_shared{j}_not_packed"));
                }
                arr[j] = NativeProjection::matrix(&m)?;
            }
            shared_projs.push(arr);
        }

        let width = self.width;
        let eps = self.eps;
        let cap_ids = capture_layers.unwrap_or(&[]);
        let cap_k = cap_ids.len();
        let cap_window = if cap_k > 0 {
            tokens.len().min(DFLASH_CAPTURE_WINDOW)
        } else {
            0
        };
        let cap_global_start = tokens.len() - cap_window;
        let final_cap_slot = cap_ids.iter().position(|&id| id + 1 == num_layers);
        let mut captured = if cap_k > 0 {
            vec![vec![0.0f32; cap_k * width]; cap_window]
        } else {
            Vec::new()
        };

        let mut final_hidden = Vec::new();
        let mut res_host = Vec::new();
        let mut top_ids = Vec::new();
        let mut top_wts = Vec::new();
        let mut cap_scratch = Vec::new();
        let mut buckets: Vec<Vec<(u32, u32, f32)>> = vec![Vec::new(); 256];

        let poison_all = |layers: &mut [Layer]| {
            for l in layers {
                if let Some(st) = l.block.resident_state() {
                    st.poison();
                }
            }
        };

        let mut slab_off = 0usize;
        let prof = std::env::var_os("EMLX_PREFILL_PROF").is_some();
        let (mut t_emb, mut t_pre_delta, mut t_pre_gqa, mut t_exp, mut t_moe, mut t_fin) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        while slab_off < tokens.len() {
            let p = (tokens.len() - slab_off).min(PREFILL_OUTER_MAX);
            let slab_tokens = &tokens[slab_off..slab_off + p];
            let is_last_slab = slab_off + p == tokens.len();

            // 1. Build initial 4-stream embeddings for all P tokens in this outer slab.
            let t0 = prof.then(std::time::Instant::now);
            res_host.clear();
            res_host.reserve(p * STREAMS * width);
            let mut tmp_emb = std::mem::take(&mut self.embed_buf);
            let slab_start = start + slab_off;
            for (j, &tok) in slab_tokens.iter().enumerate() {
                if let Err(e) = self.embed_into_at(c, tok, slab_start + j, mm, &mut tmp_emb) {
                    self.embed_buf = tmp_emb;
                    poison_all(&mut self.layers);
                    return Err(e);
                }
                res_host.extend_from_slice(&tmp_emb);
            }
            self.embed_buf = tmp_emb;
            let slab_mrope: Option<(Vec<u32>, [u64; 2])> = mm.and_then(|m| {
                m.chunk_needs_mrope(slab_start, p)
                    .then(|| (m.chunk_mrope_flat(slab_start, p), m.axis_bits))
            });

            if let Err(e) = gpu.prefill_begin(&res_host, p, width) {
                poison_all(&mut self.layers);
                return Err(e);
            }
            if let Some(t) = t0 { t_emb += t.elapsed().as_secs_f64() * 1000.0; }

            // 2. Layer-major loop across all 40 layers over this P-token outer slab!
            for i in 0..num_layers {
                if crate::interrupted() {
                    poison_all(&mut self.layers);
                    return Err("interrupted".into());
                }
                let binding = &layer_bindings[i];
                let (switch_names_owned, hidden, experts, top_k, normalize, moe_flags) = {
                    let (sw, _, h, e, k, n, fl) = self.layers[i]
                        .block
                        .mlp
                        .prefill_meta(c, width)
                        .ok_or("missing MoE metadata")?;
                    (sw.clone(), h, e, k, n, fl)
                };

                // Optional PLE embeddings for all P tokens.
                let ple_embeds_buf: Vec<f32>;
                let mut ple_next_ng = None;
                let mut ple_desc_storage: Option<PrefillPleDesc> = None;
                if let Some(ple) = &mut self.layers[i].ple {
                    let (embs, next_ng) = ple.peek_embeddings(c, slab_tokens)?;
                    let pb = ple.cached_gpu_binding(c).ok_or("missing PLE GPU binding")?;
                    ple.gpu_state.bind_pool_pub(gpu);
                    ple_embeds_buf = embs;
                    ple_next_ng = Some(next_ng);
                    ple_desc_storage = Some(PrefillPleDesc {
                        ring_state: ple.gpu_state.ring_ptr_mut(),
                        base_pos: ple.gpu_pos,
                        embed_dim: ple.meta.embed_dim as u32,
                        kernel: ple.meta.kernel as u32,
                        dilation: ple.meta.dilation as u32,
                        ring_cap: ple.meta.ring_cap as u32,
                        eps,
                        key_proj: pb.key_proj,
                        value_proj: pb.value_proj,
                        embeds: ple_embeds_buf.as_ptr(),
                        norm_key_buf: pb.norm_key_buf,
                        norm_query_buf: pb.norm_query_buf,
                        norm_conv_buf: pb.norm_conv_buf,
                        conv_w_buf: pb.conv_w_buf,
                    });
                } else {
                    ple_embeds_buf = Vec::new();
                }
                let _ = &ple_embeds_buf;

                // Determine if layer i captures DFlash2 context (target layer L captures L+1's attn input).
                let cap_slot = (i > 0)
                    .then(|| cap_ids.iter().position(|&id| id + 1 == i))
                    .flatten();
                let (cap_local_start, cap_local_len) = if cap_slot.is_some() && cap_window > 0 {
                    let seg_s = slab_off.max(cap_global_start);
                    let seg_e = (slab_off + p).min(tokens.len());
                    if seg_e > seg_s {
                        ((seg_s - slab_off) as u32, (seg_e - seg_s) as u32)
                    } else {
                        (0, 0)
                    }
                } else {
                    (0, 0)
                };
                if cap_local_len > 0 {
                    cap_scratch.resize(cap_local_len as usize * width, 0.0);
                }

                top_ids.resize(p * top_k, 0);
                top_wts.resize(p * top_k, 0.0);

                // Ensure attention weights buffer is resident on GPU if possible.
                self.layers[i].block.ensure_resident_weights(c)?;

                {
                    let state = self.layers[i]
                        .block
                        .resident_state()
                        .ok_or("missing resident state")?;
                    state.bind_pool_pub(gpu);
                    let mut shape = state.shape_val();
                    shape.offset = 1.0;
                    let w_ptr = state.weights_slice().as_ptr();
                    let w_len = state.weights_slice().len();
                    let w_buf = state.weights_buf_ptr();
                    let qsa = state.qsa_val();
                    let (qsa_raw_state, qsa_block_state) = state.qsa_ptrs_mut();
                    let qsa_blk_mrope: Vec<u32> = if shape.conv == 0 && qsa.block_topk > 0 && slab_mrope.is_some() {
                        let r = qsa.compress_ratio as usize;
                        let b0 = slab_start / r;
                        let b1 = (slab_start + p) / r;
                        let m = mm.unwrap();
                        let mut v = Vec::with_capacity(b1.saturating_sub(b0) * 3);
                        for b in b0..b1 {
                            v.extend_from_slice(&m.mrope_at(b * r));
                        }
                        v
                    } else {
                        Vec::new()
                    };
                    let (mp_ptr, qbm_ptr, mp_lo, mp_hi) = if shape.conv == 0 {
                        if let Some((mp_vec, bits)) = slab_mrope.as_ref() {
                            (
                                mp_vec.as_ptr(),
                                if qsa_blk_mrope.is_empty() { ptr::null() } else { qsa_blk_mrope.as_ptr() },
                                bits[0],
                                bits[1],
                            )
                        } else {
                            (ptr::null(), ptr::null(), 0, 0)
                        }
                    } else {
                        (ptr::null(), ptr::null(), 0, 0)
                    };
                    let pre_desc = PrefillPreMoeDesc {
                        attn_state: state.memory_ptr_mut(),
                        qk_slot: state.qk_slot_ptr_mut(),
                        shape,
                        attn_weights: w_ptr,
                        attn_weights_buf: w_buf,
                        attn_weight_count: w_len,
                        attn_jobs: binding.attention,
                        hc_attn: [binding.mixers[1], binding.mixers[2], binding.mixers[0]],
                        hc_mlp: [binding.mixers[4], binding.mixers[5], binding.mixers[3]],
                        router_jobs: [binding.mixers[6], binding.mixers[7]],
                        hc_norm_buf: binding.norm_bufs,
                        eps,
                        experts: experts as u32,
                        top_k: top_k as u32,
                        normalize: u32::from(normalize),
                        ple: ple_desc_storage
                            .as_ref()
                            .map_or(ptr::null(), |d| d as *const PrefillPleDesc),
                        qsa,
                        qsa_raw_state,
                        qsa_block_state,
                        mrope_pos: mp_ptr,
                        qsa_blk_mrope_pos: qbm_ptr,
                        mrope_axis_lo: mp_lo,
                        mrope_axis_hi: mp_hi,
                    };
                    let cap_slice = (cap_local_len > 0).then_some(&mut cap_scratch[..cap_local_len as usize * width]);
                    let tp0 = prof.then(std::time::Instant::now);
                    if let Err(e) = gpu.prefill_layer_pre_moe(
                        &pre_desc,
                        &mut top_ids,
                        &mut top_wts,
                        cap_slice,
                        cap_local_start,
                        cap_local_len,
                    ) {
                        poison_all(&mut self.layers);
                        return Err(e);
                    }
                    if let Some(t) = tp0 {
                        let ms = t.elapsed().as_secs_f64() * 1000.0;
                        if shape.conv != 0 { t_pre_delta += ms; } else { t_pre_gqa += ms; }
                    }
                    state.advance_pos(p);
                }

                if let (Some(ple), Some(ng)) = (&mut self.layers[i].ple, ple_next_ng) {
                    ple.ngrams = ng;
                    ple.gpu_pos += p as u32;
                }

                if let (Some(slot), true) = (cap_slot, cap_local_len > 0) {
                    let dst_base = (slab_off + cap_local_start as usize) - cap_global_start;
                    for t in 0..cap_local_len as usize {
                        let src = &cap_scratch[t * width..(t + 1) * width];
                        captured[dst_base + t][slot * width..(slot + 1) * width].copy_from_slice(src);
                    }
                }

                // 3. Bucket P * top_k assignments by expert_id (0..255) for grouped NAX MoE!
                for b in &mut buckets {
                    b.clear();
                }
                for tok in 0..p {
                    for rank in 0..top_k {
                        let eid = top_ids[tok * top_k + rank] as usize;
                        if eid >= experts {
                            poison_all(&mut self.layers);
                            return Err(format!("invalid routed expert id {eid}"));
                        }
                        buckets[eid].push((tok as u32, rank as u32, top_wts[tok * top_k + rank]));
                    }
                }
                let unique_experts: Vec<u32> = (0..experts)
                    .filter(|&e| !buckets[e].is_empty())
                    .map(|e| e as u32)
                    .collect();

                let expected_gu = if (moe_flags & 1) != 0 {
                    (width * hidden / 8 * 5) as u32
                } else {
                    (width * hidden / 16 * 9) as u32
                };
                let expected_dn = if (moe_flags & 4) != 0 {
                    (width * hidden / 16 * 11) as u32
                } else {
                    expected_gu
                };
                let expected_bytes = [expected_gu, expected_gu, expected_dn];
                let bytes_per_expert = 2usize * expected_gu as usize + expected_dn as usize;
                let max_exp_per_group = ((cache_budget / 4) / bytes_per_expert).clamp(1, experts);
                let num_groups = unique_experts.len().div_ceil(max_exp_per_group).max(1);

                // Classify hot experts in this layer (top half by token count when prefill is
                // non-trivial) so bounded SLRU caches retain hot experts across all layers.
                let hot_threshold = if p >= 64 && unique_experts.len() > 16 {
                    let mut counts: Vec<usize> = unique_experts.iter().map(|&e| buckets[e as usize].len()).collect();
                    counts.sort_unstable();
                    counts[counts.len() / 2].max(2)
                } else {
                    usize::MAX
                };

                for (g_idx, group_exps) in unique_experts.chunks(max_exp_per_group).enumerate() {
                    let hot_ids: Vec<u32> = group_exps
                        .iter()
                        .copied()
                        .filter(|&e| buckets[e as usize].len() >= hot_threshold)
                        .collect();
                    let te0 = prof.then(std::time::Instant::now);
                    let (addrs, slabs) = match c.ensure_experts_resident(
                        &switch_names_owned,
                        group_exps,
                        &hot_ids,
                        expected_bytes,
                    ) {
                        Ok(v) => v,
                        Err(e) => {
                            poison_all(&mut self.layers);
                            return Err(e);
                        }
                    };
                    if let Some(t) = te0 { t_exp += t.elapsed().as_secs_f64() * 1000.0; }
                    let flat_addrs: &[u64] = unsafe {
                        std::slice::from_raw_parts(addrs.as_ptr().cast::<u64>(), 256 * 3)
                    };

                    // Partition this cache group's assignments into GPU slot waves (<= PREFILL_MAX_SLOTS)
                    // sharing ONE flat group_tok_slots table so all waves execute in ONE command buffer!
                    struct WaveBuf {
                        tiles: Vec<PrefillMoeTile>,
                        sorted_tok: Vec<u32>,
                        sorted_wt: Vec<f32>,
                    }
                    let mut group_tok_slots = vec![u32::MAX; p * top_k];
                    let mut wave_bufs: Vec<WaveBuf> = Vec::new();
                    let mut cur = WaveBuf {
                        tiles: Vec::new(),
                        sorted_tok: Vec::new(),
                        sorted_wt: Vec::new(),
                    };
                    let mut global_slot_base = 0u32;
                    for &eid_u32 in group_exps {
                        let items = &buckets[eid_u32 as usize];
                        for chunk64 in items.chunks(64) {
                            if cur.sorted_tok.len() + chunk64.len() > PREFILL_MAX_SLOTS {
                                global_slot_base += cur.sorted_tok.len() as u32;
                                wave_bufs.push(cur);
                                cur = WaveBuf {
                                    tiles: Vec::new(),
                                    sorted_tok: Vec::new(),
                                    sorted_wt: Vec::new(),
                                };
                            }
                            let slot_start = cur.sorted_tok.len() as u32;
                            for &(tok, rank, wt) in chunk64 {
                                let sl = cur.sorted_tok.len() as u32;
                                cur.sorted_tok.push(tok);
                                cur.sorted_wt.push(wt);
                                group_tok_slots[tok as usize * top_k + rank as usize] =
                                    global_slot_base + sl;
                            }
                            cur.tiles.push(PrefillMoeTile {
                                expert_id: eid_u32,
                                slot_start,
                                len: chunk64.len() as u32,
                                pad: 0,
                            });
                        }
                    }
                    if !cur.tiles.is_empty() {
                        wave_bufs.push(cur);
                    }

                    let waves: Vec<PrefillMoeWave> = wave_bufs
                        .iter()
                        .map(|wb| PrefillMoeWave {
                            tiles: wb.tiles.as_ptr(),
                            num_tiles: wb.tiles.len() as u32,
                            total_slots: wb.sorted_tok.len() as u32,
                            sorted_tok: wb.sorted_tok.as_ptr(),
                            sorted_wt: wb.sorted_wt.as_ptr(),
                            tok_slots: group_tok_slots.as_ptr(),
                            expert_addrs: flat_addrs.as_ptr(),
                            slabs: slabs.as_ptr(),
                            slab_count: slabs.len(),
                        })
                        .collect();

                    let flags = (if g_idx == 0 { 1u32 } else { 0u32 })
                        | (if g_idx + 1 == num_groups { 2u32 } else { 0u32 })
                        | (if (moe_flags & 1) != 0 { 4u32 } else { 0u32 })
                        | (if (moe_flags & 4) != 0 { 8u32 } else { 0u32 });
                    let moe_desc = PrefillMoeDesc {
                        width: width as u32,
                        hidden: hidden as u32,
                        top_k: top_k as u32,
                        flags,
                        shared_jobs: shared_projs[i],
                        waves: waves.as_ptr(),
                        num_waves: waves.len(),
                    };
                    let tm0 = prof.then(std::time::Instant::now);
                    if let Err(e) = gpu.prefill_layer_moe(&moe_desc) {
                        poison_all(&mut self.layers);
                        return Err(e);
                    }
                    if let Some(t) = tm0 { t_moe += t.elapsed().as_secs_f64() * 1000.0; }
                }
            }

            // 4. Final hyperconnection mixer for final capture window and/or last emitted token.
            let need_final_cap = final_cap_slot.is_some() && cap_window > 0;
            let (fin_start, fin_count) = if need_final_cap {
                let seg_s = slab_off.max(cap_global_start);
                let seg_e = (slab_off + p).min(tokens.len());
                if seg_e > seg_s {
                    ((seg_s - slab_off) as u32, (seg_e - seg_s) as u32)
                } else if is_last_slab {
                    ((p - 1) as u32, 1u32)
                } else {
                    (0, 0)
                }
            } else if is_last_slab {
                ((p - 1) as u32, 1u32)
            } else {
                (0, 0)
            };

            if fin_count > 0 {
                let mut out_buf = vec![0.0f32; fin_count as usize * width];
                let fin_desc = PrefillFinalDesc {
                    norm_buf: final_norm_buf,
                    hc_down: final_down,
                    hc_up: final_up,
                    eps,
                    start_tok: fin_start,
                    count: fin_count,
                };
                let tf0 = prof.then(std::time::Instant::now);
                if let Err(e) = gpu.prefill_finish(&fin_desc, &mut out_buf) {
                    poison_all(&mut self.layers);
                    return Err(e);
                }
                if let Some(t) = tf0 { t_fin += t.elapsed().as_secs_f64() * 1000.0; }
                if let Some(slot) = final_cap_slot {
                    let seg_s = slab_off + fin_start as usize;
                    if seg_s >= cap_global_start {
                        let dst_base = seg_s - cap_global_start;
                        for t in 0..fin_count as usize {
                            let src = &out_buf[t * width..(t + 1) * width];
                            captured[dst_base + t][slot * width..(slot + 1) * width]
                                .copy_from_slice(src);
                        }
                    }
                }
                if is_last_slab {
                    let last_off = (fin_count as usize - 1) * width;
                    final_hidden = out_buf[last_off..last_off + width].to_vec();
                }
            }

            slab_off += p;
        }
        if let Some(m) = mm {
            if !m.is_empty() {
                let end = start + tokens.len();
                let next_p = m.mrope_at(end)[0] as i64;
                self.set_rope_delta((next_p - end as i64) as i32);
            }
        }
        if prof {
            let tot = t_emb + t_pre_delta + t_pre_gqa + t_exp + t_moe + t_fin;
            eprintln!(
                "PREFILL_PROF n={} start={} total={:.1}ms (emb={:.1} delta30={:.1} gqa10={:.1} experts_io={:.1} moe_gpu={:.1} finish={:.1})",
                tokens.len(), start, tot, t_emb, t_pre_delta, t_pre_gqa, t_exp, t_moe, t_fin
            );
        }

        c.clear_prefill_eviction_backoff();
        Ok(Some(PrefillOut {
            hidden: final_hidden,
            captured,
        }))
    }
}
