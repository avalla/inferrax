//! Qwen3.5 / Next: single residual stream and checkpoint-specific norm convention.
//! Includes a single-command-buffer GPU-resident Metal 4.1 engine (with GPU Walsh-Hadamard
//! and Metal 4.1 NAX 2-bit group-128 batched prefill) plus exact CPU fallback.

use crate::linear::{NativeProjection, Packed};
use crate::qwen::{CpuAttentionSnap, Layer, dim, eps, norm, width};
use crate::vision::PromptMultimodal;
use crate::Checkpoint;
use safetensors::Dtype;
use serde_json::Value;
use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::rc::Rc;

#[repr(C)]
#[derive(Clone, Copy)]
struct Q35LayerDesc {
    is_linear: u32,
    pad0: u32,
    aux_buf: *mut c_void,
    state_buf: *mut *mut c_void,
    qk_slot: *mut u32,
    input_norm_off: u32,
    post_norm_off: u32,
    attn_weights_off: u32,
    pad1: u32,
    p0: NativeProjection,
    p1: NativeProjection,
    p2: NativeProjection,
    p3: NativeProjection,
    p4: NativeProjection,
    gate_proj: NativeProjection,
    up_proj: NativeProjection,
    down_proj: NativeProjection,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q35RunConfig {
    hidden: u32,
    inter: u32,
    vocab: u32,
    nq: u32,
    nk: u32,
    head_dim: u32,
    rotary: u32,
    linear_nk: u32,
    linear_nv: u32,
    linear_dk: u32,
    linear_dv: u32,
    conv_kernel: u32,
    linear_sigmoid_gate: u32,
    base_pos: u32,
    kv_fp16: u32,
    eps: f32,
    norm_offset: f32,
    rope_theta: f32,
    signs_buf: *mut c_void,
    hadamard_block: u32,
    sign_off_hidden: u32,
    sign_off_attn: u32,
    sign_off_inter: u32,
    final_norm_buf: *mut c_void,
    final_norm_off: u32,
    do_greedy: u32,
    rope_delta: i32,
    mrope_pos: *const u32,
    mrope_axis_lo: u64,
    mrope_axis_hi: u64,
    lm_head: NativeProjection,
}

unsafe extern "C" {
    fn emlx_pool_retain(handle: *mut c_void) -> *mut c_void;
    fn emlx_pool_recycle(pool_handle: *mut c_void, memory: *mut c_void);
    fn emlx_pool_release(pool_handle: *mut c_void);
    fn emlx_qwen35_forward(
        handle: *mut c_void,
        cfg: *const Q35RunConfig,
        layers: *const Q35LayerDesc,
        layer_count: usize,
        x_in: *const f32,
        count: usize,
        last_hidden_out: *mut f32,
        greedy_token_out: *mut u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

fn metal_error(buffer: &[u8]) -> String {
    let end = buffer.iter().position(|&b| b == 0).unwrap_or(buffer.len());
    CStr::from_bytes_with_nul(&buffer[..=end.min(buffer.len() - 1)])
        .ok()
        .and_then(|s| s.to_str().ok())
        .unwrap_or("Metal Qwen3.5 execution failed")
        .to_owned()
}

fn trace_enabled() -> bool {
    std::env::var("INFERRAX_TRACE").as_deref() == Ok("1")
}

// Keep diagnostics off stdout, including for bench-decode JSON consumers.
macro_rules! fallback {
    ($c:expr, $detail:expr) => {{
        if trace_enabled() {
            eprintln!("[q35] fallback {}:{} {} shared={}/{} bytes",
                file!(), line!(), $detail, $c.shared_cache_bytes(), $c.shared_budget());
        }
        return Ok(None)
    }};
}

fn check_q2_g128_packed(c: &Checkpoint, base: &str) -> Result<Option<(usize, String)>, String> {
    let Some(id) = c.entry_id(&format!("{base}.weight")) else { fallback!(c, base) };
    let m = c.projection_matrix_by_id(id, base)?;
    if m.packed.is_none() || !m.rows.is_multiple_of(4) {
        fallback!(c, format_args!("{} rows={} width={} packed={} affine={:?}", base,
            m.rows, m.width, m.packed.is_some(), m.affine.map(|q| (q.bits, q.group, q.dtype))));
    }
    if m.quant.is_some() && m.width.is_multiple_of(256) {
        return Ok(Some((id, base.to_owned())));
    }
    let Some(q) = m.affine else { fallback!(c, base) };
    if q.bits != 2 || q.group != 128 || !matches!(q.dtype, Dtype::F16 | Dtype::BF16)
        || !m.width.is_multiple_of(1024)
    {
        fallback!(c, format_args!("{} rows={} width={} packed={} affine={:?}", base,
            m.rows, m.width, m.packed.is_some(), m.affine.map(|q| (q.bits, q.group, q.dtype))));
    }
    Ok(Some((id, base.to_owned())))
}

fn gate_q2_shape(rows: usize, width: usize, heads: usize, hidden: usize) -> bool {
    rows == heads && rows > 0 && rows.is_multiple_of(4)
        && width == hidden && width > 0 && width.is_multiple_of(1024)
}

fn check_gate(c: &Checkpoint, base: &str, heads: usize, hidden: usize, allow_q2: bool) -> Result<Option<(usize, String)>, String> {
    let Some(id) = c.entry_id(&format!("{base}.weight")) else { fallback!(c, base) };
    let m = c.projection_matrix_by_id(id, base)?;
    // The small GatedDeltaNet a/b gates consume the unrotated hidden vector.
    // Reuse the existing SIMD kernel only for native affine Q2, never recoded weights.
    if allow_q2 && c.prism().is_none() && m.quant.is_none() && m.native_quant.is_none()
        && gate_q2_shape(m.rows, m.width, heads, hidden)
        && m.affine.is_some_and(|q| q.bits == 2 && q.group == 128
            && matches!(q.dtype, Dtype::F16 | Dtype::BF16))
        && m.packed.is_some()
    {
        if trace_enabled() && base.contains(".layers.0.") {
            eprintln!("[q35] SIMD Q2 gate {base}");
        }
        return Ok(Some((id, base.to_owned())));
    }
    if m.affine.is_some() || !matches!(m.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16)
        || !m.width.is_multiple_of(512) || m.packed.is_none()
    {
        fallback!(c, format_args!("{} rows={} width={} packed={} affine={:?}", base,
            m.rows, m.width, m.packed.is_some(), m.affine.map(|q| (q.bits, q.group, q.dtype))));
    }
    Ok(Some((id, base.to_owned())))
}

fn push_aux(aux: &mut Vec<f32>, c: &Checkpoint, name: &str, expected: usize) -> Result<u32, String> {
    let vals = c.cached_values(name)?;
    width(name, &vals, expected)?;
    let off = aux.len() as u32;
    aux.extend_from_slice(&vals);
    Ok(off)
}

struct GpuQ35Layer {
    is_linear: bool,
    aux_buf: Rc<Packed>,
    state_buf: *mut c_void,
    qk_slot: u32,
    input_norm_off: u32,
    post_norm_off: u32,
    attn_weights_off: u32,
    p0: (usize, String),
    p1: (usize, String),
    p2: (usize, String),
    p3: (usize, String),
    p4: Option<(usize, String)>,
    gate_proj: (usize, String),
    up_proj: (usize, String),
    down_proj: (usize, String),
}

struct GpuQwen35 {
    pool: *mut c_void,
    layers: Vec<GpuQ35Layer>,
    embed_id: usize,
    embed_base: String,
    head_id: usize,
    head_base: String,
    final_norm_buf: Rc<Packed>,
    signs_buf: Option<Rc<Packed>>,
    hadamard_block: u32,
    sign_off_hidden: u32,
    sign_off_attn: u32,
    sign_off_inter: u32,
    hidden: usize,
    inter: usize,
    vocab: usize,
    nq: usize,
    nk: usize,
    head_dim: usize,
    rotary: usize,
    rope_theta: f32,
    linear_nk: usize,
    linear_nv: usize,
    linear_dk: usize,
    linear_dv: usize,
    conv_kernel: usize,
    linear_sigmoid_gate: bool,
    eps: f32,
    norm_offset: f32,
    rope_delta: i32,
    x_scratch: Vec<f32>,
    desc_scratch: Vec<Q35LayerDesc>,
    reuse_descs: bool,
    desc_owner: Option<(u64, u64)>,
}

impl Drop for GpuQwen35 {
    fn drop(&mut self) {
        for layer in &mut self.layers {
            if !layer.state_buf.is_null() {
                unsafe { emlx_pool_recycle(self.pool, layer.state_buf) };
                layer.state_buf = ptr::null_mut();
            }
        }
        if !self.pool.is_null() {
            unsafe { emlx_pool_release(self.pool) };
            self.pool = ptr::null_mut();
        }
    }
}

impl GpuQwen35 {
    fn try_new(
        c: &Checkpoint,
        model: &'static str,
        head: &str,
        cpu_layers: &[Layer],
        norm_offset: f32,
        eps_val: f32,
        hidden: usize,
    ) -> Result<Option<Self>, String> {
        if std::env::var_os("EMLX_Q35_CPU").is_some() || c.shared_budget() == 0 {
            fallback!(c, "EMLX_Q35_CPU set or shared cache disabled");
        }
        if cpu_layers.is_empty() || cpu_layers.len() > 128
            || cpu_layers.iter().any(|l| l.mlp.is_routed())
        {
            fallback!(c, "unsupported layer count or routed MLP");
        }
        let cfg = c.text();
        let Ok(inter) = dim(cfg, "intermediate_size") else { fallback!(c, "intermediate_size") };
        let Ok(vocab) = dim(cfg, "vocab_size") else { fallback!(c, "vocab_size") };
        let Ok(nq) = dim(cfg, "num_attention_heads") else { fallback!(c, "num_attention_heads") };
        let Ok(nk) = dim(cfg, "num_key_value_heads") else { fallback!(c, "num_key_value_heads") };
        let head_dim = if cfg["head_dim"].is_null() {
            hidden / nq
        } else {
            let Ok(v) = dim(cfg, "head_dim") else { fallback!(c, "head_dim") };
            v
        };
        let Ok(linear_nk) = dim(cfg, "linear_num_key_heads") else { fallback!(c, "linear_num_key_heads") };
        let Ok(linear_nv) = dim(cfg, "linear_num_value_heads") else { fallback!(c, "linear_num_value_heads") };
        let Ok(linear_dk) = dim(cfg, "linear_key_head_dim") else { fallback!(c, "linear_key_head_dim") };
        let Ok(linear_dv) = dim(cfg, "linear_value_head_dim") else { fallback!(c, "linear_value_head_dim") };
        let Ok(conv_kernel) = dim(cfg, "linear_conv_kernel_dim") else { fallback!(c, "linear_conv_kernel_dim") };
        let attn_width = nq * head_dim;
        if attn_width != linear_nv * linear_dv
            || !hidden.is_multiple_of(1024)
            || !inter.is_multiple_of(1024)
            || !attn_width.is_multiple_of(1024)
            || conv_kernel != 4
            || linear_dk != 128
            || linear_dv != 128
            || head_dim > 256
            || nq > 64
            || linear_nv > 64
            || cfg["attention_bias"].as_bool().unwrap_or(false)
            || !cfg["attn_output_gate"].as_bool().unwrap_or(true)
        {
            fallback!(c, "unsupported attention or MLP dimensions, bias or gating");
        }
        let kind = match &cfg["output_gate_type"] {
            Value::Null => cfg["hidden_act"].as_str(),
            value => value.as_str(),
        };
        let linear_sigmoid_gate = matches!(kind, Some("sigmoid"));

        let rope = cfg.get("rope_parameters").filter(|v| !v.is_null()).unwrap_or(&cfg["rope_scaling"]);
        let rope_param = |name: &str, default: f64| {
            rope.get(name)
                .filter(|v| !v.is_null())
                .or_else(|| cfg.get(name).filter(|v| !v.is_null()))
                .and_then(Value::as_f64)
                .unwrap_or(default)
        };
        let rope_theta = rope_param("rope_theta", 100_000.0) as f32;
        let rotary = (rope_param("partial_rotary_factor", 0.25) * head_dim as f64) as usize;

        let embed_base = format!("{model}.embed_tokens");
        let Some(embed_id) = c.entry_id(&format!("{embed_base}.weight")) else { fallback!(c, "missing input embeddings") };
        let Some((head_id, head_base)) = check_q2_g128_packed(c, head)? else { return Ok(None) };

        let (signs_buf, hadamard_block, sign_off_hidden, sign_off_attn, sign_off_inter) =
            if let Some(prism) = c.prism() {
                let blk = prism.block_size();
                if !matches!(blk, 512 | 1024 | 2048) {
                    fallback!(c, "unsupported Hadamard block");
                }
                let Some(sh) = prism.signs_for(hidden) else { fallback!(c, "missing hidden signs") };
                let Some(sa) = prism.signs_for(attn_width) else { fallback!(c, "missing attention signs") };
                let Some(si) = prism.signs_for(inter) else { fallback!(c, "missing MLP signs") };
                let mut all_signs = Vec::with_capacity(sh.len() + sa.len() + si.len());
                let off_h = 0u32;
                all_signs.extend_from_slice(sh);
                let off_a = all_signs.len() as u32;
                all_signs.extend_from_slice(sa);
                let off_i = all_signs.len() as u32;
                all_signs.extend_from_slice(si);
                let Some(buf) = c.cached_aux_f32_buffer("q35.prism.signs", &all_signs)? else {
                    fallback!(c, "sign buffer allocation");
                };
                (Some(buf), blk as u32, off_h, off_a, off_i)
            } else {
                (None, 0, 0, 0, 0)
            };

        let m3 = std::env::var("INFERRAX_M3").as_deref() == Ok("1");
        let mut layers = Vec::with_capacity(cpu_layers.len());
        let channels = 2 * linear_nk * linear_dk + linear_nv * linear_dv;
        for (i, cl) in cpu_layers.iter().enumerate() {
            let base = &cl.base;
            let is_linear = cl.is_linear();
            if is_linear && c.has(&format!("{base}.linear_attn.in_proj_qkvz.weight")) {
                fallback!(c, "fused in_proj_qkvz");
            }
            let mut aux = Vec::new();
            let input_norm_off = push_aux(&mut aux, c, &format!("{base}.input_layernorm.weight"), hidden)?;
            let post_norm_off = push_aux(&mut aux, c, &format!("{base}.post_attention_layernorm.weight"), hidden)?;
            let attn_weights_off = aux.len() as u32;

            let (p0, p1, p2, p3, p4) = if is_linear {
                let ab = format!("{base}.linear_attn");
                let conv_name = format!("{ab}.conv1d.weight");
                let sh = c.shape(&conv_name)?;
                if sh != [channels, conv_kernel, 1] && sh != [channels, 1, conv_kernel] {
                    fallback!(c, "unsupported convolution layout");
                }
                let _ = push_aux(&mut aux, c, &conv_name, channels * conv_kernel)?;
                let _ = push_aux(&mut aux, c, &format!("{ab}.dt_bias"), linear_nv)?;
                let _ = push_aux(&mut aux, c, &format!("{ab}.A_log"), linear_nv)?;
                let _ = push_aux(&mut aux, c, &format!("{ab}.norm.weight"), linear_dv)?;
                let Some(qkv) = check_q2_g128_packed(c, &format!("{ab}.in_proj_qkv"))? else { return Ok(None) };
                let Some(z) = check_q2_g128_packed(c, &format!("{ab}.in_proj_z"))? else { return Ok(None) };
                let Some(b) = check_gate(c, &format!("{ab}.in_proj_b"), linear_nv, hidden, m3)? else { return Ok(None) };
                let Some(a) = check_gate(c, &format!("{ab}.in_proj_a"), linear_nv, hidden, m3)? else { return Ok(None) };
                let Some(out) = check_q2_g128_packed(c, &format!("{ab}.out_proj"))? else { return Ok(None) };
                (qkv, z, b, a, Some(out))
            } else {
                let ab = format!("{base}.self_attn");
                let _ = push_aux(&mut aux, c, &format!("{ab}.q_norm.weight"), head_dim)?;
                let _ = push_aux(&mut aux, c, &format!("{ab}.k_norm.weight"), head_dim)?;
                let Some(q) = check_q2_g128_packed(c, &format!("{ab}.q_proj"))? else { return Ok(None) };
                let Some(k) = check_q2_g128_packed(c, &format!("{ab}.k_proj"))? else { return Ok(None) };
                let Some(v) = check_q2_g128_packed(c, &format!("{ab}.v_proj"))? else { return Ok(None) };
                let Some(o) = check_q2_g128_packed(c, &format!("{ab}.o_proj"))? else { return Ok(None) };
                (q, k, v, o, None)
            };

            let Some(gate_proj) = check_q2_g128_packed(c, &format!("{base}.mlp.gate_proj"))? else { return Ok(None) };
            let Some(up_proj) = check_q2_g128_packed(c, &format!("{base}.mlp.up_proj"))? else { return Ok(None) };
            let Some(down_proj) = check_q2_g128_packed(c, &format!("{base}.mlp.down_proj"))? else { return Ok(None) };
            let Some(aux_buf) = c.cached_aux_f32_buffer(&format!("q35.aux.layer.{i}"), &aux)? else {
                fallback!(c, "layer auxiliary allocation");
            };
            layers.push(GpuQ35Layer {
                is_linear, aux_buf, state_buf: ptr::null_mut(), qk_slot: 0,
                input_norm_off, post_norm_off, attn_weights_off,
                p0, p1, p2, p3, p4, gate_proj, up_proj, down_proj,
            });
        }

        let final_norm_vals = c.cached_values(&format!("{model}.norm.weight"))?;
        width("final norm", &final_norm_vals, hidden)?;
        let Some(final_norm_buf) = c.cached_aux_f32_buffer("q35.aux.final_norm", &final_norm_vals)? else {
            fallback!(c, "final norm allocation");
        };
        let gpu = c.gpu()?;
        let pool = unsafe { emlx_pool_retain(gpu.handle_ptr()) };
        Ok(Some(Self {
            pool,
            layers,
            embed_id,
            embed_base,
            head_id,
            head_base,
            final_norm_buf,
            signs_buf,
            hadamard_block,
            sign_off_hidden,
            sign_off_attn,
            sign_off_inter,
            hidden,
            inter,
            vocab,
            nq,
            nk,
            head_dim,
            rotary,
            rope_theta,
            linear_nk,
            linear_nv,
            linear_dk,
            linear_dv,
            conv_kernel,
            linear_sigmoid_gate,
            eps: eps_val,
            norm_offset,
            rope_delta: 0,
            x_scratch: Vec::new(),
            desc_scratch: Vec::with_capacity(cpu_layers.len()),
            reuse_descs: m3,
            desc_owner: None,
        }))
    }

    fn forward_chunk(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        emit_greedy: bool,
        mm: Option<&PromptMultimodal>,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        let gpu = c.gpu()?;
        let hidden = self.hidden;
        let lm_head = if emit_greedy {
            NativeProjection::matrix(&c.projection_matrix_by_id(self.head_id, &self.head_base)?)?
        } else {
            NativeProjection::zeroed()
        };

        let descs = &mut self.desc_scratch;
        // Decoder borrows its checkpoint. The packed buffers and weight views
        // remain valid for that borrow. Never reuse bindings across generations.
        let owner = c.shared_identity();
        if !self.reuse_descs || self.desc_owner != Some(owner) {
            self.desc_owner = None;
            descs.clear();
            for l in &mut self.layers {
                let p0 = NativeProjection::matrix(&c.projection_matrix_by_id(l.p0.0, &l.p0.1)?)?;
                let p1 = NativeProjection::matrix(&c.projection_matrix_by_id(l.p1.0, &l.p1.1)?)?;
                let p2 = NativeProjection::matrix(&c.projection_matrix_by_id(l.p2.0, &l.p2.1)?)?;
                let p3 = NativeProjection::matrix(&c.projection_matrix_by_id(l.p3.0, &l.p3.1)?)?;
                let p4 = match &l.p4 {
                    Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                    None => NativeProjection::zeroed(),
                };
                let gate_proj = NativeProjection::matrix(&c.projection_matrix_by_id(l.gate_proj.0, &l.gate_proj.1)?)?;
                let up_proj = NativeProjection::matrix(&c.projection_matrix_by_id(l.up_proj.0, &l.up_proj.1)?)?;
                let down_proj = NativeProjection::matrix(&c.projection_matrix_by_id(l.down_proj.0, &l.down_proj.1)?)?;
                descs.push(Q35LayerDesc {
                    is_linear: u32::from(l.is_linear),
                    pad0: 0,
                    aux_buf: l.aux_buf.handle.as_ptr(),
                    state_buf: ptr::null_mut(),
                    qk_slot: ptr::null_mut(),
                    input_norm_off: l.input_norm_off,
                    post_norm_off: l.post_norm_off,
                    attn_weights_off: l.attn_weights_off,
                    pad1: 0,
                    p0, p1, p2, p3, p4,
                    gate_proj, up_proj, down_proj,
                });
            }
            self.desc_owner = Some(owner);
        }
        // Reborrow mutable state on every submission, including after a restore.
        for (desc, layer) in descs.iter_mut().zip(&mut self.layers) {
            desc.state_buf = &mut layer.state_buf;
            desc.qk_slot = &mut layer.qk_slot;
        }

        let mut last_hidden = if emit_greedy { Vec::new() } else { vec![0.0f32; hidden] };
        let mut greedy_tok = 0u32;
        let mut done = 0usize;
        while done < tokens.len() {
            let take = (tokens.len() - done).min(512);
            let slab = &tokens[done..done + take];
            let is_last = done + take == tokens.len();

            self.x_scratch.clear();
            self.x_scratch.reserve(take * hidden);
            let slab_start = start_pos + done;
            for (j, &tok) in slab.iter().enumerate() {
                if let Some(vis) = mm.and_then(|m| m.embed_at(slab_start + j)) {
                    if vis.len() != hidden {
                        return Err(format!("vision embed width {} != hidden {hidden}", vis.len()));
                    }
                    self.x_scratch.extend_from_slice(vis);
                } else {
                    let n = c.row_into_by_id(self.embed_id, &self.embed_base, tok as usize, &mut self.x_scratch)?;
                    if n != hidden {
                        return Err(format!("embed_tokens: expected {hidden}, got {n}"));
                    }
                }
            }
            let slab_mrope = mm.and_then(|m| {
                m.chunk_needs_mrope(slab_start, take)
                    .then(|| (m.chunk_mrope_flat(slab_start, take), m.axis_bits))
            });

            let run_cfg = Q35RunConfig {
                hidden: hidden as u32,
                inter: self.inter as u32,
                vocab: self.vocab as u32,
                nq: self.nq as u32,
                nk: self.nk as u32,
                head_dim: self.head_dim as u32,
                rotary: self.rotary as u32,
                linear_nk: self.linear_nk as u32,
                linear_nv: self.linear_nv as u32,
                linear_dk: self.linear_dk as u32,
                linear_dv: self.linear_dv as u32,
                conv_kernel: self.conv_kernel as u32,
                linear_sigmoid_gate: u32::from(self.linear_sigmoid_gate),
                base_pos: slab_start as u32,
                kv_fp16: u32::from(c.kv_fp16()),
                eps: self.eps,
                norm_offset: self.norm_offset,
                rope_theta: self.rope_theta,
                signs_buf: self.signs_buf.as_ref().map_or(ptr::null_mut(), |b| b.handle.as_ptr()),
                hadamard_block: self.hadamard_block,
                sign_off_hidden: self.sign_off_hidden,
                sign_off_attn: self.sign_off_attn,
                sign_off_inter: self.sign_off_inter,
                final_norm_buf: self.final_norm_buf.handle.as_ptr(),
                final_norm_off: 0,
                do_greedy: u32::from(is_last && emit_greedy),
                rope_delta: self.rope_delta,
                mrope_pos: slab_mrope.as_ref().map_or(ptr::null(), |(v, _)| v.as_ptr()),
                mrope_axis_lo: slab_mrope.as_ref().map_or(0, |(_, b)| b[0]),
                mrope_axis_hi: slab_mrope.as_ref().map_or(0, |(_, b)| b[1]),
                lm_head,
            };

            let mut error = [0u8; 4096];
            let ok = unsafe {
                emlx_qwen35_forward(
                    gpu.handle_ptr(),
                    &run_cfg,
                    descs.as_ptr(),
                    descs.len(),
                    self.x_scratch.as_ptr(),
                    take,
                    if is_last && !emit_greedy { last_hidden.as_mut_ptr() } else { ptr::null_mut() },
                    if is_last && emit_greedy { &mut greedy_tok } else { ptr::null_mut() },
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            if !ok {
                return Err(metal_error(&error));
            }
            done += take;
        }
        if let Some(m) = mm {
            if !m.is_empty() {
                let end = start_pos + tokens.len();
                let next_p = m.mrope_at(end)[0] as i64;
                self.rope_delta = (next_p - end as i64) as i32;
            }
        }
        Ok((last_hidden, emit_greedy.then_some(greedy_tok)))
    }
}

pub(crate) struct Qwen35PromptSnap {
    pub(crate) pos: usize,
    rope_delta: i32,
    linear_bufs: Option<crate::linear::BufferSnapshot>,
    qk_slots: Vec<u32>,
    cpu_layers: Option<Vec<CpuAttentionSnap>>,
}

pub(crate) struct Qwen35 {
    model: &'static str,
    pub(crate) head: String,
    layers: Vec<Layer>,
    gpu: Option<GpuQwen35>,
    batch_dense: bool,
    offset: f32,
    eps: f32,
    width: usize,
    rope_delta: i32,
}

// mlx-lm folds 1 into Qwen3 norms when transposing HF [C,1,K] to [C,K,1].
// The separate per-value-head gated norm never uses this offset.
fn norm_offset(c: &Checkpoint, layers: &[Layer]) -> Result<f32, String> {
    let mut offset = None;
    for layer in layers.iter().filter(|l| l.is_linear()) {
        let conv = format!("{}.linear_attn.conv1d.weight", layer.base);
        let current = match c.shape(&conv)? {
            [_, 1, k] if *k > 1 => 1.,
            [_, k, 1] if *k > 1 => 0.,
            _ => return Err(format!("ambiguous RMSNorm convention for {conv}")),
        };
        if offset.replace(current).is_some_and(|previous| previous != current) {
            return Err("mixed Qwen RMSNorm conventions".into());
        }
    }
    offset.ok_or_else(|| "cannot determine Qwen RMSNorm convention without a hybrid convolution".into())
}

impl Qwen35 {
    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        let cfg = c.text();
        let model = ["language_model.model", "model.language_model", "model"].into_iter()
            .find(|m| c.has(&format!("{m}.embed_tokens.weight")))
            .ok_or("missing Qwen token embedding")?;
        let tied = cfg["tie_word_embeddings"].as_bool()
            .or_else(|| c.config["tie_word_embeddings"].as_bool()).unwrap_or(false);
        let head = if tied {
            format!("{model}.embed_tokens")
        } else if c.has("language_model.lm_head.weight") {
            "language_model.lm_head".into()
        } else {
            "lm_head".into()
        };
        let n = dim(cfg, "num_hidden_layers")?;
        if n > 4096 || cfg["layer_types"].as_array().is_some_and(|a| a.len() != n) {
            return Err("invalid Qwen layer count or layer_types length".into());
        }
        let layers = (0..n).map(|i| Layer::new(c, model, i)).collect::<Result<Vec<_>, _>>()?;
        let offset = norm_offset(c, &layers)?;
        let eps_val = eps(cfg)?;
        let hidden = dim(cfg, "hidden_size")?;
        let gpu = GpuQwen35::try_new(c, model, &head, &layers, offset, eps_val, hidden)?;
        let batch_dense = gpu.is_none() && std::env::var("INFERRAX_M3").as_deref() == Ok("1")
            && layers.iter().all(|l| !l.mlp.is_routed());
        if trace_enabled() {
            eprintln!("[q35] resident={} shared={}/{} bytes batch_dense={batch_dense}",
                gpu.is_some(), c.shared_cache_bytes(), c.shared_budget());
        }
        Ok(Self {
            model, head, layers, gpu, batch_dense, offset, eps: eps_val, width: hidden, rope_delta: 0,
        })
    }

    pub(crate) fn snapshot_prompt(&self, c: &Checkpoint, pos: usize) -> Option<Qwen35PromptSnap> {
        let Some(gpu) = self.gpu.as_ref() else {
            let cpu_layers: Option<Vec<_>> = self.layers.iter().map(Layer::snapshot_cpu_state).collect();
            return Some(Qwen35PromptSnap {
                pos,
                rope_delta: self.rope_delta,
                linear_bufs: None,
                qk_slots: Vec::new(),
                cpu_layers: Some(cpu_layers?),
            });
        };
        let mut ptrs = Vec::new();
        let mut qk_slots = Vec::new();
        for l in &gpu.layers {
            qk_slots.push(l.qk_slot);
            if l.is_linear {
                if l.state_buf.is_null() {
                    return None;
                }
                ptrs.push(l.state_buf);
            }
        }
        let linear_bufs = if ptrs.is_empty() {
            None
        } else {
            Some(c.gpu().ok()?.clone_buffers(&ptrs)?)
        };
        Some(Qwen35PromptSnap { pos, rope_delta: gpu.rope_delta, linear_bufs, qk_slots, cpu_layers: None })
    }

    pub(crate) fn restore_prompt_snapshot(&mut self, c: &Checkpoint, snap: &Qwen35PromptSnap) -> bool {
        let Some(gpu) = &mut self.gpu else {
            let Some(cpu_snaps) = &snap.cpu_layers else { return false };
            if cpu_snaps.len() != self.layers.len() {
                return false;
            }
            self.rope_delta = snap.rope_delta;
            return self.layers.iter_mut().zip(cpu_snaps).all(|(l, s)| l.restore_cpu_state(s));
        };
        if snap.qk_slots.len() != gpu.layers.len() {
            return false;
        }
        if let Some(lb) = &snap.linear_bufs {
            let ptrs: Vec<*mut c_void> = gpu
                .layers
                .iter()
                .filter(|l| l.is_linear)
                .map(|l| l.state_buf)
                .collect();
            let Ok(gl) = c.gpu() else { return false };
            if !gl.restore_buffers(lb, &ptrs) {
                return false;
            }
        }
        for (l, &qk) in gpu.layers.iter_mut().zip(&snap.qk_slots) {
            l.qk_slot = qk;
        }
        gpu.rope_delta = snap.rope_delta;
        self.rope_delta = snap.rope_delta;
        true
    }

    pub(crate) fn forward_chunk(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        emit_greedy: bool,
        mm: Option<&PromptMultimodal>,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        if let Some(gpu) = &mut self.gpu {
            let res = gpu.forward_chunk(c, tokens, start_pos, emit_greedy, mm)?;
            self.rope_delta = gpu.rope_delta;
            return Ok(res);
        }
        let mut hidden = Vec::new();
        if self.batch_dense && mm.is_none() && tokens.len() > 1 {
            for (i, span) in tokens.chunks(8).enumerate() {
                let pos = start_pos + i * 8;
                hidden = self.dense_span(c, span, pos)
                    .map_err(|e| format!("span starting at {pos}: {e}"))?;
            }
            return Ok((hidden, None));
        }
        for (i, &tok) in tokens.iter().enumerate() {
            let pos = start_pos + i;
            let x_override = mm.and_then(|m| m.embed_at(pos));
            hidden = self.forward_with_embed(c, tok, pos, x_override)
                .map_err(|e| format!("position {pos}: {e}"))?;
        }
        if let Some(m) = mm {
            if !m.is_empty() {
                let end = start_pos + tokens.len();
                self.rope_delta = (m.mrope_at(end)[0] as i64 - end as i64) as i32;
            }
        }
        Ok((hidden, None))
    }

    // Each layer consumes up to eight rows. Never retry after a recurrent
    // update. The caller invalidates the decoder on errors as in scalar mode.
    fn dense_span(&mut self, c: &Checkpoint, tokens: &[u32], pos: usize) -> Result<Vec<f32>, String> {
        let embedding = format!("{}.embed_tokens", self.model);
        let mut rows = tokens.iter().map(|&id| {
            let x = c.row(&embedding, id as usize)?;
            width("embedding", &x, self.width)?;
            Ok(x)
        }).collect::<Result<Vec<_>, String>>()?;
        for layer in &mut self.layers {
            for (name, attention) in [("input_layernorm", true), ("post_attention_layernorm", false)] {
                let key = format!("{}.{name}", layer.base);
                let normalized = crate::qwen::norm_rows(c, &key, &rows, self.eps, self.offset)?;
                let inputs: Vec<_> = normalized.iter().map(Vec::as_slice).collect();
                let updates = if attention {
                    layer.attend_dense_span(c, &inputs, pos, self.offset)?
                } else {
                    layer.mlp.forward_batch(c, &inputs)?
                };
                if updates.len() != rows.len() { return Err(format!("{key}: invalid row count")); }
                for (row, update) in rows.iter_mut().zip(updates) {
                    width(&key, &update, self.width)?;
                    for (x, y) in row.iter_mut().zip(update) { *x += y; }
                }
            }
        }
        let last = rows.last().ok_or("empty dense span")?;
        norm(c, &format!("{}.norm", self.model), last, self.eps, self.offset)
    }

    fn forward_with_embed(&mut self, c: &Checkpoint, token: u32, pos: usize, x_override: Option<&[f32]>) -> Result<Vec<f32>, String> {
        let mut x = match x_override {
            Some(v) => v.to_vec(),
            None => c.row(&format!("{}.embed_tokens", self.model), token as usize)?,
        };
        width("embedding", &x, self.width)?;
        for layer in &mut self.layers {
            let h = norm(c, &format!("{}.input_layernorm", layer.base), &x, self.eps, self.offset)?;
            let attn = layer.attend(c, &h, pos, self.offset)?;
            for (v, a) in x.iter_mut().zip(attn) { *v += a; }
            let h = norm(c, &format!("{}.post_attention_layernorm", layer.base), &x, self.eps, self.offset)?;
            let ff = layer.mlp.forward(c, &h)?;
            for (v, f) in x.iter_mut().zip(ff) { *v += f; }
        }
        norm(c, &format!("{}.norm", self.model), &x, self.eps, self.offset)
    }
}

#[cfg(test)]
pub(crate) mod m3_tests {
    use super::{Checkpoint, Qwen35, gate_q2_shape};

    // Use the two-layer Metal fixture from qwen::tests. Avoid process-global
    // environment changes when running the suite in parallel.
    pub(crate) fn compare_dense_fallback(c: &Checkpoint) {
        let mut serial = Qwen35::new(c).unwrap();
        let mut batched = Qwen35::new(c).unwrap();
        assert!(serial.gpu.is_none() && batched.gpu.is_none());
        serial.batch_dense = false;
        batched.batch_dense = true;
        let ids = [0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0];
        let before = c.metal_waits();
        let expected = serial.forward_chunk(c, &ids, 0, false, None).unwrap().0;
        let middle = c.metal_waits();
        let actual = batched.forward_chunk(c, &ids, 0, false, None).unwrap().0;
        assert!(c.metal_waits() - middle < middle - before);
        assert_eq!(expected.len(), actual.len());
        assert!(expected.iter().zip(actual).all(|(a, b)| (a - b).abs() < 1e-5));
        let next = |model: &mut Qwen35| model.forward_chunk(c, &[1], ids.len(), false, None).unwrap().0;
        assert!(next(&mut serial).iter().zip(next(&mut batched)).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn gate_requires_exact_dimensions_and_full_simd_groups() {
        assert!(gate_q2_shape(48, 5120, 48, 5120));
        assert!(!gate_q2_shape(47, 5120, 47, 5120));
        assert!(!gate_q2_shape(52, 5120, 48, 5120));
        assert!(!gate_q2_shape(48, 4096, 48, 5120));
        assert!(!gate_q2_shape(48, 4608, 48, 4608));
        assert!(!gate_q2_shape(0, 0, 0, 0));
    }
}
