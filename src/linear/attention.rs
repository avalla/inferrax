//! Fixed projection → attention → projection submission. Matrix storage stays
//! borrowed from the checkpoint. Only this sequence owns the private Metal state.
use super::{Linear, NativeProjection, all_finite, c_char, c_void, metal_error, ptr};
use crate::checkpoint::{Checkpoint, Matrix};
mod prefix;
pub(crate) use prefix::LogPool;
use prefix::{DeltaLog, Recording};
use std::borrow::Cow;
use std::rc::Rc;

// Flattened (request, position) rows, not independent sequences. Keep the
// native status bits, route buffers and Rust pointer tables in agreement.
pub(crate) const MAX_ROUTED_ROWS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Shape {
    pub nk: u32,
    pub heads: u32,
    pub dk: u32,
    pub dv: u32,
    pub conv: u32, // zero denotes gated grouped-query attention
    pub gate: u32, // delta: 0 = SiLU, 1 = sigmoid
    pub rotary: u32,
    pub pos: u32,
    pub eps: f32,
    pub theta: f32,
    pub offset: f32,
    pub rope_delta: i32,
}

#[derive(Clone, Copy)]
pub(crate) struct MropeChunk<'a> {
    pub pos: &'a [u32],
    pub qsa_blk_pos: Option<&'a [u32]>,
    pub axis_bits: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct QsaShape {
    pub n_heads: u32,
    pub head_dim: u32,
    pub compress_ratio: u32,
    pub block_topk: u32, // zero disables sparse QSA
}

pub(crate) struct State {
    shape: Shape,
    qsa: QsaShape,
    weights: Rc<Vec<f32>>,
    weights_buf: Option<Rc<super::Packed>>,
    pool: *mut c_void,
    memory: *mut c_void,
    backup: *mut c_void,
    qsa_raw_k: *mut c_void,
    qsa_block_k: *mut c_void,
    qk_slot: u32,
    backup_qk_slot: u32,
    recording: Option<Recording>,
    // The next Delta update reads the preserved prefix, writing only to memory.
    from_backup: bool,
    poisoned: bool,
    max_pos: usize,
}

/// A Qwen4 span stops at the first missing expert or the end of the group.
pub(crate) struct RoutedInput {
    pub complete: bool,
    pub failure: Option<&'static str>,
    pub residual: Vec<f32>,
    pub x: Vec<f32>,
    pub inject: [f32; 4],
    pub logits: Vec<f32>,
    pub shared: f32,
    /// Metal already selected these experts on a cache miss. In that case
    /// shared and inject also hold the final scales instead of raw logits.
    pub selection: Option<Vec<(usize, f32)>>,
}

pub(crate) struct ResidentExperts<'a> {
    pub addrs: Cow<'a, [[u64; 3]]>, // gate/up/down GPU addresses; shared expert last
    pub table_buf: Option<Rc<super::Packed>>,
    pub slot_map: Option<(u64, [u64; 3], Rc<[[u32; 3]; 256]>)>,
    pub resources: Cow<'a, [*mut c_void]>,
    pub hidden: usize,
    pub k: usize,
    pub normalize: bool,
    pub flags: u32,
    pub selected_start: usize,
    pub selected_end: usize,
}

impl ResidentExperts<'_> {
    pub(crate) fn has_selected(&self) -> bool {
        self.selected_end > self.selected_start
    }
}

#[repr(C)]
struct CachedExperts {
    shape: [u32; 6],
    addrs: *const u64,
    table_buf: *mut c_void,
    resources: *const *mut c_void,
    resource_count: usize,
    ids: *mut u32,
    scores: *mut f32,
    selected: bool,
    completed: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RoutedRow {
    residual: *mut f32,
    inject: *mut f32,
    logits: *mut f32,
    shared: *mut f32,
    failure: u32,
}

#[repr(C)]
struct RouteChain {
    jobs: *const NativeProjection,
    norm: [*const f32; 2],
    norm_buf: [*mut c_void; 2],
    rows: *mut RoutedRow,
    eps: f32,
}

pub(crate) struct PleState {
    ring: *mut c_void,
    pool: *mut c_void,
}

impl PleState {
    pub(crate) fn new() -> Self { Self { ring: ptr::null_mut(), pool: ptr::null_mut() } }
    pub(crate) fn ring_ptr(&self) -> *mut c_void { self.ring }
    pub(crate) fn ring_ptr_mut(&mut self) -> *mut *mut c_void { &mut self.ring }
    fn ptr_mut(&mut self) -> *mut *mut c_void { &mut self.ring }
    pub(crate) fn bind_pool_pub(&mut self, gpu: &Linear) { self.bind_pool(gpu); }
    fn bind_pool(&mut self, gpu: &Linear) {
        if self.pool.is_null() {
            // SAFETY: gpu handle is live; pool is independently ref-counted.
            self.pool = unsafe { emlx_pool_retain(gpu.handle.as_ptr()) };
        }
    }
}

impl Drop for PleState {
    fn drop(&mut self) {
        // SAFETY: unique owner of the retained private PLE ring buffer and pool ref.
        unsafe {
            if !self.ring.is_null() { emlx_pool_recycle(self.pool, self.ring); }
            if !self.pool.is_null() { emlx_pool_release(self.pool); }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CachedPleBindings {
    pub(crate) key_proj: NativeProjection,
    pub(crate) value_proj: NativeProjection,
    pub(crate) norm_key_buf: *mut c_void,
    pub(crate) norm_query_buf: *mut c_void,
    pub(crate) norm_conv_buf: *mut c_void,
    pub(crate) conv_w_buf: *mut c_void,
}

pub(crate) enum PleBinding<'a> {
    Cached(CachedPleBindings),
    Dynamic {
        key_proj: Matrix<'a>,
        value_proj: Matrix<'a>,
        norm_key_buf: &'a super::Packed,
        norm_query_buf: &'a super::Packed,
        norm_conv_buf: &'a super::Packed,
        conv_w_buf: &'a super::Packed,
    },
}

pub(crate) struct PleRoute<'a> {
    pub states: Vec<&'a mut PleState>,
    pub pos: Vec<u32>,
    pub binding: PleBinding<'a>,
    pub embeds: Vec<f32>,
    pub embed_dim: usize,
    pub kernel: usize,
    pub dilation: usize,
    pub ring_cap: usize,
}

#[repr(C)]
struct PleLayer {
    states: [*mut *mut c_void; 8],
    pos: [u32; 8],
    key_proj: *const NativeProjection,
    value_proj: *const NativeProjection,
    embeds: *const f32,
    norm_key_buf: *mut c_void,
    norm_query_buf: *mut c_void,
    norm_conv_buf: *mut c_void,
    conv_w_buf: *mut c_void,
    embed_dim: u32,
    kernel: u32,
    dilation: u32,
    ring_cap: u32,
    eps: f32,
}

/// Reusable host-side scratch buffers owned by `Linear` so warm routed forward
/// passes avoid per-token heap allocations and zero-filling across any model.
#[derive(Default)]
pub(crate) struct RoutedScratch {
    residual: Vec<f32>,
    inject: Vec<f32>,
    logits: Vec<f32>,
    shared: Vec<f32>,
    outputs: Vec<f32>,
    ids: Vec<u32>,
    scores: Vec<f32>,
    selected: Vec<u32>,
    tail_hidden: Vec<f32>,
    error_buf: Vec<u8>,
    work: Vec<RouteWork>,
    descriptors: Vec<AttentionLayer>,
}

impl RoutedScratch {
    pub(crate) fn selected_buf(&self) -> &[u32] {
        &self.selected
    }
}

/// Inline small-vector for up to 8 concurrent sequence states per layer,
/// avoiding a heap allocation per layer on every forward step.
pub(crate) struct SmallStates<'a> {
    items: [Option<&'a mut State>; 8],
    len: usize,
}

impl<'a> SmallStates<'a> {
    pub(crate) fn single(state: &'a mut State) -> Self {
        let mut items = [const { None }; 8];
        items[0] = Some(state);
        Self { items, len: 1 }
    }
    pub(crate) fn len(&self) -> usize { self.len }
    pub(crate) fn push(&mut self, state: &'a mut State) {
        assert!(self.len < 8, "routed sequence limit exceeded");
        self.items[self.len] = Some(state);
        self.len += 1;
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = &State> {
        self.items[..self.len].iter().map(|s| s.as_deref().unwrap())
    }
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut State> {
        self.items[..self.len].iter_mut().map(|s| s.as_deref_mut().unwrap())
    }
    pub(crate) fn split_first_mut(&mut self) -> Option<(&mut State, impl Iterator<Item = &mut State>)> {
        if self.len == 0 { return None; }
        let (first, rest) = self.items[..self.len].split_first_mut()?;
        Some((first.as_deref_mut().unwrap(), rest.iter_mut().map(|s| s.as_deref_mut().unwrap())))
    }
}

/// Pre-validated static Metal projection descriptors for one routed transformer layer,
/// cached once all shared weights and norms reside in persistent Metal buffers.
#[derive(Clone, Copy)]
pub(crate) struct CachedRouteBindings {
    pub(crate) attention: [NativeProjection; 5],
    pub(crate) mixers: [NativeProjection; 8],
    pub(crate) norm_bufs: [*mut c_void; 2],
    pub(crate) width: usize,
    pub(crate) channels: usize,
    pub(crate) experts: usize,
    pub(crate) selector: Option<(usize, bool)>,
}

pub(crate) enum RouteBinding<'a> {
    Cached(Rc<CachedRouteBindings>),
    Dynamic {
        attention: [Option<Matrix<'a>>; 5],
        attention_len: usize,
        mixers: [Matrix<'a>; 8],
        norms: [std::borrow::Cow<'a, [f32]>; 2],
        norm_bufs: [Option<&'a super::Packed>; 2],
        selector: Option<(usize, bool)>,
    },
}

impl RouteBinding<'_> {
    fn experts(&self) -> usize {
        match self {
            Self::Cached(b) => b.experts,
            Self::Dynamic { mixers, .. } => mixers[6].rows,
        }
    }

    fn selector(&self) -> Option<(usize, bool)> {
        match self {
            Self::Cached(b) => b.selector,
            Self::Dynamic { selector, .. } => *selector,
        }
    }
}

pub(crate) fn build_cached_bindings(
    state: &State,
    attention: &[Option<Matrix<'_>>],
    mixers: &[Matrix<'_>; 8],
    norms: &[std::borrow::Cow<'_, [f32]>; 2],
    norm_bufs: [Option<&super::Packed>; 2],
    selector: Option<(usize, bool)>,
) -> Result<Option<CachedRouteBindings>, String> {
    let [Some(ba), Some(bb)] = norm_bufs else { return Ok(None); };
    if mixers.iter().any(|m| m.packed.is_none()) || attention.iter().any(|m| m.as_ref().is_none_or(|m| m.packed.is_none())) {
        return Ok(None);
    }
    let width = mixers[6].width;
    let channels = width * 4;
    let experts = mixers[6].rows;
    if channels == 0 || experts > 4096 || norms.iter().any(|w| w.len() != channels)
        || (mixers[6].width, mixers[7].width, mixers[7].rows) != (width, width, 1) {
        return Ok(None);
    }
    for trio in mixers[..6].chunks_exact(3) {
        if (trio[0].width, trio[0].rows) != (channels, 4) || trio[1].width != channels
            || (trio[2].width, trio[2].rows) != (trio[1].rows, channels) {
            return Ok(None);
        }
    }
    let s = &state.shape;
    let qsa = state.qsa;
    let k = (s.nk * s.dk) as usize;
    let v = (s.heads * s.dv) as usize;
    let heads = s.heads as usize;
    let has_qsa = s.conv == 0 && qsa.block_topk > 0;
    let expected: &[usize] = if s.conv == 0 { &[2 * v, k, k] } else { &[2 * k + v, v, heads, heads] };
    let want_len = expected.len() + 1 + usize::from(has_qsa);
    if attention.len() != want_len { return Ok(None); }
    let mut attn_native = [NativeProjection::zeroed(); 5];
    for (i, m) in attention.iter().enumerate() {
        let m = m.as_ref().unwrap();
        let (rows, cols) = if has_qsa && i == 4 {
            (((qsa.n_heads + 1) * qsa.head_dim) as usize, width)
        } else {
            match expected.get(i) {
                Some(&rows) => (rows, width),
                None => (width, v),
            }
        };
        if (m.rows, m.width) != (rows, cols) { return Ok(None); }
        attn_native[i] = NativeProjection::matrix(m)?;
    }
    let mut mixer_native = [NativeProjection::zeroed(); 8];
    for (dst, m) in mixer_native.iter_mut().zip(mixers.iter()) {
        *dst = NativeProjection::matrix(m)?;
    }
    for i in [1, 4] { mixer_native[i].layout.silu_scale = 0.25; }
    Ok(Some(CachedRouteBindings {
        attention: attn_native,
        mixers: mixer_native,
        norm_bufs: [ba.handle.as_ptr(), bb.handle.as_ptr()],
        width,
        channels,
        experts,
        selector,
    }))
}

pub(crate) struct Route<'a> {
    pub states: SmallStates<'a>,
    pub binding: RouteBinding<'a>,
    pub cache: Option<(&'a [String; 3], ResidentExperts<'a>)>,
    pub capture: Option<Vec<f32>>,
    pub ple: Option<PleRoute<'a>>,
}

// Own every pointer target through the synchronous FFI call. Cached layers
// borrow directly from `Rc<CachedRouteBindings>` without copying 13 projections.
struct RouteWork {
    attention_ptr: *const NativeProjection,
    mixers_ptr: *const NativeProjection,
    _dynamic: Option<Box<([NativeProjection; 5], [NativeProjection; 8])>>,
    cache: Option<CachedExperts>,
    chain: RouteChain,
    ple_key: Option<NativeProjection>,
    ple_value: Option<NativeProjection>,
    ple: Option<PleLayer>,
}

#[repr(C)]
struct AttentionLayer {
    states: [*mut *mut c_void; 8],
    sources: [*mut c_void; 8],
    logs: [DeltaLog; 8],
    qk_slots: [u32; 8],
    sequences: usize,
    shape: Shape,
    jobs: *const NativeProjection,
    weights: *const f32,
    weights_buf: *mut c_void,
    weight_count: usize,
    chain: *const RouteChain,
    cache: *mut CachedExperts,
    capture: *mut f32,
    ple: *const PleLayer,
    qsa: QsaShape,
    qsa_raw_states: [*mut *mut c_void; 8],
    qsa_block_states: [*mut *mut c_void; 8],
    mrope_pos: *const u32,
    qsa_blk_mrope_pos: *const u32,
    mrope_axis_lo: u64,
    mrope_axis_hi: u64,
}

#[repr(C)]
struct FinalTail {
    down: *const NativeProjection,
    up: *const NativeProjection,
    norm: *const f32,
    norm_buf: *mut c_void,
    lm_head: *const NativeProjection,
    tokens: *mut u32,
    hidden: *mut f32,
    eps: f32,
    head_last_only: bool,
    need_hidden: bool,
    completed: bool,
    head_completed: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct CachedFinalBindings {
    pub(crate) down: NativeProjection,
    pub(crate) up: NativeProjection,
    pub(crate) norm_buf: *mut c_void,
    pub(crate) lm_head: Option<NativeProjection>,
    pub(crate) channels: usize,
    pub(crate) width: usize,
}

pub(crate) enum FinalSpec<'a> {
    Cached {
        bindings: CachedFinalBindings,
        head_last_only: bool,
        need_hidden: bool,
    },
    Dynamic {
        down: Matrix<'a>,
        up: Matrix<'a>,
        norm: std::borrow::Cow<'a, [f32]>,
        norm_buf: Option<&'a super::Packed>,
        lm_head: Option<Matrix<'a>>,
        head_last_only: bool,
        need_hidden: bool,
    },
}

pub(crate) struct FinalOut {
    pub hidden: Vec<Vec<f32>>,
    pub tokens: Option<Vec<u32>>,
}

unsafe extern "C" {
    fn emlx_attention_apply(
        handle: *mut c_void, layers: *const AttentionLayer, depth: usize,
        inputs: *const *const f32, outputs: *const *mut f32, count: usize,
        slabs: *const *mut c_void, slab_count: usize,
        tail: *mut FinalTail, advanced: *mut usize, error: *mut c_char, capacity: usize,
    ) -> bool;
    fn emlx_final_mixer(
        handle: *mut c_void, tail: *mut FinalTail, inputs: *const *const f32,
        count: usize, error: *mut c_char, capacity: usize,
    ) -> bool;
    fn emlx_attention_spare(handle: *mut c_void, memory: *mut c_void) -> *mut c_void;
    fn emlx_attention_destroy(memory: *mut c_void);
    fn emlx_pool_retain(handle: *mut c_void) -> *mut c_void;
    fn emlx_pool_recycle(pool: *mut c_void, memory: *mut c_void);
    fn emlx_pool_release(pool: *mut c_void);
}

pub(crate) fn final_mixer(gpu: &Linear, spec: &FinalSpec<'_>, streams: &[&[f32]], eps: f32)
    -> Result<Option<Vec<Vec<f32>>>, String>
{
    let FinalSpec::Dynamic { down: spec_down, up: spec_up, norm: spec_norm, norm_buf: spec_norm_buf, .. } = spec else {
        return Ok(None);
    };
    if streams.is_empty() || streams.len() > MAX_ROUTED_ROWS || !eps.is_finite() || eps <= 0. {
        return Ok(None);
    }
    let channels = streams[0].len();
    if channels == 0 || !channels.is_multiple_of(4) || streams.iter().any(|x| x.len() != channels || !all_finite(x)) {
        return Ok(None);
    }
    if spec_down.packed.is_none() || spec_up.packed.is_none() || spec_norm.len() != channels
        || spec_down.width != channels || spec_up.rows != channels || spec_up.width != spec_down.rows
    {
        return Ok(None);
    }
    let width = channels / 4;
    let down = NativeProjection::matrix(spec_down)?;
    let up = NativeProjection::matrix(spec_up)?;
    let mut hidden = vec![0.0f32; streams.len() * width];
    let mut tail = FinalTail {
        down: &down,
        up: &up,
        norm: spec_norm.as_ptr(),
        norm_buf: spec_norm_buf.map_or(ptr::null_mut(), |p| p.handle.as_ptr()),
        lm_head: ptr::null(),
        tokens: ptr::null_mut(),
        hidden: hidden.as_mut_ptr(),
        eps,
        head_last_only: false,
        need_hidden: true,
        completed: false,
        head_completed: false,
    };
    let mut inputs = [ptr::null(); MAX_ROUTED_ROWS];
    for (i, x) in streams.iter().enumerate() { inputs[i] = x.as_ptr(); }
    let mut error = [0_u8; 4096];
    // SAFETY: down, up, norm, norm_buf, inputs and hidden stay live until completion.
    let ok = unsafe {
        emlx_final_mixer(gpu.handle.as_ptr(), &mut tail, inputs.as_ptr(), streams.len(),
            error.as_mut_ptr().cast(), error.len())
    };
    if !ok { return Err(metal_error(&error)); }
    if !tail.completed || !all_finite(&hidden) { return Ok(None); }
    Ok(Some(hidden.chunks_exact(width).map(|c| c.to_vec()).collect()))
}

impl State {
    #[cfg(test)]
    pub(crate) fn new(shape: Shape, weights: Vec<f32>) -> Result<Self, String> {
        Self::new_with_qsa(shape, QsaShape::default(), weights)
    }

    pub(crate) fn new_with_qsa(shape: Shape, qsa: QsaShape, weights: Vec<f32>) -> Result<Self, String> {
        let s = shape;
        if !(1..=64).contains(&s.heads) || s.nk == 0 || !s.heads.is_multiple_of(s.nk)
            || !(1..=256).contains(&s.dk) || !(1..=256).contains(&s.dv)
            || s.conv > 8 || (if s.conv == 0 { s.gate > 2 } else { s.gate > 1 }) || s.rotary > s.dk || s.rotary % 2 != 0
            || (s.conv == 0 && s.dk != s.dv) || s.pos != 0
            || !s.eps.is_finite() || s.eps <= 0. || !s.theta.is_finite() || s.theta <= 0.
        {
            return Err("invalid resident attention shape".into());
        }
        if qsa.block_topk > 0 {
            if s.conv != 0 || qsa.n_heads == 0 || qsa.n_heads > 16
                || qsa.head_dim == 0 || qsa.head_dim > 256 || qsa.compress_ratio == 0
                || qsa.block_topk > 2048 || s.rotary > qsa.head_dim
            {
                return Err("invalid resident QSA shape".into());
            }
        }
        let qsa_norms = if s.conv == 0 && qsa.block_topk > 0 { 2 * qsa.head_dim } else { 0 };
        let expected = if s.conv == 0 { 2 * s.dk + qsa_norms } else {
            (2 * s.nk * s.dk + s.heads * s.dv) * s.conv + 2 * s.heads + s.dv
        };
        if weights.len() != expected as usize || !all_finite(&weights) {
            return Err("invalid resident attention weights".into());
        }
        Ok(Self {
            shape, qsa, weights: Rc::new(weights), weights_buf: None, pool: ptr::null_mut(),
            memory: ptr::null_mut(), backup: ptr::null_mut(),
            qsa_raw_k: ptr::null_mut(), qsa_block_k: ptr::null_mut(),
            qk_slot: 0, backup_qk_slot: 0, recording: None, from_backup: false, poisoned: false, max_pos: 2048,
        })
    }

    pub(crate) fn weights_rc(&self) -> Rc<Vec<f32>> {
        self.weights.clone()
    }

    pub(crate) fn from_validated(shape: Shape, qsa: QsaShape, weights: Rc<Vec<f32>>, weights_buf: Option<Rc<super::Packed>>) -> Self {
        Self {
            shape, qsa, weights, weights_buf, pool: ptr::null_mut(),
            memory: ptr::null_mut(), backup: ptr::null_mut(),
            qsa_raw_k: ptr::null_mut(), qsa_block_k: ptr::null_mut(),
            qk_slot: 0, backup_qk_slot: 0, recording: None, from_backup: false, poisoned: false, max_pos: 2048,
        }
    }

    pub(crate) fn set_max_pos(&mut self, max_pos: usize) {
        self.max_pos = max_pos.clamp(1, (u32::MAX as usize) / 2);
    }

    pub(crate) fn set_rope_delta(&mut self, delta: i32) {
        if self.shape.conv == 0 {
            self.shape.rope_delta = delta;
        }
    }

    pub(crate) fn shape_val(&self) -> Shape { self.shape }
    pub(crate) fn qsa_val(&self) -> QsaShape { self.qsa }
    pub(crate) fn qsa_ptrs_mut(&mut self) -> (*mut *mut c_void, *mut *mut c_void) {
        (&mut self.qsa_raw_k, &mut self.qsa_block_k)
    }
    pub(crate) fn is_clean_for_prefill(&self, pos: usize, span: usize) -> bool {
        !self.poisoned
            && !self.from_backup
            && self.recording.is_none()
            && pos == self.shape.pos as usize
            && pos + span <= self.max_pos
    }
    pub(crate) fn memory_ptr(&self) -> *mut c_void { self.memory }
    pub(crate) fn memory_ptr_mut(&mut self) -> *mut *mut c_void { &mut self.memory }
    pub(crate) fn qk_slot(&self) -> u32 { self.qk_slot }
    pub(crate) fn qk_slot_ptr_mut(&mut self) -> *mut u32 { &mut self.qk_slot }
    pub(crate) fn restore_prompt_meta(&mut self, pos: usize, qk_slot: u32) {
        self.shape.pos = pos as u32;
        self.qk_slot = qk_slot;
        self.backup_qk_slot = qk_slot;
        self.from_backup = false;
        self.recording = None;
    }
    pub(crate) fn weights_slice(&self) -> &[f32] { &self.weights }
    pub(crate) fn weights_buf_ptr(&self) -> *mut c_void {
        self.weights_buf.as_ref().map_or(ptr::null_mut(), |p| p.handle.as_ptr())
    }
    pub(crate) fn bind_pool_pub(&mut self, gpu: &Linear) { self.bind_pool(gpu); }
    pub(crate) fn advance_pos(&mut self, count: usize) {
        self.shape.pos = self.shape.pos.checked_add(count as u32).expect("prefill position overflow");
    }
    pub(crate) fn poison(&mut self) { self.poisoned = true; }

    fn bind_pool(&mut self, gpu: &Linear) {
        if self.pool.is_null() {
            // SAFETY: gpu handle is live; pool is independently ref-counted.
            self.pool = unsafe { emlx_pool_retain(gpu.handle.as_ptr()) };
        }
    }

    // Reserve all destinations before switching any layer. No blit: Delta
    // reads each tap and matrix entry before replacing it, even for one token.
    pub(crate) fn save<'a>(gpu: &Linear, layers: impl Iterator<Item = &'a mut Self>, pos: usize) -> Result<bool, String> {
        let mut layers: Vec<_> = layers.collect();
        if layers.iter().any(|s| s.poisoned || s.from_backup || s.recording.is_some() || pos != s.shape.pos as usize) {
            return Err("invalid attention snapshot position".into());
        }
        if pos == 0 { return Ok(true); }
        layers.retain(|s| s.shape.conv != 0);
        for state in &mut layers {
            state.bind_pool(gpu);
            if state.backup.is_null() {
                // SAFETY: memory owns the live layer's private buffer. The
                // returned spare is a distinct retained allocation or null.
                state.backup = unsafe { emlx_attention_spare(gpu.handle.as_ptr(), state.memory) };
                if state.backup.is_null() {
                    for layer in layers {
                        // SAFETY: backup slots are idle until all are reserved.
                        unsafe { emlx_pool_recycle(layer.pool, layer.backup) };
                        layer.backup = ptr::null_mut();
                    }
                    return Ok(false);
                }
            }
        }
        for state in layers {
            std::mem::swap(&mut state.memory, &mut state.backup);
            std::mem::swap(&mut state.qk_slot, &mut state.backup_qk_slot);
            state.from_backup = true;
        }
        Ok(true)
    }

    pub(crate) fn restore(&mut self, pos: usize) {
        self.recording = None;
        if self.shape.conv != 0 {
            std::mem::swap(&mut self.memory, &mut self.backup);
            std::mem::swap(&mut self.qk_slot, &mut self.backup_qk_slot);
            if pos == 0 {
                self.qk_slot = 0;
                if !self.memory.is_null() {
                    // A previous rejected first window may have left spare storage.
                    // A null live handle requests a fresh zero-initialized state.
                    // SAFETY: the owned spare is not referenced by any command.
                    unsafe { emlx_attention_destroy(self.memory) };
                    self.memory = ptr::null_mut();
                }
            }
        }
        self.shape.pos = pos as u32;
        self.from_backup = false;
        self.poisoned = false;
    }

    pub(crate) fn step(&mut self, gpu: &Linear, matrices: &[Matrix<'_>], x: &[f32], pos: usize, offset: f32)
        -> Result<Vec<f32>, String>
    {
        self.steps(gpu, matrices, &[x], pos, offset)?.pop().ok_or("missing attention output".into())
    }

    pub(crate) fn steps(&mut self, gpu: &Linear, matrices: &[Matrix<'_>], xs: &[&[f32]], pos: usize, offset: f32)
        -> Result<Vec<Vec<f32>>, String>
    {
        let width = xs.first().ok_or("empty attention input")?.len();
        let jobs = self.projections(matrices, xs.len(), width, pos, offset)?;
        if let Some(i) = xs.iter().position(|x| x.len() != width || !all_finite(x)) {
            return Err(format!("invalid resident attention input at position {}", pos + i));
        }
        let layer = self.descriptor(gpu, &jobs, offset);
        // SAFETY: the checked jobs, weights and exclusive state outlive this call.
        let (advanced, output) = unsafe { submit(gpu, &[layer], xs, width, &[], ptr::null_mut()) }
            .inspect_err(|_| self.poisoned = true)?;
        if advanced == 0 { return Err("attention staging capacity exceeded".into()); }
        self.shape.pos += xs.len() as u32;
        if self.shape.conv > 1 {
            self.qk_slot = if self.from_backup { 0 } else { self.qk_slot ^ 1 };
        }
        self.from_backup = false;
        Ok(output)
    }

    pub(crate) fn ensure_weights_buf(&mut self, c: &Checkpoint, key: &str) -> Result<(), String> {
        if self.weights_buf.is_none() && !self.weights.is_empty() {
            if let Some(buf) = c.cached_aux_f32_buffer(key, &self.weights)? {
                self.weights_buf = Some(buf);
            }
        }
        Ok(())
    }

    fn descriptor(&mut self, gpu: &Linear, jobs: &[NativeProjection], offset: f32) -> AttentionLayer {
        self.descriptor_ptr(gpu, jobs.as_ptr(), offset)
    }

    fn descriptor_ptr(&mut self, gpu: &Linear, jobs: *const NativeProjection, offset: f32) -> AttentionLayer {
        self.bind_pool(gpu);
        if self.weights_buf.is_none() && !self.weights.is_empty() {
            let bytes = std::mem::size_of_val(self.weights.as_slice());
            // SAFETY: self.weights is a valid contiguous f32 slice.
            let raw = unsafe { std::slice::from_raw_parts(self.weights.as_ptr().cast::<u8>(), bytes) };
            self.weights_buf = gpu.pack(self.weights.len(), raw, None, bytes + 256).map(Rc::new);
        }
        let logs = [self.log(); 8];
        let mut states = [ptr::null_mut(); 8];
        let mut qsa_raw_states = [ptr::null_mut(); 8];
        let mut qsa_block_states = [ptr::null_mut(); 8];
        let mut sources = [ptr::null_mut(); 8];
        let mut qk_slots = [0u32; 8];
        if self.from_backup {
            sources[0] = self.backup;
            qk_slots[0] = self.backup_qk_slot;
        } else {
            qk_slots[0] = self.qk_slot;
        }
        states[0] = &mut self.memory;
        qsa_raw_states[0] = &mut self.qsa_raw_k;
        qsa_block_states[0] = &mut self.qsa_block_k;
        AttentionLayer {
            states, sources, logs, qk_slots, sequences: 1, shape: Shape { offset, ..self.shape }, jobs,
            weights: self.weights.as_ptr(),
            weights_buf: self.weights_buf.as_ref().map_or(ptr::null_mut(), |p| p.handle.as_ptr()),
            weight_count: self.weights.len(),
            chain: ptr::null(), cache: ptr::null_mut(), capture: ptr::null_mut(), ple: ptr::null(),
            qsa: self.qsa, qsa_raw_states, qsa_block_states,
            mrope_pos: ptr::null(),
            qsa_blk_mrope_pos: ptr::null(),
            mrope_axis_lo: 0,
            mrope_axis_hi: 0,
        }
    }

    pub(crate) const MAX_DEPTH: usize = 48;

    /// Bind consecutive layers. Only the prefix through the first
    /// miss advances. Its final post-attention residual is the host fallback.
    pub(crate) fn routed(gpu: &Linear, layers: &mut [Route<'_>], streams: &[&[f32]], pos: usize, eps: f32,
                         slabs: &[*mut c_void], final_spec: Option<FinalSpec<'_>>,
                         mrope: Option<MropeChunk<'_>>)
        -> Result<(usize, Vec<RoutedInput>, Option<FinalOut>), String>
    {
        if !(1..=MAX_ROUTED_ROWS).contains(&streams.len()) || !(1..=Self::MAX_DEPTH).contains(&layers.len()) || !eps.is_finite() || eps <= 0. {
            return Err("invalid Qwen4 routed span".into());
        }
        let channels = streams[0].len();
        let sequences = layers[0].states.len();
        if !(1..=8).contains(&sequences) || !streams.len().is_multiple_of(sequences)
            || streams.iter().any(|x| x.len() != channels || !all_finite(x)) {
            return Err("invalid Qwen4 routed inputs".into());
        }
        let span = streams.len() / sequences;
        let width = channels / 4;
        let experts = layers[0].binding.experts();
        if experts > 4096 { return Ok((0, Vec::new(), None)); }
        let n_rows = streams.len();
        let mut scratch = gpu.scratch.borrow_mut();
        if scratch.residual.len() < n_rows * channels { scratch.residual.resize(n_rows * channels, 0.); }
        if scratch.inject.len() < n_rows * 4 { scratch.inject.resize(n_rows * 4, 0.); }
        if scratch.logits.len() < n_rows * experts { scratch.logits.resize(n_rows * experts, 0.); }
        if scratch.shared.len() < n_rows { scratch.shared.resize(n_rows, 0.); }
        if scratch.outputs.len() < n_rows * width { scratch.outputs.resize(n_rows * width, 0.); }
        let slot_stride = n_rows * 9;
        let total_slots = layers.len() * slot_stride;
        if scratch.ids.len() < total_slots { scratch.ids.resize(total_slots, 0); }
        if scratch.scores.len() < total_slots { scratch.scores.resize(total_slots, 0.); }
        let mut targets = [RoutedRow {
            residual: ptr::null_mut(), inject: ptr::null_mut(),
            logits: ptr::null_mut(), shared: ptr::null_mut(), failure: 0,
        }; MAX_ROUTED_ROWS];
        let mut out_ptrs = [ptr::null_mut(); MAX_ROUTED_ROWS];
        let mut in_ptrs = [ptr::null(); MAX_ROUTED_ROWS];
        for i in 0..n_rows {
            in_ptrs[i] = streams[i].as_ptr();
            // SAFETY: scratch buffers are sized >= n_rows * stride and borrowed through FFI completion.
            unsafe {
                out_ptrs[i] = scratch.outputs.as_mut_ptr().add(i * width);
                targets[i] = RoutedRow {
                    residual: scratch.residual.as_mut_ptr().add(i * channels),
                    inject: scratch.inject.as_mut_ptr().add(i * 4),
                    logits: scratch.logits.as_mut_ptr().add(i * experts),
                    shared: scratch.shared.as_mut_ptr().add(i),
                    failure: 0,
                };
            }
        }
        let mut work = std::mem::take(&mut scratch.work);
        work.clear();
        scratch.selected.clear();
        for layer in layers.iter_mut() {
            if let Some((_, table)) = &mut layer.cache {
                table.selected_start = 0;
                table.selected_end = 0;
            }
            let selector = layer.binding.selector();
            let (attention_ptr, mixers_ptr, dynamic, norm_ptrs, norm_buf) = match &layer.binding {
                RouteBinding::Cached(b) => {
                    if b.experts != experts { break; }
                    if channels == 0 || channels % 4 != 0 || b.channels != channels || b.width != width {
                        scratch.work = work;
                        return Err("invalid Qwen4 routed mixer or gate dimensions".into());
                    }
                    let first = layer.states.iter().next().ok_or("missing routed state")?;
                    let first_shape = first.shape;
                    let max_pos = first.max_pos;
                    if layer.states.len() != sequences || layer.states.iter().any(|s| s.poisoned || s.shape != first_shape) {
                        scratch.work = work;
                        return Err("inconsistent routed attention states".into());
                    }
                    if !(1..=MAX_ROUTED_ROWS).contains(&span) || pos != first_shape.pos as usize || pos + span > max_pos {
                        scratch.work = work;
                        return Err(format!("invalid resident attention input at position {pos}"));
                    }
                    (b.attention.as_ptr(), b.mixers.as_ptr(), None, [ptr::null(); 2], b.norm_bufs)
                }
                RouteBinding::Dynamic { attention: attn_mats, attention_len, mixers, norms, norm_bufs, .. } => {
                    let attn_packed = attn_mats[..*attention_len].iter().all(|m| m.as_ref().is_some_and(|m| m.packed.is_some()));
                    if mixers[6].rows != experts || !attn_packed || mixers.iter().any(|m| m.packed.is_none()) { break; }
                    if channels == 0 || channels % 4 != 0 || norms.iter().any(|w| w.len() != channels)
                        || (mixers[6].width, mixers[7].width, mixers[7].rows) != (width, width, 1) {
                        scratch.work = work;
                        return Err("invalid Qwen4 routed mixer or gate dimensions".into());
                    }
                    for trio in mixers[..6].chunks_exact(3) {
                        if (trio[0].width, trio[0].rows) != (channels, 4) || trio[1].width != channels
                            || (trio[2].width, trio[2].rows) != (trio[1].rows, channels) {
                            scratch.work = work;
                            return Err("invalid Qwen4 hyperconnection dimensions".into());
                        }
                    }
                    let mut jobs = [NativeProjection::zeroed(); 8];
                    for (dst, m) in jobs.iter_mut().zip(mixers.iter()) {
                        *dst = NativeProjection::matrix(m)?;
                    }
                    for i in [1, 4] { jobs[i].layout.silu_scale = 0.25; }
                    let first_shape = layer.states.iter().next().ok_or("missing routed state")?.shape;
                    if layer.states.len() != sequences || layer.states.iter().any(|s| s.poisoned || s.shape != first_shape) {
                        scratch.work = work;
                        return Err("inconsistent routed attention states".into());
                    }
                    // The same input streams were validated once before the layer loop.
                    let attention = layer.states.iter().next().unwrap()
                        .projections_arr(&attn_mats[..*attention_len], span, width, pos, 1.)?;
                    let norm_buf = norm_bufs.map(|b| b.map_or(ptr::null_mut(), |p| p.handle.as_ptr()));
                    let boxed = Box::new((attention, jobs));
                    let a_ptr = boxed.0.as_ptr();
                    let m_ptr = boxed.1.as_ptr();
                    (a_ptr, m_ptr, Some(boxed), norms.each_ref().map(|w| w.as_ptr()), norm_buf)
                }
            };
            let mut hidden = 0;
            let mut moe_flags = 0u32;
            if let Some((_, table)) = &layer.cache {
                if (table.table_buf.is_none() && table.addrs.len() != experts + 1)
                    || table.hidden == 0 || table.hidden > 4_194_304
                    || selector != Some((table.k, table.normalize)) {
                    return Err("invalid resident expert table".into());
                }
                hidden = table.hidden;
                moe_flags = table.flags;
            }
            let cache = if let Some((k, normalize)) = selector {
                if experts > 256 || !(1..=8).contains(&k) || k > experts || width > 4_194_304 {
                    return Err("invalid resident expert selection".into());
                }
                Some(CachedExperts {
                    shape: [width as u32, hidden as u32, experts as u32, k as u32, u32::from(normalize), moe_flags],
                    addrs: ptr::null(), table_buf: ptr::null_mut(), resources: ptr::null(), resource_count: 0,
                    ids: ptr::null_mut(), scores: ptr::null_mut(), selected: false, completed: false,
                })
            } else { None };
            let (ple_key, ple_value, ple) = if let Some(p) = &layer.ple {
                if p.states.len() != sequences || p.pos.len() != sequences
                    || p.embed_dim == 0 || p.embeds.len() != streams.len() * p.embed_dim
                    || !all_finite(&p.embeds)
                    || p.kernel == 0 || p.ring_cap < (p.kernel - 1) * p.dilation + MAX_ROUTED_ROWS
                {
                    scratch.work = work;
                    return Err("invalid GPU PLE route descriptor".into());
                }
                let (kp, vp, nk_buf, nq_buf, nc_buf, cw_buf) = match &p.binding {
                    PleBinding::Cached(b) => (b.key_proj, b.value_proj, b.norm_key_buf, b.norm_query_buf, b.norm_conv_buf, b.conv_w_buf),
                    PleBinding::Dynamic { key_proj, value_proj, norm_key_buf, norm_query_buf, norm_conv_buf, conv_w_buf } => {
                        if key_proj.packed.is_none() || value_proj.packed.is_none()
                            || (key_proj.width, key_proj.rows) != (p.embed_dim, channels)
                            || (value_proj.width, value_proj.rows) != (p.embed_dim, width)
                        {
                            scratch.work = work;
                            return Err("invalid GPU PLE route descriptor".into());
                        }
                        (
                            NativeProjection::matrix(key_proj)?,
                            NativeProjection::matrix(value_proj)?,
                            norm_key_buf.handle.as_ptr(),
                            norm_query_buf.handle.as_ptr(),
                            norm_conv_buf.handle.as_ptr(),
                            conv_w_buf.handle.as_ptr(),
                        )
                    }
                };
                let mut pos_arr = [0u32; 8];
                pos_arr[..sequences].copy_from_slice(&p.pos);
                let pl = PleLayer {
                    states: [ptr::null_mut(); 8],
                    pos: pos_arr,
                    key_proj: ptr::null(),
                    value_proj: ptr::null(),
                    embeds: p.embeds.as_ptr(),
                    norm_key_buf: nk_buf,
                    norm_query_buf: nq_buf,
                    norm_conv_buf: nc_buf,
                    conv_w_buf: cw_buf,
                    embed_dim: p.embed_dim as u32,
                    kernel: p.kernel as u32,
                    dilation: p.dilation as u32,
                    ring_cap: p.ring_cap as u32,
                    eps,
                };
                (Some(kp), Some(vp), Some(pl))
            } else {
                (None, None, None)
            };
            let chain = RouteChain {
                jobs: ptr::null(),
                norm: norm_ptrs,
                norm_buf,
                rows: targets.as_mut_ptr(),
                eps,
            };
            work.push(RouteWork { attention_ptr, mixers_ptr, _dynamic: dynamic, cache, chain, ple_key, ple_value, ple });
            if layer.cache.is_none() { break; }
        }
        if work.is_empty() { scratch.work = work; return Ok((0, Vec::new(), None)); }
        let mut descriptors = std::mem::take(&mut scratch.descriptors);
        descriptors.clear();
        for (li, (layer, slot)) in layers.iter_mut().zip(&mut work).enumerate() {
            let (first, peers) = layer.states.split_first_mut().ok_or("missing routed state")?;
            let mut item = first.descriptor_ptr(gpu, slot.attention_ptr, 1.);
            item.sequences = sequences;
            for (i, state) in peers.enumerate() {
                state.bind_pool(gpu);
                item.logs[i + 1] = state.log();
                item.states[i + 1] = &mut state.memory;
                item.qsa_raw_states[i + 1] = &mut state.qsa_raw_k;
                item.qsa_block_states[i + 1] = &mut state.qsa_block_k;
                if state.from_backup {
                    item.sources[i + 1] = state.backup;
                    item.qk_slots[i + 1] = state.backup_qk_slot;
                } else {
                    item.qk_slots[i + 1] = state.qk_slot;
                }
            }
            slot.chain.jobs = slot.mixers_ptr;
            item.chain = &slot.chain;
            if let Some(cache) = &mut slot.cache {
                // Selectors without a resident table have hidden=0 and read no planes.
                if let Some((_, table)) = layer.cache.as_ref() {
                    cache.addrs = if table.addrs.is_empty() { ptr::null() } else { table.addrs.as_flattened().as_ptr() };
                    cache.table_buf = table.table_buf.as_ref().map_or(ptr::null_mut(), |p| p.handle.as_ptr());
                    cache.resources = table.resources.as_ptr();
                    cache.resource_count = table.resources.len();
                }
                // SAFETY: scratch.ids/scores have >= layers.len() * slot_stride entries.
                unsafe {
                    cache.ids = scratch.ids.as_mut_ptr().add(li * slot_stride);
                    cache.scores = scratch.scores.as_mut_ptr().add(li * slot_stride);
                }
                item.cache = cache;
            }
            if let Some(buf) = &mut layer.capture {
                buf.resize(streams.len() * width, 0.);
                item.capture = buf.as_mut_ptr();
            }
            if let (Some(ple_route), Some(ple_native), Some(kp), Some(vp)) =
                (&mut layer.ple, &mut slot.ple, &slot.ple_key, &slot.ple_value)
            {
                for (r, state) in ple_route.states.iter_mut().enumerate() {
                    state.bind_pool(gpu);
                    ple_native.states[r] = state.ptr_mut();
                }
                ple_native.key_proj = kp as *const NativeProjection;
                ple_native.value_proj = vp as *const NativeProjection;
                item.ple = ple_native as *const PleLayer;
            }
            if item.shape.conv == 0 {
                if let Some(mc) = mrope {
                    if sequences == 1 && mc.pos.len() >= span * 3 {
                        item.mrope_pos = mc.pos.as_ptr();
                        item.qsa_blk_mrope_pos = mc.qsa_blk_pos.map_or(ptr::null(), |b| b.as_ptr());
                        item.mrope_axis_lo = mc.axis_bits[0];
                        item.mrope_axis_hi = mc.axis_bits[1];
                    }
                }
            }
            descriptors.push(item);
        }
        // Prepare optional fused final mixer (+ optional greedy lm_head) when
        // every layer in this span is bound and final weights are GPU-packed.
        let tail_down;
        let tail_up;
        let mut tail_head = None;
        let mut tail_tokens = [0u32; MAX_ROUTED_ROWS];
        let mut tail_head_count = 0usize;
        let mut tail_storage = None;
        let mut tail_need_hidden = true;
        if work.len() == layers.len() {
            match final_spec.as_ref() {
                Some(FinalSpec::Cached { bindings: b, head_last_only, need_hidden })
                    if b.channels == channels && b.width == width =>
                {
                    tail_down = b.down;
                    tail_up = b.up;
                    let hidden_len = streams.len() * width;
                    if scratch.tail_hidden.len() < hidden_len {
                        scratch.tail_hidden.resize(hidden_len, 0.);
                    }
                    if let Some(head_np) = b.lm_head {
                        tail_head = Some(head_np);
                        tail_head_count = if *head_last_only { sequences } else { streams.len() };
                    }
                    tail_need_hidden = *need_hidden || tail_head.is_none();
                    tail_storage = Some(FinalTail {
                        down: &tail_down,
                        up: &tail_up,
                        norm: ptr::null(),
                        norm_buf: b.norm_buf,
                        lm_head: tail_head.as_ref().map_or(ptr::null(), |p| p as *const _),
                        tokens: if tail_head.is_some() { tail_tokens.as_mut_ptr() } else { ptr::null_mut() },
                        hidden: scratch.tail_hidden.as_mut_ptr(),
                        eps,
                        head_last_only: *head_last_only,
                        need_hidden: tail_need_hidden,
                        completed: false,
                        head_completed: false,
                    });
                }
                Some(FinalSpec::Dynamic { down, up, norm, norm_buf, lm_head, head_last_only, need_hidden })
                    if down.packed.is_some() && up.packed.is_some()
                        && norm.len() == channels && down.width == channels
                        && up.rows == channels && up.width == down.rows =>
                {
                    tail_down = NativeProjection::matrix(down)?;
                    tail_up = NativeProjection::matrix(up)?;
                    let hidden_len = streams.len() * width;
                    if scratch.tail_hidden.len() < hidden_len {
                        scratch.tail_hidden.resize(hidden_len, 0.);
                    }
                    if let Some(m) = lm_head.as_ref() {
                        if m.packed.is_some() && m.width == width && m.rows > 0 && m.rows <= 4_194_304 {
                            tail_head = Some(NativeProjection::matrix(m)?);
                            tail_head_count = if *head_last_only { sequences } else { streams.len() };
                        }
                    }
                    tail_need_hidden = *need_hidden || tail_head.is_none();
                    tail_storage = Some(FinalTail {
                        down: &tail_down,
                        up: &tail_up,
                        norm: norm.as_ptr(),
                        norm_buf: norm_buf.map_or(ptr::null_mut(), |p| p.handle.as_ptr()),
                        lm_head: tail_head.as_ref().map_or(ptr::null(), |p| p as *const _),
                        tokens: if tail_head.is_some() { tail_tokens.as_mut_ptr() } else { ptr::null_mut() },
                        hidden: scratch.tail_hidden.as_mut_ptr(),
                        eps,
                        head_last_only: *head_last_only,
                        need_hidden: tail_need_hidden,
                        completed: false,
                        head_completed: false,
                    });
                }
                _ => {}
            }
        }
        let tail_ptr = tail_storage.as_mut().map_or(ptr::null_mut(), |t| t as *mut FinalTail);
        if scratch.error_buf.len() < 4096 { scratch.error_buf.resize(4096, 0); }
        scratch.error_buf[0] = 0;
        // SAFETY: work, targets, scratch buffers, optional tail_storage/projections and
        // borrowed route tables remain fixed through synchronous FFI completion.
        let mut advanced = 0;
        let ok = unsafe {
            emlx_attention_apply(gpu.handle.as_ptr(), descriptors.as_ptr(), descriptors.len(),
                in_ptrs.as_ptr(), out_ptrs.as_ptr(), n_rows, slabs.as_ptr(), slabs.len(),
                tail_ptr, &mut advanced, scratch.error_buf.as_mut_ptr().cast(), scratch.error_buf.len())
        };
        let n_desc = descriptors.len();
        descriptors.clear();
        scratch.descriptors = descriptors;
        if !ok {
            work.clear();
            scratch.work = work;
            for layer in &mut layers[..n_desc] {
                for state in layer.states.iter_mut() { state.poisoned = true; }
            }
            return Err(metal_error(&scratch.error_buf));
        }
        if advanced > n_desc { work.clear(); scratch.work = work; return Err("invalid attention prefix".into()); }
        if advanced == 0 { work.clear(); scratch.work = work; return Ok((0, Vec::new(), None)); }
        let complete = work[advanced - 1].cache.as_ref().is_some_and(|cache| cache.completed);
        let fused_done = complete && advanced == layers.len()
            && tail_storage.as_ref().is_some_and(|t| t.completed);
        let mut rows: Vec<RoutedInput> = if fused_done {
            (0..n_rows).map(|_| RoutedInput {
                complete: true, failure: None, residual: Vec::new(), x: Vec::new(),
                inject: [0.; 4], logits: Vec::new(), shared: 0., selection: None,
            }).collect()
        } else {
            (0..n_rows).map(|i| {
                let mut inject = [0.; 4];
                inject.copy_from_slice(&scratch.inject[i * 4..(i + 1) * 4]);
                RoutedInput {
                    complete,
                    failure: None,
                    residual: scratch.residual[i * channels..(i + 1) * channels].to_vec(),
                    x: if complete { Vec::new() } else { scratch.outputs[i * width..(i + 1) * width].to_vec() },
                    inject,
                    logits: if complete { Vec::new() } else { scratch.logits[i * experts..(i + 1) * experts].to_vec() },
                    shared: if complete { 0. } else { scratch.shared[i] },
                    selection: None,
                }
            }).collect()
        };
        // Validate host-selected gates as well as native flags before queuing
        // *any* fallback row. One bad token invalidates that entire history.
        if fused_done {
            for (group, flags) in rows.chunks_mut(span).zip(targets[..n_rows].chunks(span)) {
                let error = match flags.iter().find(|f| f.failure != 0) {
                    Some(bad) if bad.failure == 1 => "non-finite attention projection or mixer",
                    Some(_) => "non-finite resident expert projection or router",
                    None => continue,
                };
                for row in group { row.failure = Some(error); }
            }
        } else {
            for (group, flags) in rows.chunks_mut(span).zip(targets[..n_rows].chunks(span)) {
                let error = match flags.iter().find(|f| f.failure != 0) {
                    Some(bad) if bad.failure == 1 => "non-finite attention projection or mixer",
                    Some(_) => "non-finite resident expert projection or router",
                    None if group.iter().any(|row| !row.shared.is_finite() ||
                        !row.logits.iter().chain(&row.inject).chain(&row.residual).chain(&row.x).all(|v| v.is_finite()))
                        => "non-finite Qwen4 residual or router projection",
                    None => continue,
                };
                for row in group { row.failure = Some(error); }
            }
        }
        {
            let RoutedScratch { ids: ref scratch_ids, scores: ref scratch_scores, selected: ref mut scratch_selected, .. } = *scratch;
            for (li, (layer, slot)) in layers.iter_mut().zip(work.iter()).take(advanced).enumerate() {
                for (state, group) in layer.states.iter_mut().zip(rows.chunks(span)) {
                    state.shape.pos += span as u32;
                    if state.shape.conv > 1 {
                        state.qk_slot = if state.from_backup { 0 } else { state.qk_slot ^ 1 };
                    }
                    state.from_backup = false;
                    state.poisoned = group[0].failure.is_some();
                }
                let Some(native) = slot.cache.as_ref().filter(|c| c.selected) else { continue };
                let stride = native.shape[3] as usize + 1;
                let ids_slice = &scratch_ids[li * slot_stride..li * slot_stride + n_rows * stride];
                let scores_slice = &scratch_scores[li * slot_stride..li * slot_stride + n_rows * stride];
                for ((row, group), scores) in rows.iter_mut().zip(ids_slice.chunks_exact(stride)).zip(scores_slice.chunks_exact(stride)) {
                    if row.failure.is_some() { continue; }
                    if group[0] as usize != experts || group[1..].iter().any(|&id| id as usize >= experts) {
                        work.clear();
                        scratch.work = work;
                        return Err("invalid resident selection".into());
                    }
                    if native.completed {
                        let (_, table) = layer.cache.as_mut().ok_or("missing resident table")?;
                        let chosen = &group[1..];
                        if table.selected_end == table.selected_start {
                            table.selected_start = scratch_selected.len();
                        }
                        scratch_selected.extend_from_slice(chosen);
                        table.selected_end = scratch_selected.len();
                    } else {
                        if !scores.iter().all(|v| v.is_finite()) {
                            work.clear();
                            scratch.work = work;
                            return Err("invalid resident scores".into());
                        }
                        row.shared = scores[0];
                        row.selection = Some(group[1..].iter().zip(&scores[1..]).map(|(&id, &p)| (id as usize, p)).collect());
                    }
                }
            }
        }
        work.clear();
        scratch.work = work;
        let final_out = tail_storage.and_then(|t| {
            if !t.completed || advanced != layers.len() || rows.iter().any(|r| r.failure.is_some()) {
                return None;
            }
            if t.head_completed && !tail_need_hidden {
                return Some(FinalOut { hidden: Vec::new(), tokens: Some(tail_tokens[..tail_head_count].to_vec()) });
            }
            let th = &scratch.tail_hidden[..streams.len() * width];
            if !all_finite(th) {
                return None;
            }
            let hidden = th.chunks_exact(width).map(|c| c.to_vec()).collect();
            let tokens = t.head_completed.then(|| tail_tokens[..tail_head_count].to_vec());
            Some(FinalOut { hidden, tokens })
        });
        Ok((advanced, rows, final_out))
    }

    fn projections_arr(&self, matrices: &[Option<Matrix<'_>>], span: usize, width: usize, pos: usize, offset: f32)
        -> Result<[NativeProjection; 5], String>
    {
        let s = &self.shape;
        let qsa = self.qsa;
        if self.poisoned { return Err("invalid resident state after failed submission".into()); }
        if !(1..=MAX_ROUTED_ROWS).contains(&span) || pos != s.pos as usize || pos + span > self.max_pos || !offset.is_finite() {
            return Err(format!("invalid resident attention input at position {pos}"));
        }
        let k = (s.nk * s.dk) as usize;
        let v = (s.heads * s.dv) as usize;
        let heads = s.heads as usize;
        let has_qsa = s.conv == 0 && qsa.block_topk > 0;
        let expected: &[usize] = if s.conv == 0 { &[2 * v, k, k] } else { &[2 * k + v, v, heads, heads] };
        if matrices.len() != expected.len() + 1 + usize::from(has_qsa) {
            return Err("invalid attention projection count".into());
        }
        let mut jobs = [NativeProjection::zeroed(); 5];
        for (i, m) in matrices.iter().enumerate() {
            let m = m.as_ref().ok_or("missing attention projection")?;
            let (rows, cols) = if has_qsa && i == 4 {
                (((qsa.n_heads + 1) * qsa.head_dim) as usize, width)
            } else {
                match expected.get(i) {
                    Some(&rows) => (rows, width),
                    None => (width, v),
                }
            };
            if (m.rows, m.width) != (rows, cols) {
                return Err(format!("invalid attention projection {i}, expected [{rows}, {cols}]"));
            }
            jobs[i] = NativeProjection::matrix(m)?;
        }
        Ok(jobs)
    }

    fn projections(&self, matrices: &[Matrix<'_>], span: usize, width: usize, pos: usize, offset: f32)
        -> Result<Vec<NativeProjection>, String>
    {
        let s = &self.shape;
        let qsa = self.qsa;
        if self.poisoned { return Err("invalid resident state after failed submission".into()); }
        if !(1..=MAX_ROUTED_ROWS).contains(&span) || pos != s.pos as usize || pos + span > self.max_pos || !offset.is_finite() {
            return Err(format!("invalid resident attention input at position {pos}"));
        }
        let k = (s.nk * s.dk) as usize;
        let v = (s.heads * s.dv) as usize;
        let heads = s.heads as usize;
        let has_qsa = s.conv == 0 && qsa.block_topk > 0;
        let expected: &[usize] = if s.conv == 0 { &[2 * v, k, k] } else { &[2 * k + v, v, heads, heads] };
        if matrices.len() != expected.len() + 1 + usize::from(has_qsa) {
            return Err("invalid attention projection count".into());
        }
        let mut jobs = Vec::with_capacity(matrices.len());
        for (i, m) in matrices.iter().enumerate() {
            let (rows, cols) = if has_qsa && i == 4 {
                (((qsa.n_heads + 1) * qsa.head_dim) as usize, width)
            } else {
                match expected.get(i) {
                    Some(&rows) => (rows, width),
                    None => (width, v),
                }
            };
            if (m.rows, m.width) != (rows, cols) {
                return Err(format!("invalid attention projection {i}, expected [{rows}, {cols}]"));
            }
            jobs.push(NativeProjection::matrix(m)?);
        }
        Ok(jobs)
    }
}

// SAFETY: descriptors must come from the checked builders above; each
// borrowed allocation and memory slot must remain live until submission ends.
unsafe fn submit(gpu: &Linear, layers: &[AttentionLayer], xs: &[&[f32]], width: usize,
                 slabs: &[*mut c_void], tail: *mut FinalTail)
    -> Result<(usize, Vec<Vec<f32>>), String>
{
        let mut output = vec![vec![0.; width]; xs.len()];
        let mut inputs = [ptr::null(); MAX_ROUTED_ROWS];
        let mut outputs = [ptr::null_mut(); MAX_ROUTED_ROWS];
        for i in 0..xs.len() {
            inputs[i] = xs[i].as_ptr();
            outputs[i] = output[i].as_mut_ptr();
        }
        let mut error = [0_u8; 4096];
        let mut advanced = 0;
        // SAFETY: inputs span width floats (4 * width for routed residuals),
        // outputs are distinct, and the synchronous call owns private state.
        // routed() keeps all layer descriptors, norm slices and disjoint output
        // pointers live, and checks their dimensions before this call. The
        // optional cache borrows expert slab and shared handles through completion.
        let ok = unsafe {
            emlx_attention_apply(gpu.handle.as_ptr(), layers.as_ptr(), layers.len(), inputs.as_ptr(),
                outputs.as_ptr(), xs.len(), slabs.as_ptr(), slabs.len(), tail, &mut advanced,
                error.as_mut_ptr().cast(), error.len())
        };
        if !ok { return Err(metal_error(&error)); }
        if advanced > layers.len() { return Err("invalid attention prefix".into()); }
        if layers[0].chain.is_null() && !output.iter().flatten().all(|v| v.is_finite()) {
            return Err("non-finite attention output".into());
        }
        Ok((advanced, output))
}

impl Drop for State {
    fn drop(&mut self) {
        for memory in [self.memory, self.backup, self.qsa_raw_k, self.qsa_block_k] {
            // SAFETY: each non-null slot owns one distinct retained private buffer.
            if !memory.is_null() { unsafe { emlx_pool_recycle(self.pool, memory) }; }
        }
        if !self.pool.is_null() { unsafe { emlx_pool_release(self.pool) }; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::Dtype;

    fn scalar_chain(conv: u32) -> State {
        State::new(Shape {
            nk: 1, heads: 1, dk: 1, dv: 1, conv, gate: 1, rotary: 0,
            pos: 0, eps: 1e-6, theta: 10000., offset: 0., rope_delta: 0,
        }, vec![1.; if conv == 0 { 2 } else { 6 }]).unwrap()
    }

    fn column(data: &[u8]) -> Matrix<'_> {
        Matrix { width: 1, rows: data.len() / 4, dtype: Dtype::F32, data, affine: None, packed: None, quant: None, native_quant: None }
    }

    #[test]
    fn four_row_delta_span_matches_independent_rows_and_shifted_taps() {
        let gpu = Linear::new().unwrap();
        let run = |dv: usize, conv: usize, span: usize| {
            // Repeat one value channel per head: RMS and the selected output
            // are unchanged. A leading zero tap exercises generic convolution.
            let channels = 256 + 2 * dv;
            let taps = [0., -0.5, 0.125, 0.75, 1.];
            let mut weights = taps[5 - conv..].repeat(channels);
            weights.extend([0.75, -0.25, 0.5, 0.125]);
            weights.extend(vec![1.; dv]);
            let mut state = State::new(Shape {
                nk: 1, heads: 2, dk: 128, dv: dv as u32, conv: conv as u32, gate: 0,
                rotary: 0, pos: 0, eps: 1e-6, theta: 1., offset: 0., rope_delta: 0,
            }, weights).unwrap();
            let encode = |v: Vec<f32>| v.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
            let mut qkv: Vec<_> = (0..256).map(|i| (i as f32 * 0.081).cos()).collect();
            qkv.extend(vec![0.4; dv]);
            qkv.extend(vec![-0.7; dv]);
            let qkv = encode(qkv);
            let z = encode(vec![0.6; 2 * dv]);
            let b = encode(vec![-0.5, 0.3]);
            let mut out = vec![0.; 2 * dv];
            out[0] = 1.;
            out[2 * dv - 1] = -0.25;
            let out = encode(out);
            let jobs = [column(&qkv), column(&z), column(&b), column(&b),
                Matrix { width: 2 * dv, rows: 1, ..column(&out) }];
            let inputs = [[1.], [-0.5], [0.2], [0.6], [1.5], [-2.], [1.], [3.], [-1.]];
            let xs = inputs.each_ref().map(|x| x.as_slice());
            let mut result = Vec::new();
            for chunk in xs.chunks(span) {
                result.extend(state.steps(&gpu, &jobs, chunk, result.len(), 0.).unwrap());
            }
            result
        };
        let expected = run(1, 5, 1);
        assert!(expected.iter().any(|row| row[0].abs() > 0.1));
        assert_eq!(run(4, 4, 8), expected);
        assert_eq!(run(128, 4, 1), expected);
        assert_eq!(run(128, 4, 2), expected);
        assert_eq!(run(128, 4, 3), expected);
        assert_eq!(run(128, 4, 8), expected);
    }

    #[test]
    fn packed_attention_output_preserves_every_lane_and_tail() {
        use crate::linear::Affine;
        let gpu = Linear::new().unwrap();
        let (width, values) = (1024, 256);
        let codes: Vec<_> = (0..width * values / 2).map(|i| (i * 13 + i / 37) as u8).collect();
        let scales = 0x3c00_u16.to_le_bytes().repeat(width * values / 64);
        let biases = 0xbd60_u16.to_le_bytes().repeat(width * values / 64);
        let affine = Some(Affine { bits: 4, group: 64, dtype: Dtype::BF16, scales: &scales, biases: &biases });
        let packed = gpu.pack(values, &codes, affine, 1 << 20).unwrap();
        let inputs: Vec<Vec<_>> = (0..11).map(|t| (0..width)
            .map(|j| ((j + t * 7) as f32 * 0.49).sin()).collect()).collect();
        let xs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        for conv in [0, 1] {
            let rows = if conv == 0 { vec![512, 128, 128] } else { vec![512, 256, 2, 2] };
            let data: Vec<u8> = (0..512 * width).flat_map(|i| ((i * 31 + i / 13) as f32).sin().to_le_bytes()).collect();
            let run = |batch, binding| {
                let mut state = State::new(Shape {
                    nk: 1, heads: 2, dk: 128, dv: 128, conv, gate: 1, rotary: 0,
                    pos: 0, eps: 1e-6, theta: 10000., offset: 0., rope_delta: 0,
                }, vec![0.1; if conv == 0 { 256 } else { 644 }]).unwrap();
                let mut jobs: Vec<_> = rows.iter().map(|&rows| Matrix {
                    width, rows, ..column(&data[..rows * width * 4])
                }).collect();
                jobs.push(Matrix { width: values, rows: width, dtype: Dtype::U32, data: &codes, affine, packed: binding, quant: None, native_quant: None });
                let mut out = Vec::new();
                for chunk in xs.chunks(batch) {
                    out.extend(state.steps(&gpu, &jobs, chunk, out.len(), 0.).unwrap());
                }
                out
            };
            let expected = run(1, None);
            assert_ne!(expected[0], expected[1]);
            for n in [4, 6, 8, 11] {
                assert!(run(n, Some(&packed)) == expected, "conv={conv} span={n}");
            }
        }
    }

    #[test]
    fn delta_repair_matches_serial_after_split_windows_and_log_budget_miss() {
        let gpu = Linear::new().unwrap();
        for (dk, dv, conv) in [(128, 128, 4), (37, 5, 6), (64, 4, 1)] {
            let (nk, heads) = (2, 4);
            let channels = 2 * nk * dk + heads * dv;
            let data = |len: u32, freq: f32| (0..len).map(|i| (i as f32 * freq + 0.3).sin()).collect::<Vec<_>>();
            let make = || State::new(Shape {
                nk, heads, dk, dv, conv, gate: 0, rotary: 0, pos: 0, eps: 1e-6, theta: 1., offset: 0., rope_delta: 0,
            }, data(channels * conv + 2 * heads + dv, 0.31)).unwrap();
            let (mut candidate, mut serial) = (make(), make());
            let bytes = |n, f| data(n, f).into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
            let qkv = bytes(channels, 0.4);
            let z = bytes(heads * dv, 0.7);
            let a = bytes(heads, 0.25);
            let out = bytes(heads * dv, 0.19);
            let jobs = [column(&qkv), column(&z), column(&a), column(&a),
                Matrix { width: (heads * dv) as usize, rows: 1, ..column(&out) }];
            let inputs = [[1.], [-0.5], [0.2], [0.6], [1.5], [-2.], [1.], [3.], [-1.]];
            let xs = inputs.each_ref().map(|x| x.as_slice());
            let mut start = 0;
            for keep in [1, 3, 5, 8, 2, 9] {
                let span = xs.len();
                assert!(State::save(&gpu, std::iter::once(&mut candidate), start).unwrap());
                let budget = if keep == 2 { 1 } else { 1 << 20 };
                let recorded = State::record(&gpu, std::iter::once(&mut candidate), start, span, budget, None);
                assert_eq!(recorded, keep != 2);
                for (i, chunk) in xs.chunks(4).enumerate() {
                    candidate.steps(&gpu, &jobs, chunk, start + 4 * i, 0.).unwrap();
                }
                if recorded {
                    State::accept(&gpu, std::iter::once(&mut candidate), start, span, keep).unwrap();
                } else {
                    candidate.restore(start);
                    candidate.steps(&gpu, &jobs, &xs[..keep], start, 0.).unwrap();
                }
                for (i, &x) in xs[..keep].iter().enumerate() {
                    serial.step(&gpu, &jobs, x, start + i, 0.).unwrap();
                }
                start += keep;
                for x in [[-0.8], [0.13], [1.6]] {
                    assert_eq!(candidate.step(&gpu, &jobs, &x, start, 0.).unwrap(),
                               serial.step(&gpu, &jobs, &x, start, 0.).unwrap(), "dk={dk} keep={keep} pos={start}");
                    start += 1;
                }
            }
        }
    }

    #[test]
    fn unavailable_delta_spare_leaves_every_live_layer_unchanged() {
        let gpu = Linear::new().unwrap();
        let one = 1_f32.to_le_bytes();
        let qkv = [one; 3].concat();
        let jobs = [column(&qkv), column(&one), column(&one), column(&one), column(&one)];
        let mut live = scalar_chain(1);
        let mut reference = scalar_chain(1);
        for state in [&mut live, &mut reference] { state.step(&gpu, &jobs, &[1.], 0, 0.).unwrap(); }
        let original = live.memory;
        // A nil Metal source makes the second reservation return nil without
        // exhausting real device memory. The first spare must be released.
        let mut unavailable = scalar_chain(1);
        unavailable.shape.pos = 1;
        assert!(!State::save(&gpu, [&mut live, &mut unavailable].into_iter(), 1).unwrap());
        assert_eq!(live.memory, original);
        assert!(live.backup.is_null() && !live.from_backup);
        assert_eq!(live.step(&gpu, &jobs, &[-1.], 1, 0.).unwrap(), reference.step(&gpu, &jobs, &[-1.], 1, 0.).unwrap());
    }

    #[test]
    fn failed_recurrent_submission_cannot_replay_an_advanced_history() {
        let gpu = Linear::new().unwrap();
        let one = 1_f32.to_le_bytes();
        let huge = f32::MAX.to_le_bytes();
        let qkv = [one; 3].concat();
        let jobs = [column(&qkv), column(&one), column(&huge), column(&one), column(&one)];
        let mut state = scalar_chain(1);
        state.step(&gpu, &jobs, &[0.], 0, 0.).unwrap();
        assert!(state.step(&gpu, &jobs, &[2.], 1, 0.).unwrap_err().contains("non-finite"));
        let waits = gpu.waits();
        assert!(state.step(&gpu, &jobs, &[0.], 1, 0.).is_err());
        assert_eq!(gpu.waits(), waits);
    }

    #[test]
    fn resident_gates_cannot_hide_projection_overflow() {
        let gpu = Linear::new().unwrap();
        let one = 1_f32.to_le_bytes();
        let huge = f32::MAX.to_le_bytes();
        let q = [one, huge].concat();
        let qkv = [one; 3].concat();
        for (conv, projections) in [
            (0, vec![column(&q), column(&one), column(&one), column(&one)]),
            (1, vec![column(&qkv), column(&one), column(&huge), column(&one), column(&one)]),
        ] {
            let before = gpu.waits();
            let error = scalar_chain(conv).step(&gpu, &projections, &[2.], 0, 0.).unwrap_err();
            assert!(error.contains("non-finite"), "{error}");
            assert_eq!(gpu.waits() - before, 1);
            let error = scalar_chain(conv).steps(&gpu, &projections, &[&[0.], &[2.]], 0, 0.).unwrap_err();
            assert!(error.contains("non-finite"), "{error}");
            assert_eq!(gpu.waits() - before, 2);
        }
    }

    #[test]
    fn resident_gqa_rejects_bad_inputs_before_dispatch_and_accepts_last_position() {
        let gpu = Linear::new().unwrap();
        let mut state = scalar_chain(0);
        let one = 1_f32.to_le_bytes();
        let q = [one, 0_f32.to_le_bytes()].concat();
        let jobs = [column(&q), column(&one), column(&one), column(&one)];
        assert!(state.step(&gpu, &jobs[..3], &[1.], 0, 0.).is_err());
        assert!(state.step(&gpu, &jobs, &[1., 1.], 0, 0.).is_err());
        assert!(state.step(&gpu, &jobs, &[f32::NAN], 0, 0.).is_err());
        assert!(state.step(&gpu, &jobs, &[1.], 1, 0.).is_err());
        assert!(state.steps(&gpu, &jobs, &[], 0, 0.).is_err());
        assert!(state.steps(&gpu, &jobs, &[&[1.][..]; MAX_ROUTED_ROWS + 1], 0, 0.).is_err());
        assert!(state.steps(&gpu, &jobs, &[&[1.], &[1., 2.]], 0, 0.).is_err());
        assert!(state.steps(&gpu, &jobs, &[&[1.], &[f32::NAN]], 0, 0.).is_err());
        assert_eq!(gpu.waits(), 0);
        for pos in 0..2048 {
            if pos == 2047 { assert!(state.steps(&gpu, &jobs, &[&[1.][..]; 2], pos, 0.).is_err()); }
            let out = state.step(&gpu, &jobs, &[1.], pos, 0.).unwrap();
            assert!((out[0] - 0.5).abs() < 5e-5, "position {pos}: {out:?}");
        }
        assert!(state.step(&gpu, &jobs, &[1.], 2048, 0.).is_err());
        assert_eq!(gpu.waits(), 2048);
    }

    #[test]
    fn resident_gqa_flash_matches_exact_attention_past_2048() {
        let gpu = Linear::new().unwrap();
        let (nk, heads, dk, rotary, eps, theta) = (1usize, 2usize, 4usize, 2usize, 1e-6f32, 10000.0f32);
        let qk_norm = vec![1.0f32; 2 * dk];
        let mut state = State::new(
            Shape {
                nk: nk as u32, heads: heads as u32, dk: dk as u32, dv: dk as u32,
                conv: 0, gate: 1, rotary: rotary as u32, pos: 0, eps, theta, offset: 0.0, rope_delta: 0,
            },
            qk_norm,
        ).unwrap();
        state.set_max_pos(4096);

        // Width = 4, Q+gate = 16x4, K = 4x4, V = 4x4, O = 4x8 (simple deterministic weights).
        let q_w: Vec<f32> = (0..16 * 4).map(|i| ((i % 7) as f32 - 3.0) * 0.15).collect();
        let k_w: Vec<f32> = (0..4 * 4).map(|i| ((i % 5) as f32 - 2.0) * 0.2).collect();
        let v_w: Vec<f32> = (0..4 * 4).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let o_w: Vec<f32> = (0..4 * 8).map(|i| ((i % 9) as f32 - 4.0) * 0.12).collect();
        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let (qb, kb, vb, ob) = (to_bytes(&q_w), to_bytes(&k_w), to_bytes(&v_w), to_bytes(&o_w));
        fn mat(rows: usize, width: usize, data: &[u8]) -> Matrix<'_> {
            Matrix { rows, width, dtype: Dtype::F32, data, affine: None, packed: None, quant: None, native_quant: None }
        }
        let jobs = [mat(16, 4, &qb), mat(4, 4, &kb), mat(4, 4, &vb), mat(4, 8, &ob)];

        let matvec = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
            (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum()).collect()
        };
        let rms_rope = |src: &[f32], pos: usize| -> Vec<f32> {
            let ss: f32 = src.iter().map(|v| v * v).sum::<f32>() / dk as f32;
            let sc = (ss + eps).sqrt().recip();
            let mut out: Vec<f32> = src.iter().map(|&v| v * sc).collect();
            let pairs = rotary / 2;
            for i in 0..pairs {
                let angle = pos as f32 * theta.powf(-(i as f32) / pairs as f32);
                let (sn, cs) = angle.sin_cos();
                let (a, b) = (out[i], out[i + pairs]);
                out[i] = a * cs - b * sn;
                out[i + pairs] = b * cs + a * sn;
            }
            out
        };

        let total = 2112usize; // 2112 > 2048 -> exercises 8+ tiles of gqa_flash + partial tail!
        let xs: Vec<[f32; 4]> = (0..total).map(|t| {
            let f = t as f32;
            [(f * 0.013).sin(), (f * 0.029).cos(), ((t % 17) as f32 - 8.0) * 0.1, 0.5]
        }).collect();

        // Maintain CPU KV cache to verify the post-2048 gqa_flash outputs against exact math.
        let mut cpu_k: Vec<Vec<f32>> = Vec::with_capacity(total);
        let mut cpu_v: Vec<Vec<f32>> = Vec::with_capacity(total);
        for t in 0..total {
            cpu_k.push(rms_rope(&matvec(&k_w, 4, 4, &xs[t]), t));
            cpu_v.push(matvec(&v_w, 4, 4, &xs[t]));
        }

        let mut pos = 0;
        while pos < total {
            let end = (pos + 16).min(total);
            let refs: Vec<&[f32]> = xs[pos..end].iter().map(|x| x.as_slice()).collect();
            let outs = state.steps(&gpu, &jobs, &refs, pos, 0.0).unwrap();
            if end > 2047 {
                // Verify both boundary (2047) and gqa_flash tiles (2048..2112).
                for (j, actual) in outs.iter().enumerate() {
                    let t = pos + j;
                    if t < 2047 { continue; }
                    let qg = matvec(&q_w, 16, 4, &xs[t]);
                    let mut attn = vec![0.0f32; heads * dk];
                    let inv_sqrt_dk = (dk as f32).sqrt().recip();
                    for h in 0..heads {
                        let qh = rms_rope(&qg[2 * h * dk..(2 * h + 1) * dk], t);
                        let gate = &qg[(2 * h + 1) * dk..(2 * h + 2) * dk];
                        let mut scores = Vec::with_capacity(t + 1);
                        let mut max_s = f32::NEG_INFINITY;
                        for s_idx in 0..=t {
                            let dot: f32 = (0..dk).map(|d| qh[d] * cpu_k[s_idx][d]).sum();
                            let sc = dot * inv_sqrt_dk;
                            max_s = max_s.max(sc);
                            scores.push(sc);
                        }
                        let mut denom = 0.0f32;
                        for sc in &mut scores {
                            *sc = (*sc - max_s).exp();
                            denom += *sc;
                        }
                        for d in 0..dk {
                            let mix: f32 = (0..=t).map(|s_idx| (scores[s_idx] / denom) * cpu_v[s_idx][d]).sum();
                            let sig = 1.0 / (1.0 + (-gate[d]).exp());
                            attn[h * dk + d] = mix * sig;
                        }
                    }
                    let expected = matvec(&o_w, 4, 8, &attn);
                    let err = actual.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(err < 1e-4, "gqa_flash mismatch at pos {t}: err={err} actual={actual:?} expected={expected:?}");
                }
            }
            pos = end;
        }

        // Also validate FP16 KV storage (gate == 2) across >2048 positions against exact FP32 attention.
        let mut state16 = State::new(
            Shape {
                nk: nk as u32, heads: heads as u32, dk: dk as u32, dv: dk as u32,
                conv: 0, gate: 2, rotary: rotary as u32, pos: 0, eps, theta, offset: 0.0, rope_delta: 0,
            },
            vec![1.0f32; 2 * dk],
        ).unwrap();
        state16.set_max_pos(4096);
        let mut pos16 = 0;
        while pos16 < total {
            let end = (pos16 + 16).min(total);
            let refs: Vec<&[f32]> = xs[pos16..end].iter().map(|x| x.as_slice()).collect();
            let outs = state16.steps(&gpu, &jobs, &refs, pos16, 0.0).unwrap();
            if end > 2047 {
                for (j, actual) in outs.iter().enumerate() {
                    let t = pos16 + j;
                    if t < 2047 { continue; }
                    let qg = matvec(&q_w, 16, 4, &xs[t]);
                    let mut attn = vec![0.0f32; heads * dk];
                    let inv_sqrt_dk = (dk as f32).sqrt().recip();
                    for h in 0..heads {
                        let qh = rms_rope(&qg[2 * h * dk..(2 * h + 1) * dk], t);
                        let gate = &qg[(2 * h + 1) * dk..(2 * h + 2) * dk];
                        let mut scores = Vec::with_capacity(t + 1);
                        let mut max_s = f32::NEG_INFINITY;
                        for s_idx in 0..=t {
                            let dot: f32 = (0..dk).map(|d| qh[d] * cpu_k[s_idx][d]).sum();
                            let sc = dot * inv_sqrt_dk;
                            max_s = max_s.max(sc);
                            scores.push(sc);
                        }
                        let mut denom = 0.0f32;
                        for sc in &mut scores {
                            *sc = (*sc - max_s).exp();
                            denom += *sc;
                        }
                        for d in 0..dk {
                            let mix: f32 = (0..=t).map(|s_idx| (scores[s_idx] / denom) * cpu_v[s_idx][d]).sum();
                            let sig = 1.0 / (1.0 + (-gate[d]).exp());
                            attn[h * dk + d] = mix * sig;
                        }
                    }
                    let expected = matvec(&o_w, 4, 8, &attn);
                    let err = actual.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(err < 3e-3, "gqa_flash fp16 mismatch at pos {t}: err={err} actual={actual:?} expected={expected:?}");
                }
            }
            pos16 = end;
        }
    }
}
