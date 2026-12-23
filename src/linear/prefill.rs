//! Batched GPU-resident Metal 4.1 NAX prefill FFI bridge.
//!
//! Operates on model-agnostic `NativeProjection` descriptors and existing
//! `attention::State` / `PleState` / `ExpertCache` Metal buffers.

use super::{Linear, NativeProjection, attention::{QsaShape, Shape}, c_char, c_void, metal_error};
use std::ptr;

pub(crate) const PREFILL_MAX_SLOTS: usize = 8192;
pub(crate) const PREFILL_OUTER_MAX: usize = 24576;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct PrefillMoeTile {
    pub expert_id: u32,
    pub slot_start: u32,
    pub len: u32,
    pub pad: u32,
}

#[repr(C)]
pub(crate) struct PrefillPleDesc {
    pub ring_state: *mut *mut c_void,
    pub base_pos: u32,
    pub embed_dim: u32,
    pub kernel: u32,
    pub dilation: u32,
    pub ring_cap: u32,
    pub eps: f32,
    pub key_proj: NativeProjection,
    pub value_proj: NativeProjection,
    pub embeds: *const f32,
    pub norm_key_buf: *mut c_void,
    pub norm_query_buf: *mut c_void,
    pub norm_conv_buf: *mut c_void,
    pub conv_w_buf: *mut c_void,
}

#[repr(C)]
pub(crate) struct PrefillPreMoeDesc {
    pub attn_state: *mut *mut c_void,
    pub qk_slot: *mut u32,
    pub shape: Shape,
    pub attn_weights: *const f32,
    pub attn_weights_buf: *mut c_void,
    pub attn_weight_count: usize,
    pub attn_jobs: [NativeProjection; 5],
    pub hc_attn: [NativeProjection; 3],
    pub hc_mlp: [NativeProjection; 3],
    pub router_jobs: [NativeProjection; 2],
    pub hc_norm_buf: [*mut c_void; 2],
    pub eps: f32,
    pub experts: u32,
    pub top_k: u32,
    pub normalize: u32,
    pub ple: *const PrefillPleDesc,
    pub qsa: QsaShape,
    pub qsa_raw_state: *mut *mut c_void,
    pub qsa_block_state: *mut *mut c_void,
    pub mrope_pos: *const u32,
    pub qsa_blk_mrope_pos: *const u32,
    pub mrope_axis_lo: u64,
    pub mrope_axis_hi: u64,
}

#[repr(C)]
pub(crate) struct PrefillMoeWave {
    pub tiles: *const PrefillMoeTile,
    pub num_tiles: u32,
    pub total_slots: u32,
    pub sorted_tok: *const u32,
    pub sorted_wt: *const f32,
    pub tok_slots: *const u32,
    pub expert_addrs: *const u64,
    pub slabs: *const *mut c_void,
    pub slab_count: usize,
}

#[repr(C)]
pub(crate) struct PrefillMoeDesc {
    pub width: u32,
    pub hidden: u32,
    pub top_k: u32,
    pub flags: u32,
    pub shared_jobs: [NativeProjection; 3],
    pub waves: *const PrefillMoeWave,
    pub num_waves: usize,
}

#[repr(C)]
pub(crate) struct PrefillFinalDesc {
    pub norm_buf: *mut c_void,
    pub hc_down: NativeProjection,
    pub hc_up: NativeProjection,
    pub eps: f32,
    pub start_tok: u32,
    pub count: u32,
}

unsafe extern "C" {
    fn emlx_prefill_supported(handle: *mut c_void) -> bool;
    fn emlx_prefill_begin(
        handle: *mut c_void,
        res_host: *const f32,
        p: usize,
        width: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_prefill_layer_pre_moe(
        handle: *mut c_void,
        desc: *const PrefillPreMoeDesc,
        out_top_ids: *mut u32,
        out_top_wts: *mut f32,
        capture_dst: *mut f32,
        capture_start: u32,
        capture_len: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_prefill_layer_moe(
        handle: *mut c_void,
        desc: *const PrefillMoeDesc,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_prefill_finish(
        handle: *mut c_void,
        desc: *const PrefillFinalDesc,
        out_hidden: *mut f32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

impl Linear {
    pub(crate) fn prefill_supported(&self) -> bool {
        // SAFETY: live Metal handle.
        unsafe { emlx_prefill_supported(self.handle.as_ptr()) }
    }

    pub(crate) fn prefill_begin(&self, res_host: &[f32], p: usize, width: usize) -> Result<(), String> {
        debug_assert_eq!(res_host.len(), p * 4 * width);
        let mut err = [0u8; 4096];
        // SAFETY: pointers and lengths match validated slice.
        let ok = unsafe {
            emlx_prefill_begin(
                self.handle.as_ptr(),
                res_host.as_ptr(),
                p,
                width,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if ok { Ok(()) } else { Err(metal_error(&err)) }
    }

    pub(crate) fn prefill_layer_pre_moe(
        &self,
        desc: &PrefillPreMoeDesc,
        out_top_ids: &mut [u32],
        out_top_wts: &mut [f32],
        mut capture_dst: Option<&mut [f32]>,
        capture_start: u32,
        capture_len: u32,
    ) -> Result<(), String> {
        let mut err = [0u8; 4096];
        let cap_ptr = capture_dst
            .as_deref_mut()
            .map_or(ptr::null_mut(), |s| s.as_mut_ptr());
        // SAFETY: descriptor buffers and output slices stay live across synchronous call.
        let ok = unsafe {
            emlx_prefill_layer_pre_moe(
                self.handle.as_ptr(),
                desc,
                out_top_ids.as_mut_ptr(),
                out_top_wts.as_mut_ptr(),
                cap_ptr,
                capture_start,
                capture_len,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if ok { Ok(()) } else { Err(metal_error(&err)) }
    }

    pub(crate) fn prefill_layer_moe(&self, desc: &PrefillMoeDesc) -> Result<(), String> {
        let mut err = [0u8; 4096];
        // SAFETY: descriptor wave slices and slab handles remain pinned across synchronous call.
        let ok = unsafe {
            emlx_prefill_layer_moe(
                self.handle.as_ptr(),
                desc,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if ok { Ok(()) } else { Err(metal_error(&err)) }
    }

    pub(crate) fn prefill_finish(
        &self,
        desc: &PrefillFinalDesc,
        out_hidden: &mut [f32],
    ) -> Result<(), String> {
        let mut err = [0u8; 4096];
        // SAFETY: out_hidden holds desc.count * width floats.
        let ok = unsafe {
            emlx_prefill_finish(
                self.handle.as_ptr(),
                desc,
                out_hidden.as_mut_ptr(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if ok { Ok(()) } else { Err(metal_error(&err)) }
    }
}
