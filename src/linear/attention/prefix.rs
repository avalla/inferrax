//! Bounded forward factors for resolving a partially accepted Delta window.
use super::{Linear, MAX_ROUTED_ROWS, Shape, State, emlx_pool_recycle, emlx_pool_release, emlx_pool_retain, metal_error};
use std::{ffi::{c_char, c_void}, ptr, rc::Rc};

// One private allocation per verification window, partitioned by Delta
// layer. Never retain a pointer into staging or a reference to another peer.
struct LogBuffer {
    handle: ptr::NonNull<c_void>,
    pool: *mut c_void,
}

impl Drop for LogBuffer {
    fn drop(&mut self) {
        // SAFETY: this is the last owner and all submissions are synchronous.
        unsafe {
            emlx_pool_recycle(self.pool, self.handle.as_ptr());
            emlx_pool_release(self.pool);
        }
    }
}

/// Request-local reusable private Metal buffer for Delta verification logs.
#[derive(Default)]
pub(crate) struct LogPool {
    buffer: Option<(Rc<LogBuffer>, usize)>,
}

impl LogPool {
    pub(crate) fn new() -> Self { Self { buffer: None } }
}

pub(super) struct Recording {
    buffer: Rc<LogBuffer>,
    offset: usize,
    start: usize,
    span: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct DeltaLog {
    buffer: *mut c_void,
    offset: usize,
    start: usize,
    span: usize,
}

#[repr(C)]
struct DeltaRepair {
    shape: Shape,
    source: *mut c_void,
    memory: *mut c_void,
    log: DeltaLog,
    src_qk_slot: u32,
}

unsafe extern "C" {
    fn emlx_attention_log(handle: *mut c_void, bytes: usize) -> *mut c_void;
    fn emlx_delta_repair(handle: *mut c_void, layers: *const DeltaRepair, count: usize, keep: usize,
                         error: *mut c_char, capacity: usize) -> bool;
}

impl State {
    pub(crate) fn record<'a>(gpu: &Linear, layers: impl Iterator<Item = &'a mut Self>, start: usize,
                             span: usize, budget: usize, pool: Option<&mut LogPool>) -> bool {
        if !(1..=MAX_ROUTED_ROWS).contains(&span) { return false; }
        let mut bytes = 0;
        let mut offsets = Vec::new();
        for state in layers.filter(|s| s.shape.conv != 0) {
            let s = state.shape;
            // Per input: raw convolution channels, normalized keys, decay,
            // and the rank-one update vector (not a copy of the full matrix).
            let stride = 3 * s.nk * s.dk + s.heads * (2 * s.dv + 1);
            let size = span * stride as usize * size_of::<f32>();
            if size > budget - bytes { return false; }
            offsets.push((state, bytes));
            bytes += size;
        }
        if bytes == 0 { return true; }
        let alloc_log = || -> Option<Rc<LogBuffer>> {
            let handle = ptr::NonNull::new(unsafe { emlx_attention_log(gpu.handle.as_ptr(), bytes) })?;
            let pool = unsafe { emlx_pool_retain(gpu.handle.as_ptr()) };
            Some(Rc::new(LogBuffer { handle, pool }))
        };
        let buffer = if let Some(pool) = pool {
            if let Some((buf, cap)) = &pool.buffer {
                if *cap >= bytes && Rc::strong_count(buf) == 1 {
                    buf.clone()
                } else {
                    let Some(buf) = alloc_log() else { return false };
                    pool.buffer = Some((buf.clone(), bytes));
                    buf
                }
            } else {
                let Some(buf) = alloc_log() else { return false };
                pool.buffer = Some((buf.clone(), bytes));
                buf
            }
        } else {
            let Some(buf) = alloc_log() else { return false };
            buf
        };
        for (state, offset) in offsets {
            state.recording = Some(Recording { buffer: buffer.clone(), offset, start, span });
        }
        true
    }

    pub(super) fn log(&self) -> DeltaLog {
        match &self.recording {
            Some(r) => DeltaLog { buffer: r.buffer.handle.as_ptr(), offset: r.offset, start: r.start, span: r.span },
            None => DeltaLog { buffer: ptr::null_mut(), offset: 0, start: 0, span: 0 },
        }
    }

    pub(crate) fn accept<'a>(gpu: &Linear, layers: impl Iterator<Item = &'a mut Self>,
                             start: usize, span: usize, keep: usize) -> Result<(), String> {
        let mut layers: Vec<_> = layers.collect();
        if !(1..=span).contains(&keep) || layers.iter().any(|s| s.poisoned || s.from_backup
            || s.shape.pos as usize != start + span || (s.shape.conv != 0 && !s.recording.as_ref()
                .is_some_and(|r| r.start == start && r.span == span))) {
            return Err("invalid verified attention prefix".into());
        }
        if keep < span {
            let jobs: Vec<_> = layers.iter().filter(|s| s.shape.conv != 0).map(|s| DeltaRepair {
                shape: s.shape, source: if start == 0 { ptr::null_mut() } else { s.backup },
                memory: s.memory, log: s.log(), src_qk_slot: if start == 0 { 0 } else { s.backup_qk_slot },
            }).collect();
            if !jobs.is_empty() {
                let mut error = [0_u8; 4096];
                // SAFETY: the exclusive layer borrows keep every destination,
                // original state and log range live through synchronous repair.
                let ok = unsafe { emlx_delta_repair(gpu.handle.as_ptr(), jobs.as_ptr(), jobs.len(), keep,
                    error.as_mut_ptr().cast(), error.len()) };
                if !ok {
                    for state in &mut layers { state.poisoned = true; }
                    return Err(metal_error(&error));
                }
            }
            for state in &mut layers {
                if state.shape.conv > 1 { state.qk_slot = 0; }
            }
        }
        for state in layers {
            state.shape.pos = (start + keep) as u32;
            state.recording = None;
        }
        Ok(())
    }
}
