//! Qwen's dense, shared and routed SwiGLU paths. The scheduler and the Metal
//! bridge do not need to know about checkpoint naming or routing conventions.
use super::{Checkpoint, Value, dim, sigmoid, silu, softmax, width};
use crate::checkpoint::SwiGlu;

#[cfg(test)]
mod tests;

pub(super) struct Routing {
    experts: usize,
    top_k: usize,
    normalize: bool,
}

impl Routing {
    pub(super) fn parse(cfg: &Value) -> Result<Self, String> {
        let experts = dim(cfg, "num_experts")?;
        let top_k = dim(cfg, "num_experts_per_tok")?;
        if top_k > experts {
            return Err("num_experts_per_tok exceeds num_experts".into());
        }
        let normalize = match cfg.get("norm_topk_prob") {
            Some(v) => v.as_bool().ok_or("invalid norm_topk_prob")?,
            None => cfg["model_type"] != "qwen3_next",
        };
        Ok(Self { experts, top_k, normalize })
    }
}

pub(super) fn route(mut logits: Vec<f32>, k: usize, normalize: bool) -> Result<Vec<(usize, f32)>, String> {
    if k == 0 || k > logits.len() { return Err("invalid num_experts_per_tok".into()); }
    // Ordering rounded probabilities loses distinctions near ties and in the
    // underflow tail. Rank logits first, resolving equal values by expert ID.
    if logits.iter().any(|v| !v.is_finite()) { return Err("invalid router logits".into()); }
    let mut ranked: Vec<_> = logits.iter().copied().enumerate().collect();
    let order = |a: &(usize, f32), b: &(usize, f32)| {
        if a.1 == b.1 { a.0.cmp(&b.0) } else { b.1.total_cmp(&a.1) }
    };
    if k < ranked.len() { ranked.select_nth_unstable_by(k, order); }
    ranked.truncate(k);
    ranked.sort_unstable_by(order);
    softmax(&mut logits)?;
    for (id, p) in &mut ranked { *p = logits[*id]; }
    if normalize {
        let mass: f32 = ranked.iter().map(|(_, p)| p).sum();
        for (_, p) in &mut ranked { *p /= mass; }
    }
    Ok(ranked)
}

fn block<'a>(base: &str, expert: Option<usize>, inputs: Vec<&'a [f32]>) -> SwiGlu<'a> {
    let names = ["gate", "up", "down"].map(|p| format!("{base}.{p}_proj"));
    SwiGlu { names, expert, inputs }
}

fn swiglu(c: &Checkpoint, groups: &[SwiGlu<'_>]) -> Result<Vec<Vec<f32>>, String> {
    if let Some(output) = c.try_swiglu(groups)? { return Ok(output); }
    // An oversized shared block must not change the activation arithmetic
    // used for otherwise eligible experts. Preserve the original block order.
    if groups.len() > 1 {
        let mut output = Vec::new();
        for group in groups { output.extend(swiglu(c, std::slice::from_ref(group))?); }
        return Ok(output);
    }
    // Prism rotates the down input on the host. A block too large for the
    // staging arena also needs the ordinary row-splitting projection path.
    let mut jobs = Vec::new();
    for group in groups {
        for name in &group.names[..2] {
            for &x in &group.inputs { jobs.push((name.as_str(), group.expert, x)); }
        }
    }
    let mut values = c.project_many(&jobs)?.into_iter();
    let mut hidden = Vec::new();
    for g in groups {
        let gates: Vec<_> = values.by_ref().take(g.inputs.len()).collect();
        for (mut gate, &x) in gates.into_iter().zip(&g.inputs) {
            let up = values.next().ok_or("missing SwiGLU up projection")?;
            width("SwiGLU up projection", &up, gate.len())?;
            for (v, u) in gate.iter_mut().zip(up) { *v = silu(*v) * u; }
            hidden.push((g.names[2].as_str(), g.expert, gate, x.len()));
        }
    }
    let jobs: Vec<_> = hidden.iter().map(|(name, expert, x, _)| (*name, *expert, x.as_slice())).collect();
    let output = c.project_many(&jobs)?;
    for (row, (name, _, _, n)) in output.iter().zip(hidden) { width(name, row, n)?; }
    Ok(output)
}

/// Keep identical matrices adjacent so project_many can coalesce their rows.
pub(super) fn project_columns<const N: usize>(
    c: &Checkpoint, names: &[String; N], inputs: &[&[f32]],
) -> Result<[Vec<Vec<f32>>; N], String> {
    let jobs: Vec<_> = names.iter().flat_map(|name| {
        inputs.iter().map(move |&x| (name.as_str(), None, x))
    }).collect();
    let values = c.project_many(&jobs)?;
    if values.len() != N * inputs.len() { return Err("invalid batch projection count".into()); }
    let mut values = values.into_iter();
    Ok(std::array::from_fn(|_| values.by_ref().take(inputs.len()).collect()))
}

/// Select at most 16 experts, then consume each row's longest available prefix.
/// Each expert occurs once per row: eight rows have at most 128 route assignments.
/// Prefixes avoid retaining unbounded out-of-order results for large top-k.
fn next_routes(tops: &[Vec<(usize, f32)>], cursors: &mut [usize]) -> Vec<(usize, usize, usize, f32)> {
    let mut ids = Vec::with_capacity(16);
    'rows: for (top, &cursor) in tops.iter().zip(cursors.iter()) {
        for &(id, _) in &top[cursor..] {
            if !ids.contains(&id) {
                if ids.len() == 16 { break 'rows; }
                ids.push(id);
            }
        }
    }
    let mut assignments = Vec::new();
    for (row, (top, cursor)) in tops.iter().zip(cursors).enumerate() {
        while let Some(&(id, p)) = top.get(*cursor) {
            if !ids.contains(&id) { break; }
            assignments.push((id, row, *cursor, p));
            *cursor += 1;
        }
    }
    assignments
}

// The native table is expert-major, with gate/up/down consecutive and the
// shared expert last. A partial cached expert must not expose any of its planes.
fn complete_triples<T>(planes: &mut [[Option<T>; 3]]) -> usize {
    let mut complete = 0;
    for triple in planes {
        if triple.iter().all(Option::is_some) {
            complete += 1;
        } else {
            *triple = [None, None, None];
        }
    }
    complete
}

struct SharedMeta {
    hidden: usize,
    flags: u32,
    addrs: [u64; 3],
    handles: [*mut std::ffi::c_void; 3],
}

struct AddrsCache {
    cid: u64,
    generation: [u64; 3],
    complete: usize,
    addrs: Vec<[u64; 3]>,
    table_buf: Option<std::rc::Rc<crate::linear::Packed>>,
    slots: Option<std::rc::Rc<[[u32; 3]; 256]>>,
}

struct Routed {
    routing: Routing,
    stacked: bool,
    switch_names: [String; 3],
    shared_names: [String; 3],
    shared_meta: std::cell::OnceCell<SharedMeta>,
    addrs_cache: std::cell::RefCell<Option<AddrsCache>>,
}

#[derive(Clone)]
pub(crate) struct Mlp {
    inner: std::rc::Rc<MlpInner>,
}

struct MlpInner {
    base: String,
    routed: Option<Routed>,
}

impl Mlp {
    /// Stateless groups: a failure discards the whole result, allowing the caller
    /// to retry rows independently. Larger requests retain the same eight-row bound.
    pub(crate) fn forward_batch(&self, c: &Checkpoint, inputs: &[&[f32]]) -> Result<Vec<Vec<f32>>, String> {
        let mut output = Vec::with_capacity(inputs.len());
        for group in inputs.chunks(8) { output.extend(self.forward_group(c, group)?); }
        Ok(output)
    }

    fn forward_group(&self, c: &Checkpoint, inputs: &[&[f32]]) -> Result<Vec<Vec<f32>>, String> {
        let base = &self.inner.base;
        if self.inner.routed.is_none() {
            return swiglu(c, &[block(base, None, inputs.to_vec())]);
        }
        let [logits, weights] = project_columns(c, &[
            format!("{base}.gate"), format!("{base}.shared_expert_gate"),
        ], inputs)?;
        let scales = weights.into_iter().map(|weight| {
            width("shared_expert_gate", &weight, 1)?;
            Ok(sigmoid(weight[0]))
        }).collect::<Result<Vec<_>, String>>()?;
        let tops = logits.into_iter().map(|row| self.select(row)).collect::<Result<Vec<_>, _>>()?;
        self.experts(c, inputs, tops, scales)
    }

    pub(crate) fn is_routed(&self) -> bool { self.inner.routed.is_some() }

    /// Metadata needed by the batched GPU-resident prefill MoE path.
    /// `flags`: bit 0 = routed 4-bit g32 BF16 (else 4-bit g64 BF16);
    ///          bit 1 = shared 8-bit g64 BF16 (including promoted g128, else 4-bit g64 BF16);
    ///          bit 2 = routed down_proj 5-bit g64 BF16 (e.g. Unsloth mixed-bit Qwen4).
    pub(crate) fn prefill_meta(&self, c: &Checkpoint, width: usize)
        -> Option<(&[String; 3], &[String; 3], usize, usize, usize, bool, u32)>
    {
        let Routed { routing, stacked: true, switch_names, shared_names, .. } = self.inner.routed.as_ref()? else {
            return None;
        };
        if routing.experts != 256 || routing.top_k > 8 || width % 256 != 0 {
            return None;
        }
        let hidden = c.projection_matrix(&switch_names[0], Some(0)).ok()?.rows;
        if hidden % 64 != 0 {
            return None;
        }
        let mut routed_g32 = None;
        let mut routed_down_q5 = false;
        let mut shared_q8 = None;
        for j in 0..3 {
            let sh = c.projection_matrix(&shared_names[j], None).ok()?;
            let st = c.projection_matrix(&switch_names[j], Some(0)).ok()?;
            let dims = if j == 2 { (hidden, width) } else { (width, hidden) };
            let qsh = sh.affine?;
            let qst = st.affine?;
            if (sh.width, sh.rows) != dims || (st.width, st.rows) != dims {
                return None;
            }
            let packed = sh.packed?;
            let is_sh_q8 = match (qsh.bits, qsh.group, qsh.dtype) {
                (4, 64, safetensors::Dtype::BF16) => false,
                (8, 64, safetensors::Dtype::BF16) => true,
                (8, 128, safetensors::Dtype::BF16) if packed.expanded_g64 => true,
                _ => return None,
            };
            let is_st_g32 = match (qst.bits, qst.group, qst.dtype, j) {
                (4, 64, safetensors::Dtype::BF16, _) => false,
                (4, 32, safetensors::Dtype::BF16, _) => true,
                (5, 64, safetensors::Dtype::BF16, 2) => {
                    routed_down_q5 = true;
                    false
                }
                _ => return None,
            };
            if *shared_q8.get_or_insert(is_sh_q8) != is_sh_q8
                || *routed_g32.get_or_insert(is_st_g32) != is_st_g32
            {
                return None;
            }
        }
        let flags = u32::from(routed_g32.unwrap_or(false))
            | (u32::from(shared_q8.unwrap_or(false)) << 1)
            | (u32::from(routed_down_q5) << 2);
        Some((switch_names, shared_names, hidden, routing.experts, routing.top_k, routing.normalize, flags))
    }

    pub(crate) fn selector(&self, width: usize, experts: usize) -> Option<(usize, bool)> {
        let routing = &self.inner.routed.as_ref()?.routing;
        (width % 256 == 0 && routing.experts == experts && experts <= 256 && routing.top_k <= 8)
            .then_some((routing.top_k, routing.normalize))
    }

    /// Only published complete triples can be bound indirectly. Checking a
    /// stacked tensor's layout slices metadata, not the bytes of a cold plane.
    pub(super) fn resident_experts<'a>(&'a self, c: &'a Checkpoint, cache: &crate::experts::ExpertCache,
        width: usize, experts: usize)
        -> Option<(&'a [String; 3], crate::linear::attention::ResidentExperts<'a>)>
    {
        let Routed { routing, stacked: true, switch_names, shared_names, shared_meta, addrs_cache } = self.inner.routed.as_ref()? else { return None };
        if experts != routing.experts || experts > 256 || routing.top_k > 8 || width % 256 != 0 {
            return None;
        }
        let meta = match shared_meta.get() {
            Some(m) => m,
            None => {
                let hidden = c.projection_matrix(&switch_names[0], Some(0)).ok()?.rows;
                if hidden % 256 != 0 || hidden > 4_194_304 { return None; }
                let mut addrs = [0u64; 3];
                let mut handles = [std::ptr::null_mut(); 3];
                let mut routed_g32 = None;
                let mut routed_down_q5 = false;
                let mut shared_q8 = None;
                for j in 0..3 {
                    let shared = c.projection_matrix(&shared_names[j], None).ok()?;
                    let stacked = c.projection_matrix(&switch_names[j], Some(0)).ok()?;
                    let dims = if j == 2 { (hidden, width) } else { (width, hidden) };
                    let qsh = shared.affine?;
                    let qst = stacked.affine?;
                    if (shared.width, shared.rows) != dims || (stacked.width, stacked.rows) != dims {
                        return None;
                    }
                    let packed = shared.packed?;
                    if packed.gpu_addr == 0 { return None; }
                    let is_sh_q8 = match (qsh.bits, qsh.group, qsh.dtype) {
                        (4, 64, safetensors::Dtype::BF16) => false,
                        (8, 64, safetensors::Dtype::BF16) => true,
                        (8, 128, safetensors::Dtype::BF16) if packed.expanded_g64 => true,
                        _ => return None,
                    };
                    let is_st_g32 = match (qst.bits, qst.group, qst.dtype, j) {
                        (4, 64, safetensors::Dtype::BF16, _) => false,
                        (4, 32, safetensors::Dtype::BF16, _) => true,
                        (5, 64, safetensors::Dtype::BF16, 2) => {
                            routed_down_q5 = true;
                            false
                        }
                        _ => return None,
                    };
                    if *shared_q8.get_or_insert(is_sh_q8) != is_sh_q8
                        || *routed_g32.get_or_insert(is_st_g32) != is_st_g32
                    {
                        return None;
                    }
                    addrs[j] = packed.gpu_addr;
                    handles[j] = packed.handle.as_ptr();
                }
                let flags = u32::from(routed_g32.unwrap_or(false))
                    | (u32::from(shared_q8.unwrap_or(false)) << 1)
                    | (u32::from(routed_down_q5) << 2);
                let _ = shared_meta.set(SharedMeta { hidden, flags, addrs, handles });
                shared_meta.get()?
            }
        };
        let hidden = meta.hidden;
        let flags = meta.flags;
        let expected_gu = if (flags & 1) != 0 {
            (width * hidden / 8 * 5) as u32
        } else {
            (width * hidden / 16 * 9) as u32
        };
        let expected_dn = if (flags & 4) != 0 {
            (width * hidden / 16 * 11) as u32
        } else {
            expected_gu
        };
        if cache.uses_slabs() {
            let cid = cache.id();
            let generation = [
                cache.key_generation(&switch_names[0]),
                cache.key_generation(&switch_names[1]),
                cache.key_generation(&switch_names[2]),
            ];
            {
                let ro = addrs_cache.borrow();
                if let Some(ac) = ro.as_ref().filter(|ac| ac.cid == cid && ac.generation == generation && ac.addrs.len() == experts + 1) {
                    if ac.complete < routing.top_k { return None; }
                    let table_buf = ac.table_buf.clone();
                    let slot_map = ac.slots.clone().map(|s| (cid, generation, s));
                    let addrs = if table_buf.is_some() { Vec::new() } else { ac.addrs.clone() };
                    return Some((switch_names, crate::linear::attention::ResidentExperts {
                        addrs: std::borrow::Cow::Owned(addrs),
                        table_buf,
                        slot_map,
                        resources: std::borrow::Cow::Borrowed(&meta.handles[..]),
                        hidden, k: routing.top_k, normalize: routing.normalize, flags,
                        selected_start: 0,
                        selected_end: 0,
                    }));
                }
            }
            let mut cache_guard = addrs_cache.borrow_mut();
            let hit = cache_guard.as_ref().is_some_and(|ac| ac.cid == cid && ac.generation == generation && ac.addrs.len() == experts + 1);
            if !hit {
                let tg = cache.ready_addrs(&switch_names[0])?;
                let tu = cache.ready_addrs(&switch_names[1])?;
                let td = cache.ready_addrs(&switch_names[2])?;
                let mut addrs = vec![[0u64; 3]; experts + 1];
                let mut complete = 0usize;
                for id in 0..experts {
                    let (g, gl) = tg[id];
                    let (u, ul) = tu[id];
                    let (d, dl) = td[id];
                    if g != 0 && u != 0 && d != 0
                        && gl == expected_gu && ul == expected_gu && dl == expected_dn
                    {
                        addrs[id] = [g, u, d];
                        complete += 1;
                    }
                }
                addrs[experts] = meta.addrs;
                let table_buf = c.gpu().ok().and_then(|gpu| {
                    let bytes = std::mem::size_of_val(addrs.as_slice());
                    // SAFETY: addrs is a contiguous slice of [u64; 3].
                    let raw = unsafe { std::slice::from_raw_parts(addrs.as_ptr().cast::<u8>(), bytes) };
                    gpu.pack(bytes / 4, raw, None, bytes + 256).map(std::rc::Rc::new)
                });
                let slots = match (
                    cache.ready_slots(&switch_names[0]),
                    cache.ready_slots(&switch_names[1]),
                    cache.ready_slots(&switch_names[2]),
                ) {
                    (Some(sg), Some(su), Some(sd)) => {
                        let mut map = [[u32::MAX; 3]; 256];
                        for id in 0..experts {
                            map[id] = [sg[id], su[id], sd[id]];
                        }
                        Some(std::rc::Rc::new(map))
                    }
                    _ => None,
                };
                *cache_guard = Some(AddrsCache { cid, generation, complete, addrs, table_buf, slots });
            }
            let ac = cache_guard.as_ref().unwrap();
            if ac.complete < routing.top_k { return None; }
            let table_buf = ac.table_buf.clone();
            let slot_map = ac.slots.clone().map(|s| (cid, generation, s));
            let addrs = if table_buf.is_some() {
                Vec::new()
            } else {
                ac.addrs.clone()
            };
            return Some((switch_names, crate::linear::attention::ResidentExperts {
                addrs: std::borrow::Cow::Owned(addrs),
                table_buf,
                slot_map,
                resources: std::borrow::Cow::Borrowed(&meta.handles[..]),
                hidden, k: routing.top_k, normalize: routing.normalize, flags,
                selected_start: 0,
                selected_end: 0,
            }));
        }
        let mut addrs = vec![[0u64; 3]; experts + 1];
        let mut planes = vec![[None; 3]; experts];
        for (j, name) in switch_names.iter().enumerate() {
            let expected = if j == 2 { expected_dn } else { expected_gu } as usize;
            for (id, buffer) in cache.ready(name) {
                if id < experts && buffer.gpu_addr != 0 && buffer.bytes == expected {
                    planes[id][j] = Some(buffer);
                }
            }
        }
        if complete_triples(&mut planes) < routing.top_k { return None; }
        let mut resources = Vec::with_capacity(3 + experts * 3);
        for (id, triple) in planes.iter().enumerate() {
            if let [Some(g), Some(u), Some(d)] = *triple {
                addrs[id] = [g.gpu_addr, u.gpu_addr, d.gpu_addr];
                resources.push(g.handle.as_ptr());
                resources.push(u.handle.as_ptr());
                resources.push(d.handle.as_ptr());
            }
        }
        addrs[experts] = meta.addrs;
        resources.extend_from_slice(&meta.handles);
        Some((switch_names, crate::linear::attention::ResidentExperts {
            addrs: std::borrow::Cow::Owned(addrs),
            table_buf: None,
            slot_map: None,
            resources: std::borrow::Cow::Owned(resources),
            hidden, k: routing.top_k, normalize: routing.normalize, flags,
            selected_start: 0,
            selected_end: 0,
        }))
    }

    pub(crate) fn selected(&self, c: &Checkpoint, rows: &[&crate::linear::attention::RoutedInput])
        -> Result<Vec<Vec<f32>>, String>
    {
        let inputs: Vec<_> = rows.iter().map(|row| row.x.as_slice()).collect();
        let tops = rows.iter().map(|row| match &row.selection {
            Some(tops) => Ok(tops.clone()),
            None => self.select(row.logits.clone()),
        }).collect::<Result<Vec<_>, String>>()?;
        let scales = rows.iter().map(|row| if row.selection.is_some() { row.shared } else { sigmoid(row.shared) }).collect();
        self.experts(c, &inputs, tops, scales)
    }

    fn select(&self, logits: Vec<f32>) -> Result<Vec<(usize, f32)>, String> {
        let routing = &self.inner.routed.as_ref().ok_or("expected routed MLP")?.routing;
        width("router", &logits, routing.experts)?;
        route(logits, routing.top_k, routing.normalize)
    }

    fn experts(&self, c: &Checkpoint, inputs: &[&[f32]], tops: Vec<Vec<(usize, f32)>>, scales: Vec<f32>)
        -> Result<Vec<Vec<f32>>, String>
    {
        let base = &self.inner.base;
        let Routed { stacked, .. } = self.inner.routed.as_ref().ok_or("expected routed MLP")?;
        let mut output = Vec::with_capacity(inputs.len());
        let mut cursors = vec![0; inputs.len()];
        loop {
            let mut assignments = next_routes(&tops, &mut cursors);
            if assignments.is_empty() { break; }
            let first = output.is_empty();
            assignments.sort_by_key(|&(id, row, rank, _)| (id, row, rank));
            let mut selected = Vec::new();
            if first {
                selected.push(block(&format!("{base}.shared_expert"), None, inputs.to_vec()));
            }
            for same in assignments.chunk_by(|a, b| a.0 == b.0) {
                let id = same[0].0;
                let (prefix, plane) = if *stacked {
                    (format!("{base}.switch_mlp"), Some(id))
                } else { (format!("{base}.experts.{id}"), None) };
                let xs = same.iter().map(|&(_, row, _, _)| inputs[row]).collect();
                selected.push(block(&prefix, plane, xs));
            }
            // Exactly once per selected stacked plane per group, regardless of
            // how many rows select it. Never inspect unselected expert matrices.
            for group in &selected {
                if let Some(id) = group.expert {
                    for name in &group.names { c.prefetch_expert(name, id)?; }
                }
            }
            let mut values = swiglu(c, &selected)?.into_iter();
            if first {
                for scale in &scales {
                    let mut row = values.next().ok_or("missing shared projection")?;
                    for v in &mut row { *v *= scale; }
                    output.push(row);
                }
            }
            if values.len() != assignments.len() { return Err("missing expert down projection".into()); }
            let mut contributions: Vec<_> = assignments.into_iter().zip(values).collect();
            contributions.sort_by_key(|&((_, row, rank, _), _)| (row, rank));
            for ((_, row, _, p), expert) in contributions {
                for (dst, v) in output[row].iter_mut().zip(expert) { *dst += p * v; }
            }
        }
        Ok(output)
    }

    pub(crate) fn new(c: &Checkpoint, cfg: &Value, layer: &str) -> Result<Self, String> {
        let base = format!("{layer}.mlp");
        if !matches!(cfg.get("hidden_act"), None | Some(Value::Null))
            && !matches!(cfg["hidden_act"].as_str(), Some("silu" | "swish"))
        {
            return Err(format!("{base}: unsupported MLP activation {}", cfg["hidden_act"]));
        }
        // Next may interleave dense and sparse blocks in the same model.
        let routed = if c.has(&format!("{base}.gate.weight")) {
            Some(Routed {
                routing: Routing::parse(cfg)?,
                stacked: c.has(&format!("{base}.switch_mlp.gate_proj.weight")),
                switch_names: ["gate", "up", "down"].map(|p| format!("{base}.switch_mlp.{p}_proj")),
                shared_names: ["gate", "up", "down"].map(|p| format!("{base}.shared_expert.{p}_proj")),
                shared_meta: std::cell::OnceCell::new(),
                addrs_cache: std::cell::RefCell::new(None),
            })
        } else { None };
        Ok(Self { inner: std::rc::Rc::new(MlpInner { base, routed }) })
    }

    pub(crate) fn forward(&self, c: &Checkpoint, x: &[f32]) -> Result<Vec<f32>, String> {
        self.forward_group(c, &[x])?.pop().ok_or("missing MLP output".into())
    }
}
