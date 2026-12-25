use std::collections::VecDeque;

pub(super) const STREAMS: usize = 4;

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

pub(super) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

// mlx-vlm's `language_model.*`/`shards.{i}` layout stores the *offset*,
// unlike the already folded scales of the MLX-LM text-only conversion.
pub(super) fn norm(x: &[f32], offset: &[f32], eps: f32) -> Result<Vec<f32>, String> {
    if x.is_empty() || x.len() != offset.len() || !x.len().is_multiple_of(STREAMS) {
        return Err("invalid Qwen4 grouped RMSNorm dimensions".into());
    }
    let d = x.len() / STREAMS;
    let mut out = Vec::with_capacity(x.len());
    for (stream, w) in x.chunks_exact(d).zip(offset.chunks_exact(d)) {
        let ms = stream.iter().map(|x| x * x).sum::<f32>() / d as f32;
        if !ms.is_finite() { return Err("non-finite Qwen4 RMSNorm mean square".into()); }
        let inv = (ms + eps).sqrt().recip();
        out.extend(stream.iter().zip(w).map(|(x, w)| x * inv * (1. + w)));
    }
    Ok(out)
}

pub(super) fn mix(normed: &[f32], up: &[f32]) -> Result<Vec<f32>, String> {
    if up.len() != normed.len() || up.is_empty() || !up.len().is_multiple_of(STREAMS) {
        return Err("invalid Qwen4 input mix dimensions".into());
    }
    let d = up.len() / STREAMS;
    let mut mixed = vec![0.; d];
    for (stream, w) in normed.chunks_exact(d).zip(up.chunks_exact(d)) {
        for ((m, x), logit) in mixed.iter_mut().zip(stream).zip(w) {
            *m += x * sigmoid(*logit) / STREAMS as f32;
        }
    }
    Ok(mixed)
}

pub(super) fn inject(residual: &mut [f32], x: &[f32], logits: &[f32]) -> Result<(), String> {
    let logits: &[f32; STREAMS] = logits.try_into().map_err(|_| "invalid Qwen4 block injection dimensions")?;
    inject_scaled(residual, x, &logits.map(|logit| 2. * sigmoid(logit / STREAMS as f32)))
}

pub(super) fn inject_scaled(residual: &mut [f32], x: &[f32], scales: &[f32; STREAMS]) -> Result<(), String> {
    if x.is_empty() || residual.len() != x.len() * STREAMS {
        return Err("invalid Qwen4 block injection dimensions".into());
    }
    for (stream, scale) in residual.chunks_exact_mut(x.len()).zip(scales) {
        for (r, x) in stream.iter_mut().zip(x) {
            *r += scale * x;
        }
    }
    Ok(())
}

pub(super) fn gate(key: &[f32], query: &[f32], value: &[f32]) -> Result<Vec<f32>, String> {
    let d = value.len();
    if d == 0 || key.len() != query.len() || key.len() != d * STREAMS {
        return Err("invalid Qwen4 PLE projection dimensions".into());
    }
    let mut gated = Vec::with_capacity(key.len());
    for (k, q) in key.chunks_exact(d).zip(query.chunks_exact(d)) {
        let dot = k.iter().zip(q).map(|(k, q)| k * q).sum::<f32>() / (d as f32).sqrt();
        // torch.sign(0) is zero, unlike f32::signum(0).
        let score = if dot == 0. { 0. } else { dot.abs().max(1e-6).sqrt().copysign(dot) };
        let scale = sigmoid(score);
        gated.extend(value.iter().map(|v| v * scale));
    }
    Ok(gated)
}

#[derive(Clone)]
pub(super) struct ShortConv {
    weights: std::rc::Rc<[f32]>,
    kernel: usize,
    dilation: usize,
    history: VecDeque<Vec<f32>>,
    speculative: usize,
}

impl ShortConv {
    pub(super) fn new(weights: &[f32], kernel: usize, dilation: usize) -> Self {
        // The checkpoint is channel-major, oldest tap first. Walk one entire
        // contiguous channel plane per history sample, newest tap first.
        let mut planes = Vec::with_capacity(weights.len());
        for tap in (0..kernel).rev() {
            planes.extend(weights.chunks_exact(kernel).map(|w| w[tap]));
        }
        Self { weights: planes.into(), kernel, dilation, history: VecDeque::new(), speculative: 0 }
    }

    // Keep the older taps alive until the target chooses a prefix. `push`
    // still consumes only one sample per weight plane, newest first.
    pub(super) fn begin_window(&mut self, span: usize) {
        self.speculative = span;
    }

    pub(super) fn finish_window(&mut self, rejected: usize) {
        let drop = rejected.min(self.history.len());
        self.history.drain(..drop);
        self.speculative = 0;
        self.history.truncate((self.kernel - 1) * self.dilation);
    }

    pub(super) fn push(&mut self, x: Vec<f32>) -> Vec<f32> {
        self.history.push_front(x);
        let channels = self.history[0].len();
        let mut out = vec![0.; channels];
        let samples = self.history.iter().step_by(self.dilation);
        for (weights, x) in self.weights.chunks_exact(channels).zip(samples) {
            for ((sum, w), v) in out.iter_mut().zip(weights).zip(x) { *sum += w * v; }
        }
        for v in &mut out { *v = silu(*v); }
        self.history.truncate(((self.kernel - 1) * self.dilation).saturating_add(self.speculative));
        out
    }
}

// Keep hash operations in I64 like Qwen4MoeTextNGramEmbedding. In particular
// the stored layer multipliers lose low bits if converted through f32.
#[derive(Clone)]
pub(super) struct NGrams {
    eos: u32,
    previous: Vec<u32>,
    multipliers: Vec<i64>,
    sizes: Vec<i64>,
    heads_per_order: usize,
}

impl NGrams {
    pub(super) fn new(vocab: u32, eos: u32, heads_per_order: usize, multipliers: Vec<i64>, sizes: Vec<i64>, offsets: Vec<i64>) -> Result<Self, String> {
        let n = multipliers.len();
        if eos >= vocab || n < 2 || heads_per_order == 0
            || (n - 1).checked_mul(heads_per_order) != Some(sizes.len()) || sizes.len() != offsets.len()
            || multipliers.iter().any(|&m| m <= 0 || m.checked_mul(i64::from(vocab)).is_none()) {
            return Err("invalid Qwen4 n-gram parameters".into());
        }
        let mut total = 0i64;
        for (&size, offset) in sizes.iter().zip(offsets) {
            if size <= 0 || offset != total {
                return Err("invalid Qwen4 n-gram sizes or offsets".into());
            }
            total = total.checked_add(size).ok_or("Qwen4 PLE table overflow")?;
        }
        Ok(Self { eos, previous: vec![eos; n - 1], multipliers, sizes, heads_per_order })
    }

    pub(super) fn total_rows(&self) -> usize {
        self.sizes.iter().sum::<i64>() as usize
    }

    pub(super) fn rows(&mut self, token: u32) -> Vec<usize> {
        let mut hash = i64::from(token) * self.multipliers[0];
        let mut rows = Vec::with_capacity(self.sizes.len());
        let mut offset = 0;
        for (i, heads) in self.sizes.chunks_exact(self.heads_per_order).enumerate() {
            hash ^= i64::from(self.previous[i]) * self.multipliers[i + 1];
            for &size in heads {
                rows.push((offset + hash % size) as usize);
                offset += size;
            }
        }
        // EOS itself still sees its segment; only future hashes lose the past.
        if token == self.eos {
            self.previous.fill(self.eos);
        } else {
            self.previous.rotate_right(1);
            self.previous[0] = token;
        }
        rows
    }
}

/// Rebuild `(multipliers, head sizes, head offsets)` like
/// `Qwen4MoeTextNGramEmbedding.__init__` in transformers. `order` is the
/// position of the layer in `ple_layer_ids`.
pub(super) fn ngram_constants(vocab: u32, ngram: usize, heads_per_order: usize, base: usize, order: usize, seed: u64)
    -> Result<(Vec<i64>, Vec<i64>, Vec<i64>), String>
{
    const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
    fn splitmix64(v: u64) -> u64 {
        let v = v.wrapping_add(GAMMA);
        let v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        v ^ (v >> 31)
    }
    let prime = |v: u64| v == 2 || v > 2 && v % 2 != 0
        && (3..).step_by(2).take_while(|d| d * d <= v).all(|d| !v.is_multiple_of(d));
    let heads = ngram.checked_sub(1).and_then(|n| n.checked_mul(heads_per_order))
        .filter(|&h| h > 0 && h <= 1024 && order < 1024 && base < 1 << 32)
        .ok_or("invalid Qwen4 n-gram parameters")?;
    let half = (i64::MAX as u64 / u64::from(vocab.max(1)) / 2).max(1);
    let start = seed.wrapping_add(10007 * order as u64);
    let mults = (1..=ngram as u64)
        .map(|i| (2 * (splitmix64(start.wrapping_add(GAMMA.wrapping_mul(i))) % half) + 1) as i64).collect();
    let sizes: Vec<i64> = (base as u64..).filter(|&v| prime(v)).skip(order * heads).take(heads)
        .map(|v| v as i64).collect();
    let offsets = sizes.iter().scan(0, |total, size| { let at = *total; *total += size; Some(at) }).collect();
    Ok((mults, sizes, offsets))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Values stored in Qwen/Qwen4-35B-A3B, layers.1.ple.ple_embedding.
    #[test]
    fn rebuilt_ngram_constants_match_the_original_checkpoint() {
        let (mults, sizes, offsets) = ngram_constants(248_320, 3, 8, 10_000_000, 0, 1234).unwrap();
        assert_eq!(mults, [23703573157769, 20109073645365, 8052911324071]);
        assert_eq!(sizes, [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
            10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]);
        assert_eq!((offsets[1], offsets[15]), (10000019, 150002747));
        assert!(ngram_constants(8, 1, 8, 100, 0, 0).is_err());
        assert_eq!(ngram_constants(8, 2, 2, 10, 1, 0).unwrap().1, [17, 19], "a second PLE layer continues the primes");
    }

    fn close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn norm_is_per_stream_with_offset_scale() {
        let x = [1., -1., 10., 10., -4., 4., 0., 0.];
        let offset = [1., 0., -1., -2., 0., 0.5, 0., 0.];
        close(&norm(&x, &offset, 1e-6).unwrap(), &[2., -1., 0., -1., -1., 1.5, 0., 0.]);
        assert!(norm(&x, &offset[..2], 1e-6).is_err());
        assert!(norm(&[1e20; 8], &offset, 1e-6).is_err(), "overflow was normalized to zero");
    }

    #[test]
    fn hc_mixes_features_and_injects_into_original_streams() {
        let log3 = 3f32.ln();
        let mut x = [1., 2., 3., 4., 5., 6., 7., 8.];
        let up = [log3, -log3, 0., 0., 0., 0., -log3, log3];
        close(&mix(&x, &up).unwrap(), &[1.625, 2.875]);
        inject(&mut x, &[2., -2.], &[4. * log3, -4. * log3, 0., 0.]).unwrap();
        close(&x, &[4., -1., 4., 3., 7., 4., 9., 6.]);
        assert!(inject(&mut x, &[1.], &[0.; 4]).is_err());
        assert!(mix(&x, &[1.; 4]).is_err());
    }

    #[test]
    fn ple_gate_has_signed_root_and_zero_sign() {
        let key = [1., 1., 1., 1.];
        let query = [4., -4., 0., 1e-10];
        let gated = gate(&key, &query, &[2.]).unwrap();
        close(&gated, &[1.7615942, 0.23840584, 1., 1.0005]);
        let key = [1.; 16];
        let query = [2.; 16];
        close(&gate(&key, &query, &[1.; 4]).unwrap(), &[0.8807971; 16]);
    }

    #[test]
    fn short_conv_matches_channel_oracle_across_history_wraps() {
        for (kernel, dilation) in [(1, 1), (2, 3), (4, 3), (7, 2)] {
            let channels = 131;
            let weights: Vec<_> = (0..channels * kernel).map(|i| (i as f32 * 0.31).sin()).collect();
            let mut conv = ShortConv::new(&weights, kernel, dilation);
            let mut history: Vec<Vec<f32>> = Vec::new();
            for step in 0..61 {
                let x: Vec<_> = (0..channels).map(|i| ((step * 19 + i) as f32 * 0.07).cos()).collect();
                history.push(x.clone());
                let actual = conv.push(x);
                let expected: Vec<_> = weights.chunks_exact(kernel).enumerate().map(|(i, taps)| {
                    let samples = history.iter().rev().step_by(dilation);
                    silu(taps.iter().rev().zip(samples).map(|(w, x)| w * x[i]).sum())
                }).collect();
                assert_eq!(actual, expected, "kernel={kernel}, dilation={dilation}, step={step}");
                assert!(conv.history.len() <= (kernel - 1) * dilation);
            }
        }
    }

    #[test]
    fn short_conv_is_causal_dilated_and_channel_major() {
        let mut conv = ShortConv::new(&[2., 3., 4., 1., 0., -1.], 3, 2);
        for t in 1..=8 {
            let x = t as f32;
            let y = conv.push(vec![x, 1.]);
            let expected = 2. * (x - 4.).max(0.) + 3. * (x - 2.).max(0.) + 4. * x;
            close(&y, &[expected / (1. + (-expected).exp()), if t <= 4 { -0.26894143 } else { 0. }]);
        }
    }

    #[test]
    fn ngram_heads_keep_i64_precision_and_concatenated_offsets() {
        let m = vec![23703573157769, 20109073645365];
        let hash = (248319 * m[0]) ^ (248044 * m[1]);
        let mut h = NGrams::new(248320, 248044, 2, m, vec![10000019, 10000079], vec![0, 10000019]).unwrap();
        assert_eq!(h.total_rows(), 20000098);
        assert_eq!(h.rows(248319), [(hash % 10000019) as usize, (10000019 + hash % 10000079) as usize]);
        assert!(NGrams::new(20, 7, 1, vec![1, 3], vec![0], vec![0]).is_err());
        assert!(NGrams::new(20, 7, 1, vec![1, 3], vec![11], vec![1]).is_err());
        assert!(NGrams::new(20, 7, 1, vec![1, i64::MAX], vec![11], vec![0]).is_err());
    }

    #[test]
    fn hash_uses_recent_tokens_first_and_masks_past_eos_only() {
        let mut h = NGrams::new(20, 7, 1, vec![1,3,5], vec![11,13], vec![0,11]).unwrap();
        // Two prime tables of 11 and 13 rows, the second offset by 11.
        let first = h.rows(2);
        assert_eq!(first, [(2 ^ 21) % 11, 11 + (2 ^ 21 ^ 35) % 13]);
        assert_eq!(h.rows(4), [(4 ^ 6) % 11, 11 + (4 ^ 6 ^ 35) % 13]);
        assert_eq!(h.rows(7), [(7 ^ 12) % 11, 11 + (7 ^ 12 ^ 10) % 13]);
        assert_eq!(h.rows(2), first);
    }
}
