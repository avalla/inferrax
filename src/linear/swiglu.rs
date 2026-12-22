//! Fixed gate/up → SwiGLU → down chains. No host-visible hidden vectors.
use super::{Linear, NativeProjection, c_char, c_void, metal_error, ptr};
use crate::checkpoint::Matrix;

#[repr(C)]
struct Block {
    jobs: [NativeProjection; 3],
    inputs: [*const f32; 8],
    outputs: [*mut f32; 8],
    count: usize,
}

unsafe extern "C" {
    fn emlx_swiglu_apply(handle: *mut c_void, blocks: *const Block, count: usize,
        fits: *mut bool, error: *mut c_char, capacity: usize) -> bool;
}

impl Linear {
    /// None means an individual block needs ordinary row tiling. The bridge
    /// reports that before submission; actual execution errors are final.
    pub(crate) fn swiglu(&self, groups: &[([Matrix<'_>; 3], &[&[f32]])])
        -> Result<Option<Vec<Vec<f32>>>, String>
    {
        let mut blocks = Vec::with_capacity(groups.len());
        let mut result = Vec::new();
        let mut total = 0;
        for ([gate, up, down], xs) in groups {
            if !(1..=8).contains(&xs.len()) || (gate.width, gate.rows) != (up.width, up.rows)
                || (gate.rows, gate.width) != (down.width, down.rows)
                || gate.rows > 4_194_304 || down.rows > 4_194_304
            {
                return Err("invalid SwiGLU dimensions".into());
            }
            total += down.rows * xs.len();
            if total > 16_777_216 { return Err("oversized SwiGLU output".into()); }
            let mut block = Block {
                jobs: [NativeProjection::matrix(gate)?, NativeProjection::matrix(up)?,
                    NativeProjection::matrix(down)?],
                inputs: [ptr::null(); 8], outputs: [ptr::null_mut(); 8], count: xs.len(),
            };
            for (i, x) in xs.iter().enumerate() {
                if x.len() != gate.width || !x.iter().all(|v| v.is_finite()) {
                    return Err("invalid SwiGLU input".into());
                }
                let mut row = vec![0.; down.rows];
                block.inputs[i] = x.as_ptr();
                block.outputs[i] = row.as_mut_ptr();
                result.push(row);
            }
            blocks.push(block);
        }
        if blocks.is_empty() { return Ok(Some(result)); }
        let mut error = [0_u8; 4096];
        let mut fits = false;
        // SAFETY: all three matrix layouts and row widths are checked above.
        // Each live output allocation is distinct and never resized; the call
        // completes all submissions before returning to the owning checkpoint.
        let ok = unsafe { emlx_swiglu_apply(self.handle.as_ptr(), blocks.as_ptr(), blocks.len(),
            &mut fits, error.as_mut_ptr().cast(), error.len()) };
        if !ok { return Err(metal_error(&error)); }
        if !fits {
            // No dispatch occurred. Split rows of a single block before
            // falling back to the host activation. Try the larger half first:
            // once it fits, so must the shorter tail with identical weights.
            let [(weights, xs)] = groups else { return Ok(None) };
            if xs.len() == 1 { return Ok(None); }
            drop(result);
            let (left, right) = xs.split_at(xs.len().div_ceil(2));
            let Some(mut rows) = self.swiglu(&[(*weights, left)])? else { return Ok(None) };
            rows.extend(self.swiglu(&[(*weights, right)])?.ok_or("inconsistent SwiGLU staging limit")?);
            return Ok(Some(rows));
        }
        // The checkpoint validates final rows with their matrix and plane
        // names, which are not part of the native projection descriptors.
        Ok(Some(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::Affine;
    use safetensors::Dtype;

    fn dense(n: usize, bytes: &[u8]) -> Matrix<'_> {
        Matrix { width: n, rows: n, dtype: Dtype::F32, packed: None, data: bytes, affine: None, quant: None, native_quant: None }
    }

    #[test]
    fn affine_swiglu_mixed_packed_weights_and_nonuniform_rows() {
        let gpu = Linear::new().unwrap();
        let scales = 0.25f32.to_le_bytes().repeat(8);
        let biases = (-0.5f32).to_le_bytes().repeat(8);
        let affine = Some(Affine { bits: 4, group: 8, dtype: Dtype::F32, scales: &scales, biases: &biases });
        let m = Matrix { width: 8, rows: 8, dtype: Dtype::U32, packed: None, data: &[0x33; 32], affine, quant: None, native_quant: None };
        let packed = gpu.pack(m.width, m.data, affine, 4096).unwrap();
        let direct = Matrix { packed: Some(&packed), ..m };
        let xs: &[&[f32]] = &[&[1.; 8], &[-1.; 8], &[0.25; 8]];
        let y = gpu.swiglu(&[([m, direct, m], xs), ([direct, m, direct], &xs[..1])]).unwrap().unwrap();
        assert_eq!((gpu.waits(), gpu.batched_dispatches()), (1, 3));
        assert_eq!(y.len(), 4);
        for (row, g) in y.iter().zip([2f32, -2., 0.5, 2.]) {
            let expected = 2. * g * g / (1. + (-g).exp());
            assert!(row.iter().all(|v| (v - expected).abs() < 1e-5), "{row:?}");
        }
    }

    #[test]
    fn selected_packed_swiglu_shares_three_grids_across_ragged_experts() {
        let gpu = Linear::new().unwrap();
        let (width, hidden) = (512, 256);
        let n = width * hidden;
        let scales = 0x3b80_u16.to_le_bytes().repeat(n / 64);
        let biases = 0xbd00_u16.to_le_bytes().repeat(n / 64);
        let affine = Some(Affine { bits: 4, group: 64, dtype: Dtype::BF16, scales: &scales, biases: &biases });
        let codes: Vec<Vec<_>> = (0..5).map(|p| {
            (0..n / 2).map(|i| (i * 13 + i / 27 + p * 37) as u8).collect()
        }).collect();
        let buffers: Vec<_> = codes.iter().map(|w| gpu.pack(width, w, affine, n).unwrap()).collect();
        let matrix = |i: usize, down| Matrix {
            width: if down { hidden } else { width }, rows: if down { width } else { hidden },
            dtype: Dtype::U32, packed: Some(&buffers[i]), data: &codes[i], affine, quant: None, native_quant: None,
        };
        let inputs: Vec<Vec<_>> = (0..8).map(|i| (0..width)
            .map(|j| ((j * 33 + i * 7) as f32 * 0.013).sin()).collect()).collect();
        let xs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        let groups: Vec<_> = (0..17).map(|i| {
            let m = [matrix(i % 5, false), matrix((i + 1) % 5, false), matrix((i + 2) % 5, true)];
            (m, &xs[..1 + i % 8])
        }).collect();
        let reference: Vec<_> = groups.iter().flat_map(|&(mut m, xs)| {
            for weight in &mut m { weight.packed = None; }
            gpu.swiglu(&[(m, xs)]).unwrap().unwrap()
        }).collect();
        for count in [3, 9, 17] {
            let before = gpu.batched_dispatches();
            let y = gpu.swiglu(&groups[..count]).unwrap().unwrap();
            assert_eq!(y, reference[..y.len()]);
            assert_eq!(y.len(), groups[..count].iter().map(|g| g.1.len()).sum::<usize>());
            assert_eq!(gpu.batched_dispatches() - before, 3, "repeated per-expert dispatches");
        }
        let huge = vec![f32::MAX; width];
        let bad = [(groups[0].0, &xs[..1]), (groups[1].0, &[huge.as_slice()][..])];
        assert!(gpu.swiglu(&bad).unwrap_err().contains("non-finite"));
    }

    #[test]
    fn swiglu_preflights_every_block_then_splits_only_between_blocks() {
        let gpu = Linear::new().unwrap();
        let bytes = vec![0; 2048 * 2048 * 4];
        let small = dense(1280, &bytes[..1280 * 1280 * 4]); // ~19 MiB per chain
        let large = dense(2048, &bytes);
        let xs: &[&[f32]] = &[&[1.; 1280]];
        assert!(gpu.swiglu(&[([small; 3], xs), ([large; 3], &[&[0.; 2048]])]).unwrap().is_none());
        assert!(gpu.swiglu(&[([small; 3], xs), ([large; 3], xs)]).is_err());
        assert_eq!(gpu.waits(), 0);
        let result = gpu.swiglu(&[([small; 3], xs); 2]).unwrap().unwrap();
        assert_eq!(gpu.waits(), 2);
        assert_eq!(result, vec![vec![0.; 1280]; 2]);
    }

    #[test]
    fn swiglu_keeps_metal_arithmetic_when_only_the_activations_exceed_staging() {
        // The F32 matrices fit for one input, but not with eight rows of
        // activations. Avoid a CPU SiLU round trip just because peers joined.
        let gpu = Linear::new().unwrap();
        let (width, hidden) = (2048, 1360);
        let mut bytes = vec![0; width * hidden * 4];
        for i in 0..hidden {
            let start = (i * width + i) * 4;
            bytes[start..start + 4].copy_from_slice(&0.75f32.to_le_bytes());
        }
        let gate = Matrix { width, rows: hidden, dtype: Dtype::F32, packed: None, data: &bytes, affine: None, quant: None, native_quant: None };
        let down = Matrix { width: hidden, rows: width, ..gate };
        let weights = [gate, gate, down];
        let rows: Vec<_> = (0..8).map(|p| vec![(p as f32 - 3.5) * 0.41; width]).collect();
        let xs: Vec<_> = rows.iter().map(Vec::as_slice).collect();
        let expected: Vec<_> = xs.iter().map(|&x| {
            gpu.swiglu(&[(weights, &[x])]).unwrap().unwrap().remove(0)
        }).collect();
        assert_ne!(expected[0], expected[7]);
        let before = gpu.waits();
        let actual = gpu.swiglu(&[(weights, &xs)]).unwrap().expect("lost Metal path for eight inputs");
        assert_eq!(actual, expected);
        assert!((2..8).contains(&(gpu.waits() - before)));
    }

    #[test]
    fn swiglu_rejects_projection_and_activation_overflow_then_recovers() {
        let gpu = Linear::new().unwrap();
        let one = 1f32.to_le_bytes();
        let huge = f32::MAX.to_le_bytes();
        let (m, h) = (dense(1, &one), dense(1, &huge));
        for (matrices, x) in [([h, m, m], 2.), ([m, h, m], 2.), ([h, h, m], 1.)] {
            let error = gpu.swiglu(&[(matrices, &[&[x]])]).unwrap_err();
            assert!(error.contains("non-finite"), "{error}");
        }
        let y = gpu.swiglu(&[([m; 3], &[&[0.]])]).unwrap().unwrap();
        assert_eq!(y, [[0.]]);
    }
}
