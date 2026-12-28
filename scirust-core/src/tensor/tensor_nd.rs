//! Public N-D tensor and its bridge to the 2-D reverse-mode tape.
use crate::autodiff::reverse::Tensor;
use crate::error::{Result, check_rank};
pub use crate::nd_storage::TensorND;
use crate::nd_storage::compute_strides;
use std::sync::Arc;

impl TensorND {
    // ------------------------------------------------------------------
    //  Conversion 2D ↔ ND
    // ------------------------------------------------------------------
    pub fn from_tensor_2d(t: &Tensor) -> Self {
        let (rows, cols) = t.shape();
        Self {
            data: Arc::from(t.data.clone()),
            shape: vec![rows, cols],
            strides: compute_strides(&[rows, cols]),
        }
    }

    pub fn to_tensor_2d(&self) -> Result<Tensor> {
        check_rank("to_tensor_2d", 2, self.ndim())?;
        Ok(Tensor::from_vec(
            self.data.to_vec(),
            self.shape[0],
            self.shape[1],
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn from_tensor_2d_round_trip() {
        let t2d = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
        let tnd = TensorND::from_tensor_2d(&t2d);
        assert_eq!(tnd.shape(), &[2, 3]);
        assert_eq!(tnd.data, Arc::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));

        let back = tnd.to_tensor_2d().unwrap();
        assert_eq!(back.shape(), (2, 3));
        assert_eq!(back.data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    // The 2D↔ND bridge is bit-exact: every f32 keeps its exact bit pattern
    // (including -0.0 and subnormals) and the ND side is contiguous row-major.
    #[test]
    fn tensor_2d_nd_bridge_bitexact_and_strides() {
        let vals = vec![
            std::f32::consts::PI,
            -0.0,
            1.0e-38, // subnormal
            -2.5e7,
            f32::MIN_POSITIVE,
            6.0,
        ];
        let t2d = Tensor::from_vec(vals.clone(), 2, 3);
        let nd = TensorND::from_tensor_2d(&t2d);
        assert_eq!(nd.ndim(), 2);
        assert_eq!(nd.shape(), &[2, 3]);
        assert_eq!(nd.strides, vec![3, 1], "row-major strides");
        assert!(nd.is_contiguous());

        let back = nd.to_tensor_2d().unwrap();
        assert_eq!(back.shape(), (2, 3));
        for (a, b) in vals.iter().zip(back.data.iter())
        {
            assert_eq!(a.to_bits(), b.to_bits(), "round trip must be bit-exact");
        }

        // to_tensor_2d refuses non-rank-2 tensors (RankMismatch, not a panic).
        assert!(TensorND::zeros(&[2, 3, 4]).to_tensor_2d().is_err());
    }
}
