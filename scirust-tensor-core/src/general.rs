use std::fmt;
use std::sync::Arc;

use scirust_compute::{DType, Shape, Strides};

/// Logical placement carried by a canonical tensor value.
///
/// `scirust-tensor-core` deliberately owns no backend buffer. A non-host
/// placement therefore describes where a runtime should materialise the value;
/// the canonical byte payload remains host-visible and deterministic.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum TensorDevice {
    #[default]
    Host,
    Backend {
        name: String,
        ordinal: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    ShapeOverflow,
    ByteLengthMismatch {
        expected: usize,
        actual: usize,
    },
    RankMismatch {
        shape_rank: usize,
        stride_rank: usize,
    },
    ViewOutOfBounds,
    InvalidPermutation,
    InvalidAxis {
        axis: usize,
        rank: usize,
    },
    InvalidSlice,
    BroadcastMismatch {
        source: Vec<usize>,
        target: Vec<usize>,
    },
    ReshapeElementCount {
        current: usize,
        requested: usize,
    },
    ReshapeRequiresContiguous,
    DTypeMismatch {
        expected: DType,
        actual: DType,
    },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self
        {
            Self::ShapeOverflow => f.write_str("tensor shape or layout overflows usize"),
            Self::ByteLengthMismatch { expected, actual } =>
            {
                write!(
                    f,
                    "tensor byte length mismatch: expected {expected}, got {actual}"
                )
            },
            Self::RankMismatch {
                shape_rank,
                stride_rank,
            } => write!(
                f,
                "tensor rank mismatch: shape rank {shape_rank}, stride rank {stride_rank}"
            ),
            Self::ViewOutOfBounds => f.write_str("tensor view reaches outside its storage"),
            Self::InvalidPermutation => f.write_str("tensor permutation is not a rank permutation"),
            Self::InvalidAxis { axis, rank } =>
            {
                write!(f, "tensor axis {axis} is invalid for rank {rank}")
            },
            Self::InvalidSlice => f.write_str("invalid tensor slice"),
            Self::BroadcastMismatch { source, target } =>
            {
                write!(f, "cannot broadcast shape {source:?} to {target:?}")
            },
            Self::ReshapeElementCount { current, requested } => write!(
                f,
                "reshape changes element count from {current} to {requested}"
            ),
            Self::ReshapeRequiresContiguous =>
            {
                f.write_str("zero-copy reshape requires a contiguous tensor view")
            },
            Self::DTypeMismatch { expected, actual } =>
            {
                write!(f, "dtype mismatch: expected {expected:?}, got {actual:?}")
            },
        }
    }
}

impl std::error::Error for TensorError {}

/// Read-only matrix over the last two axes of an f32 tensor.
///
/// Obtain a view with [`Tensor::f32_matrix`]. The view borrows the original
/// storage, including for slices, transposes and zero-stride broadcasts.
#[derive(Clone, Copy)]
pub struct F32MatrixView<'a> {
    words: &'a [[u8; 4]],
    rows: usize,
    cols: usize,
    row_stride: usize,
    col_stride: usize,
}

impl F32MatrixView<'_> {
    /// Return the logical row and column counts, respectively.
    pub fn dimensions(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Read one logical element, or return `None` outside either axis.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Option<f32> {
        if row >= self.rows || col >= self.cols
        {
            return None;
        }
        // Tensor construction checked the largest reachable element offset.
        let index = row * self.row_stride + col * self.col_stride;
        Some(f32::from_le_bytes(self.words[index]))
    }
}

/// Backend-neutral, dtype-aware N-dimensional tensor value.
///
/// Unlike the historical [`crate::TensorND`], metadata is private and cannot be
/// made inconsistent by callers. Views share immutable storage through `Arc`;
/// transpose, slicing, broadcasting and contiguous reshape therefore allocate
/// no tensor payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    storage: Arc<[u8]>,
    dtype: DType,
    shape: Shape,
    strides: Strides,
    offset_elements: usize,
    device: TensorDevice,
}

impl Tensor {
    /// Construct a contiguous tensor from canonical little-endian scalar bytes.
    pub fn from_bytes(
        bytes: Vec<u8>,
        dtype: DType,
        shape: Shape,
        device: TensorDevice,
    ) -> Result<Self, TensorError> {
        let numel = checked_numel(&shape)?;
        let expected = numel
            .checked_mul(dtype.size_bytes())
            .ok_or(TensorError::ShapeOverflow)?;
        if bytes.len() != expected
        {
            return Err(TensorError::ByteLengthMismatch {
                expected,
                actual: bytes.len(),
            });
        }
        let strides = Strides::contiguous(&shape).map_err(|_| TensorError::ShapeOverflow)?;
        Self::from_shared_parts(Arc::from(bytes), dtype, shape, strides, 0, device)
    }

    pub fn from_f32(data: Vec<f32>, shape: impl Into<Vec<usize>>) -> Result<Self, TensorError> {
        let mut bytes = Vec::with_capacity(data.len().saturating_mul(4));
        for value in data
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        Self::from_bytes(
            bytes,
            DType::F32,
            Shape::new(shape.into()),
            TensorDevice::Host,
        )
    }

    pub fn from_f64(data: Vec<f64>, shape: impl Into<Vec<usize>>) -> Result<Self, TensorError> {
        let mut bytes = Vec::with_capacity(data.len().saturating_mul(8));
        for value in data
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        Self::from_bytes(
            bytes,
            DType::F64,
            Shape::new(shape.into()),
            TensorDevice::Host,
        )
    }

    pub fn from_i64(data: Vec<i64>, shape: impl Into<Vec<usize>>) -> Result<Self, TensorError> {
        let mut bytes = Vec::with_capacity(data.len().saturating_mul(8));
        for value in data
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        Self::from_bytes(
            bytes,
            DType::I64,
            Shape::new(shape.into()),
            TensorDevice::Host,
        )
    }

    pub fn zeros(dtype: DType, shape: Shape, device: TensorDevice) -> Result<Self, TensorError> {
        let bytes = checked_payload_len(checked_numel(&shape)?, dtype)?;
        Self::from_bytes(vec![0; bytes], dtype, shape, device)
    }

    pub fn scalar_f32(value: f32) -> Self {
        Self::from_f32(vec![value], Vec::<usize>::new())
            .expect("a scalar f32 tensor is always representable")
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    pub fn device(&self) -> &TensorDevice {
        &self.device
    }

    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    pub fn numel(&self) -> usize {
        self.shape
            .checked_num_elements()
            .expect("validated tensor shape")
    }

    pub fn storage_offset(&self) -> usize {
        self.offset_elements
    }

    pub fn shares_storage_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
    }

    pub fn is_contiguous(&self) -> bool {
        crate::has_contiguous_strides(self.shape.dims(), self.strides.values()) == Some(true)
    }

    /// Borrow a matrix without materialising the tensor. The last two axes
    /// are rows and columns. `batch` indexes the leading axes in logical
    /// row-major order, so only batch zero is valid for a rank-two tensor.
    ///
    /// Returns [`TensorError::DTypeMismatch`] for non-f32 data,
    /// [`TensorError::InvalidAxis`] below rank two, or
    /// [`TensorError::ViewOutOfBounds`] for an invalid batch.
    ///
    /// ```
    /// use scirust_tensor_core::Tensor;
    /// let t = Tensor::from_f32(vec![1., 2., 3., 4., 5., 6.], [2, 3])?;
    /// let transposed = t.transpose(0, 1)?;
    /// let view = transposed.f32_matrix(0)?;
    /// assert_eq!(view.dimensions(), (3, 2));
    /// assert_eq!(view.get(1, 0), Some(2.));
    /// assert_eq!(view.get(0, 2), None);
    /// # Ok::<(), scirust_tensor_core::TensorError>(())
    /// ```
    pub fn f32_matrix(&self, mut batch: usize) -> Result<F32MatrixView<'_>, TensorError> {
        if self.dtype != DType::F32
        {
            return Err(TensorError::DTypeMismatch {
                expected: DType::F32,
                actual: self.dtype,
            });
        }
        let rank = self.rank();
        if rank < 2
        {
            return Err(TensorError::InvalidAxis { axis: 1, rank });
        }
        let dims = self.shape.dims();
        let strides = self.strides.values();
        let rows = dims[rank - 2];
        let cols = dims[rank - 1];
        let mut start = self.offset_elements;
        for axis in (0..rank - 2).rev()
        {
            if dims[axis] == 0
            {
                return Err(TensorError::ViewOutOfBounds);
            }
            // Empty matrices have no reachable addresses. Their strides need
            // not describe representable offsets, even for a valid batch.
            if rows != 0 && cols != 0
            {
                start += (batch % dims[axis]) * strides[axis];
            }
            batch /= dims[axis];
        }
        if batch != 0
        {
            return Err(TensorError::ViewOutOfBounds);
        }
        let (words, tail) = self.storage.as_chunks::<4>();
        debug_assert!(tail.is_empty());
        Ok(F32MatrixView {
            words: &words[start..],
            rows,
            cols,
            row_stride: strides[rank - 2],
            col_stride: strides[rank - 1],
        })
    }

    /// Return the logical tensor payload in row-major order.
    ///
    /// # Panics
    ///
    /// A zero-stride view can describe more bytes than a `Vec` can hold.
    /// Use [`Self::contiguous`] for a fallible materialisation.
    pub fn to_contiguous_bytes(&self) -> Vec<u8> {
        self.try_contiguous_bytes()
            .expect("tensor payload exceeds Vec capacity")
    }

    /// Borrow the canonical little-endian payload in logical row-major order.
    ///
    /// Each chunk contains whole elements and all chunks have the same size
    /// within one traversal. Chunk boundaries depend on the view. A nonempty
    /// contiguous tensor yields one slice, an empty tensor yields none.
    /// Broadcasts may yield the same storage repeatedly. Traversal needs at
    /// most O(rank) auxiliary space, even for views too large for a Vec.
    ///
    /// ```
    /// use scirust_tensor_core::{Shape, Tensor};
    /// let row = Tensor::from_f32(vec![1., 2.], [1, 2])?;
    /// let matrix = row.broadcast_to(Shape::new([3, 2]))?;
    /// let mut chunks = matrix.logical_byte_chunks();
    /// assert_eq!(chunks.len(), 3);
    /// assert_eq!(chunks.next().unwrap(), row.to_contiguous_bytes());
    /// # Ok::<(), scirust_tensor_core::TensorError>(())
    /// ```
    pub fn logical_byte_chunks(&self) -> impl ExactSizeIterator<Item = &[u8]> + '_ {
        let count = self.numel();
        let width = self.dtype.size_bytes();
        let mut run = 1;
        let mut axes = Vec::new();
        if count != 0
        {
            // Coalesce the contiguous suffix. Singleton strides never affect
            // an address, including a very large step on a one-element slice.
            for (&dim, &stride) in self.shape.dims().iter().zip(self.strides.values()).rev()
            {
                if dim == 1
                {
                    continue;
                }
                if axes.is_empty() && stride == run
                {
                    run *= dim;
                }
                else
                {
                    axes.push((dim, stride, 0usize));
                }
            }
        }
        let mut offset = self.offset_elements;
        let storage = &self.storage[..];
        (0..count / run).map(move |index| {
            // Advance fastest axis first. Rewind before carrying, so even
            // intermediate offsets stay inside the validated view bounds.
            if index != 0
            {
                for (dim, stride, coordinate) in &mut axes
                {
                    if *coordinate < *dim - 1
                    {
                        *coordinate += 1;
                        offset += *stride;
                        break;
                    }
                    offset -= *coordinate * *stride;
                    *coordinate = 0;
                }
            }
            &storage[offset * width..(offset + run) * width]
        })
    }

    fn try_contiguous_bytes(&self) -> Result<Vec<u8>, TensorError> {
        let mut out = Vec::with_capacity(checked_payload_len(self.numel(), self.dtype)?);
        for chunk in self.logical_byte_chunks()
        {
            out.extend_from_slice(chunk);
        }
        Ok(out)
    }

    pub fn to_f32_vec(&self) -> Result<Vec<f32>, TensorError> {
        if self.dtype != DType::F32
        {
            return Err(TensorError::DTypeMismatch {
                expected: DType::F32,
                actual: self.dtype,
            });
        }
        let count = self.numel();
        checked_payload_len(count, self.dtype)?;
        let mut out = Vec::with_capacity(count);
        for chunk in self.logical_byte_chunks()
        {
            let (values, remainder) = chunk.as_chunks::<4>();
            debug_assert!(remainder.is_empty());
            out.extend(values.iter().copied().map(f32::from_le_bytes));
        }
        Ok(out)
    }

    /// Zero-copy reshape. Non-contiguous views must be made contiguous first.
    pub fn reshape(&self, new_shape: Shape) -> Result<Self, TensorError> {
        let requested = checked_numel(&new_shape)?;
        if requested != self.numel()
        {
            return Err(TensorError::ReshapeElementCount {
                current: self.numel(),
                requested,
            });
        }
        if !self.is_contiguous()
        {
            return Err(TensorError::ReshapeRequiresContiguous);
        }
        let strides = Strides::contiguous(&new_shape).map_err(|_| TensorError::ShapeOverflow)?;
        Self::from_shared_parts(
            self.storage.clone(),
            self.dtype,
            new_shape,
            strides,
            self.offset_elements,
            self.device.clone(),
        )
    }

    pub fn transpose(&self, first: usize, second: usize) -> Result<Self, TensorError> {
        if first >= self.rank()
        {
            return Err(TensorError::InvalidAxis {
                axis: first,
                rank: self.rank(),
            });
        }
        if second >= self.rank()
        {
            return Err(TensorError::InvalidAxis {
                axis: second,
                rank: self.rank(),
            });
        }
        let mut permutation: Vec<usize> = (0..self.rank()).collect();
        permutation.swap(first, second);
        self.permute(&permutation)
    }

    pub fn permute(&self, permutation: &[usize]) -> Result<Self, TensorError> {
        if permutation.len() != self.rank()
        {
            return Err(TensorError::InvalidPermutation);
        }
        let mut seen = vec![false; self.rank()];
        for &axis in permutation
        {
            if axis >= self.rank() || seen[axis]
            {
                return Err(TensorError::InvalidPermutation);
            }
            seen[axis] = true;
        }

        let dims = permutation
            .iter()
            .map(|&axis| self.shape.dims()[axis])
            .collect::<Vec<_>>();
        let strides = permutation
            .iter()
            .map(|&axis| self.strides.values()[axis])
            .collect::<Vec<_>>();
        Self::from_shared_parts(
            self.storage.clone(),
            self.dtype,
            Shape::new(dims),
            Strides::new(strides),
            self.offset_elements,
            self.device.clone(),
        )
    }

    /// Positive-step, half-open slice along one axis, implemented as a view.
    /// Empty slices beyond the final stored element use the one-past-end offset.
    pub fn slice(
        &self,
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    ) -> Result<Self, TensorError> {
        if axis >= self.rank()
        {
            return Err(TensorError::InvalidAxis {
                axis,
                rank: self.rank(),
            });
        }
        let dim = self.shape.dims()[axis];
        if step == 0 || start > end || end > dim
        {
            return Err(TensorError::InvalidSlice);
        }
        let span = end - start;
        let new_dim = if span == 0 { 0 } else { 1 + (span - 1) / step };
        let axis_stride = self.strides.values()[axis];
        let new_offset = self
            .offset_elements
            .checked_add(
                start
                    .checked_mul(axis_stride)
                    .ok_or(TensorError::ShapeOverflow)?,
            )
            .ok_or(TensorError::ShapeOverflow)?;
        let new_axis_stride = axis_stride
            .checked_mul(step)
            .ok_or(TensorError::ShapeOverflow)?;

        let mut dims = self.shape.dims().to_vec();
        dims[axis] = new_dim;
        let new_offset = if dims.contains(&0)
        {
            new_offset.min(self.storage.len() / self.dtype.size_bytes())
        }
        else
        {
            new_offset
        };
        let mut strides = self.strides.values().to_vec();
        strides[axis] = new_axis_stride;
        Self::from_shared_parts(
            self.storage.clone(),
            self.dtype,
            Shape::new(dims),
            Strides::new(strides),
            new_offset,
            self.device.clone(),
        )
    }

    /// NumPy-style right-aligned broadcasting as a zero-stride view.
    pub fn broadcast_to(&self, target: Shape) -> Result<Self, TensorError> {
        if target.rank() < self.rank()
        {
            return Err(TensorError::BroadcastMismatch {
                source: self.shape.dims().to_vec(),
                target: target.dims().to_vec(),
            });
        }

        let mut strides = vec![0usize; target.rank()];
        let rank_delta = target.rank() - self.rank();
        for source_axis in 0..self.rank()
        {
            let target_axis = source_axis + rank_delta;
            let source_dim = self.shape.dims()[source_axis];
            let target_dim = target.dims()[target_axis];
            if source_dim == target_dim
            {
                strides[target_axis] = self.strides.values()[source_axis];
            }
            else if source_dim == 1
            {
                strides[target_axis] = 0;
            }
            else
            {
                return Err(TensorError::BroadcastMismatch {
                    source: self.shape.dims().to_vec(),
                    target: target.dims().to_vec(),
                });
            }
        }

        Self::from_shared_parts(
            self.storage.clone(),
            self.dtype,
            target,
            Strides::new(strides),
            self.offset_elements,
            self.device.clone(),
        )
    }

    /// Materialise this value as a compact row-major tensor while preserving
    /// dtype and logical placement metadata.
    pub fn contiguous(&self) -> Result<Self, TensorError> {
        Self::from_bytes(
            self.try_contiguous_bytes()?,
            self.dtype,
            self.shape.clone(),
            self.device.clone(),
        )
    }

    fn from_shared_parts(
        storage: Arc<[u8]>,
        dtype: DType,
        shape: Shape,
        strides: Strides,
        offset_elements: usize,
        device: TensorDevice,
    ) -> Result<Self, TensorError> {
        if shape.rank() != strides.values().len()
        {
            return Err(TensorError::RankMismatch {
                shape_rank: shape.rank(),
                stride_rank: strides.values().len(),
            });
        }
        let width = dtype.size_bytes();
        if storage.len().checked_rem(width) != Some(0)
        {
            return Err(TensorError::ViewOutOfBounds);
        }
        let storage_elements = storage.len() / width;
        validate_view_bounds(&shape, &strides, offset_elements, storage_elements)?;
        Ok(Self {
            storage,
            dtype,
            shape,
            strides,
            offset_elements,
            device,
        })
    }
}

// A virtual broadcast need not fit in a Vec. Check the byte bound only
// when materialising it, so callers can still slice it into smaller views.
fn checked_payload_len(count: usize, dtype: DType) -> Result<usize, TensorError> {
    count
        .checked_mul(dtype.size_bytes())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(TensorError::ShapeOverflow)
}

fn checked_numel(shape: &Shape) -> Result<usize, TensorError> {
    shape
        .checked_num_elements()
        .map_err(|_| TensorError::ShapeOverflow)
}

fn validate_view_bounds(
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    storage_elements: usize,
) -> Result<(), TensorError> {
    let numel = checked_numel(shape)?;
    if numel == 0
    {
        return if offset <= storage_elements
        {
            Ok(())
        }
        else
        {
            Err(TensorError::ViewOutOfBounds)
        };
    }

    let mut max_index = offset;
    for (&dim, &stride) in shape.dims().iter().zip(strides.values())
    {
        debug_assert!(dim > 0);
        max_index = max_index
            .checked_add(
                (dim - 1)
                    .checked_mul(stride)
                    .ok_or(TensorError::ShapeOverflow)?,
            )
            .ok_or(TensorError::ShapeOverflow)?;
    }
    if max_index >= storage_elements
    {
        Err(TensorError::ViewOutOfBounds)
    }
    else
    {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_and_slice_share_storage() {
        let tensor = Tensor::from_f32((0..12).map(|v| v as f32).collect(), vec![3, 4]).unwrap();
        let transposed = tensor.transpose(0, 1).unwrap();
        let sliced = transposed.slice(0, 1, 4, 2).unwrap();

        assert!(tensor.shares_storage_with(&transposed));
        assert!(tensor.shares_storage_with(&sliced));
        assert_eq!(transposed.shape().dims(), &[4, 3]);
        assert_eq!(sliced.shape().dims(), &[2, 3]);
        assert_eq!(sliced.to_f32_vec().unwrap(), vec![1., 5., 9., 3., 7., 11.]);
    }

    #[test]
    fn reshape_is_zero_copy_for_contiguous_values() {
        let tensor = Tensor::from_f32(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).unwrap();
        let reshaped = tensor.reshape(Shape::new(vec![3, 2])).unwrap();
        assert!(tensor.shares_storage_with(&reshaped));
        assert_eq!(reshaped.to_f32_vec().unwrap(), vec![1., 2., 3., 4., 5., 6.]);
    }

    #[test]
    fn broadcast_uses_zero_strides_and_materialises_correctly() {
        let row = Tensor::from_f32(vec![10., 20., 30.], vec![1, 3]).unwrap();
        let broadcast = row.broadcast_to(Shape::new(vec![2, 3])).unwrap();
        assert_eq!(broadcast.strides().values(), &[0, 1]);
        assert!(row.shares_storage_with(&broadcast));
        assert_eq!(
            broadcast.to_f32_vec().unwrap(),
            vec![10., 20., 30., 10., 20., 30.]
        );
    }

    #[test]
    fn non_contiguous_reshape_requires_materialisation() {
        let tensor = Tensor::from_f32(vec![1., 2., 3., 4.], vec![2, 2]).unwrap();
        let transpose = tensor.transpose(0, 1).unwrap();
        assert_eq!(
            transpose.reshape(Shape::new(vec![4])),
            Err(TensorError::ReshapeRequiresContiguous)
        );
        let compact = transpose.contiguous().unwrap();
        assert_eq!(
            compact
                .reshape(Shape::new(vec![4]))
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            vec![1., 3., 2., 4.]
        );
    }

    #[test]
    fn dtype_is_not_implicitly_reinterpreted() {
        let tensor = Tensor::from_i64(vec![1, 2], vec![2]).unwrap();
        assert_eq!(tensor.dtype(), DType::I64);
        assert!(matches!(
            tensor.to_f32_vec(),
            Err(TensorError::DTypeMismatch { .. })
        ));
    }

    #[test]
    fn zeros_rejects_unrepresentable_allocation() {
        let shape = Shape::new([isize::MAX as usize / 8 + 1]);
        assert_eq!(
            Tensor::zeros(DType::F64, shape, TensorDevice::Host),
            Err(TensorError::ShapeOverflow)
        );
    }

    #[test]
    fn huge_broadcast_can_be_sliced_but_not_materialised() {
        for n in [isize::MAX as usize / 4 + 1, usize::MAX]
        {
            let view = Tensor::scalar_f32(7.)
                .broadcast_to(Shape::new([n]))
                .unwrap();
            let last = view.slice(0, n - 1, n, 1).unwrap();
            assert_eq!(last.to_f32_vec().unwrap(), vec![7.]);
            assert_eq!(view.to_f32_vec(), Err(TensorError::ShapeOverflow));
            assert_eq!(view.contiguous(), Err(TensorError::ShapeOverflow));
        }
    }

    #[test]
    fn slicing_an_empty_or_stepped_view_keeps_an_in_bounds_empty_offset() {
        let empty = Tensor::from_f32(vec![], [0, 3]).unwrap();
        let column = empty.slice(1, 1, 2, 1).unwrap();
        assert_eq!(column.shape().dims(), &[0, 1]);
        assert_eq!(column.storage_offset(), 0);
        assert!(column.to_contiguous_bytes().is_empty());

        let t = Tensor::from_f32(vec![1., 2., 3., 4., 5.], [5]).unwrap();
        let odds = t.slice(0, 0, 5, 2).unwrap();
        let end = odds.slice(0, 3, 3, 1).unwrap();
        assert_eq!(end.storage_offset(), t.numel());
        assert!(end.shares_storage_with(&t));
        assert!(end.to_f32_vec().unwrap().is_empty());
        assert_eq!(odds.slice(0, 4, 4, 1), Err(TensorError::InvalidSlice));
    }

    #[test]
    fn materialisation_matches_row_major_oracle_for_offset_and_strided_views() {
        let values = [0x8000_0000u32, 0x7fc0_0001, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let t = Tensor::from_f32(values.map(f32::from_bits).to_vec(), [3, 4]).unwrap();
        let rows = t.slice(0, 1, 3, 1).unwrap();
        let columns = t.slice(1, 1, 3, 1).unwrap();
        let transposed = columns.transpose(0, 1).unwrap();
        for (view, indices) in [
            (&rows, &[4, 5, 6, 7, 8, 9, 10, 11][..]),
            (&columns, &[1, 2, 5, 6, 9, 10]),
            (&transposed, &[1, 5, 9, 2, 6, 10]),
        ]
        {
            let expected: Vec<u32> = indices.iter().map(|&i| values[i]).collect();
            let bytes: Vec<u8> = expected.iter().flat_map(|x| x.to_le_bytes()).collect();
            let actual: Vec<u32> = view
                .to_f32_vec()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect();
            assert_eq!(actual, expected);
            assert_eq!(view.to_contiguous_bytes(), bytes);
        }
        let wide = Tensor::from_i64(vec![1, 2, 3, 4], [2, 2]).unwrap();
        let row = wide.slice(0, 1, 2, 1).unwrap();
        assert_eq!(
            row.to_contiguous_bytes(),
            [3i64.to_le_bytes(), 4i64.to_le_bytes()].concat()
        );
    }

    #[test]
    fn chunks_borrow_only_the_logical_range_and_skip_singletons() {
        let t = Tensor::from_i64((0..24).collect(), [2, 3, 4]).unwrap();
        let view = t.slice(1, 1, 2, 7).unwrap();
        let chunks: Vec<_> = view.logical_byte_chunks().collect();
        assert_eq!(chunks.len(), 2);
        assert!(std::ptr::eq(chunks[0], &t.storage[32..64]));
        assert!(std::ptr::eq(chunks[1], &t.storage[128..160]));
        assert_eq!(t.logical_byte_chunks().len(), 1);
        assert_eq!(
            t.slice(0, 2, 2, 1).unwrap().logical_byte_chunks().next(),
            None
        );
        let last = Tensor::from_i64(vec![0, 1], [2])
            .unwrap()
            .slice(0, 1, 2, usize::MAX)
            .unwrap();
        assert_eq!(
            last.logical_byte_chunks().next().unwrap(),
            1i64.to_le_bytes()
        );
    }

    #[test]
    fn huge_virtual_payload_can_be_consumed_lazily() {
        let scalar = Tensor::scalar_f32(-0.);
        let view = scalar.broadcast_to(Shape::new([usize::MAX])).unwrap();
        let mut chunks = view.logical_byte_chunks();
        assert_eq!(chunks.len(), usize::MAX);
        for _ in 0..3
        {
            assert_eq!(chunks.next().unwrap(), (-0.0f32).to_le_bytes());
        }
        assert_eq!(chunks.len(), usize::MAX - 3);
    }

    #[test]
    fn permuted_stepped_broadcast_matches_nested_loops_at_every_width() {
        for dtype in [DType::U8, DType::Bf16, DType::F32, DType::I64]
        {
            let width = dtype.size_bytes();
            let bytes: Vec<_> = (0..60 * width).map(|i| i as u8).collect();
            let source = Tensor::from_bytes(
                bytes.clone(),
                dtype,
                Shape::new([3, 4, 5]),
                TensorDevice::Host,
            )
            .unwrap();
            let view = source
                .slice(1, 1, 4, 2)
                .unwrap()
                .permute(&[1, 0, 2])
                .unwrap()
                .broadcast_to(Shape::new([2, 2, 3, 5]))
                .unwrap();
            let mut expected = Vec::new();
            for _ in 0..2
            {
                for j in [1, 3]
                {
                    for i in 0..3
                    {
                        let start = (4 * i + j) * 5 * width;
                        expected.extend_from_slice(&bytes[start..start + 5 * width]);
                    }
                }
            }
            assert_eq!(view.logical_byte_chunks().len(), 12);
            assert_eq!(view.to_contiguous_bytes(), expected);
        }
    }

    #[test]
    fn matrix_view_tracks_offsets_permuted_batches_and_steps() {
        let t = Tensor::from_f32((0..120).map(|i| i as f32).collect(), [2, 3, 4, 5]).unwrap();
        let v = t.permute(&[1, 0, 3, 2]).unwrap().slice(2, 1, 5, 2).unwrap();
        for batch in 0..6
        {
            let matrix = v.f32_matrix(batch).unwrap();
            assert_eq!(matrix.dimensions(), (2, 4));
            for row in 0..2
            {
                for col in 0..4
                {
                    let i = (((batch % 2) * 3 + batch / 2) * 4 + col) * 5 + 1 + 2 * row;
                    assert_eq!(matrix.get(row, col), Some(i as f32));
                }
            }
            assert_eq!(matrix.get(0, 4), None);
            assert_eq!(matrix.get(2, 0), None);
            assert_eq!(matrix.get(usize::MAX, usize::MAX), None);
        }
        assert!(matches!(v.f32_matrix(6), Err(TensorError::ViewOutOfBounds)));
    }

    #[test]
    fn matrix_view_checks_rank_dtype_empty_axes_and_virtual_batches() {
        let scalar = Tensor::scalar_f32(-0.);
        assert!(matches!(
            scalar.f32_matrix(0),
            Err(TensorError::InvalidAxis { .. })
        ));
        let wrong = Tensor::from_i64(vec![1], [1, 1]).unwrap();
        assert!(matches!(
            wrong.f32_matrix(0),
            Err(TensorError::DTypeMismatch { .. })
        ));
        let huge = scalar.broadcast_to(Shape::new([usize::MAX, 1, 1])).unwrap();
        let matrix = huge.f32_matrix(usize::MAX - 1).unwrap();
        assert_eq!(matrix.get(0, 0).unwrap().to_bits(), (-0.0f32).to_bits());
        assert!(matches!(
            huge.f32_matrix(usize::MAX),
            Err(TensorError::ViewOutOfBounds)
        ));
        let none = Tensor::from_f32(vec![], [0, 2, 3]).unwrap();
        assert!(matches!(
            none.f32_matrix(0),
            Err(TensorError::ViewOutOfBounds)
        ));
        let empty = Tensor::from_f32(vec![], [2, 0, 3]).unwrap();
        assert_eq!(empty.f32_matrix(1).unwrap().dimensions(), (0, 3));
        let sliced = Tensor::from_f32(vec![1., 2., 3.], [3, 1, 1])
            .unwrap()
            .slice(2, 1, 1, 1)
            .unwrap();
        assert_eq!(sliced.f32_matrix(2).unwrap().get(0, 0), None);
        assert!(matches!(
            sliced.f32_matrix(3),
            Err(TensorError::ViewOutOfBounds)
        ));
        let wide = scalar.broadcast_to(Shape::new([1, usize::MAX])).unwrap();
        assert_eq!(
            wide.f32_matrix(0).unwrap().get(0, usize::MAX - 1),
            Some(-0.)
        );
        assert!(matches!(
            wide.f32_matrix(1),
            Err(TensorError::ViewOutOfBounds)
        ));
    }
}
