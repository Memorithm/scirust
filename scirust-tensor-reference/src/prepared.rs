use scirust_compute::{DType, KernelFormat, KernelModule};
use scirust_tensor_compile::LogicalKernelId;

use crate::artifact::{ReferenceAttributes, ReferenceKernelArtifact};
use crate::error::ReferenceExecutionError;
use crate::format::{REFERENCE_MAX_RANK, ReferenceOpcode};

/// Upper bound on rank, as a `usize`, matching [`REFERENCE_MAX_RANK`].
pub(crate) const MAX_RANK: usize = REFERENCE_MAX_RANK as usize;

/// Attribute payload converted once, at preparation, into the exact form the
/// executor needs.
///
/// `MatrixProduct` is derived from tensor layouts in the Reference artefact; it
/// is runtime preparation metadata, not an additional wire-format attribute.
#[derive(Debug, Clone)]
pub(crate) enum PreparedAttributes {
    None,
    Scale {
        factor: f32,
    },
    Permute {
        input_dims: Vec<usize>,
        output_dims: Vec<usize>,
        input_strides: Vec<usize>,
        output_strides: Vec<usize>,
        permutation: Vec<usize>,
    },
    MatrixProduct {
        batches: usize,
        m: usize,
        k: usize,
        n: usize,
    },
}

/// A Reference artefact decoded, validated and converted into the form the CPU
/// interpreter executes.
///
/// Holds no pointer, no borrowed data, no device handle and no backend buffer:
/// it is `'static` and independent of any invocation. All fields are private,
/// and the only ways to build one are [`Self::from_artifact`] and
/// [`Self::from_kernel_module`], both of which reject anything they cannot
/// execute.
///
/// `Exp` and `Log` are rejected **here**, at preparation, rather than at
/// execution: a caller learns that a kernel is not executable before it ever
/// assembles operand buffers for it.
#[derive(Debug, Clone)]
pub struct PreparedReferenceKernel {
    kernel_id: LogicalKernelId,
    opcode: ReferenceOpcode,
    dtype: DType,
    operand_lengths: Vec<usize>,
    result_length: usize,
    prepared_attributes: PreparedAttributes,
}

impl PreparedReferenceKernel {
    /// Prepares a decoded artefact for CPU execution.
    ///
    /// Rejects a non-`F32` element type, `Exp`, `Log`, and any attribute payload
    /// inconsistent with the opcode. Converts every `u64` dimension and element
    /// count to `usize` through a checked conversion, precomputes `Permute`
    /// strides, and extracts checked matrix-product dimensions once.
    pub fn from_artifact(
        artifact: &ReferenceKernelArtifact,
    ) -> Result<Self, ReferenceExecutionError> {
        let opcode = artifact.opcode();

        // Reject what this interpreter cannot evaluate, before any other work.
        match opcode
        {
            ReferenceOpcode::Exp | ReferenceOpcode::Log =>
            {
                return Err(ReferenceExecutionError::DeterministicMathUnavailable { opcode });
            },
            ReferenceOpcode::ReluGrad
            | ReferenceOpcode::BroadcastTo
            | ReferenceOpcode::ReduceSumTo =>
            {
                return Err(ReferenceExecutionError::UnsupportedOpcode { opcode });
            },
            ReferenceOpcode::Relu
            | ReferenceOpcode::ZerosLike
            | ReferenceOpcode::OnesLike
            | ReferenceOpcode::Scale
            | ReferenceOpcode::Add
            | ReferenceOpcode::Sub
            | ReferenceOpcode::Mul
            | ReferenceOpcode::Div
            | ReferenceOpcode::ShapeCopy
            | ReferenceOpcode::Permute
            | ReferenceOpcode::MatMul
            | ReferenceOpcode::BatchMatMul =>
            {},
        }

        let dtype = artifact.dtype();
        if dtype != DType::F32
        {
            return Err(ReferenceExecutionError::UnsupportedDType { dtype });
        }

        let mut operand_lengths = Vec::with_capacity(artifact.operands().len());
        for layout in artifact.operands()
        {
            operand_lengths.push(checked_usize(layout.elements())?);
        }
        let result_length = checked_usize(artifact.result().elements())?;

        let prepared_attributes = match (opcode, artifact.attributes())
        {
            (ReferenceOpcode::Scale, ReferenceAttributes::Scale { factor_bits }) =>
            {
                PreparedAttributes::Scale {
                    factor: f32::from_bits(*factor_bits),
                }
            },
            (ReferenceOpcode::Permute, ReferenceAttributes::Permute { axes }) =>
            {
                let operand = artifact
                    .operands()
                    .first()
                    .ok_or(ReferenceExecutionError::AttributeMismatch { opcode })?;

                let input_dims = checked_dims(operand.dims())?;
                let output_dims = checked_dims(artifact.result().dims())?;

                if axes.len() > MAX_RANK
                    || input_dims.len() > MAX_RANK
                    || output_dims.len() > MAX_RANK
                {
                    return Err(ReferenceExecutionError::InternalIndexOutOfBounds);
                }

                let mut permutation = Vec::with_capacity(axes.len());
                for &axis in axes
                {
                    permutation.push(usize::from(axis));
                }

                let input_strides = row_major_strides(&input_dims)?;
                let output_strides = row_major_strides(&output_dims)?;

                PreparedAttributes::Permute {
                    input_dims,
                    output_dims,
                    input_strides,
                    output_strides,
                    permutation,
                }
            },
            (ReferenceOpcode::MatMul | ReferenceOpcode::BatchMatMul, ReferenceAttributes::None) =>
            {
                prepare_matrix_product(artifact, opcode)?
            },
            (
                ReferenceOpcode::Relu
                | ReferenceOpcode::ZerosLike
                | ReferenceOpcode::OnesLike
                | ReferenceOpcode::Add
                | ReferenceOpcode::Sub
                | ReferenceOpcode::Mul
                | ReferenceOpcode::Div
                | ReferenceOpcode::ShapeCopy,
                ReferenceAttributes::None,
            ) => PreparedAttributes::None,
            _ =>
            {
                return Err(ReferenceExecutionError::AttributeMismatch { opcode });
            },
        };

        Ok(Self {
            kernel_id: artifact.kernel_id(),
            opcode,
            dtype,
            operand_lengths,
            result_length,
            prepared_attributes,
        })
    }

    /// Prepares a [`KernelModule`] for CPU execution.
    pub fn from_kernel_module(module: &KernelModule) -> Result<Self, ReferenceExecutionError> {
        if module.format != KernelFormat::Reference
        {
            return Err(ReferenceExecutionError::WrongKernelFormat {
                found: module.format,
            });
        }

        let artifact = ReferenceKernelArtifact::decode(&module.code)
            .map_err(ReferenceExecutionError::InvalidEncoding)?;

        let expected = artifact.entry_point();
        if module.entry_point != expected
        {
            return Err(ReferenceExecutionError::EntryPointMismatch {
                expected,
                found: module.entry_point.clone(),
            });
        }

        Self::from_artifact(&artifact)
    }

    /// The canonical [`LogicalKernelId`] this kernel was generated from.
    pub const fn kernel_id(&self) -> LogicalKernelId {
        self.kernel_id
    }

    pub const fn opcode(&self) -> ReferenceOpcode {
        self.opcode
    }

    /// Element type of every operand and of the result. Always `F32` for a
    /// kernel this crate agreed to prepare.
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Element count each operand slice must hold, in operand order.
    pub fn operand_lengths(&self) -> &[usize] {
        &self.operand_lengths
    }

    /// Element count the output slice must hold.
    pub const fn result_length(&self) -> usize {
        self.result_length
    }

    pub(crate) const fn attributes(&self) -> &PreparedAttributes {
        &self.prepared_attributes
    }
}

fn prepare_matrix_product(
    artifact: &ReferenceKernelArtifact,
    opcode: ReferenceOpcode,
) -> Result<PreparedAttributes, ReferenceExecutionError> {
    let lhs = artifact
        .operands()
        .first()
        .ok_or(ReferenceExecutionError::AttributeMismatch { opcode })?;
    let rhs = artifact
        .operands()
        .get(1)
        .ok_or(ReferenceExecutionError::AttributeMismatch { opcode })?;
    let lhs_dims = checked_dims(lhs.dims())?;
    let rhs_dims = checked_dims(rhs.dims())?;
    let output_dims = checked_dims(artifact.result().dims())?;

    let rank = lhs_dims.len();
    let batched = opcode == ReferenceOpcode::BatchMatMul;
    if (!batched && (rank != 2 || rhs_dims.len() != 2 || output_dims.len() != 2))
        || (batched && (rank < 3 || rhs_dims.len() != rank || output_dims.len() != rank))
    {
        return Err(ReferenceExecutionError::AttributeMismatch { opcode });
    }

    let matrix_axis = rank - 2;
    let prefixes_match = !batched
        || (lhs_dims[..matrix_axis] == rhs_dims[..matrix_axis]
            && lhs_dims[..matrix_axis] == output_dims[..matrix_axis]);
    let matrix_contract = lhs_dims.get(matrix_axis + 1) == rhs_dims.get(matrix_axis)
        && output_dims.get(matrix_axis) == lhs_dims.get(matrix_axis)
        && output_dims.get(matrix_axis + 1) == rhs_dims.get(matrix_axis + 1);
    if !prefixes_match || !matrix_contract
    {
        return Err(ReferenceExecutionError::AttributeMismatch { opcode });
    }

    let batches = if batched
    {
        checked_product(&lhs_dims[..matrix_axis])?
    }
    else
    {
        1
    };

    Ok(PreparedAttributes::MatrixProduct {
        batches,
        m: lhs_dims[matrix_axis],
        k: lhs_dims[matrix_axis + 1],
        n: rhs_dims[matrix_axis + 1],
    })
}

fn row_major_strides(dims: &[usize]) -> Result<Vec<usize>, ReferenceExecutionError> {
    let mut strides = vec![0usize; dims.len()];
    let mut accumulator = 1usize;

    for axis in (0..dims.len()).rev()
    {
        let stride = strides
            .get_mut(axis)
            .ok_or(ReferenceExecutionError::InternalIndexOutOfBounds)?;
        *stride = accumulator;

        let dim = *dims
            .get(axis)
            .ok_or(ReferenceExecutionError::InternalIndexOutOfBounds)?;
        accumulator = accumulator
            .checked_mul(dim)
            .ok_or(ReferenceExecutionError::IndexOverflow)?;
    }

    Ok(strides)
}

fn checked_product(dims: &[usize]) -> Result<usize, ReferenceExecutionError> {
    let mut product = 1usize;
    for &dimension in dims
    {
        product = product
            .checked_mul(dimension)
            .ok_or(ReferenceExecutionError::IndexOverflow)?;
    }
    Ok(product)
}

/// Checked `u64 -> usize` conversion for one dimension or element count.
fn checked_usize(value: u64) -> Result<usize, ReferenceExecutionError> {
    usize::try_from(value)
        .map_err(|_| ReferenceExecutionError::DimensionConversionOverflow { dimension: value })
}

/// Checked `u64 -> usize` conversion for a whole dimension list.
fn checked_dims(dims: &[u64]) -> Result<Vec<usize>, ReferenceExecutionError> {
    let mut converted = Vec::with_capacity(dims.len());
    for &dim in dims
    {
        converted.push(checked_usize(dim)?);
    }

    Ok(converted)
}
