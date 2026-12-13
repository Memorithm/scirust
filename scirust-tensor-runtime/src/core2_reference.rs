use std::fmt;

use scirust_tensor_core::{Strides, Tensor, TensorDevice, TensorError};
use scirust_tensor_ir::{
    ConstantId, DType, Graph, GraphError, Node, NodeId, Operation, SemanticError, Shape,
    TensorType, validate_semantics,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Core2RuntimeError {
    InvalidGraph(GraphError),
    InvalidSemantics(SemanticError),
    MissingInput(NodeId),
    DuplicateInput(NodeId),
    MissingConstant(ConstantId),
    DuplicateConstant(ConstantId),
    TypeMismatch { node: NodeId },
    HostReferenceRequired { node: NodeId },
    UnsupportedDType { node: NodeId, dtype: DType },
    InvalidScale { node: NodeId },
    UnsupportedOperation { node: NodeId, operation: Operation },
    Tensor(TensorError),
}

impl fmt::Display for Core2RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self
        {
            Self::InvalidGraph(error) => write!(f, "invalid Core2 graph: {error}"),
            Self::InvalidSemantics(error) => write!(f, "invalid Core2 tensor semantics: {error}"),
            Self::MissingInput(node) => write!(f, "missing Core2 input node {}", node.get()),
            Self::DuplicateInput(node) => write!(f, "duplicate Core2 input node {}", node.get()),
            Self::MissingConstant(id) => write!(f, "missing Core2 constant {}", id.get()),
            Self::DuplicateConstant(id) => write!(f, "duplicate Core2 constant {}", id.get()),
            Self::TypeMismatch { node } =>
            {
                write!(f, "Core2 value type mismatch at node {}", node.get())
            },
            Self::HostReferenceRequired { node } => write!(
                f,
                "Core2 reference runtime requires Host placement at node {}",
                node.get()
            ),
            Self::UnsupportedDType { node, dtype } => write!(
                f,
                "Core2 reference runtime does not yet execute dtype {dtype:?} at node {}",
                node.get()
            ),
            Self::InvalidScale { node } => write!(
                f,
                "Core2 scale attribute is not an F32 scalar at node {}",
                node.get()
            ),
            Self::UnsupportedOperation { node, operation } => write!(
                f,
                "Core2 reference runtime has no executor for node {} operation {operation:?}",
                node.get()
            ),
            Self::Tensor(error) => write!(f, "Core2 tensor error: {error}"),
        }
    }
}

impl std::error::Error for Core2RuntimeError {}

impl From<GraphError> for Core2RuntimeError {
    fn from(value: GraphError) -> Self {
        Self::InvalidGraph(value)
    }
}

impl From<TensorError> for Core2RuntimeError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Core2Inputs {
    values: Vec<(NodeId, Tensor)>,
}

impl Core2Inputs {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, node: NodeId, tensor: Tensor) -> Result<(), Core2RuntimeError> {
        if self.values.iter().any(|(existing, _)| *existing == node)
        {
            return Err(Core2RuntimeError::DuplicateInput(node));
        }
        self.values.push((node, tensor));
        Ok(())
    }

    fn get(&self, node: NodeId) -> Option<&Tensor> {
        self.values
            .iter()
            .find(|(candidate, _)| *candidate == node)
            .map(|(_, tensor)| tensor)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Core2Constants {
    values: Vec<(ConstantId, Tensor)>,
}

impl Core2Constants {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, id: ConstantId, tensor: Tensor) -> Result<(), Core2RuntimeError> {
        if self.values.iter().any(|(existing, _)| *existing == id)
        {
            return Err(Core2RuntimeError::DuplicateConstant(id));
        }
        self.values.push((id, tensor));
        Ok(())
    }

    fn get(&self, id: ConstantId) -> Option<&Tensor> {
        self.values
            .iter()
            .find(|(candidate, _)| *candidate == id)
            .map(|(_, tensor)| tensor)
    }
}

#[derive(Debug, Clone)]
pub struct Core2Outputs {
    values: Vec<(NodeId, Tensor)>,
}

impl Core2Outputs {
    pub fn values(&self) -> &[(NodeId, Tensor)] {
        &self.values
    }

    pub fn get(&self, node: NodeId) -> Option<&Tensor> {
        self.values
            .iter()
            .find(|(candidate, _)| *candidate == node)
            .map(|(_, tensor)| tensor)
    }
}

/// Prepared deterministic CPU oracle for the canonical Core2 IR.
///
/// This path intentionally favors semantic coverage and auditability. Compiled
/// backends can be tested against it without sharing their lowering code.
#[derive(Debug, Clone)]
pub struct Core2ReferenceSession {
    graph: Graph,
    constants: Core2Constants,
    // Index of the last consuming node. Outputs live until extraction.
    last_use: Vec<usize>,
    // At these ReLU nodes the matrix input is needed only as a sign test
    // after this step. Its slot can share the activation's storage.
    share_relu: Vec<bool>,
}

impl Core2ReferenceSession {
    pub fn prepare(graph: Graph, constants: Core2Constants) -> Result<Self, Core2RuntimeError> {
        graph.validate()?;
        validate_semantics(&graph).map_err(Core2RuntimeError::InvalidSemantics)?;

        for (index, node) in graph.nodes().iter().enumerate()
        {
            let node_id = NodeId::new(index as u32);
            require_f32(node_id, &node.output)?;
            if let Operation::Constant { id } = &node.operation
            {
                let tensor = constants
                    .get(*id)
                    .ok_or(Core2RuntimeError::MissingConstant(*id))?;
                validate_value(node_id, tensor, &node.output)?;
            }
        }

        // Validation guarantees topological order. Unused values expire as
        // soon as they have been computed and checked, including dead inputs.
        let mut last_use: Vec<_> = (0..graph.nodes().len()).collect();
        let mut last_full_read = last_use.clone();
        for (index, node) in graph.nodes().iter().enumerate()
        {
            for (position, input) in node.inputs.iter().enumerate()
            {
                let slot = input.get() as usize;
                last_use[slot] = index;
                // Only the primal argument of ReluGrad observes just x > 0.
                // Its tangent argument must retain the exact original bits.
                if position != 0 || !matches!(node.operation, Operation::ReluGrad)
                {
                    last_full_read[slot] = index;
                }
            }
        }
        for output in graph.outputs()
        {
            let slot = output.get() as usize;
            last_use[slot] = graph.nodes().len();
            last_full_read[slot] = graph.nodes().len();
        }
        let mut share_relu = vec![false; graph.nodes().len()];
        for (index, node) in graph.nodes().iter().enumerate()
        {
            if matches!(node.operation, Operation::Relu) && last_use[index] > index
            {
                let input = node.inputs[0].get() as usize;
                share_relu[index] = matches!(
                    graph.nodes()[input].operation,
                    Operation::MatMul | Operation::BatchMatMul
                ) && last_full_read[input] == index
                    && last_use[input] > index;
            }
        }
        Ok(Self {
            graph,
            constants,
            last_use,
            share_relu,
        })
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    pub fn execute(&self, inputs: &Core2Inputs) -> Result<Core2Outputs, Core2RuntimeError> {
        let mut values: Vec<Option<Tensor>> = vec![None; self.graph.nodes().len()];

        for (index, node) in self.graph.nodes().iter().enumerate()
        {
            let node_id = NodeId::new(index as u32);
            let value = self.execute_node(node_id, node, &values, inputs)?;
            validate_value(node_id, &value, &node.output)?;
            // Finish reading all operands before releasing any of them:
            // a node may read the same input twice, or return a shared view.
            for input in &node.inputs
            {
                let slot = input.get() as usize;
                if self.last_use[slot] == index
                {
                    values[slot] = None;
                }
            }
            if self.share_relu[index]
            {
                // max(x, 0) > 0 iff x > 0, including NaNs and signed zeros.
                // No remaining read of this slot can observe any other bits.
                values[node.inputs[0].get() as usize] = Some(value.clone());
            }
            if self.last_use[index] != index
            {
                values[index] = Some(value);
            }
        }

        let mut outputs = Vec::with_capacity(self.graph.outputs().len());
        for &output in self.graph.outputs()
        {
            outputs.push((output, value_at(&values, output)?.clone()));
        }
        Ok(Core2Outputs { values: outputs })
    }

    fn execute_node(
        &self,
        node_id: NodeId,
        node: &Node,
        values: &[Option<Tensor>],
        inputs: &Core2Inputs,
    ) -> Result<Tensor, Core2RuntimeError> {
        match &node.operation
        {
            Operation::Input { .. } =>
            {
                let tensor = inputs
                    .get(node_id)
                    .ok_or(Core2RuntimeError::MissingInput(node_id))?;
                validate_value(node_id, tensor, &node.output)?;
                Ok(tensor.clone())
            },
            Operation::Constant { id } => Ok(self
                .constants
                .get(*id)
                .ok_or(Core2RuntimeError::MissingConstant(*id))?
                .clone()),
            Operation::Add => binary_f32(values, node, |a, b| a + b),
            Operation::Sub => binary_f32(values, node, |a, b| a - b),
            Operation::Mul => binary_f32(values, node, |a, b| a * b),
            Operation::Div => binary_f32(values, node, |a, b| a / b),
            Operation::Scale { factor } =>
            {
                let factor = factor
                    .as_f32()
                    .ok_or(Core2RuntimeError::InvalidScale { node: node_id })?;
                unary_f32(values, node, |value| value * factor)
            },
            Operation::Relu => unary_f32(values, node, |value| value.max(0.0)),
            Operation::Exp => unary_f32(values, node, f32::exp),
            Operation::Log => unary_f32(values, node, f32::ln),
            Operation::ReluGrad =>
            {
                binary_f32(
                    values,
                    node,
                    |primal, tangent| {
                        if primal > 0.0 { tangent } else { 0.0 }
                    },
                )
            },
            Operation::ZerosLike => Ok(Tensor::zeros(
                DType::F32,
                node.output.shape.clone(),
                TensorDevice::Host,
            )?),
            Operation::OnesLike =>
            {
                let shape = &node.output.shape;
                let count = checked_f32_count(shape)?;
                Ok(Tensor::from_bytes(
                    1.0f32.to_le_bytes().repeat(count),
                    DType::F32,
                    shape.clone(),
                    TensorDevice::Host,
                )?)
            },
            Operation::MatMul | Operation::BatchMatMul => matmul_f32(values, node),
            Operation::Reshape { shape } =>
            {
                let input = value_at(values, node.inputs[0])?;
                if input.is_contiguous()
                {
                    Ok(input.reshape(shape.clone())?)
                }
                else
                {
                    Ok(input.contiguous()?.reshape(shape.clone())?)
                }
            },
            Operation::Transpose { permutation } =>
            {
                Ok(value_at(values, node.inputs[0])?.permute(permutation)?)
            },
            Operation::BroadcastTo { shape } =>
            {
                Ok(value_at(values, node.inputs[0])?.broadcast_to(shape.clone())?)
            },
            Operation::ReduceSumTo { shape } =>
            {
                reduce_sum_to_f32(value_at(values, node.inputs[0])?, shape)
            },
            Operation::StopGradient | Operation::Checkpoint =>
            {
                Ok(value_at(values, node.inputs[0])?.clone())
            },
            operation => Err(Core2RuntimeError::UnsupportedOperation {
                node: node_id,
                operation: operation.clone(),
            }),
        }
    }
}

fn value_at(values: &[Option<Tensor>], id: NodeId) -> Result<&Tensor, Core2RuntimeError> {
    values
        .get(id.get() as usize)
        .and_then(Option::as_ref)
        .ok_or(Core2RuntimeError::MissingInput(id))
}

fn require_f32(node: NodeId, ty: &TensorType) -> Result<(), Core2RuntimeError> {
    if ty.dtype == DType::F32
    {
        Ok(())
    }
    else
    {
        Err(Core2RuntimeError::UnsupportedDType {
            node,
            dtype: ty.dtype,
        })
    }
}

fn validate_value(node: NodeId, tensor: &Tensor, ty: &TensorType) -> Result<(), Core2RuntimeError> {
    if tensor.dtype() != ty.dtype || tensor.shape() != &ty.shape
    {
        return Err(Core2RuntimeError::TypeMismatch { node });
    }
    if tensor.device() != &TensorDevice::Host
    {
        return Err(Core2RuntimeError::HostReferenceRequired { node });
    }
    Ok(())
}

// Shape validation alone cannot guarantee a materialisable result. A
// broadcast can be virtual and an empty contraction can have a large output.
fn checked_f32_count(shape: &Shape) -> Result<usize, TensorError> {
    let count = shape
        .checked_num_elements()
        .map_err(|_| TensorError::ShapeOverflow)?;
    if count > isize::MAX as usize / size_of::<f32>()
    {
        return Err(TensorError::ShapeOverflow);
    }
    Ok(count)
}

// Preparation and validate_value guarantee f32 inputs. Chunk boundaries
// can differ between operands, so pair the decoded elements, not the runs.
fn logical_f32(input: &Tensor) -> impl Iterator<Item = f32> + '_ {
    debug_assert_eq!(input.dtype(), DType::F32);
    input.logical_byte_chunks().flat_map(|chunk| {
        let (words, tail) = chunk.as_chunks::<4>();
        debug_assert!(tail.is_empty());
        words.iter().copied().map(f32::from_le_bytes)
    })
}

fn collect_f32(
    shape: &Shape,
    values: impl Iterator<Item = f32>,
) -> Result<Tensor, Core2RuntimeError> {
    let count = checked_f32_count(shape)?;
    let mut bytes = Vec::with_capacity(count * size_of::<f32>());
    for value in values
    {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(Tensor::from_bytes(
        bytes,
        DType::F32,
        shape.clone(),
        TensorDevice::Host,
    )?)
}

fn unary_f32(
    values: &[Option<Tensor>],
    node: &Node,
    function: impl Fn(f32) -> f32,
) -> Result<Tensor, Core2RuntimeError> {
    let input = value_at(values, node.inputs[0])?;
    collect_f32(&node.output.shape, logical_f32(input).map(function))
}

fn binary_f32(
    values: &[Option<Tensor>],
    node: &Node,
    function: impl Fn(f32, f32) -> f32,
) -> Result<Tensor, Core2RuntimeError> {
    let lhs = value_at(values, node.inputs[0])?;
    let rhs = value_at(values, node.inputs[1])?;
    collect_f32(
        &node.output.shape,
        logical_f32(lhs)
            .zip(logical_f32(rhs))
            .map(|(a, b)| function(a, b)),
    )
}

fn matmul_f32(values: &[Option<Tensor>], node: &Node) -> Result<Tensor, Core2RuntimeError> {
    let lhs_tensor = value_at(values, node.inputs[0])?;
    let rhs_tensor = value_at(values, node.inputs[1])?;
    let count = checked_f32_count(&node.output.shape)?;
    let lhs_dims = lhs_tensor.shape().dims();
    let rhs_dims = rhs_tensor.shape().dims();
    let rank = lhs_dims.len();
    let m = lhs_dims[rank - 2];
    let k = lhs_dims[rank - 1];
    let n = rhs_dims[rank - 1];
    if count == 0 || k == 0
    {
        return Ok(Tensor::zeros(
            DType::F32,
            node.output.shape.clone(),
            TensorDevice::Host,
        )?);
    }
    // Retain the reference evaluator's operand limits. Even a small output
    // can otherwise entail an effectively unbounded virtual contraction.
    checked_f32_count(lhs_tensor.shape())?;
    checked_f32_count(rhs_tensor.shape())?;
    // The verified output shape is [..batch, m, n] and is nonempty here.
    let batches = count / m / n;
    let mut bytes = Vec::with_capacity(count * size_of::<f32>());
    const COLS: usize = 16;
    for batch in 0..batches
    {
        let lhs = lhs_tensor.f32_matrix(batch)?;
        let rhs = rhs_tensor.f32_matrix(batch)?;
        for row in 0..m
        {
            for start in (0..n).step_by(COLS)
            {
                // Reuse a left element across columns while retaining the
                // original increasing inner order for every dot product.
                let mut sums = [0.0f32; COLS];
                let block = &mut sums[..(n - start).min(COLS)];
                for inner in 0..k
                {
                    let a = lhs.get(row, inner).ok_or(TensorError::ViewOutOfBounds)?;
                    for (j, sum) in block.iter_mut().enumerate()
                    {
                        let b = rhs
                            .get(inner, start + j)
                            .ok_or(TensorError::ViewOutOfBounds)?;
                        *sum += a * b;
                    }
                }
                for &sum in block.iter()
                {
                    bytes.extend_from_slice(&sum.to_le_bytes());
                }
            }
        }
    }
    Ok(Tensor::from_bytes(
        bytes,
        DType::F32,
        node.output.shape.clone(),
        TensorDevice::Host,
    )?)
}

fn reduce_sum_to_f32(input: &Tensor, target: &Shape) -> Result<Tensor, Core2RuntimeError> {
    let source_dims = input.shape().dims();
    let target_dims = target.dims();
    let target_elements = checked_f32_count(target)?;
    let target_strides = Strides::contiguous(target).map_err(|_| TensorError::ShapeOverflow)?;
    // Retain the reference executor's input bound even though the source
    // is now streamed. Reject an oversized virtual reduction immediately.
    checked_f32_count(input.shape())?;
    let mut output = vec![0.0f32; target_elements];
    let rank_delta = source_dims.len() - target_dims.len();

    for (linear, value) in logical_f32(input).enumerate()
    {
        let mut remainder = linear;
        let mut target_offset = 0usize;
        for source_axis in (0..source_dims.len()).rev()
        {
            let dimension = source_dims[source_axis];
            let coordinate = remainder % dimension;
            remainder /= dimension;
            if source_axis >= rank_delta
            {
                let target_axis = source_axis - rank_delta;
                let target_coordinate = if target_dims[target_axis] == 1
                {
                    0
                }
                else
                {
                    coordinate
                };
                target_offset += target_coordinate * target_strides.values()[target_axis];
            }
        }
        output[target_offset] += value;
    }

    Ok(Tensor::from_f32(output, target_dims.to_vec())?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirust_tensor_ir::{Operation, TensorType, grad, vmap};

    fn ty(shape: &[usize]) -> TensorType {
        TensorType::new(DType::F32, Shape::new(shape.to_vec()))
    }

    #[test]
    fn executes_vmap_and_autodiff_composition() {
        let mut source = Graph::new();
        let x = source.add_input("x", ty(&[3])).unwrap();
        let square = source
            .add_node(Operation::Mul, vec![x, x], ty(&[3]))
            .unwrap();
        source.set_outputs(vec![square]).unwrap();

        let batched = vmap(&source, 2, &[x]).unwrap();
        let batched_x = batched.mapping[x.get() as usize];
        let differentiated = grad(&batched.graph, batched.outputs[0], &[batched_x]).unwrap();
        let session =
            Core2ReferenceSession::prepare(differentiated.graph, Core2Constants::new()).unwrap();
        let mut inputs = Core2Inputs::new();
        inputs
            .insert(
                batched_x,
                Tensor::from_f32(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).unwrap(),
            )
            .unwrap();
        let outputs = session.execute(&inputs).unwrap();
        assert_eq!(
            outputs.values()[0].1.to_f32_vec().unwrap(),
            vec![2., 4., 6., 8., 10., 12.]
        );
    }

    #[test]
    fn executes_batch_matmul() {
        let mut graph = Graph::new();
        let a = graph.add_input("a", ty(&[2, 1, 2])).unwrap();
        let b = graph.add_input("b", ty(&[2, 2, 1])).unwrap();
        let out = graph
            .add_node(Operation::BatchMatMul, vec![a, b], ty(&[2, 1, 1]))
            .unwrap();
        graph.set_outputs(vec![out]).unwrap();
        let session = Core2ReferenceSession::prepare(graph, Core2Constants::new()).unwrap();
        let mut inputs = Core2Inputs::new();
        inputs
            .insert(
                a,
                Tensor::from_f32(vec![1., 2., 3., 4.], vec![2, 1, 2]).unwrap(),
            )
            .unwrap();
        inputs
            .insert(
                b,
                Tensor::from_f32(vec![5., 6., 7., 8.], vec![2, 2, 1]).unwrap(),
            )
            .unwrap();
        let outputs = session.execute(&inputs).unwrap();
        assert_eq!(
            outputs.get(out).unwrap().to_f32_vec().unwrap(),
            vec![17., 53.]
        );
    }

    fn execute_one(
        op: Operation,
        inputs: &[Tensor],
        shape: &[usize],
    ) -> Result<Tensor, Core2RuntimeError> {
        let mut graph = Graph::new();
        let mut values = Core2Inputs::new();
        let mut nodes = Vec::new();
        for (index, input) in inputs.iter().enumerate()
        {
            let node = graph
                .add_input(format!("x{index}"), ty(input.shape().dims()))
                .unwrap();
            values.insert(node, input.clone()).unwrap();
            nodes.push(node);
        }
        let out = graph.add_node(op, nodes, ty(shape)).unwrap();
        graph.set_outputs(vec![out]).unwrap();
        let session = Core2ReferenceSession::prepare(graph, Core2Constants::new()).unwrap();
        Ok(session.execute(&values)?.get(out).unwrap().clone())
    }

    fn empty(dims: &[usize]) -> Tensor {
        Tensor::from_f32(Vec::new(), dims.to_vec()).unwrap()
    }

    const TOO_MANY: usize = isize::MAX as usize / 4 + 1;

    #[test]
    fn oversized_ones_like_rejects_virtual_length() {
        let shape = [TOO_MANY];
        let input = Tensor::scalar_f32(3.)
            .broadcast_to(Shape::new(shape))
            .unwrap();
        assert_eq!(
            execute_one(Operation::OnesLike, &[input], &shape),
            Err(Core2RuntimeError::Tensor(TensorError::ShapeOverflow))
        );
    }

    #[test]
    fn oversized_product_rejects_empty_inner_axis_before_allocation() {
        for m in [TOO_MANY, usize::MAX]
        {
            assert_eq!(
                execute_one(
                    Operation::MatMul,
                    &[empty(&[m, 0]), empty(&[0, 2])],
                    &[m, 2]
                ),
                Err(Core2RuntimeError::Tensor(TensorError::ShapeOverflow))
            );
        }
        assert_eq!(
            execute_one(
                Operation::BatchMatMul,
                &[empty(&[2, TOO_MANY, 0]), empty(&[2, 0, 1])],
                &[2, TOO_MANY, 1]
            ),
            Err(Core2RuntimeError::Tensor(TensorError::ShapeOverflow))
        );
    }

    #[test]
    fn oversized_reduction_checks_the_target_even_if_the_source_is_empty() {
        let dims = [1, TOO_MANY];
        let op = Operation::ReduceSumTo {
            shape: Shape::new(dims),
        };
        assert_eq!(
            execute_one(op, &[empty(&[0, TOO_MANY])], &dims),
            Err(Core2RuntimeError::Tensor(TensorError::ShapeOverflow))
        );
    }

    #[test]
    fn zero_width_product_does_not_expand_a_virtual_operand() {
        let lhs = Tensor::scalar_f32(3.)
            .broadcast_to(Shape::new([TOO_MANY, 1]))
            .unwrap();
        let product =
            execute_one(Operation::MatMul, &[lhs, empty(&[1, 0])], &[TOO_MANY, 0]).unwrap();
        assert_eq!(product.shape().dims(), &[TOO_MANY, 0]);
        assert_eq!(product.numel(), 0);
    }

    #[test]
    fn empty_contractions_still_return_the_additive_identity() {
        let result = execute_one(
            Operation::MatMul,
            &[empty(&[2, 0]), empty(&[0, 3])],
            &[2, 3],
        )
        .unwrap();
        assert_eq!(result.to_f32_vec().unwrap(), [0.; 6]);
        let op = Operation::ReduceSumTo {
            shape: Shape::new([1, 3]),
        };
        let sum = execute_one(op, &[empty(&[0, 3])], &[1, 3]).unwrap();
        assert_eq!(sum.to_f32_vec().unwrap(), [0.; 3]);
    }

    #[test]
    fn last_use_preserves_shared_views_repeated_operands_and_output_order() {
        let mut g = Graph::new();
        let x = g.add_input("x", ty(&[2, 2])).unwrap();
        let square = g.add_node(Operation::Mul, vec![x, x], ty(&[2, 2])).unwrap();
        let transposed = g
            .add_node(
                Operation::Transpose {
                    permutation: vec![1, 0],
                },
                vec![square],
                ty(&[2, 2]),
            )
            .unwrap();
        let sum = g
            .add_node(Operation::Add, vec![transposed, x], ty(&[2, 2]))
            .unwrap();
        let unused = g.add_node(Operation::Relu, vec![sum], ty(&[2, 2])).unwrap();
        g.set_outputs(vec![sum, transposed, sum]).unwrap();
        let session = Core2ReferenceSession::prepare(g, Core2Constants::new()).unwrap();
        assert_eq!(session.last_use, [3, 2, 5, 5, unused.get() as usize]);
        for sign in [1.0, -1.0]
        {
            let mut inputs = Core2Inputs::new();
            inputs
                .insert(x, Tensor::from_f32(vec![sign, 2., 3., 4.], [2, 2]).unwrap())
                .unwrap();
            let result = session.execute(&inputs).unwrap();
            let values = result.values();
            assert_eq!(values.len(), 3);
            assert_eq!(values[0].0, sum);
            assert_eq!(values[1].0, transposed);
            assert_eq!(values[2].0, sum);
            assert_eq!(values[0].1.to_f32_vec().unwrap(), [1. + sign, 11., 7., 20.]);
            assert_eq!(values[1].1.to_f32_vec().unwrap(), [1., 9., 4., 16.]);
            assert!(values[0].1.shares_storage_with(&values[2].1));
        }
    }

    #[test]
    fn unused_inputs_are_still_checked() {
        let mut graph = Graph::new();
        let x = graph.add_input("x", ty(&[])).unwrap();
        let unused = graph.add_input("unused", ty(&[])).unwrap();
        graph.set_outputs(vec![x]).unwrap();
        let session = Core2ReferenceSession::prepare(graph, Core2Constants::new()).unwrap();
        let mut inputs = Core2Inputs::new();
        inputs.insert(x, Tensor::scalar_f32(3.)).unwrap();
        assert!(
            matches!(session.execute(&inputs),Err(Core2RuntimeError::MissingInput(id)) if id==unused)
        );
    }

    #[test]
    fn streaming_pairs_elements_across_unrelated_chunk_boundaries() {
        let x = Tensor::from_f32(vec![1., -1., 2., 0., 3., 4.], [3, 2])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let row = Tensor::from_f32(vec![1., 2., 3.], [3])
            .unwrap()
            .broadcast_to(Shape::new([2, 3]))
            .unwrap();
        for (op, expected) in [
            (Operation::Add, [2., 4., 6., 0., 2., 7.]),
            (Operation::Sub, [0., 0., 0., -2., -2., 1.]),
            (Operation::Mul, [1., 4., 9., -1., 0., 12.]),
            (Operation::Div, [1., 1., 1., -1., 0., 4. / 3.]),
            (Operation::ReluGrad, [1., 2., 3., 0., 0., 3.]),
        ]
        {
            let result = execute_one(op, &[x.clone(), row.clone()], &[2, 3]).unwrap();
            assert_eq!(result.to_f32_vec().unwrap(), expected);
        }
        let scaled = execute_one(
            Operation::Scale {
                factor: scirust_tensor_ir::Scalar::f32(-1.),
            },
            &[x],
            &[2, 3],
        )
        .unwrap();
        assert_eq!(
            scaled.to_contiguous_bytes(),
            [-1.0f32, -2., -3., 1., -0., -4.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn relu_grad_preserves_selected_bits_and_masks_inactive_values() {
        let nan = f32::from_bits(0x7fc0_1234);
        let x = Tensor::from_f32(vec![1., -0., nan, 2.], [4]).unwrap();
        let tangent = Tensor::from_f32(vec![nan, nan, 1., -0.], [4]).unwrap();
        let result = execute_one(Operation::ReluGrad, &[x, tangent], &[4]).unwrap();
        assert_eq!(
            result.to_contiguous_bytes(),
            [nan, 0., 0., -0.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn streamed_reduction_preserves_row_major_addition_order() {
        let input = Tensor::from_f32(vec![1e20, -1e20, 1., 1., 2., 3.], [2, 3])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let result = execute_one(
            Operation::ReduceSumTo {
                shape: Shape::new([2]),
            },
            &[input],
            &[2],
        )
        .unwrap();
        assert_eq!(result.to_f32_vec().unwrap(), [1., 6.]);
    }

    #[test]
    fn streamed_operations_reject_oversized_views_before_traversal() {
        let input = Tensor::scalar_f32(3.)
            .broadcast_to(Shape::new([TOO_MANY]))
            .unwrap();
        let error = Err(Core2RuntimeError::Tensor(TensorError::ShapeOverflow));
        assert_eq!(
            execute_one(Operation::Relu, std::slice::from_ref(&input), &[TOO_MANY]),
            error
        );
        assert_eq!(
            execute_one(Operation::Mul, &[input.clone(), input.clone()], &[TOO_MANY]),
            error
        );
        assert_eq!(
            execute_one(
                Operation::ReduceSumTo {
                    shape: Shape::scalar()
                },
                &[input],
                &[]
            ),
            error
        );
    }

    #[test]
    fn training_steps_match_analytic_loss_and_gradients() {
        // Four observations of y = 2x + 1 with balanced x in {-1,1}.
        // The summed square loss is 4 * ((w - 2)^2 + (b - 1)^2).
        let mut g = Graph::new();
        let x = g.add_input("x", ty(&[2, 2])).unwrap();
        let y = g.add_input("y", ty(&[2, 2])).unwrap();
        let w = g.add_input("w", ty(&[])).unwrap();
        let b = g.add_input("b", ty(&[])).unwrap();
        let spread = Operation::BroadcastTo {
            shape: Shape::new([2, 2]),
        };
        let weights = g.add_node(spread.clone(), vec![w], ty(&[2, 2])).unwrap();
        let bias = g.add_node(spread, vec![b], ty(&[2, 2])).unwrap();
        let wx = g
            .add_node(Operation::Mul, vec![weights, x], ty(&[2, 2]))
            .unwrap();
        let prediction = g
            .add_node(Operation::Add, vec![wx, bias], ty(&[2, 2]))
            .unwrap();
        let error = g
            .add_node(Operation::Sub, vec![prediction, y], ty(&[2, 2]))
            .unwrap();
        let square = g
            .add_node(Operation::Mul, vec![error, error], ty(&[2, 2]))
            .unwrap();
        let loss = g
            .add_node(
                Operation::ReduceSumTo {
                    shape: Shape::scalar(),
                },
                vec![square],
                ty(&[]),
            )
            .unwrap();
        g.set_outputs(vec![loss]).unwrap();
        let vg = scirust_tensor_ir::value_and_grad(&g, loss, &[w, b]).unwrap();
        let session = Core2ReferenceSession::prepare(vg.graph, Core2Constants::new()).unwrap();
        let features = Tensor::from_f32(vec![-1., -1., 1., 1.], [2, 2])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let targets = Tensor::from_f32(vec![-1., 3., -1., 3.], [2, 2]).unwrap();
        let (mut weight, mut intercept) = (0., 0.);
        for step in 0..=8
        {
            let mut inputs = Core2Inputs::new();
            inputs.insert(x, features.clone()).unwrap();
            inputs.insert(y, targets.clone()).unwrap();
            inputs.insert(w, Tensor::scalar_f32(weight)).unwrap();
            inputs.insert(b, Tensor::scalar_f32(intercept)).unwrap();
            let result = session.execute(&inputs).unwrap();
            let [value, dw, db] = [vg.primal_output, vg.gradients[0], vg.gradients[1]]
                .map(|id| result.get(id).unwrap().to_f32_vec().unwrap()[0]);
            assert_eq!(value, 20. / (1u32 << (2 * step)) as f32);
            assert_eq!(dw, 8. * (weight - 2.));
            assert_eq!(db, 8. * (intercept - 1.));
            if step < 8
            {
                weight -= dw / 16.;
                intercept -= db / 16.;
            }
        }
        assert_eq!((weight, intercept), (2. - 2. / 256., 1. - 1. / 256.));
    }

    #[test]
    fn matrix_products_preserve_dot_order_across_column_blocks() {
        let lhs = Tensor::from_f32(vec![1e20, -1e20, 1., 1., 1., -1.], [2, 3]).unwrap();
        for n in [1, 15, 16, 17, 31, 32, 33]
        {
            let storage: Vec<_> = (0..n).flat_map(|i| [99., 1., 1., i as f32, -99.]).collect();
            let rhs = Tensor::from_f32(storage, [n, 5])
                .unwrap()
                .slice(1, 1, 4, 1)
                .unwrap()
                .transpose(0, 1)
                .unwrap();
            let result = execute_one(Operation::MatMul, &[lhs.clone(), rhs], &[2, n]).unwrap();
            // The first two terms cancel before adding the third.
            let expected: Vec<_> = (0..n)
                .map(|i| i as f32)
                .chain((0..n).map(|i| 2. - i as f32))
                .flat_map(f32::to_le_bytes)
                .collect();
            assert_eq!(result.to_contiguous_bytes(), expected);
        }
    }

    #[test]
    fn batch_product_and_gradients_match_independent_integer_loops() {
        // Permute the two leading axes, step through a nonzero offset, and
        // broadcast the RHS. The reverse pass transposes both matrix views.
        let mut graph = Graph::new();
        let x = graph.add_input("x", ty(&[3, 2, 2, 4])).unwrap();
        let w = graph.add_input("w", ty(&[3, 2, 4, 17])).unwrap();
        let y = graph
            .add_node(Operation::BatchMatMul, vec![x, w], ty(&[3, 2, 2, 17]))
            .unwrap();
        graph.set_outputs(vec![y]).unwrap();
        let mut vjp = scirust_tensor_ir::vjp(&graph, y, &[x, w]).unwrap();
        vjp.graph
            .set_outputs(vec![vjp.primal_output, vjp.gradients[0], vjp.gradients[1]])
            .unwrap();
        let session = Core2ReferenceSession::prepare(vjp.graph, Core2Constants::new()).unwrap();

        let a = |i: usize| (i % 13) as i32 - 6;
        let b = |i: usize| (i % 11) as i32 - 5;
        let q = |i: usize| (i % 7) as i32 - 3;
        let lhs = Tensor::from_f32((0..96).map(|i| a(i) as f32).collect(), [2, 3, 2, 8])
            .unwrap()
            .slice(3, 1, 8, 2)
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let rhs = Tensor::from_f32((0..68).map(|i| b(i) as f32).collect(), [4, 17])
            .unwrap()
            .broadcast_to(Shape::new([3, 2, 4, 17]))
            .unwrap();
        let cot = Tensor::from_f32((0..204).map(|i| q(i) as f32).collect(), [3, 2, 2, 17]).unwrap();
        let mut inputs = Core2Inputs::new();
        inputs.insert(x, lhs).unwrap();
        inputs.insert(w, rhs).unwrap();
        inputs.insert(vjp.cotangent_input, cot).unwrap();
        let result = session.execute(&inputs).unwrap();
        let mut expected = vec![0i32; 204];
        let mut dx = vec![0i32; 48];
        let mut dw = vec![0i32; 408];
        for batch in 0..6
        {
            let original = (batch % 2) * 3 + batch / 2;
            for row in 0..2
            {
                for col in 0..17
                {
                    let pos = (batch * 2 + row) * 17 + col;
                    for k in 0..4
                    {
                        let lhs = a((original * 2 + row) * 8 + 2 * k + 1);
                        let rhs = b(k * 17 + col);
                        expected[pos] += lhs * rhs;
                        dx[(batch * 2 + row) * 4 + k] += q(pos) * rhs;
                        dw[(batch * 4 + k) * 17 + col] += q(pos) * lhs;
                    }
                }
            }
        }
        assert_eq!(result.values().len(), 3);
        for ((_, actual), reference) in result.values().iter().zip([expected, dx, dw])
        {
            assert!(
                actual
                    .to_f32_vec()
                    .unwrap()
                    .into_iter()
                    .eq(reference.into_iter().map(|n| n as f32))
            );
        }
    }

    #[test]
    fn oversized_virtual_dot_is_rejected_even_for_a_scalar_sized_result() {
        let lhs = Tensor::scalar_f32(1.)
            .broadcast_to(Shape::new([1, TOO_MANY]))
            .unwrap();
        let rhs = lhs.transpose(0, 1).unwrap();
        assert_eq!(
            execute_one(Operation::MatMul, &[lhs, rhs], &[1, 1]),
            Err(Core2RuntimeError::Tensor(TensorError::ShapeOverflow))
        );
    }

    #[test]
    fn relu_shares_only_when_the_product_is_read_as_a_gate() {
        for batched in [false, true]
        {
            let dims = if batched { vec![1, 1, 6] } else { vec![1, 6] };
            let left = if batched { vec![1, 1, 1] } else { vec![1, 1] };
            let mut g = Graph::new();
            let x = g.add_input("x", ty(&left)).unwrap();
            let w = g.add_input("w", ty(&dims)).unwrap();
            let t = g.add_input("t", ty(&dims)).unwrap();
            let op = if batched
            {
                Operation::BatchMatMul
            }
            else
            {
                Operation::MatMul
            };
            let z = g.add_node(op, vec![x, w], ty(&dims)).unwrap();
            let h = g.add_node(Operation::Relu, vec![z], ty(&dims)).unwrap();
            let dx = g
                .add_node(Operation::ReluGrad, vec![z, t], ty(&dims))
                .unwrap();
            let dx2 = g
                .add_node(Operation::ReluGrad, vec![z, dx], ty(&dims))
                .unwrap();
            let mut inputs = Core2Inputs::new();
            inputs
                .insert(x, Tensor::from_f32(vec![1.], left).unwrap())
                .unwrap();
            inputs
                .insert(
                    w,
                    Tensor::from_f32(
                        vec![-2., -0., 0., f32::NAN, 3., f32::INFINITY],
                        dims.clone(),
                    )
                    .unwrap(),
                )
                .unwrap();
            inputs
                .insert(
                    t,
                    Tensor::from_f32(vec![1., 1., 1., 1., -0., -3.], dims.clone()).unwrap(),
                )
                .unwrap();
            g.set_outputs(vec![h, dx, dx2]).unwrap();
            let session = Core2ReferenceSession::prepare(g.clone(), Core2Constants::new()).unwrap();
            assert!(session.share_relu[h.get() as usize]);
            let result = session.execute(&inputs).unwrap();
            let expected: Vec<_> = [0.0f32, 0., 0., 0., -0., -3.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            for id in [dx, dx2]
            {
                assert_eq!(result.get(id).unwrap().to_contiguous_bytes(), expected);
            }

            // Returning the original matrix forbids replacing its contents.
            g.set_outputs(vec![h, dx, z]).unwrap();
            let session = Core2ReferenceSession::prepare(g.clone(), Core2Constants::new()).unwrap();
            assert!(!session.share_relu[h.get() as usize]);
            let original = session
                .execute(&inputs)
                .unwrap()
                .get(z)
                .unwrap()
                .to_f32_vec()
                .unwrap();
            assert_eq!(original[0], -2.);
            assert!(original[3].is_nan());

            // A second use as a tangent must see negative entries unchanged.
            let pass = g
                .add_node(Operation::ReluGrad, vec![t, z], ty(&dims))
                .unwrap();
            g.set_outputs(vec![h, dx, pass]).unwrap();
            let session = Core2ReferenceSession::prepare(g, Core2Constants::new()).unwrap();
            assert!(!session.share_relu[h.get() as usize]);
            let result = session.execute(&inputs).unwrap();
            assert_eq!(result.get(pass).unwrap().to_f32_vec().unwrap()[0], -2.);
        }
    }
}
