use std::fmt;

use scirust_tensor_core::{Tensor, TensorDevice, TensorError};
use scirust_tensor_ir::{
    Graph, NodeId, Operation, ShardError, ShardMapGraph, TensorType, shard_map,
};

use crate::{Core2Constants, Core2Inputs, Core2ReferenceSession, Core2RuntimeError};

#[derive(Debug, Clone, Default)]
pub struct SpmdInputs {
    values: Vec<(NodeId, Tensor)>,
}

impl SpmdInputs {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, node: NodeId, tensor: Tensor) -> Result<(), SpmdError> {
        if self.values.iter().any(|(existing, _)| *existing == node)
        {
            return Err(SpmdError::DuplicateInput(node));
        }
        self.values.push((node, tensor));
        Ok(())
    }

    pub fn get(&self, node: NodeId) -> Option<&Tensor> {
        self.values
            .iter()
            .find(|(candidate, _)| *candidate == node)
            .map(|(_, tensor)| tensor)
    }

    pub fn entries(&self) -> &[(NodeId, Tensor)] {
        &self.values
    }
}

#[derive(Debug, Clone)]
pub struct SpmdOutputs {
    values: Vec<(NodeId, Tensor)>,
}

impl SpmdOutputs {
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

#[derive(Debug)]
pub enum SpmdError {
    Shard(ShardError),
    Runtime(Core2RuntimeError),
    Tensor(TensorError),
    MissingInput(NodeId),
    DuplicateInput(NodeId),
    UnexpectedInput(NodeId),
    InputTypeMismatch { node: NodeId },
    InputMustBeHost { node: NodeId },
    OutputMappingLost(NodeId),
    ReplicatedOutputDiverged { node: NodeId, rank: usize },
}

impl fmt::Display for SpmdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self
        {
            Self::Shard(error) => write!(f, "SPMD sharding failed: {error}"),
            Self::Runtime(error) => write!(f, "SPMD local execution failed: {error}"),
            Self::Tensor(error) => write!(f, "SPMD tensor operation failed: {error}"),
            Self::MissingInput(node) => write!(f, "missing SPMD input node {}", node.get()),
            Self::DuplicateInput(node) => write!(f, "duplicate SPMD input node {}", node.get()),
            Self::UnexpectedInput(node) => write!(f, "unexpected SPMD input node {}", node.get()),
            Self::InputTypeMismatch { node } =>
            {
                write!(f, "SPMD input type mismatch at node {}", node.get())
            },
            Self::InputMustBeHost { node } => write!(
                f,
                "reference SPMD input node {} must use Host placement",
                node.get()
            ),
            Self::OutputMappingLost(node) =>
            {
                write!(f, "SPMD output mapping lost node {}", node.get())
            },
            Self::ReplicatedOutputDiverged { node, rank } => write!(
                f,
                "replicated SPMD output node {} diverged at rank {rank}",
                node.get()
            ),
        }
    }
}

impl std::error::Error for SpmdError {}

impl From<ShardError> for SpmdError {
    fn from(value: ShardError) -> Self {
        Self::Shard(value)
    }
}

impl From<Core2RuntimeError> for SpmdError {
    fn from(value: Core2RuntimeError) -> Self {
        Self::Runtime(value)
    }
}

impl From<TensorError> for SpmdError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

/// Deterministic single-process SPMD reference executor.
///
/// The same local graph is executed once per logical rank, strictly in ascending
/// rank order. Sharded inputs are zero-copy slices of the global input whenever
/// the leading-axis slice remains contiguous. Sharded outputs are concatenated
/// in rank order. Each rank is consumed before executing the next. Replicated
/// outputs must be bit-identical across all ranks, independent of strides.
///
/// This type deliberately contains no networking or device transport. Its role
/// is to make `shard_map` semantics executable and testable before a physical
/// multi-device/multi-host transport is selected.
#[derive(Debug, Clone)]
pub struct ReferenceSpmdSession {
    source: Graph,
    transform: ShardMapGraph,
    local: Core2ReferenceSession,
}

impl ReferenceSpmdSession {
    pub fn prepare(
        source: Graph,
        constants: Core2Constants,
        world_size: usize,
        sharded_inputs: &[NodeId],
    ) -> Result<Self, SpmdError> {
        let transform = shard_map(&source, world_size, sharded_inputs)?;
        let local = Core2ReferenceSession::prepare(transform.graph.clone(), constants)?;
        Ok(Self {
            source,
            transform,
            local,
        })
    }

    pub fn world_size(&self) -> usize {
        self.transform.world_size
    }

    pub fn local_batch(&self) -> usize {
        self.transform.local_batch
    }

    pub fn local_graph(&self) -> &Graph {
        &self.transform.graph
    }

    pub fn transform(&self) -> &ShardMapGraph {
        &self.transform
    }

    pub fn execute(&self, inputs: &SpmdInputs) -> Result<SpmdOutputs, SpmdError> {
        self.validate_global_inputs(inputs)?;

        let mut pending = Vec::with_capacity(self.source.outputs().len());
        for (position, &source) in self.source.outputs().iter().enumerate()
        {
            let local = *self
                .transform
                .outputs
                .get(position)
                .ok_or(SpmdError::OutputMappingLost(source))?;
            let index = source.get() as usize;
            let ty = &self.source.nodes()[index].output;
            let accumulator = if self.transform.sharded[index]
            {
                OutputAccumulator::sharded(ty)?
            }
            else
            {
                OutputAccumulator::Replicated(None)
            };
            pending.push((source, local, accumulator));
        }

        for rank in 0..self.transform.world_size
        {
            let mut local_inputs = Core2Inputs::new();
            for (index, node) in self.source.nodes().iter().enumerate()
            {
                if !matches!(&node.operation, Operation::Input { .. })
                {
                    continue;
                }
                let source_id = NodeId::new(index as u32);
                let global = inputs
                    .get(source_id)
                    .ok_or(SpmdError::MissingInput(source_id))?;
                let local_value = if self.transform.sharded[index]
                {
                    let start = rank
                        .checked_mul(self.transform.local_batch)
                        .ok_or(TensorError::ShapeOverflow)?;
                    let end = start
                        .checked_add(self.transform.local_batch)
                        .ok_or(TensorError::ShapeOverflow)?;
                    global.slice(0, start, end, 1)?
                }
                else
                {
                    global.clone()
                };
                local_inputs.insert(self.transform.mapping[index], local_value)?;
            }
            let outputs = self.local.execute(&local_inputs)?;
            for (source, local, accumulator) in &mut pending
            {
                let value = outputs
                    .get(*local)
                    .ok_or(SpmdError::OutputMappingLost(*source))?;
                accumulator.push(*source, rank, value)?;
            }
        }

        let mut outputs = Vec::with_capacity(pending.len());
        for (source, _, accumulator) in pending
        {
            outputs.push((source, accumulator.finish(source)?));
        }
        Ok(SpmdOutputs { values: outputs })
    }

    fn validate_global_inputs(&self, inputs: &SpmdInputs) -> Result<(), SpmdError> {
        for (node, _) in inputs.entries()
        {
            let Some(source) = self.source.nodes().get(node.get() as usize)
            else
            {
                return Err(SpmdError::UnexpectedInput(*node));
            };
            if !matches!(&source.operation, Operation::Input { .. })
            {
                return Err(SpmdError::UnexpectedInput(*node));
            }
        }

        for (index, node) in self.source.nodes().iter().enumerate()
        {
            if !matches!(&node.operation, Operation::Input { .. })
            {
                continue;
            }
            let id = NodeId::new(index as u32);
            let tensor = inputs.get(id).ok_or(SpmdError::MissingInput(id))?;
            validate_input_type(id, tensor, &node.output)?;
        }
        Ok(())
    }
}

fn validate_input_type(
    node: NodeId,
    tensor: &Tensor,
    expected: &TensorType,
) -> Result<(), SpmdError> {
    if tensor.dtype() != expected.dtype || tensor.shape() != &expected.shape
    {
        return Err(SpmdError::InputTypeMismatch { node });
    }
    if tensor.device() != &TensorDevice::Host
    {
        return Err(SpmdError::InputMustBeHost { node });
    }
    Ok(())
}

// Keep only the assembled payload or the first replica. All state stays
// private until every rank and every output has been checked.
enum OutputAccumulator<'a> {
    Sharded { ty: &'a TensorType, bytes: Vec<u8> },
    Replicated(Option<Tensor>),
}

impl<'a> OutputAccumulator<'a> {
    fn sharded(ty: &'a TensorType) -> Result<Self, TensorError> {
        let capacity = ty
            .shape
            .checked_num_elements()
            .map_err(|_| TensorError::ShapeOverflow)?
            .checked_mul(ty.dtype.size_bytes())
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(TensorError::ShapeOverflow)?;
        Ok(Self::Sharded {
            ty,
            bytes: Vec::with_capacity(capacity),
        })
    }

    fn push(&mut self, node: NodeId, rank: usize, value: &Tensor) -> Result<(), SpmdError> {
        match self
        {
            Self::Sharded { bytes, .. } =>
            {
                for chunk in value.logical_byte_chunks()
                {
                    bytes.extend_from_slice(chunk);
                }
            },
            Self::Replicated(first) => match first
            {
                None => *first = Some(value.clone()),
                Some(reference) if !same_replica(reference, value) =>
                {
                    return Err(SpmdError::ReplicatedOutputDiverged { node, rank });
                },
                Some(_) =>
                {},
            },
        }
        Ok(())
    }

    fn finish(self, node: NodeId) -> Result<Tensor, SpmdError> {
        match self
        {
            Self::Sharded { ty, bytes } => Ok(Tensor::from_bytes(
                bytes,
                ty.dtype,
                ty.shape.clone(),
                TensorDevice::Host,
            )?),
            Self::Replicated(value) => value.ok_or(SpmdError::OutputMappingLost(node)),
        }
    }
}

fn same_replica(first: &Tensor, candidate: &Tensor) -> bool {
    if candidate.dtype() != first.dtype() || candidate.shape() != first.shape()
    {
        return false;
    }
    // A cloned view can describe more bytes than a Vec can hold.
    if first.shares_storage_with(candidate)
        && first.storage_offset() == candidate.storage_offset()
        && first.strides() == candidate.strides()
    {
        return true;
    }
    let lhs = first.logical_byte_chunks();
    let rhs = candidate.logical_byte_chunks();
    // Equal chunk counts imply equal chunk widths for equal types and shapes.
    if lhs.len() == rhs.len()
    {
        lhs.eq(rhs)
    }
    else
    {
        lhs.flatten().eq(rhs.flatten())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirust_tensor_ir::{DType, Shape, TensorType, grad, vmap};

    fn ty(shape: &[usize]) -> TensorType {
        TensorType::new(DType::F32, Shape::new(shape.to_vec()))
    }

    #[test]
    fn executes_grad_vmap_through_four_spmd_ranks() {
        let mut scalar = Graph::new();
        let x = scalar.add_input("x", ty(&[3])).unwrap();
        let square = scalar
            .add_node(Operation::Mul, vec![x, x], ty(&[3]))
            .unwrap();
        scalar.set_outputs(vec![square]).unwrap();

        let batched = vmap(&scalar, 8, &[x]).unwrap();
        let batched_x = batched.mapping[x.get() as usize];
        let differentiated = grad(&batched.graph, batched.outputs[0], &[batched_x]).unwrap();
        let session = ReferenceSpmdSession::prepare(
            differentiated.graph,
            Core2Constants::new(),
            4,
            &[batched_x],
        )
        .unwrap();

        assert_eq!(session.local_batch(), 2);
        let mut inputs = SpmdInputs::new();
        inputs
            .insert(
                batched_x,
                Tensor::from_f32(
                    vec![
                        1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16., 17.,
                        18., 19., 20., 21., 22., 23., 24.,
                    ],
                    vec![8, 3],
                )
                .unwrap(),
            )
            .unwrap();

        let outputs = session.execute(&inputs).unwrap();
        let gradient = outputs.values()[0].1.to_f32_vec().unwrap();
        assert_eq!(
            gradient,
            vec![
                2., 4., 6., 8., 10., 12., 14., 16., 18., 20., 22., 24., 26., 28., 30., 32., 34.,
                36., 38., 40., 42., 44., 46., 48.,
            ]
        );
    }

    #[test]
    fn replicated_bias_is_broadcast_locally_after_vmap() {
        let mut scalar = Graph::new();
        let x = scalar.add_input("x", ty(&[3])).unwrap();
        let bias = scalar.add_input("bias", ty(&[3])).unwrap();
        let sum = scalar
            .add_node(Operation::Add, vec![x, bias], ty(&[3]))
            .unwrap();
        scalar.set_outputs(vec![sum]).unwrap();

        let batched = vmap(&scalar, 4, &[x]).unwrap();
        let batched_x = batched.mapping[x.get() as usize];
        let batched_bias = batched.mapping[bias.get() as usize];
        let session =
            ReferenceSpmdSession::prepare(batched.graph, Core2Constants::new(), 2, &[batched_x])
                .unwrap();

        let mut inputs = SpmdInputs::new();
        inputs
            .insert(
                batched_x,
                Tensor::from_f32(
                    vec![1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
                    vec![4, 3],
                )
                .unwrap(),
            )
            .unwrap();
        inputs
            .insert(
                batched_bias,
                Tensor::from_f32(vec![10., 20., 30.], vec![3]).unwrap(),
            )
            .unwrap();

        let outputs = session.execute(&inputs).unwrap();
        assert_eq!(
            outputs.values()[0].1.to_f32_vec().unwrap(),
            vec![11., 22., 33., 14., 25., 36., 17., 28., 39., 20., 31., 42.]
        );
    }
    #[test]
    fn oversized_sharded_broadcast_returns_an_error_before_allocation() {
        let n = isize::MAX as usize / 4 + 1;
        let mut graph = Graph::new();
        let x = graph.add_input("x", ty(&[n])).unwrap();
        graph.set_outputs(vec![x]).unwrap();
        let session = ReferenceSpmdSession::prepare(graph, Core2Constants::new(), 2, &[x]).unwrap();
        let mut inputs = SpmdInputs::new();
        inputs
            .insert(
                x,
                Tensor::scalar_f32(3.)
                    .broadcast_to(Shape::new([n]))
                    .unwrap(),
            )
            .unwrap();
        assert!(matches!(
            session.execute(&inputs),
            Err(SpmdError::Tensor(TensorError::ShapeOverflow))
        ));
    }

    #[test]
    fn streams_strided_shards_and_preserves_a_virtual_replica() {
        let mut graph = Graph::new();
        let x = graph.add_input("x", ty(&[6, 2])).unwrap();
        let n = isize::MAX as usize / 4 + 1;
        let y = graph.add_input("y", ty(&[n])).unwrap();
        graph.set_outputs(vec![y, x]).unwrap();
        let session = ReferenceSpmdSession::prepare(graph, Core2Constants::new(), 3, &[x]).unwrap();
        let mut inputs = SpmdInputs::new();
        let source = Tensor::from_f32((0..12).map(|i| i as f32).collect(), [2, 6]).unwrap();
        let replica = Tensor::scalar_f32(-0.)
            .broadcast_to(Shape::new([n]))
            .unwrap();
        inputs.insert(x, source.transpose(0, 1).unwrap()).unwrap();
        inputs.insert(y, replica.clone()).unwrap();
        let outputs = session.execute(&inputs).unwrap();
        assert_eq!(outputs.values()[0].0, y);
        assert!(outputs.get(y).unwrap().shares_storage_with(&replica));
        assert_eq!(
            outputs.get(x).unwrap().to_f32_vec().unwrap(),
            [0., 6., 1., 7., 2., 8., 3., 9., 4., 10., 5., 11.]
        );
    }

    #[test]
    fn replicas_compare_bits_across_chunk_boundaries_and_report_rank() {
        let node = NodeId::new(7);
        let nan = f32::from_bits(0x7fc0_0001);
        let first = Tensor::from_f32(vec![nan, -0.], [1, 2])
            .unwrap()
            .broadcast_to(Shape::new([2, 2]))
            .unwrap();
        let dense = Tensor::from_f32(vec![nan, -0., nan, -0.], [2, 2]).unwrap();
        let mut acc = OutputAccumulator::Replicated(None);
        acc.push(node, 0, &first).unwrap();
        acc.push(node, 1, &dense).unwrap();
        for different in [
            Tensor::from_f32(vec![nan, -0., nan, 0.], [2, 2]).unwrap(),
            Tensor::from_f32(
                vec![nan, -0., f32::from_bits(nan.to_bits() + 1), -0.],
                [2, 2],
            )
            .unwrap(),
            dense.transpose(0, 1).unwrap(),
            dense.reshape(Shape::new([4])).unwrap(),
        ]
        {
            assert!(matches!(acc.push(node,2,&different),
                Err(SpmdError::ReplicatedOutputDiverged {node: id,rank:2}) if id == node));
        }
        let base = Tensor::from_f32(vec![0., -0.], [2]).unwrap();
        assert!(!same_replica(
            &base.slice(0, 0, 1, 1).unwrap(),
            &base.slice(0, 1, 2, 1).unwrap()
        ));
    }
}
