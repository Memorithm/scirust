use scirust_tensor_ir::{NodeId, Operation, TensorType};

/// Une instruction conservant les identifiants du graphe canonique.
///
/// Elle ne contient ni stockage concret, ni kernel, ni état de backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instruction {
    pub id: NodeId,
    pub operation: Operation,
    pub inputs: Vec<NodeId>,
    pub output: TensorType,
}
