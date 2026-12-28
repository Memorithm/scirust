//! Deterministic batched SciRust reverse-mode integration for exact expectations.

use super::error::{QuantumError, QuantumResult};
use super::ir::{Circuit, ParameterId};
use super::observable::Observable;
use std::collections::BTreeSet;

/// A batched quantum layer backed by exact dense CPU execution.
///
/// `input_parameters[i]` binds feature tensor column `i`; likewise,
/// `trainable_parameters[i]` binds quantum-parameter tensor column `i`.
/// Every circuit symbol must occur exactly once across those two mappings.
/// [`Self::forward_batch`] accepts features shaped `batch x input_parameter_count`
/// and one shared quantum-parameter row shaped `1 x trainable_parameter_count`.
/// It returns `batch x observable_count` in row-major `output[sample, observable]`
/// order. Backward uses exact dense adjoint differentiation for symbolic
/// `Rx`, `Ry`, and `Rz`, including encoded inputs, so gradients can reach
/// classical layers before this operation.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantumLayer {
    circuit: Circuit,
    observables: Vec<Observable>,
    input_parameters: Vec<ParameterId>,
    trainable_parameters: Vec<ParameterId>,
}

impl QuantumLayer {
    /// Constructs a backward-compatible layer containing one observable.
    pub fn new(
        circuit: Circuit,
        observable: Observable,
        input_parameters: Vec<ParameterId>,
        trainable_parameters: Vec<ParameterId>,
    ) -> QuantumResult<Self> {
        Self::new_multi(
            circuit,
            vec![observable],
            input_parameters,
            trainable_parameters,
        )
    }

    /// Constructs a layer with observables retained in output-column order.
    ///
    /// The observable list must be non-empty. The two parameter mappings must
    /// together cover every circuit symbol exactly once without duplicates.
    pub fn new_multi(
        circuit: Circuit,
        observables: Vec<Observable>,
        input_parameters: Vec<ParameterId>,
        trainable_parameters: Vec<ParameterId>,
    ) -> QuantumResult<Self> {
        if observables.is_empty()
        {
            return Err(QuantumError::InvalidObservableCount {
                minimum: 1,
                maximum: None,
                actual: 0,
            });
        }
        let circuit_ids: BTreeSet<_> = circuit.parameter_ids().into_iter().collect();
        let mut mapped = BTreeSet::new();
        for &id in input_parameters.iter().chain(&trainable_parameters)
        {
            if !mapped.insert(id)
            {
                return Err(QuantumError::InvalidParameterMapping {
                    reason: "a parameter ID appears more than once",
                });
            }
            circuit.parameter_occurrences(id)?;
        }
        if mapped != circuit_ids
        {
            return Err(QuantumError::InvalidParameterMapping {
                reason: "mappings must cover every circuit symbol exactly once",
            });
        }
        Ok(Self {
            circuit,
            observables,
            input_parameters,
            trainable_parameters,
        })
    }

    /// Circuit template.
    pub fn circuit(&self) -> &Circuit {
        &self.circuit
    }

    /// The sole measured Pauli product for a single-observable layer.
    ///
    /// For a multi-observable layer use [`Self::observables`] or
    /// [`Self::try_observable`].
    ///
    /// # Panics
    ///
    /// Panics if this layer contains more than one observable.
    pub fn observable(&self) -> &Observable {
        self.try_observable()
            .expect("QuantumLayer::observable requires exactly one observable")
    }

    /// Returns the sole observable, rejecting a multi-observable layer.
    pub fn try_observable(&self) -> QuantumResult<&Observable> {
        if self.observables.len() == 1
        {
            Ok(&self.observables[0])
        }
        else
        {
            Err(QuantumError::InvalidObservableCount {
                minimum: 1,
                maximum: Some(1),
                actual: self.observables.len(),
            })
        }
    }

    /// Measured Pauli products in deterministic output-column order.
    pub fn observables(&self) -> &[Observable] {
        &self.observables
    }

    /// Feature-column parameter IDs.
    pub fn input_parameters(&self) -> &[ParameterId] {
        &self.input_parameters
    }

    /// Trainable-tensor parameter IDs.
    pub fn trainable_parameters(&self) -> &[ParameterId] {
        &self.trainable_parameters
    }
}
