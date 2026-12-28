use core::fmt;
use scirust_tensor_ir::NodeId;

/// An opaque value produced by a [`crate::CanonicalProgram`].
///
/// Copyable, comparable, and meaningful only to the program that created it.
/// Its internal identity is private and is not part of this API.
///
/// # Handles from another program
///
/// A handle carries a position in its own program. Using one in a *different*
/// program is detected when that position does not exist there
/// ([`crate::CanonicalBuildError::ForeignValue`]), which covers every handle from a
/// larger program and every handle built before the values it names. It cannot
/// be detected when the position happens to exist in both programs: preventing
/// that statically would need lifetime branding, and distinguishing programs at
/// run time would need a global counter — this crate has neither a
/// closure-shaped API nor global mutable state. Use one program's handles with
/// that program.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CanonicalValue {
    pub(crate) node: NodeId,
}

impl fmt::Debug for CanonicalValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("CanonicalValue")
            .field(&self.node.get())
            .finish()
    }
}

/// An opaque input of a [`crate::CanonicalProgram`], and the key an execution binds.
///
/// Usable directly wherever a [`CanonicalValue`] is expected. The same
/// cross-program caveat as [`CanonicalValue`] applies.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CanonicalInput {
    pub(crate) node: NodeId,
}

impl fmt::Debug for CanonicalInput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("CanonicalInput")
            .field(&self.node.get())
            .finish()
    }
}

impl From<CanonicalInput> for CanonicalValue {
    fn from(input: CanonicalInput) -> Self {
        Self { node: input.node }
    }
}

impl CanonicalInput {
    /// The input, seen as a value an operation can consume.
    pub const fn value(self) -> CanonicalValue {
        CanonicalValue { node: self.node }
    }
}
