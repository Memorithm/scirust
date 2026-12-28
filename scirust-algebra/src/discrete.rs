//! Discrete and combinatorial group algorithms.

use crate::schreier::{Bsgs, SchreierError};

pub use crate::permutation::{Permutation, PermutationError};

/// Capacity error for finite-group closure algorithms.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CapacityExceeded;

/// Deterministic finite permutation group with fixed generator capacity.
#[derive(Clone, Copy, Debug)]
pub struct PermutationGroup<const N: usize, const G: usize> {
    generators: [Permutation<N>; G],
}

impl<const N: usize, const G: usize> PermutationGroup<N, G> {
    /// Construct from generators.
    pub const fn new(generators: [Permutation<N>; G]) -> Self { Self { generators } }
    /// Borrow generators.
    pub const fn generators(&self) -> &[Permutation<N>; G] { &self.generators }

    /// Enumerate the generated subgroup into caller storage.
    ///
    /// This exact deterministic reference algorithm is intended for small groups and
    /// validation. Large groups should use [`SchreierSims`] below.
    pub fn enumerate_into(&self, out: &mut [Permutation<N>]) -> Result<usize, CapacityExceeded> {
        if out.is_empty() { return Err(CapacityExceeded); }
        out[0] = Permutation::identity_array();
        let mut len = 1usize;
        let mut cursor = 0usize;
        while cursor < len {
            let current = out[cursor];
            let mut gi = 0usize;
            while gi < G {
                let next = current.compose(&self.generators[gi]);
                if !out[..len].contains(&next) {
                    if len == out.len() { return Err(CapacityExceeded); }
                    out[len] = next;
                    len += 1;
                }
                gi += 1;
            }
            cursor += 1;
        }
        Ok(len)
    }
}

/// Deterministic Schreier-Sims facade backed by a completed BSGS.
///
/// `G` is the number of ordinary input generators and `K` is the maximum number of
/// strong generators retained during completion. Construction is allocation-free and
/// deterministic. Membership and order use stabilizer-chain sifting rather than full
/// subgroup enumeration.
pub struct SchreierSims<const N: usize, const G: usize, const K: usize> {
    bsgs: Bsgs<N, K>,
    generator_arity: [(); G],
}

impl<const N: usize, const G: usize, const K: usize> SchreierSims<N, G, K> {
    /// Build the deterministic BSGS from the group's ordinary generators.
    pub fn build(group: PermutationGroup<N, G>) -> Result<Self, SchreierError> {
        let bsgs = Bsgs::<N, K>::build(group.generators())?;
        Ok(Self { bsgs, generator_arity: [(); G] })
    }

    /// Exact membership by stabilizer-chain sifting.
    #[inline]
    pub fn contains(&self, candidate: &Permutation<N>) -> bool { self.bsgs.contains(candidate) }

    /// Exact order from the orbit-stabilizer product.
    #[inline]
    pub fn order(&self) -> Option<usize> { self.bsgs.order() }

    /// Borrow the completed strong generating set.
    pub fn strong_generators(&self) -> &[Permutation<N>] { self.bsgs.strong_generators() }

    /// Input generator arity encoded in the facade type.
    pub const fn generator_arity(&self) -> usize {
        let _ = &self.generator_arity;
        G
    }
}

/// Signed generator in a free-group word. `generator` is zero-based and
/// `inverse` selects `x^-1`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Letter {
    /// Generator index.
    pub generator: u16,
    /// Whether this letter is inverted.
    pub inverse: bool,
}

impl Letter {
    /// Return the inverse letter.
    pub const fn inverted(self) -> Self { Self { generator: self.generator, inverse: !self.inverse } }
}

/// Reduce a free-group word in-place by cancelling adjacent inverse pairs.
/// Returns the reduced length.
pub fn reduce_word(word: &mut [Letter], len: usize) -> usize {
    let mut top = 0usize;
    let mut i = 0usize;
    while i < len {
        let x = word[i];
        if top != 0 && word[top - 1] == x.inverted() { top -= 1; }
        else { word[top] = x; top += 1; }
        i += 1;
    }
    top
}

/// Bounded rewriting system for a presented-group word problem.
pub struct RewritingSystem<'a> {
    rules: &'a [(&'a [Letter], &'a [Letter])],
}

impl<'a> RewritingSystem<'a> {
    /// Construct an ordered deterministic rewriting system.
    pub const fn new(rules: &'a [(&'a [Letter], &'a [Letter])]) -> Self { Self { rules } }

    /// Apply rules left-to-right into caller-owned work storage until stable or
    /// `max_passes` is reached. Returns the resulting length.
    pub fn reduce(&self, input: &[Letter], work: &mut [Letter], max_passes: usize) -> Result<usize, CapacityExceeded> {
        if input.len() > work.len() { return Err(CapacityExceeded); }
        work[..input.len()].copy_from_slice(input);
        let mut len = reduce_word(work, input.len());
        let mut pass = 0usize;
        while pass < max_passes {
            let mut changed = false;
            let mut ri = 0usize;
            while ri < self.rules.len() {
                let (lhs, rhs) = self.rules[ri];
                if !lhs.is_empty() && lhs.len() <= len {
                    let mut pos = 0usize;
                    while pos + lhs.len() <= len {
                        if &work[pos..pos + lhs.len()] == lhs {
                            let new_len = len - lhs.len() + rhs.len();
                            if new_len > work.len() { return Err(CapacityExceeded); }
                            if rhs.len() != lhs.len() {
                                work.copy_within(pos + lhs.len()..len, pos + rhs.len());
                            }
                            work[pos..pos + rhs.len()].copy_from_slice(rhs);
                            len = reduce_word(work, new_len);
                            changed = true;
                            break;
                        }
                        pos += 1;
                    }
                }
                if changed { break; }
                ri += 1;
            }
            if !changed { break; }
            pass += 1;
        }
        Ok(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_group_s3_has_order_six() {
        let a = Permutation::new([1, 0, 2]).unwrap();
        let b = Permutation::new([1, 2, 0]).unwrap();
        let group = PermutationGroup::new([a, b]);
        let ss = SchreierSims::<3, 2, 8>::build(group).unwrap();
        let stabilizer = Permutation::new([0, 2, 1]).unwrap();
        assert_eq!(ss.order(), Some(6));
        assert!(ss.contains(&stabilizer));
        assert_eq!(ss.generator_arity(), 2);
        assert_eq!(a.signature(), -1);
        assert_eq!(b.signature(), 1);
    }

    #[test]
    fn free_word_cancels() {
        let x = Letter { generator: 0, inverse: false };
        let mut w = [x, x.inverted(), x];
        assert_eq!(reduce_word(&mut w, 3), 1);
        assert_eq!(w[0], x);
    }
}
