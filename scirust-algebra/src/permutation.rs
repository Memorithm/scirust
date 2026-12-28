use crate::core::{Group, Magma, Monoid, Semigroup};

/// Error returned when an array is not a permutation of `0..N`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PermutationError {
    /// An image is outside the domain.
    OutOfRange,
    /// Two points have the same image.
    Duplicate,
}

/// A compact fixed-size permutation of `0..N`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(transparent)]
pub struct Permutation<const N: usize> {
    image: [u16; N],
}

impl<const N: usize> Permutation<N> {
    /// Construct a validated permutation.
    pub fn new(image: [u16; N]) -> Result<Self, PermutationError> {
        let mut seen = [false; N];
        let mut i = 0;
        while i < N
        {
            let x = image[i] as usize;
            if x >= N
            {
                return Err(PermutationError::OutOfRange);
            }
            if seen[x]
            {
                return Err(PermutationError::Duplicate);
            }
            seen[x] = true;
            i += 1;
        }
        Ok(Self { image })
    }

    /// Identity permutation.
    pub fn identity_array() -> Self {
        assert!(
            N <= u16::MAX as usize + 1,
            "permutation degree exceeds u16 representation"
        );
        let mut image = [0u16; N];
        let mut i = 0;
        while i < N
        {
            image[i] = i as u16;
            i += 1;
        }
        Self { image }
    }

    /// Image of one point.
    #[inline]
    pub fn apply(&self, point: usize) -> usize {
        self.image[point] as usize
    }

    /// Borrow the compact image array.
    #[inline]
    pub const fn as_array(&self) -> &[u16; N] {
        &self.image
    }

    /// Composition `self ∘ rhs`.
    pub fn compose(&self, rhs: &Self) -> Self {
        let mut out = [0u16; N];
        let mut i = 0;
        while i < N
        {
            out[i] = self.image[rhs.image[i] as usize];
            i += 1;
        }
        Self { image: out }
    }

    /// Parity: `1` for even, `-1` for odd.
    pub fn signature(&self) -> i8 {
        let mut inversions = 0usize;
        let mut i = 0;
        while i < N
        {
            let mut j = i + 1;
            while j < N
            {
                inversions ^= usize::from(self.image[i] > self.image[j]);
                j += 1;
            }
            i += 1;
        }
        if inversions & 1 == 0 { 1 } else { -1 }
    }

    /// Write disjoint cycles into caller-owned storage. Each cycle is terminated by
    /// `u16::MAX`; fixed points are omitted. Returns the number of written entries.
    pub fn disjoint_cycles_into(&self, out: &mut [u16]) -> Option<usize> {
        let mut seen = [false; N];
        let mut written = 0usize;
        let mut start = 0usize;
        while start < N
        {
            if seen[start] || self.apply(start) == start
            {
                seen[start] = true;
                start += 1;
                continue;
            }
            let mut p = start;
            loop
            {
                if written >= out.len()
                {
                    return None;
                }
                out[written] = p as u16;
                written += 1;
                seen[p] = true;
                p = self.apply(p);
                if p == start
                {
                    break;
                }
            }
            if written >= out.len()
            {
                return None;
            }
            out[written] = u16::MAX;
            written += 1;
            start += 1;
        }
        Some(written)
    }

    /// Number of transpositions in the standard cycle decomposition.
    pub fn transposition_count(&self) -> usize {
        let mut seen = [false; N];
        let mut count = 0usize;
        let mut i = 0usize;
        while i < N
        {
            if !seen[i]
            {
                let mut p = i;
                let mut len = 0usize;
                while !seen[p]
                {
                    seen[p] = true;
                    len += 1;
                    p = self.apply(p);
                }
                count += len.saturating_sub(1);
            }
            i += 1;
        }
        count
    }
}

impl<const N: usize> Magma for Permutation<N> {
    fn op(&self, rhs: &Self) -> Self {
        self.compose(rhs)
    }
}
impl<const N: usize> Semigroup for Permutation<N> {}
impl<const N: usize> Monoid for Permutation<N> {
    fn identity() -> Self {
        Self::identity_array()
    }
}
impl<const N: usize> Group for Permutation<N> {
    fn inverse(&self) -> Self {
        let mut out = [0u16; N];
        let mut i = 0;
        while i < N
        {
            out[self.image[i] as usize] = i as u16;
            i += 1;
        }
        Self { image: out }
    }
}
