use crate::algebra::Oct;
use crate::algebra::word::Word;

/// Per-round key material used by the v0.1 round function (spec §12.2).
#[derive(Copy, Clone, Debug)]
pub struct RoundMaterial<W: Word> {
    /// `K_{r,0}` (added to the branch).
    pub k0: Oct<W>,
    /// `K_{r,1}` (left multiplier).
    pub k1: Oct<W>,
    /// `K_{r,2}` (right multiplier).
    pub k2: Oct<W>,
    /// `RC_r` (round-constant XOR).
    pub rc: Oct<W>,
}

/// Even–Mansour whitening octonions (spec §12.3).
#[derive(Copy, Clone, Debug)]
pub struct Whitening<W: Word> {
    /// Input-side whitening for `L`.
    pub in_l: Oct<W>,
    /// Input-side whitening for `R`.
    pub in_r: Oct<W>,
    /// Output-side whitening for `L`.
    pub out_l: Oct<W>,
    /// Output-side whitening for `R`.
    pub out_r: Oct<W>,
}
