//! Bounded Morris screening and first/total-order Sobol estimators.
//!
//! Inputs are evaluations of a caller-owned deterministic function on declared
//! independent uniform factors. Designs, domains, budgets and model evidence
//! belong to the consumer. This module neither evaluates models nor chooses a
//! scientific decision. SALib 1.5.2 is the differential reference; constant
//! Sobol outputs are explicitly rejected instead of returning undefined ratios.

use crate::describe::pow2_floor;
use crate::resampling::{ResearchStatsError, checked_mean, compensated_sum};

/// Per-factor elementary-effect summaries in output units per unit input range.
#[derive(Clone, Debug, PartialEq)]
pub struct MorrisSummary {
    /// Signed mean elementary effect.
    pub mu: Vec<f64>,
    /// Mean absolute elementary effect; screening magnitude, not a causal claim.
    pub mu_star: Vec<f64>,
    /// Sample standard deviation (ddof=1) across independent trajectories.
    pub sigma: Vec<f64>,
    /// Number of complete trajectories actually used.
    pub trajectories: usize,
}

/// Summarize complete one-factor-at-a-time trajectories in `[0,1]^d`.
///
/// Every consecutive block of `d+1` rows must change each factor exactly once.
/// Requires 2..=10,000 trajectories, 1..=32 factors and at most 1,000,000 input
/// scalars. Invalid, duplicate, truncated or non-finite designs are rejected.
/// The signed step may be negative; its actual magnitude is used. For standard
/// Morris inference the caller must use a declared Morris design (typically an
/// even-level grid), not choose trajectories in response to observed effects.
///
/// ```
/// use scirust_stats::sensitivity::morris_effects;
/// let x = vec![vec![0.0], vec![1.0], vec![1.0], vec![0.0]];
/// let result = morris_effects(&x, &[0.0, 3.0, 3.0, 0.0]).unwrap();
/// assert_eq!(result.mu_star, vec![3.0]);
/// assert_eq!(result.sigma, vec![0.0]);
/// assert!(morris_effects(&x, &[0.0]).is_err());
/// ```
pub fn morris_effects(
    inputs: &[Vec<f64>],
    outputs: &[f64],
) -> Result<MorrisSummary, ResearchStatsError> {
    let dimensions = inputs.first().map_or(0, Vec::len);
    if !(1..=32).contains(&dimensions)
        || inputs.len() != outputs.len()
        || !inputs.len().is_multiple_of(dimensions + 1)
        || !(2..=10_000).contains(&(inputs.len() / (dimensions + 1)))
        || inputs.iter().any(|row| row.len() != dimensions)
    {
        return Err(ResearchStatsError::InvalidInput);
    }
    if inputs.len() * dimensions > 1_000_000
    {
        return Err(ResearchStatsError::BudgetExceeded);
    }
    if outputs
        .iter()
        .chain(inputs.iter().flatten())
        .any(|x| !x.is_finite())
    {
        return Err(ResearchStatsError::NonFinite);
    }
    if inputs.iter().flatten().any(|x| !(0.0..=1.0).contains(x))
    {
        return Err(ResearchStatsError::InvalidInput);
    }
    let trajectories = inputs.len() / (dimensions + 1);
    let mut effects = vec![Vec::with_capacity(trajectories); dimensions];
    for start in (0..inputs.len()).step_by(dimensions + 1)
    {
        let mut seen = vec![false; dimensions];
        for i in start..start + dimensions
        {
            let changed: Vec<usize> = (0..dimensions)
                .filter(|&j| inputs[i][j] != inputs[i + 1][j])
                .collect();
            if changed.len() != 1 || seen[changed[0]]
            {
                return Err(ResearchStatsError::InvalidInput);
            }
            let j = changed[0];
            seen[j] = true;
            let effect = (outputs[i + 1] - outputs[i]) / (inputs[i + 1][j] - inputs[i][j]);
            if !effect.is_finite()
            {
                return Err(ResearchStatsError::NonFinite);
            }
            effects[j].push(effect);
        }
    }
    let mut result = MorrisSummary {
        mu: Vec::new(),
        mu_star: Vec::new(),
        sigma: Vec::new(),
        trajectories,
    };
    for values in effects
    {
        let mu = checked_mean(&values)?;
        let mu_star = checked_mean(&values.iter().map(|x| x.abs()).collect::<Vec<_>>())?;
        let sigma = sample_std_dev_about(&values, mu);
        if !sigma.is_finite()
        {
            return Err(ResearchStatsError::NonFinite);
        }
        result.mu.push(mu);
        result.mu_star.push(mu_star);
        result.sigma.push(sigma);
    }
    Ok(result)
}

/// Sample standard deviation (ddof = 1) of `values` about their mean `mu`.
///
/// The deviations are divided by their largest magnitude before squaring, so
/// the sum of squares neither overflows for deviations above about `1e154`
/// (which would reject finite effects as non-finite) nor underflows to zero
/// below about `1e-154` (which would report `sigma = 0` for effects that
/// differ). If a deviation itself overflows (effects of opposite sign near
/// `f64::MAX`), half-deviations are used and the result is doubled; a standard
/// deviation beyond `f64::MAX` is still returned as infinite.
fn sample_std_dev_about(values: &[f64], mu: f64) -> f64 {
    let dof = (values.len() - 1) as f64;
    let mut factor = 1.0;
    let mut deviations: Vec<f64> = values.iter().map(|x| x - mu).collect();
    if deviations.iter().any(|d| !d.is_finite())
    {
        factor = 2.0;
        deviations = values.iter().map(|x| x / 2.0 - mu / 2.0).collect();
    }
    let largest = deviations.iter().fold(0.0_f64, |m, d| m.max(d.abs()));
    if largest == 0.0
    {
        return 0.0;
    }
    let scaled_sum = deviations
        .iter()
        .map(|d| (d / largest).powi(2))
        .sum::<f64>();
    // `largest · sqrt(...)` first: `factor · largest` alone can overflow.
    largest * (scaled_sum / dof).sqrt() * factor
}

/// Saltelli 2010 first-order and total-order sample estimates.
#[derive(Clone, Debug, PartialEq)]
pub struct SobolSummary {
    /// First-order estimates; sampling error can place them outside `[0,1]`.
    pub first: Vec<f64>,
    /// Total-order estimates; estimates are not clipped or renormalized.
    pub total: Vec<f64>,
    /// Number of rows in each base matrix A and B.
    pub base_samples: usize,
}

/// Estimate Sobol indices from a Saltelli cross-sampled output layout.
///
/// `a[i]` and `b[i]` are base-matrix outputs. `ab[j][i]` evaluates A's row i
/// with factor j replaced by B's. Factors must be independent; correlated or
/// conditionally constrained inputs require another estimator. The complete
/// output set is centered; variance uses the combined A/B sample with ddof=0.
/// This is the first/total-order Saltelli 2010 convention used by SALib 1.5.2
/// with `calc_second_order=False`. No uncertainty interval is inferred here.
///
/// Requires 2..=100,000 base rows, 1..=32 factors, at most 1,000,000 outputs
/// and a strictly positive finite scaled A/B variance. Negative estimates are
/// retained. Constant A/B outputs return `ZeroVariance` even if the cross
/// outputs vary. A common shift and power-of-two scale preserve small
/// differences between representable outputs with a large shared offset.
///
/// ```
/// use scirust_stats::sensitivity::sobol_first_total;
/// let a = [0.0, 1.0, 0.0, 1.0];
/// let b = [0.0, 0.0, 1.0, 1.0];
/// let s = sobol_first_total(&a, &b, &[b.to_vec()]).unwrap();
/// assert!((s.first[0] - 1.0).abs() <= 1e-12);
/// assert!((s.total[0] - 1.0).abs() <= 1e-12);
/// assert!(sobol_first_total(&[1.0, 1.0], &[1.0, 1.0], &[vec![1.0, 1.0]]).is_err());
/// ```
pub fn sobol_first_total(
    a: &[f64],
    b: &[f64],
    ab: &[Vec<f64>],
) -> Result<SobolSummary, ResearchStatsError> {
    if !(2..=100_000).contains(&a.len())
        || b.len() != a.len()
        || !(1..=32).contains(&ab.len())
        || ab.iter().any(|row| row.len() != a.len())
    {
        return Err(ResearchStatsError::InvalidInput);
    }
    let count = a.len() * (ab.len() + 2);
    if count > 1_000_000
    {
        return Err(ResearchStatsError::BudgetExceeded);
    }
    if a.iter()
        .chain(b)
        .chain(ab.iter().flatten())
        .any(|x| !x.is_finite())
    {
        return Err(ResearchStatsError::NonFinite);
    }
    // The denominator depends on A/B only. Testing equality before arithmetic
    // prevents a rounded mean from creating a spurious positive variance.
    if a.iter().chain(b).all(|&x| x == a[0])
    {
        return Err(ResearchStatsError::ZeroVariance);
    }
    let largest = a
        .iter()
        .chain(b)
        .chain(ab.iter().flatten())
        .map(|x| x.abs())
        .fold(0.0, f64::max);
    // Scale before subtracting so opposite extremes cannot overflow. Shifting
    // by a base observation avoids summing a potentially large common offset.
    let scale = pow2_floor(largest);
    let origin = a[0] / scale;
    let shifted = |x: &f64| x / scale - origin;
    let base = a.iter().chain(b).map(shifted);
    let n = a.len() as f64;
    let mean_ab = compensated_sum(base.clone()).ok_or(ResearchStatsError::NonFinite)? / (2.0 * n);
    let center = compensated_sum(base.clone().chain(ab.iter().flatten().map(shifted)))
        .ok_or(ResearchStatsError::NonFinite)?
        / count as f64;
    let variance = compensated_sum(base.map(|x| (x - mean_ab).powi(2)))
        .ok_or(ResearchStatsError::NonFinite)?
        / (2.0 * n);
    if !variance.is_finite() || variance <= 0.0
    {
        return Err(ResearchStatsError::ZeroVariance);
    }
    let mut result = SobolSummary {
        first: Vec::new(),
        total: Vec::new(),
        base_samples: a.len(),
    };
    for cross in ab
    {
        // The global centering cancels from each difference. Subtract the
        // scaled observations directly to avoid subtracting the center twice.
        let deltas = a.iter().zip(cross).map(|(x, y)| y / scale - x / scale);
        let first = compensated_sum(
            deltas
                .clone()
                .zip(b)
                .map(|(d, y)| (shifted(y) - center) * d),
        )
        .ok_or(ResearchStatsError::NonFinite)?
            / n
            / variance;
        let total = compensated_sum(deltas.map(|d| d * d)).ok_or(ResearchStatsError::NonFinite)?
            / (2.0 * n)
            / variance;
        if !first.is_finite() || !total.is_finite()
        {
            return Err(ResearchStatsError::NonFinite);
        }
        result.first.push(first);
        result.total.push(total);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morris_rejects_missing_duplicate_and_multifactor_steps() {
        for x in [
            vec![vec![0.0, 0.0]; 6],
            vec![
                vec![0.0, 0.0],
                vec![1.0, 1.0],
                vec![1.0, 0.0],
                vec![0.0, 0.0],
                vec![1.0, 0.0],
                vec![1.0, 1.0],
            ],
        ]
        {
            assert!(morris_effects(&x, &[0.0; 6]).is_err());
        }
    }

    /// One-factor trajectories `x: 0 → 1`, so each effect is `y₁ − y₀`.
    fn one_factor(effects: &[f64]) -> Result<MorrisSummary, ResearchStatsError> {
        let x: Vec<Vec<f64>> = effects
            .iter()
            .flat_map(|_| [vec![0.0], vec![1.0]])
            .collect();
        let y: Vec<f64> = effects
            .iter()
            .flat_map(|&e| if e >= 0.0 { [0.0, e] } else { [-e, 0.0] })
            .collect();
        morris_effects(&x, &y)
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-14 * expected.abs(),
            "{actual} vs {expected}"
        );
    }

    #[test]
    fn morris_sigma_stays_finite_for_large_effects() {
        // Effects 1e200 and 3e200: sample sd sqrt(2)·1e200. Squaring the raw
        // deviations overflowed and the call returned NonFinite.
        let r = one_factor(&[1e200, 3e200]).unwrap();
        assert_eq!(r.mu, vec![2e200]);
        assert_close(r.sigma[0], 2f64.sqrt() * 1e200);
    }

    #[test]
    fn morris_sigma_survives_overflowing_deviation() {
        // Effects [a, a, a, a, -a] with a = 0.7·MAX: mean 0.6a, the last
        // deviation (1.6a) exceeds f64::MAX, but the sample sd is
        // sqrt(0.8)·a ≈ 0.63·MAX and representable.
        let a = 0.7 * f64::MAX;
        let r = one_factor(&[a, a, a, a, -a]).unwrap();
        assert_close(r.mu[0], 0.6 * a);
        assert_close(r.sigma[0], 0.8f64.sqrt() * a);
    }

    #[test]
    fn morris_sigma_does_not_underflow_for_tiny_distinct_effects() {
        // Effects 1e-170 and 3e-170 differ, so sigma is sqrt(2)·1e-170;
        // squaring raw deviations underflowed and reported sigma = 0.
        let r = one_factor(&[1e-170, 3e-170]).unwrap();
        assert_close(r.sigma[0], 2f64.sqrt() * 1e-170);
        // Identical effects still give exactly zero.
        assert_eq!(one_factor(&[1e-170, 1e-170]).unwrap().sigma, vec![0.0]);
    }

    #[test]
    fn morris_sigma_unchanged_at_ordinary_scale() {
        // Effects 1, 2, 3, 4: sample sd sqrt(5/3) (NumPy std ddof=1).
        let r = one_factor(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_close(r.sigma[0], (5.0f64 / 3.0).sqrt());
    }

    #[test]
    fn morris_identical_decimal_effects_have_zero_dispersion() {
        let r = one_factor(&[0.1; 3]).unwrap();
        assert_eq!(r.mu, vec![0.1]);
        assert_eq!(r.sigma, vec![0.0]);
    }

    #[test]
    fn sobol_rejects_constant_base_despite_different_cross_outputs() {
        for n in [2, 6, 9, 11]
        {
            assert_eq!(
                sobol_first_total(&vec![1.0; n], &vec![1.0; n], &[vec![2.0; n]]),
                Err(ResearchStatsError::ZeroVariance)
            );
        }
        assert_eq!(
            sobol_first_total(&[1.0; 6], &[1.0; 6], &[vec![f64::NAN; 6]]),
            Err(ResearchStatsError::NonFinite)
        );
    }

    #[test]
    fn sobol_distinguishes_adjacent_outputs_at_large_offsets() {
        // In units of one ULP, A=[0,1], B=AB=[2,3]. The combined A/B
        // variance is 5/4, the six-output mean is 11/6 and AB-A is 2.
        // Thus S1=(4/3)/(5/4) and ST=2/(5/4), without clipping.
        for origin in [1.0, 1e10, 1e200]
        {
            let at = |i| f64::from_bits(f64::to_bits(origin) + i);
            let a = [at(0), at(1)];
            let b = [at(2), at(3)];
            let result = sobol_first_total(&a, &b, &[b.to_vec()]).unwrap();
            assert_close(result.first[0], 16.0 / 15.0);
            assert_close(result.total[0], 8.0 / 5.0);
        }
    }

    #[test]
    fn sobol_rejects_invalid_and_retains_signed_estimates() {
        assert_eq!(
            sobol_first_total(&[2.0; 4], &[2.0; 4], &[vec![2.0; 4]]),
            Err(ResearchStatsError::ZeroVariance)
        );
        assert!(sobol_first_total(&[0.0, f64::NAN], &[1.0, 2.0], &[vec![1.0, 2.0]]).is_err());
        let result = sobol_first_total(&[0.0, 1.0], &[1.0, 0.0], &[vec![-1.0, 2.0]]).unwrap();
        assert!(result.first[0] < 0.0);
    }
}
