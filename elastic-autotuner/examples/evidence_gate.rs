//! Exercise plan admission on synthetic inputs. No kernels are timed or promoted.

use elastic_autotuner::{
    ElasticAutoTuner, ElasticCandidate, ElasticConfig, ElasticEvidence, ElasticEvidenceError,
    ElasticHardwareProfile, ElasticMeasurement, ElasticProblemClass,
};
use scirust_compute::DeviceCapabilities;

fn main() {
    let hardware = ElasticHardwareProfile::from_capabilities(
        &DeviceCapabilities::reference_cpu().hardware_baseline(),
    )
    .unwrap();
    let tuner = ElasticAutoTuner::new(ElasticConfig::default());
    let problem = ElasticProblemClass::new("fixture", vec![1]);
    let candidate = ElasticCandidate::new("fixture", vec![1], [], true, 0).unwrap();
    let measurement = ElasticMeasurement {
        sample_count: 1,
        median_ns: 1,
        p95_ns: 1,
        p99_ns: 1,
        mad_ns: 0,
    };
    let evidence = ElasticEvidence::validated(candidate, vec![1], measurement).unwrap();
    let mut invalid = evidence.clone();
    invalid.correctness_evidence.clear();
    assert_eq!(
        tuner
            .plan_from_evidence(hardware.clone(), problem.clone(), invalid)
            .unwrap_err(),
        ElasticEvidenceError::MissingCorrectnessEvidence
    );
    let plan = tuner
        .plan_from_evidence(hardware, problem, evidence.clone())
        .unwrap();
    assert_eq!(plan.evidence, evidence);
}
