/// Type de kernel fusionné.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelType {
    // Matrix + activation
    MatmulSilu,
    MatmulRelu,
    MatmulLayerNorm,
    MatmulSiluLayerNorm,
    MatmulScale,
    TwoLayerMlp,

    // Normalization + activation
    LayerNormActivation,

    // SSM
    SsmScan,

    // Pas de fusion possible
    Identity,
}
