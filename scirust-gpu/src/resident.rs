use std::sync::Arc;

/// A float tensor resident in GPU memory (a wgpu storage buffer + shape).
#[derive(Debug, Clone)]
pub struct GpuTensor {
    pub(crate) buf: Arc<wgpu::Buffer>,
    pub rows: usize,
    pub cols: usize,
    /// Total element count: rows * cols
    pub elems: usize,
}
