use scirust_compute::{ComputeBackend, MemorySpace};
use scirust_gpu::{CpuBuffer, CpuComputeAdapter};

#[test]
fn adapter_returns_the_public_host_buffer() {
    let cpu = CpuComputeAdapter::new();
    let buffer: CpuBuffer = cpu.allocate(4, 1, MemorySpace::Host).unwrap();
    cpu.write(&buffer, 1, &[4, 5]).unwrap();
    let mut out = [0; 4];
    cpu.read(&buffer, 0, &mut out).unwrap();
    assert_eq!(out, [0, 4, 5, 0]);
}

#[cfg(feature = "wgpu")]
#[test]
fn resident_empty_tensor_round_trip() {
    use scirust_gpu::{GpuTensor, WgpuContext};
    let Ok(ctx) = WgpuContext::new()
    else
    {
        return;
    };
    let t = GpuTensor::upload(&ctx, &[], 0, 2);
    assert_eq!((t.rows, t.cols, t.elems), (0, 2, 0));
    assert!(t.download(&ctx).unwrap().is_empty());
}
