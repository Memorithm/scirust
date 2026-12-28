extern crate alloc;
use alloc::vec::Vec;
use core::cell::RefCell;
use scirust_compute::MemorySpace;

#[derive(Debug)]
pub struct CpuBuffer {
    pub(crate) bytes: RefCell<Vec<u8>>,
    pub(crate) alignment: usize,
    pub(crate) memory_space: MemorySpace,
}

impl CpuBuffer {
    pub fn len(&self) -> usize {
        self.bytes.borrow().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn memory_space(&self) -> MemorySpace {
        self.memory_space
    }
}
