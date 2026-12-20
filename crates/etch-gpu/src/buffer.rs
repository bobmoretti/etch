//! Persistent buffers and per-frame allocations in CPU-mapped GPU memory.
//! Buffer writes go directly to device-local memory, without staging copies.

use std::marker::PhantomData;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use super::device::Device;

const ALIGNMENT: u64 = 16;

/// Handle to a contiguous span of type `T`. Memory layout of the handle matches
/// that of the one in `shaders/etch_gpu.slang` so it can be read directly in
/// the GPU.
/// The elements must also match the shader's layout for `T`.
#[repr(C)]
pub struct GpuSlice<T> {
    address: vk::DeviceAddress,
    len: u32,
    padding: u32,
    element: PhantomData<fn() -> T>,
}

impl<T> GpuSlice<T> {
    fn new(address: vk::DeviceAddress, len: usize) -> Self {
        Self {
            address,
            len: len as u32,
            padding: 0,
            element: PhantomData,
        }
    }

    pub fn len(&self) -> u32 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn address(&self) -> vk::DeviceAddress {
        self.address
    }
}

impl<T> Clone for GpuSlice<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for GpuSlice<T> {}

// Explicit padding leaves no uninitialized bytes. All bit patterns are valid;
// `T` is a marker and contributes no bytes.
unsafe impl<T: 'static> Zeroable for GpuSlice<T> {}
unsafe impl<T: 'static> Pod for GpuSlice<T> {}

/// Handle returned by `VulkanCore::create_buffer`. Resolves to `None` after unload,
/// even if its slot is reused.
pub struct BufferHandle<T> {
    index: u32,
    generation: u32,
    element: PhantomData<fn() -> T>,
}

impl<T> Clone for BufferHandle<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for BufferHandle<T> {}

/// Supported index element types.
pub trait Index: Pod {
    const TYPE: vk::IndexType;
}

impl Index for u16 {
    const TYPE: vk::IndexType = vk::IndexType::UINT16;
}

impl Index for u32 {
    const TYPE: vk::IndexType = vk::IndexType::UINT32;
}

/// A buffer in mapped video memory.
struct MappedBuffer {
    buffer: vk::Buffer,
    allocation: Allocation,
    address: vk::DeviceAddress,
    size: u64,
}

impl MappedBuffer {
    fn new(
        device: &Device,
        allocator: &mut Allocator,
        size: u64,
        usage: vk::BufferUsageFlags,
        name: &str,
    ) -> Self {
        let buffer_ci = vk::BufferCreateInfo::default()
            .size(size.max(1))
            .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.raw.create_buffer(&buffer_ci, None) }
            .unwrap_or_else(|err| panic!("Failed to create buffer {name}: {err}"));
        let requirements = unsafe { device.raw.get_buffer_memory_requirements(buffer) };
        let allocation = allocator
            .allocate(&AllocationCreateDesc {
                name,
                requirements,
                location: MemoryLocation::CpuToGpu,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .unwrap_or_else(|err| panic!("Failed to allocate buffer {name}: {err}"));
        // Reject fallback allocations in system memory.
        assert!(
            allocation
                .memory_properties()
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
            "Out of mappable video memory for buffer {name}."
        );
        unsafe {
            device
                .raw
                .bind_buffer_memory(buffer, allocation.memory(), allocation.offset())
        }
        .unwrap_or_else(|err| panic!("Failed to bind buffer {name}: {err}"));
        device.set_name(buffer, name);
        let address_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let address = unsafe { device.raw.get_buffer_device_address(&address_info) };
        Self {
            buffer,
            allocation,
            address,
            size,
        }
    }

    // Copy without reading the mapped memory; CPU reads can be slow.
    fn write(&mut self, offset: u64, bytes: &[u8]) {
        assert!(offset + bytes.len() as u64 <= self.size);
        let base = self
            .allocation
            .mapped_ptr()
            .expect("Buffer memory is mapped.")
            .cast::<u8>();
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                base.as_ptr().add(offset as usize),
                bytes.len(),
            )
        };
    }

    /// # Safety
    /// The GPU must no longer be using the buffer.
    unsafe fn destroy(self, device: &Device, allocator: &mut Allocator) {
        unsafe { device.raw.destroy_buffer(self.buffer, None) };
        allocator
            .free(self.allocation)
            .expect("Failed to free buffer memory.");
    }
}

/// Persistent buffers retained until explicitly unloaded.
pub(super) struct Buffers {
    slots: Vec<Slot>,
    free_slots: Vec<u32>,
    /// Unloaded buffers paired with the last render submission that could use them.
    retired: Vec<(MappedBuffer, u64)>,
}

struct Slot {
    generation: u32,
    buffer: Option<(MappedBuffer, u32)>,
}

impl Buffers {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            retired: Vec::new(),
        }
    }

    pub fn create<T: Pod>(
        &mut self,
        device: &Device,
        allocator: &mut Allocator,
        data: &[T],
        name: &str,
    ) -> BufferHandle<T> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let usage = vk::BufferUsageFlags::INDEX_BUFFER;
        let mut mapped = MappedBuffer::new(device, allocator, bytes.len() as u64, usage, name);
        mapped.write(0, bytes);

        let index = self.free_slots.pop().unwrap_or_else(|| {
            self.slots.push(Slot {
                generation: 0,
                buffer: None,
            });
            self.slots.len() as u32 - 1
        });
        let slot = &mut self.slots[index as usize];
        slot.buffer = Some((mapped, data.len() as u32));
        BufferHandle {
            index,
            generation: slot.generation,
            element: PhantomData,
        }
    }

    pub fn get<T>(&self, handle: BufferHandle<T>) -> Option<GpuSlice<T>> {
        let (mapped, len) = self.resolve(handle)?;
        Some(GpuSlice::new(mapped.address, len as usize))
    }

    pub fn raw<T>(&self, handle: BufferHandle<T>) -> Option<(vk::Buffer, u32)> {
        self.resolve(handle)
            .map(|(mapped, len)| (mapped.buffer, len))
    }

    fn resolve<T>(&self, handle: BufferHandle<T>) -> Option<(&MappedBuffer, u32)> {
        let slot = self.slots.get(handle.index as usize)?;
        match &slot.buffer {
            Some((mapped, len)) if slot.generation == handle.generation => Some((mapped, *len)),
            _ => None,
        }
    }

    /// Invalidates the handle now and keeps the buffer until `last_submitted` has finished.
    pub fn unload<T>(&mut self, handle: BufferHandle<T>, last_submitted: u64) {
        if self.resolve(handle).is_none() {
            return;
        }
        let slot = &mut self.slots[handle.index as usize];
        slot.generation = slot.generation.wrapping_add(1);
        if let Some((mapped, _)) = slot.buffer.take() {
            self.retired.push((mapped, last_submitted));
        }
        self.free_slots.push(handle.index);
    }

    /// Frees retired buffers whose last possible use is at or before `completed_through`.
    pub fn retire(&mut self, device: &Device, allocator: &mut Allocator, completed_through: u64) {
        let mut i = 0;
        while i < self.retired.len() {
            let (_, free_after) = &self.retired[i];
            if *free_after <= completed_through {
                let (mapped, _) = self.retired.swap_remove(i);
                unsafe { mapped.destroy(device, allocator) };
            } else {
                i += 1;
            }
        }
    }

    /// # Safety
    /// The GPU must be idle.
    pub unsafe fn destroy(&mut self, device: &Device, allocator: &mut Allocator) {
        let live = self
            .slots
            .drain(..)
            .filter_map(|slot| slot.buffer.map(|(mapped, _)| mapped));
        let retired = self.retired.drain(..).map(|(mapped, _)| mapped);
        for mapped in live.chain(retired) {
            unsafe { mapped.destroy(device, allocator) };
        }
        self.free_slots.clear();
    }
}

/// Allocates temporary ranges in CPU-mapped GPU memory.
/// Reused only after the GPU finishes the previous frame assigned to this arena.
pub(super) struct MappedArena {
    mapped: MappedBuffer,
    /// Bytes requested this frame, including alignment padding and failed allocations.
    used: u64,
}

impl MappedArena {
    pub const INITIAL_CAPACITY: u64 = 64 * 1024;

    pub fn new(device: &Device, allocator: &mut Allocator, slot: usize, capacity: u64) -> Self {
        let name = format!("Mapped arena {slot}");
        let usage = vk::BufferUsageFlags::empty();
        Self {
            mapped: MappedBuffer::new(device, allocator, capacity, usage, &name),
            used: 0,
        }
    }

    pub fn capacity(&self) -> u64 {
        self.mapped.size
    }

    /// Includes padding and failed allocations so the caller can size the next arena.
    pub fn used(&self) -> u64 {
        self.used
    }

    /// Resets the allocation offset. The GPU must have finished using all allocated ranges.
    pub fn reset(&mut self) {
        self.used = 0;
    }

    /// Copies `data` into an aligned range in mapped GPU memory, if capacity permits.
    pub fn write<T: Pod>(&mut self, data: &[T]) -> Option<GpuSlice<T>> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let offset = self.used.next_multiple_of(ALIGNMENT);
        self.used = offset + bytes.len() as u64;
        if self.used > self.capacity() {
            return None;
        }
        self.mapped.write(offset, bytes);
        Some(GpuSlice::new(self.mapped.address + offset, data.len()))
    }

    /// # Safety
    /// The GPU must no longer be using the arena.
    pub unsafe fn destroy(self, device: &Device, allocator: &mut Allocator) {
        unsafe { self.mapped.destroy(device, allocator) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_matches_the_shader_layout() {
        assert_eq!(size_of::<GpuSlice<[f32; 3]>>(), 16);
        assert_eq!(align_of::<GpuSlice<[f32; 3]>>(), 8);
        let slice = GpuSlice::<u8>::new(0x1122_3344_5566_7788, 9);
        let bytes = bytemuck::bytes_of(&slice);
        assert_eq!(bytes[..8], 0x1122_3344_5566_7788u64.to_ne_bytes());
        assert_eq!(bytes[8..12], 9u32.to_ne_bytes());
    }
}
