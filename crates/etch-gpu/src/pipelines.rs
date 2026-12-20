//! Stores pipelines and the descriptions needed to rebuild them when
//! the swapchain format changes. Existing handles remain valid after rebuilding.

use std::marker::PhantomData;

use ash::vk;
use bytemuck::Pod;

use super::bindless::Bindless;
use super::device::Device;
use super::pipeline::{Pipeline, PipelineDesc, PipelineHandle};

pub(super) struct Pipelines {
    core_id: u64,
    entries: Vec<Entry>,
    /// The color attachment format the pipelines are built for.
    format: vk::Format,
}

struct Entry {
    desc: PipelineDesc,
    push_size: u32,
    pipeline: Pipeline,
}

impl Pipelines {
    pub fn new(core_id: u64, format: vk::Format) -> Self {
        Self {
            core_id,
            entries: Vec::new(),
            format,
        }
    }

    pub fn create<P: Pod>(
        &mut self,
        device: &Device,
        bindless: &Bindless,
        desc: &PipelineDesc,
    ) -> PipelineHandle<P> {
        let push_size =
            u32::try_from(size_of::<P>()).expect("Push constant type exceeds u32::MAX bytes.");
        assert!(
            push_size.is_multiple_of(4),
            "Push constant size ({push_size} bytes) must be a multiple of 4."
        );
        assert!(
            push_size <= device.properties.limits.max_push_constants_size,
            "Push constant size ({push_size} bytes) exceeds device limit ({} bytes).",
            device.properties.limits.max_push_constants_size,
        );
        let pipeline = Pipeline::new(device, bindless, self.format, desc, push_size);
        self.entries.push(Entry {
            desc: *desc,
            push_size,
            pipeline,
        });
        PipelineHandle {
            core_id: self.core_id,
            index: self.entries.len() as u32 - 1,
            constants: PhantomData,
        }
    }

    pub fn get<P>(&self, handle: PipelineHandle<P>) -> &Pipeline {
        assert_eq!(
            handle.core_id, self.core_id,
            "PipelineHandle belongs to a different VulkanCore."
        );
        &self.entries[handle.index as usize].pipeline
    }

    /// Rebuilds the pipelines if the swapchain now has a different format.
    ///
    /// # Safety
    /// The GPU must no longer be using the pipelines, and `device` must own them.
    pub unsafe fn set_format(&mut self, device: &Device, bindless: &Bindless, format: vk::Format) {
        if format == self.format {
            return;
        }
        self.format = format;
        for entry in &mut self.entries {
            // Build the replacement before destroying the old pipeline so unwinding on panic
            // cannot leave destroyed handles in `self.entries` for `Drop` to double-free.
            let replacement = Pipeline::new(device, bindless, format, &entry.desc, entry.push_size);
            let old = std::mem::replace(&mut entry.pipeline, replacement);
            // SAFETY: Caller guarantees the GPU is no longer using `old` and `device` owns it.
            unsafe { old.destroy(device) };
        }
    }

    /// # Safety
    /// The GPU must no longer be using the pipelines, and `device` must own them.
    pub unsafe fn destroy(&mut self, device: &Device) {
        for entry in self.entries.drain(..) {
            // SAFETY: Caller guarantees the GPU is no longer using these pipelines.
            unsafe { entry.pipeline.destroy(device) };
        }
    }
}
