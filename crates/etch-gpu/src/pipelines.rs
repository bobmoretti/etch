//! Stores pipelines and the descriptions needed to rebuild them when
//! the swapchain format changes. Existing handles remain valid after rebuilding.

use std::marker::PhantomData;

use ash::vk;
use bytemuck::Pod;

use super::bindless::Bindless;
use super::device::Device;
use super::pipeline::{Pipeline, PipelineDesc, PipelineHandle};

pub(super) struct Pipelines {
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
    pub fn new(format: vk::Format) -> Self {
        Self {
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
        let push_size = size_of::<P>() as u32;
        let pipeline = Pipeline::new(device, bindless, self.format, desc, push_size);
        self.entries.push(Entry {
            desc: *desc,
            push_size,
            pipeline,
        });
        PipelineHandle {
            index: self.entries.len() as u32 - 1,
            constants: PhantomData,
        }
    }

    pub fn get<P>(&self, handle: PipelineHandle<P>) -> &Pipeline {
        &self.entries[handle.index as usize].pipeline
    }

    /// Rebuilds the pipelines if the swapchain now has a different format.
    ///
    /// # Safety
    /// The GPU must no longer be using the pipelines.
    pub unsafe fn set_format(&mut self, device: &Device, bindless: &Bindless, format: vk::Format) {
        if format == self.format {
            return;
        }
        self.format = format;
        for entry in &mut self.entries {
            unsafe { entry.pipeline.destroy(device) };
            entry.pipeline = Pipeline::new(device, bindless, format, &entry.desc, entry.push_size);
        }
    }

    /// # Safety
    /// The GPU must no longer be using the pipelines.
    pub unsafe fn destroy(&mut self, device: &Device) {
        for entry in &mut self.entries {
            unsafe { entry.pipeline.destroy(device) };
        }
        self.entries.clear();
    }
}
