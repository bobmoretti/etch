//! Loads textures from KTX2 files or from pixels supplied by a callback.
//! The `texture loader` thread decompresses KTX2 files. The `texture fill` thread
//! runs the callbacks. The render thread uploads the results from staging buffers
//! and checks a timeline semaphore for completion.

use std::fs::File;
use std::io::Read;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;
use std::time::Instant;

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use super::super::device::Device;
use super::super::image::{self, ImageState};
use super::ktx::{self, Layout, Level};
use super::{Texture, TextureDesc, TextureError, TextureHandle};

/// Writes a texture's pixels: tightly packed rows, top row first.
type Fill = Box<dyn FnOnce(&mut [u8]) + Send>;

pub(in super::super) struct Textures {
    slots: Vec<Slot>,
    free_slots: Vec<u32>,
    /// Queue of the KTX2 loader thread.
    loads: Option<Sender<Job>>,
    /// Queue of the fill thread. We keep it apart from the loader so that a small texture
    /// never waits behind a large file being decompressed.
    fills: Option<Sender<Job>>,
    done: Receiver<Done>,
    workers: Vec<JoinHandle<()>>,
    pool: vk::CommandPool,
    timeline: vk::Semaphore,
    last_signal: u64,
    uploads: Vec<Upload>,
    /// Slots that became ready since the last `take_ready`.
    ready: Vec<u32>,
    /// Unloaded textures paired with the last render submission that could use them.
    retired: Vec<(Texture, u64)>,
}

struct Slot {
    generation: u32,
    name: String,
    state: State,
}

enum State {
    Free,
    Loading { started: Instant },
    Ready(Texture),
    Failed,
}

struct Staging {
    buffer: vk::Buffer,
    allocation: Allocation,
}

struct Job {
    handle: TextureHandle,
    format: vk::Format,
    layout: Layout,
    staging: Staging,
    source: Source,
}

enum Source {
    Ktx(PathBuf),
    Image(PathBuf),
    Fill(Fill),
}

struct Done {
    job: Job,
    result: Result<(), TextureError>,
}

struct Upload {
    handle: TextureHandle,
    signal: u64,
    cmd: vk::CommandBuffer,
    staging: Staging,
    image: vk::Image,
    allocation: Allocation,
    format: vk::Format,
    extent: vk::Extent2D,
    mip_levels: u32,
}

impl Textures {
    pub fn new(device: &Device) -> Self {
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.queue_family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let pool = unsafe { device.raw.create_command_pool(&pool_ci, None) }
            .expect("Failed to create texture upload command pool.");
        device.set_name(pool, "texture upload command pool");

        let mut type_ci = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let semaphore_ci = vk::SemaphoreCreateInfo::default().push_next(&mut type_ci);
        let timeline = unsafe { device.raw.create_semaphore(&semaphore_ci, None) }
            .expect("Failed to create texture upload semaphore.");
        device.set_name(timeline, "texture upload timeline");

        let (done_tx, done) = mpsc::channel();
        let spawn = |name: &str| {
            let (jobs, job_rx) = mpsc::channel();
            let done = done_tx.clone();
            let worker = std::thread::Builder::new()
                .name(name.into())
                .spawn(move || run_worker(job_rx, done))
                .unwrap_or_else(|err| panic!("Failed to spawn {name} thread: {err}"));
            (jobs, worker)
        };
        let (loads, loader) = spawn("texture loader");
        let (fills, filler) = spawn("texture fill");

        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            loads: Some(loads),
            fills: Some(fills),
            done,
            workers: vec![loader, filler],
            pool,
            timeline,
            last_signal: 0,
            uploads: Vec::new(),
            ready: Vec::new(),
            retired: Vec::new(),
        }
    }

    /// Reads the texture header (KTX2 or PNG/JPEG image) and starts loading in the background.
    /// `get(handle)` returns `Some(texture)` once the upload completes.
    /// If loading fails, we log the error and `get(handle)` keeps returning `None`.
    pub fn load(
        &mut self,
        device: &Device,
        allocator: &mut Allocator,
        path: &Path,
        name: &str,
    ) -> TextureHandle {
        let started = Instant::now();
        let handle = self.alloc_slot(name, State::Loading { started });
        let prepared = prepare_file_load(path);
        match prepared {
            Ok((format, layout, source)) => {
                let staging = Staging::new(
                    device,
                    allocator,
                    layout.staging_size,
                    &format!("{name} staging"),
                );
                let job = Job {
                    handle,
                    format,
                    layout,
                    staging,
                    source,
                };
                self.loads
                    .as_ref()
                    .and_then(|jobs| jobs.send(job).ok())
                    .expect("Texture loader thread has exited.");
            }
            Err(err) => self.fail(handle, err),
        }
        handle
    }

    /// Calls `fill` in the background to write the pixel data.
    /// Both dimensions in `desc` must be greater than zero.
    /// If `fill` panics, we log the error and `get(handle)` keeps returning `None`.
    pub fn create(
        &mut self,
        device: &Device,
        allocator: &mut Allocator,
        desc: &TextureDesc,
        fill: Fill,
    ) -> TextureHandle {
        assert!(
            desc.width > 0 && desc.height > 0,
            "Texture {} has no pixels.",
            desc.name
        );
        let started = Instant::now();
        let handle = self.alloc_slot(desc.name, State::Loading { started });
        let extent = vk::Extent2D {
            width: desc.width,
            height: desc.height,
        };
        let len = desc.width as u64 * desc.height as u64 * desc.format.bytes_per_pixel();
        let layout = Layout {
            extent,
            levels: vec![Level {
                extent,
                file_offset: 0,
                file_len: 0,
                staging_offset: 0,
                len,
            }],
            staging_size: len,
        };
        let staging = Staging::new(device, allocator, len, &format!("{} staging", desc.name));
        let job = Job {
            handle,
            format: desc.format.vk(),
            layout,
            staging,
            source: Source::Fill(fill),
        };
        self.fills
            .as_ref()
            .and_then(|jobs| jobs.send(job).ok())
            .expect("Texture fill thread has exited.");
        handle
    }

    /// Uploads `pixels` immediately and waits on the upload timeline semaphore so the texture
    /// is ready before the next draw call, without stalling in-flight render submissions.
    pub fn create_immediate(
        &mut self,
        device: &Device,
        allocator: &mut Allocator,
        desc: &TextureDesc,
        pixels: &[u8],
    ) -> TextureHandle {
        assert!(
            desc.width > 0 && desc.height > 0,
            "Texture {} has no pixels.",
            desc.name
        );
        let len = desc.width as u64 * desc.height as u64 * desc.format.bytes_per_pixel();
        assert_eq!(
            pixels.len() as u64,
            len,
            "Texture {} pixel buffer size mismatch.",
            desc.name
        );
        let started = Instant::now();
        let handle = self.alloc_slot(desc.name, State::Loading { started });
        let extent = vk::Extent2D {
            width: desc.width,
            height: desc.height,
        };
        let layout = Layout {
            extent,
            levels: vec![Level {
                extent,
                file_offset: 0,
                file_len: 0,
                staging_offset: 0,
                len,
            }],
            staging_size: len,
        };
        let mut staging = Staging::new(device, allocator, len, &format!("{} staging", desc.name));
        let dst = staging
            .allocation
            .mapped_slice_mut()
            .expect("Staging buffer memory is mapped.");
        dst[..pixels.len()].copy_from_slice(pixels);

        let job = Job {
            handle,
            format: desc.format.vk(),
            layout,
            staging,
            source: Source::Fill(Box::new(|_| {})),
        };
        self.submit_upload(device, allocator, job);

        let signal = self.last_signal;
        let semaphores = [self.timeline];
        let values = [signal];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        unsafe { device.raw.wait_semaphores(&wait_info, u64::MAX) }
            .expect("Failed to wait for immediate texture upload.");

        let (finished, pending) = std::mem::take(&mut self.uploads)
            .into_iter()
            .partition(|upload| upload.signal <= signal);
        self.uploads = pending;
        for upload in finished {
            self.finish_upload(device, allocator, upload);
        }
        handle
    }

    pub fn get(&self, handle: TextureHandle) -> Option<&Texture> {
        match &self.slots.get(handle.index as usize)? {
            Slot {
                generation,
                state: State::Ready(texture),
                ..
            } if *generation == handle.generation => Some(texture),
            _ => None,
        }
    }

    /// Invalidates `handle` immediately. If the texture was ready, keep its image
    /// and descriptor slot until the `last_submitted` render submission has finished.
    pub fn unload(&mut self, handle: TextureHandle, last_submitted: u64) {
        if !self.is_current(handle) {
            return;
        }
        let slot = &mut self.slots[handle.index as usize];
        slot.generation = slot.generation.wrapping_add(1);
        match std::mem::replace(&mut slot.state, State::Free) {
            State::Ready(texture) => self.retired.push((texture, last_submitted)),
            _ => self.free_slots.push(handle.index),
        }
    }

    /// Returns the slot and image view for each texture that became ready since
    /// the last call. Use these to update the bindless descriptor set before drawing.
    pub fn take_ready(&mut self) -> Vec<(u32, vk::ImageView)> {
        std::mem::take(&mut self.ready)
            .into_iter()
            .filter_map(|index| match &self.slots[index as usize].state {
                State::Ready(texture) => Some((index, texture.view)),
                _ => None,
            })
            .collect()
    }

    /// Submits uploads for texture data prepared by the workers.
    /// Checks the upload timeline so `get()` can return textures once they're ready.
    /// Call once per tick, even if we skip rendering.
    pub fn update(&mut self, device: &Device, allocator: &mut Allocator) {
        while let Ok(Done { job, result }) = self.done.try_recv() {
            if !self.is_current(job.handle) {
                unsafe { job.staging.free(device, allocator) };
                continue;
            }
            match result {
                Ok(()) => self.submit_upload(device, allocator, job),
                Err(err) => {
                    unsafe { job.staging.free(device, allocator) };
                    self.fail(job.handle, err);
                }
            }
        }

        if self.uploads.is_empty() {
            return;
        }
        let completed = unsafe { device.raw.get_semaphore_counter_value(self.timeline) }
            .expect("Failed to read texture upload semaphore.");
        let (finished, pending) = std::mem::take(&mut self.uploads)
            .into_iter()
            .partition(|upload| upload.signal <= completed);
        self.uploads = pending;
        for upload in finished {
            self.finish_upload(device, allocator, upload);
        }
    }

    /// Frees retired images and descriptor slots through `completed_through`.
    pub fn retire(&mut self, device: &Device, allocator: &mut Allocator, completed_through: u64) {
        let mut i = 0;
        while i < self.retired.len() {
            let (_, free_after) = &self.retired[i];
            if *free_after <= completed_through {
                let (texture, _) = self.retired.swap_remove(i);
                self.free_slots.push(texture.slot);
                unsafe { texture.destroy(device, allocator) };
            } else {
                i += 1;
            }
        }
    }

    /// Waits for both workers to finish their queued jobs, then frees the textures
    /// and upload resources.
    ///
    /// # Safety
    /// The GPU must be idle.
    pub unsafe fn destroy(&mut self, device: &Device, allocator: &mut Allocator) {
        self.loads = None;
        self.fills = None;
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                log::error!("Texture worker thread panicked.");
            }
        }
        unsafe {
            while let Ok(done) = self.done.try_recv() {
                done.job.staging.free(device, allocator);
            }
            for upload in self.uploads.drain(..) {
                upload.staging.free(device, allocator);
                device.raw.destroy_image(upload.image, None);
                allocator
                    .free(upload.allocation)
                    .expect("Failed to free texture memory.");
            }
            for slot in &mut self.slots {
                if let State::Ready(texture) = std::mem::replace(&mut slot.state, State::Free) {
                    texture.destroy(device, allocator);
                }
            }
            for (texture, _) in self.retired.drain(..) {
                texture.destroy(device, allocator);
            }
            // Destroying the pool frees any upload command buffers too.
            device.raw.destroy_command_pool(self.pool, None);
            device.raw.destroy_semaphore(self.timeline, None);
        }
    }

    fn alloc_slot(&mut self, name: &str, state: State) -> TextureHandle {
        let index = self.free_slots.pop().unwrap_or_else(|| {
            self.slots.push(Slot {
                generation: 0,
                name: String::new(),
                state: State::Free,
            });
            self.slots.len() as u32 - 1
        });
        let slot = &mut self.slots[index as usize];
        slot.name = name.to_owned();
        slot.state = state;
        TextureHandle {
            index,
            generation: slot.generation,
        }
    }

    fn is_current(&self, handle: TextureHandle) -> bool {
        self.slots
            .get(handle.index as usize)
            .is_some_and(|slot| slot.generation == handle.generation)
    }

    fn fail(&mut self, handle: TextureHandle, err: TextureError) {
        let slot = &mut self.slots[handle.index as usize];
        log::warn!("Failed to load texture {}: {err}", slot.name);
        slot.state = State::Failed;
    }

    fn submit_upload(&mut self, device: &Device, allocator: &mut Allocator, job: Job) {
        let Job {
            handle,
            format,
            layout,
            staging,
            ..
        } = job;
        let name = self.slots[handle.index as usize].name.clone();
        let mip_levels = layout.levels.len() as u32;

        let image_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: layout.extent.width,
                height: layout.extent.height,
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { device.raw.create_image(&image_ci, None) }
            .expect("Failed to create texture image.");
        let requirements = unsafe { device.raw.get_image_memory_requirements(image) };
        let allocation = allocator
            .allocate(&AllocationCreateDesc {
                name: &name,
                requirements,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .expect("Failed to allocate texture memory.");
        unsafe {
            device
                .raw
                .bind_image_memory(image, allocation.memory(), allocation.offset())
        }
        .expect("Failed to bind texture memory.");
        device.set_name(image, &name);

        let cmd_ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .command_buffer_count(1);
        let cmd = unsafe { device.raw.allocate_command_buffers(&cmd_ai) }
            .expect("Failed to allocate texture upload command buffer.")[0];
        device.set_name(cmd, &format!("{name} upload"));

        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { device.raw.begin_command_buffer(cmd, &begin_info) }
            .expect("Failed to begin texture upload command buffer.");
        let color = vk::ImageAspectFlags::COLOR;
        image::transition(
            device,
            cmd,
            image,
            color,
            ImageState::UNDEFINED,
            ImageState::TRANSFER_DST,
        );
        let regions: Vec<vk::BufferImageCopy> = layout
            .levels
            .iter()
            .enumerate()
            .map(|(mip, level)| {
                vk::BufferImageCopy::default()
                    .buffer_offset(level.staging_offset)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: color,
                        mip_level: mip as u32,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: level.extent.width,
                        height: level.extent.height,
                        depth: 1,
                    })
            })
            .collect();
        unsafe {
            device.raw.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            )
        };
        image::transition(
            device,
            cmd,
            image,
            color,
            ImageState::TRANSFER_DST,
            ImageState::SHADER_READ,
        );
        unsafe { device.raw.end_command_buffer(cmd) }
            .expect("Failed to end texture upload command buffer.");

        self.last_signal += 1;
        let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let signal_info = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.timeline)
            .value(self.last_signal)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submit_info = vk::SubmitInfo2::default()
            .command_buffer_infos(&cmd_info)
            .signal_semaphore_infos(&signal_info);
        unsafe {
            device
                .raw
                .queue_submit2(device.queue, &[submit_info], vk::Fence::null())
        }
        .expect("Failed to submit texture upload.");

        self.uploads.push(Upload {
            handle,
            signal: self.last_signal,
            cmd,
            staging,
            image,
            allocation,
            format,
            extent: layout.extent,
            mip_levels,
        });
    }

    fn finish_upload(&mut self, device: &Device, allocator: &mut Allocator, upload: Upload) {
        unsafe {
            device.raw.free_command_buffers(self.pool, &[upload.cmd]);
            upload.staging.free(device, allocator);
        }

        let slot = &mut self.slots[upload.handle.index as usize];
        let started = match slot.state {
            State::Loading { started } if slot.generation == upload.handle.generation => started,
            _ => {
                unsafe { device.raw.destroy_image(upload.image, None) };
                allocator
                    .free(upload.allocation)
                    .expect("Failed to free texture memory.");
                return;
            }
        };

        let view_ci = vk::ImageViewCreateInfo::default()
            .image(upload.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(upload.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: upload.mip_levels,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { device.raw.create_image_view(&view_ci, None) }
            .expect("Failed to create texture image view.");
        device.set_name(view, &format!("{} view", slot.name));

        log::info!(
            "Loaded texture {} ({}x{}, {} mips) in {:.0?}",
            slot.name,
            upload.extent.width,
            upload.extent.height,
            upload.mip_levels,
            started.elapsed()
        );
        slot.state = State::Ready(Texture {
            slot: upload.handle.index,
            image: upload.image,
            view,
            extent: upload.extent,
            mip_levels: upload.mip_levels,
            allocation: upload.allocation,
        });
        self.ready.push(upload.handle.index);
    }
}

impl Staging {
    fn new(device: &Device, allocator: &mut Allocator, size: u64, name: &str) -> Self {
        let buffer_ci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.raw.create_buffer(&buffer_ci, None) }
            .expect("Failed to create staging buffer.");
        let requirements = unsafe { device.raw.get_buffer_memory_requirements(buffer) };
        let allocation = allocator
            .allocate(&AllocationCreateDesc {
                name,
                requirements,
                location: MemoryLocation::CpuToGpu,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .expect("Failed to allocate staging memory.");
        unsafe {
            device
                .raw
                .bind_buffer_memory(buffer, allocation.memory(), allocation.offset())
        }
        .expect("Failed to bind staging memory.");
        device.set_name(buffer, name);
        Self { buffer, allocation }
    }

    /// # Safety
    /// The GPU must no longer be using the buffer.
    unsafe fn free(self, device: &Device, allocator: &mut Allocator) {
        unsafe { device.raw.destroy_buffer(self.buffer, None) };
        allocator
            .free(self.allocation)
            .expect("Failed to free staging memory.");
    }
}

fn run_worker(jobs: Receiver<Job>, done: Sender<Done>) {
    let mut decompressor =
        zstd::bulk::Decompressor::new().expect("Failed to create zstd decompressor.");
    for mut job in jobs {
        let result = produce(&mut decompressor, &mut job);
        if done.send(Done { job, result }).is_err() {
            return;
        }
    }
}

/// Decompresses a KTX2 texture or runs the pixel-fill closure, then copies
/// the pixels into the staging buffer.
///
/// Uses a temporary buffer because decompression and pixel generation may
/// read previously written pixels. CPU reads from staging memory can be slow.
fn produce(decompressor: &mut zstd::bulk::Decompressor, job: &mut Job) -> Result<(), TextureError> {
    let mut pixels = vec![0u8; job.layout.staging_size as usize];
    match std::mem::replace(&mut job.source, Source::Ktx(PathBuf::new())) {
        Source::Ktx(path) => {
            let file = std::fs::read(&path)?;
            ktx::inflate_into(decompressor, &file, &job.layout, &mut pixels)?;
        }
        Source::Image(path) => {
            decode_image_mips(&path, &job.layout, &mut pixels)?;
        }
        Source::Fill(fill) => {
            // Keep the thread alive for later jobs if the closure panics.
            let filled = catch_unwind(AssertUnwindSafe(|| fill(&mut pixels)));
            filled.map_err(|_| TextureError::FillPanicked)?;
        }
    }
    let staging = job
        .staging
        .allocation
        .mapped_slice_mut()
        .expect("Staging memory is host-visible.");
    staging[..pixels.len()].copy_from_slice(&pixels);
    Ok(())
}

const KTX2_MAGIC: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

fn prepare_file_load(path: &Path) -> Result<(vk::Format, Layout, Source), TextureError> {
    let mut magic = [0u8; 12];
    let mut file = File::open(path)?;
    let n = file.read(&mut magic)?;
    if n == KTX2_MAGIC.len() && magic == KTX2_MAGIC {
        let mut reader = File::open(path)?;
        let layout = ktx::read_layout(&mut reader)?;
        Ok((ktx::FORMAT, layout, Source::Ktx(path.to_owned())))
    } else {
        let layout = read_image_layout(path)?;
        Ok((
            vk::Format::R8G8B8A8_SRGB,
            layout,
            Source::Image(path.to_owned()),
        ))
    }
}

fn read_image_layout(path: &Path) -> Result<Layout, TextureError> {
    let reader = ::image::ImageReader::open(path)?
        .with_guessed_format()
        .map_err(|e| TextureError::Image(e.to_string()))?;
    let (width, height) = reader
        .into_dimensions()
        .map_err(|e| TextureError::Image(e.to_string()))?;
    if width == 0 || height == 0 {
        return Err(TextureError::Image("image has zero dimensions".into()));
    }
    let mip_count = 32 - width.max(height).leading_zeros();
    let mut levels = Vec::with_capacity(mip_count as usize);
    let mut staging_offset = 0u64;
    for i in 0..mip_count {
        let extent = vk::Extent2D {
            width: (width >> i).max(1),
            height: (height >> i).max(1),
        };
        let len = extent.width as u64 * extent.height as u64 * 4;
        levels.push(Level {
            extent,
            file_offset: 0,
            file_len: 0,
            staging_offset,
            len,
        });
        staging_offset += len;
    }
    Ok(Layout {
        extent: vk::Extent2D { width, height },
        levels,
        staging_size: staging_offset,
    })
}

fn decode_image_mips(path: &Path, layout: &Layout, dst: &mut [u8]) -> Result<(), TextureError> {
    let rgba = ::image::ImageReader::open(path)?
        .with_guessed_format()
        .map_err(|e| TextureError::Image(e.to_string()))?
        .decode()
        .map_err(|e| TextureError::Image(e.to_string()))?
        .into_rgba8();
    if rgba.width() != layout.extent.width || rgba.height() != layout.extent.height {
        return Err(TextureError::Corrupt(format!(
            "decoded {}x{}, expected {}x{}",
            rgba.width(),
            rgba.height(),
            layout.extent.width,
            layout.extent.height
        )));
    }
    let level0 = layout.levels[0];
    dst[level0.staging_offset as usize..][..level0.len as usize].copy_from_slice(rgba.as_raw());

    // Build sRGB-to-linear LUT once for gamma-correct 2x2 mipmap downsampling.
    let mut to_lin = [0.0_f32; 256];
    for (i, v) in to_lin.iter_mut().enumerate() {
        let c = i as f32 / 255.0;
        *v = if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        };
    }

    for pair in layout.levels.windows(2) {
        let src_lvl = pair[0];
        let dst_lvl = pair[1];
        let sw = src_lvl.extent.width as usize;
        let sh = src_lvl.extent.height as usize;
        let dw = dst_lvl.extent.width as usize;
        let dh = dst_lvl.extent.height as usize;
        let (before, after) = dst.split_at_mut(dst_lvl.staging_offset as usize);
        let src = &before[src_lvl.staging_offset as usize..][..src_lvl.len as usize];
        let out = &mut after[..dst_lvl.len as usize];

        for y in 0..dh {
            let sy0 = (y * 2).min(sh - 1);
            let sy1 = (y * 2 + 1).min(sh - 1);
            for x in 0..dw {
                let sx0 = (x * 2).min(sw - 1);
                let sx1 = (x * 2 + 1).min(sw - 1);
                let p00 = (sy0 * sw + sx0) * 4;
                let p10 = (sy0 * sw + sx1) * 4;
                let p01 = (sy1 * sw + sx0) * 4;
                let p11 = (sy1 * sw + sx1) * 4;

                let mut lin = [0.0_f32; 3];
                for c in 0..3 {
                    lin[c] = 0.25
                        * (to_lin[src[p00 + c] as usize]
                            + to_lin[src[p10 + c] as usize]
                            + to_lin[src[p01 + c] as usize]
                            + to_lin[src[p11 + c] as usize]);
                }
                let a = ((src[p00 + 3] as u32
                    + src[p10 + 3] as u32
                    + src[p01 + 3] as u32
                    + src[p11 + 3] as u32
                    + 2)
                    / 4) as u8;

                let di = (y * dw + x) * 4;
                for c in 0..3 {
                    let srgb = if lin[c] <= 0.003_130_8 {
                        lin[c] * 12.92
                    } else {
                        1.055 * lin[c].powf(1.0 / 2.4) - 0.055
                    };
                    out[di + c] = (srgb.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
                out[di + 3] = a;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_png_into_full_rgba_mip_chain() {
        let dir = std::env::temp_dir().join(format!("etch-gpu-img-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("custom_map.png");
        let img = ::image::RgbaImage::from_fn(20, 12, |x, y| {
            ::image::Rgba([(x * 12) as u8, (y * 20) as u8, 160, 255])
        });
        img.save(&path).unwrap();

        let (format, layout, _) = prepare_file_load(&path).unwrap();
        assert_eq!(format, vk::Format::R8G8B8A8_SRGB);
        assert_eq!((layout.extent.width, layout.extent.height), (20, 12));
        // 20x12 -> 10x6 -> 5x3 -> 2x1 -> 1x1 (5 mip levels)
        assert_eq!(layout.levels.len(), 5);

        let mut buf = vec![0u8; layout.staging_size as usize];
        decode_image_mips(&path, &layout, &mut buf).unwrap();
        // Top-left pixel of mip 0 matches (0, 0, 160, 255).
        assert_eq!(&buf[0..4], &[0, 0, 160, 255]);
        // Final 1x1 mip has blue ~160 and full alpha 255.
        let last = layout.levels.last().unwrap();
        let px = &buf[last.staging_offset as usize..][..4];
        assert_eq!(px[2], 160);
        assert_eq!(px[3], 255);

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
