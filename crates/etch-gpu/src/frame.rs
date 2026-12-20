use ash::vk::{self};

use super::device::Device;
use super::swapchain::ACQUIRE_WAIT_STAGE;

pub(super) struct Frame {
    render_fence: vk::Fence,
    pub image_acq_sem: vk::Semaphore,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
}

impl Frame {
    pub(super) fn new(idx: u32, device: &Device) -> Self {
        let semaphore_ci = vk::SemaphoreCreateInfo::default();
        let fence_ci = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        let render_fence = unsafe { device.raw.create_fence(&fence_ci, None) }
            .expect("Failed to create render fence.");

        let image_acq_sem = unsafe { device.raw.create_semaphore(&semaphore_ci, None) }
            .expect("Failed to create semaphore.");
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.queue_family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let pool = unsafe { device.raw.create_command_pool(&pool_ci, None) }
            .expect("Failed to create pool.");

        let cmd_buffer_ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .command_buffer_count(1);

        let cmds = unsafe { device.raw.allocate_command_buffers(&cmd_buffer_ai) }
            .expect("Failed to allocate command buffer.");

        device.set_name(render_fence, &format!("Frame {idx} render fence"));
        device.set_name(
            image_acq_sem,
            &format!("Frame {idx} image acquisition semaphore"),
        );
        device.set_name(pool, &format!("Frame {idx} command buffer pool"));
        device.set_name(cmds[0], &format!("Frame {idx} command buffer"));

        Frame {
            render_fence,
            image_acq_sem,
            pool,
            cmd: cmds[0],
        }
    }

    /// Blocks until the GPU has finished this frame's previous submission.
    pub fn wait(&self, device: &Device) -> Result<(), vk::Result> {
        unsafe {
            device
                .raw
                .wait_for_fences(&[self.render_fence; 1], true, u64::MAX)
        }
    }

    /// Resets the command pool and starts recording GPU commands. Also resets
    /// `render_fence`, so this must be followed by `submit()` before calling
    /// `wait()` again.
    pub fn begin(&self, device: &Device) -> vk::CommandBuffer {
        unsafe { device.raw.reset_fences(&[self.render_fence]) }.expect("Failed to reset fence.");
        unsafe {
            device
                .raw
                .reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())
        }
        .expect("Failed to reset command pool");
        let cmd_buffer_begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            device
                .raw
                .begin_command_buffer(self.cmd, &cmd_buffer_begin_info)
        }
        .expect("Failed to begin command buffer.");
        self.cmd
    }

    /// Ends recording of commands and submits them to the GPU command queue
    /// associating `image_acq_sem` as a wait semaphore for the submission. Also
    /// queues up the signaling of `render_done` and `render_fence`.
    pub fn submit(&self, device: &Device, render_done: vk::Semaphore) {
        unsafe { device.raw.end_command_buffer(self.cmd) }.expect("Failed to end command buffer.");
        let wait_info = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.image_acq_sem)
            .stage_mask(ACQUIRE_WAIT_STAGE)];
        let cmd_submit_info = [vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd)];
        let signal_info = [vk::SemaphoreSubmitInfo::default()
            .semaphore(render_done)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submit_info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_info)
            .command_buffer_infos(&cmd_submit_info)
            .signal_semaphore_infos(&signal_info);
        unsafe {
            device
                .raw
                .queue_submit2(device.queue, &[submit_info], self.render_fence)
        }
        .expect("Failed to submit frame.");
    }

    /// GPU queue submission to wait on (and thus consume) `image_acq_sem` for
    /// cases where a swapchain image was acquired but not rendered. Also queues
    /// up the signaling of `render_fence` so `wait` can still block on it.
    pub fn consume_acquire(&self, device: &Device) -> Result<(), vk::Result> {
        unsafe { device.raw.reset_fences(&[self.render_fence]) }?;
        let wait_info = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.image_acq_sem)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submit_info = vk::SubmitInfo2::default().wait_semaphore_infos(&wait_info);
        unsafe {
            device
                .raw
                .queue_submit2(device.queue, &[submit_info], self.render_fence)
        }
    }

    /// # Safety
    /// The GPU must no longer be using this frame's resources. Only call after
    /// `device_wait_idle()` or equivalent synchronization.
    pub unsafe fn destroy(&mut self, device: &Device) {
        unsafe {
            // Destroying the pool frees its command buffers too.
            device.raw.destroy_command_pool(self.pool, None);
            device.raw.destroy_semaphore(self.image_acq_sem, None);
            device.raw.destroy_fence(self.render_fence, None);
        }
    }
}
