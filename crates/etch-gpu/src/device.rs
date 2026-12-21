use std::ffi::{CStr, CString};

use ash::{ext::debug_utils, khr, vk};
use gpu_allocator::vulkan::Allocation;

use super::bindless::MAX_TEXTURES;
use super::instance::Instance;

/// Physical GPU, logical device and graphics queue.
pub struct Device {
    pub gpu: vk::PhysicalDevice,
    pub raw: ash::Device,
    pub queue_family: u32,
    pub queue: vk::Queue,
    pub properties: vk::PhysicalDeviceProperties,
    /// Whether `VK_KHR_present_id` and `VK_KHR_present_wait` are enabled for low-latency pacing.
    pub present_wait_enabled: bool,
    debug_utils: Option<debug_utils::Device>,
}

impl Device {
    pub(super) fn new(
        instance: &Instance,
        surface_loader: &khr::surface::Instance,
        surface: vk::SurfaceKHR,
    ) -> Self {
        let gpu = select_gpu(&instance.raw);

        let queue_family = get_graphics_queue_idx(&instance.raw, gpu);
        // SAFETY: `gpu`, `queue_family`, and `surface` belong to `instance`.
        let can_present = unsafe {
            surface_loader.get_physical_device_surface_support(gpu, queue_family, surface)
        }
        .expect("Failed to query surface present support.");
        assert!(
            can_present,
            "Graphics queue family cannot present to the window surface."
        );

        // Verify Vulkan 1.3+, update-after-bind descriptor limits, extensions, and features
        // before chaining Vulkan 1.2/1.3 structs into vkCreateDevice.
        let mut vk12_props = vk::PhysicalDeviceVulkan12Properties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut vk12_props);
        // SAFETY: `gpu` is a valid physical device from `instance`; `vk12_props` stays alive
        // across the call.
        unsafe { instance.raw.get_physical_device_properties2(gpu, &mut props2) };
        let properties = props2.properties;
        assert!(
            properties.api_version >= vk::make_api_version(0, 1, 3, 0),
            "GPU must support Vulkan 1.3 or newer (found {}.{}.{}).",
            vk::api_version_major(properties.api_version),
            vk::api_version_minor(properties.api_version),
            vk::api_version_patch(properties.api_version),
        );
        assert!(
            vk12_props.max_per_stage_descriptor_update_after_bind_sampled_images >= MAX_TEXTURES
                && vk12_props.max_descriptor_set_update_after_bind_sampled_images >= MAX_TEXTURES,
            "GPU does not support {MAX_TEXTURES} update-after-bind sampled image descriptors."
        );

        // SAFETY: `gpu` is a valid physical device from `instance`.
        let available_exts = unsafe { instance.raw.enumerate_device_extension_properties(gpu) }
            .expect("Failed to enumerate device extensions.");
        let has_ext = |target: &CStr| {
            available_exts.iter().any(|ext| {
                ext.extension_name_as_c_str()
                    .is_ok_and(|name| name == target)
            })
        };
        assert!(
            has_ext(khr::swapchain::NAME),
            "GPU does not support VK_KHR_swapchain."
        );
        let has_present_wait_exts =
            has_ext(khr::present_id::NAME) && has_ext(khr::present_wait::NAME);

        let queue_priorities = [1.0_f32];
        let qcis = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&queue_priorities)];

        // SAFETY: `gpu` is a valid physical device from `instance`.
        let bc7 = unsafe {
            instance
                .raw
                .get_physical_device_format_properties(gpu, vk::Format::BC7_SRGB_BLOCK)
        };
        assert!(
            bc7.optimal_tiling_features.contains(
                vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_DST
            ),
            "GPU does not support BC7 textures."
        );

        assert!(
            video_memory_is_mappable(&instance.raw, gpu),
            "The CPU can't map the GPU's memory. Turn on Resizable BAR (and Above 4G Decoding) \
             in the firmware settings."
        );

        let mut supported_vk12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut supported_vk13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut supported_present_id = vk::PhysicalDevicePresentIdFeaturesKHR::default();
        let mut supported_present_wait = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
        let mut supported_features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut supported_vk12)
            .push_next(&mut supported_vk13);
        if has_present_wait_exts {
            supported_features2 = supported_features2
                .push_next(&mut supported_present_id)
                .push_next(&mut supported_present_wait);
        }
        // SAFETY: `gpu` supports Vulkan 1.3+ (verified above); chained structs stay alive across the call.
        unsafe {
            instance
                .raw
                .get_physical_device_features2(gpu, &mut supported_features2)
        };
        let supported_vk10 = supported_features2.features;
        let present_wait_enabled = has_present_wait_exts
            && supported_present_id.present_id == vk::TRUE
            && supported_present_wait.present_wait == vk::TRUE;
        assert!(
            supported_vk10.sampler_anisotropy == vk::TRUE
                && supported_vk10.texture_compression_bc == vk::TRUE,
            "GPU missing required Vulkan 1.0 features (samplerAnisotropy, textureCompressionBC)."
        );
        assert!(
            supported_vk12.timeline_semaphore == vk::TRUE
                && supported_vk12.descriptor_indexing == vk::TRUE
                && supported_vk12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
                && supported_vk12.descriptor_binding_variable_descriptor_count == vk::TRUE
                && supported_vk12.descriptor_binding_partially_bound == vk::TRUE
                && supported_vk12.descriptor_binding_sampled_image_update_after_bind == vk::TRUE
                && supported_vk12.descriptor_binding_update_unused_while_pending == vk::TRUE
                && supported_vk12.runtime_descriptor_array == vk::TRUE
                && supported_vk12.buffer_device_address == vk::TRUE
                && supported_vk12.scalar_block_layout == vk::TRUE,
            "GPU missing required Vulkan 1.2 features (bindless descriptor indexing, timeline \
             semaphores, buffer device address, or scalar block layout)."
        );
        assert!(
            supported_vk13.synchronization2 == vk::TRUE
                && supported_vk13.dynamic_rendering == vk::TRUE,
            "GPU missing required Vulkan 1.3 features (synchronization2, dynamicRendering)."
        );

        let mut device_extensions = vec![khr::swapchain::NAME.as_ptr()];
        if present_wait_enabled {
            device_extensions.push(khr::present_id::NAME.as_ptr());
            device_extensions.push(khr::present_wait::NAME.as_ptr());
        }

        let vk10 = vk::PhysicalDeviceFeatures::default()
            .sampler_anisotropy(true)
            .texture_compression_bc(true);
        let mut vk12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .descriptor_indexing(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .descriptor_binding_variable_descriptor_count(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .descriptor_binding_update_unused_while_pending(true)
            .runtime_descriptor_array(true)
            .buffer_device_address(true)
            .scalar_block_layout(true);
        let mut vk13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .dynamic_rendering(true);
        let mut present_id_features =
            vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
        let mut present_wait_features =
            vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);

        let mut dci = vk::DeviceCreateInfo::default()
            .enabled_extension_names(&device_extensions)
            .queue_create_infos(&qcis)
            .enabled_features(&vk10)
            .push_next(&mut vk12)
            .push_next(&mut vk13);
        if present_wait_enabled {
            dci = dci
                .push_next(&mut present_id_features)
                .push_next(&mut present_wait_features);
        }

        // SAFETY: All requested extensions and features were verified above and all referenced
        // structs live across the call.
        let raw = unsafe { instance.raw.create_device(gpu, &dci, None) }
            .expect("Failed to create vulkan device instance.");

        // SAFETY: `queue_family` was created with 1 queue in `qcis`.
        let queue = unsafe { raw.get_device_queue(queue_family, 0) };

        let debug_utils = instance
            .debug_utils_enabled
            .then(|| debug_utils::Device::new(&instance.raw, &raw));

        let device = Device {
            gpu,
            raw,
            queue_family,
            queue,
            properties,
            present_wait_enabled,
            debug_utils,
        };
        // SAFETY: `gpu`, `device.raw`, and `queue` are valid handles from this instance/device
        // and no other thread is mutating them during initialization.
        unsafe {
            device.set_name(gpu, &get_name(&instance.raw, gpu));
            device.set_name(device.raw.handle(), "device");
            device.set_name(queue, "graphics queue");
        }
        device
    }

    /// Attaches a debug name to a Vulkan handle (shown in validation messages, RenderDoc,
    /// Nsight, ...). No-op when `VK_EXT_debug_utils` isn't enabled or `handle` is null.
    ///
    /// # Safety
    /// `handle` must be a valid, live handle belonging to this device (or its parent instance),
    /// and must be externally synchronized against concurrent Vulkan calls on the same handle.
    pub unsafe fn set_name<H: vk::Handle + Copy>(&self, handle: H, name: &str) {
        if handle.is_null() {
            return;
        }
        let Some(debug_utils) = &self.debug_utils else {
            return;
        };
        let name = CString::new(name).expect("Debug name contains a NUL byte.");
        let info = vk::DebugUtilsObjectNameInfoEXT::default()
            .object_handle(handle)
            .object_name(&name);
        // SAFETY: Caller guarantees `handle` is valid, live, belongs to this device/instance,
        // and is externally synchronized; `name` stays alive for the call.
        if let Err(err) = unsafe { debug_utils.set_debug_utils_object_name(&info) } {
            log::warn!("Failed to set debug name {name:?}: {err}");
        }
    }

    /// Flushes host writes to `allocation` if its memory type is not `HOST_COHERENT`.
    pub(super) fn flush_if_non_coherent(&self, allocation: &Allocation) {
        if allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
        {
            return;
        }
        let atom = self.properties.limits.non_coherent_atom_size.max(1);
        let offset = (allocation.offset() / atom) * atom;
        // SAFETY: `allocation` stays alive for the duration of `flush_mapped_memory_ranges`,
        // and we neither free nor rebind its underlying `VkDeviceMemory`.
        let memory = unsafe { allocation.memory() };
        let range = vk::MappedMemoryRange::default()
            .memory(memory)
            .offset(offset)
            .size(vk::WHOLE_SIZE);
        // SAFETY: `allocation` is a live host-visible mapped allocation from this device,
        // `offset` is aligned to `non_coherent_atom_size`, and `WHOLE_SIZE` is always valid.
        unsafe { self.raw.flush_mapped_memory_ranges(&[range]) }
            .expect("Failed to flush mapped memory range.");
    }

    /// Destroys the logical device.
    ///
    /// # Safety
    /// Every object created from this device (allocator, swapchain, buffers,
    /// ...) must already be destroyed, the GPU must be idle, and this must be called at most once.
    pub(super) unsafe fn destroy(&mut self) {
        // SAFETY: Caller guarantees all child objects are destroyed and the GPU is idle.
        unsafe { self.raw.destroy_device(None) };
    }
}

/// Checks for host-visible, host-coherent memory in the largest device-local
/// heap. The renderer needs this to write buffers directly into GPU memory.
fn video_memory_is_mappable(instance: &ash::Instance, gpu: vk::PhysicalDevice) -> bool {
    // SAFETY: `gpu` is a valid physical device from `instance`.
    let memory = unsafe { instance.get_physical_device_memory_properties(gpu) };
    let video_heap = memory
        .memory_heaps_as_slice()
        .iter()
        .enumerate()
        .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .max_by_key(|(_, heap)| heap.size)
        .map(|(index, _)| index as u32);
    let wanted = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    memory.memory_types_as_slice().iter().any(|memory_type| {
        Some(memory_type.heap_index) == video_heap && memory_type.property_flags.contains(wanted)
    })
}

fn select_gpu(instance: &ash::Instance) -> vk::PhysicalDevice {
    // SAFETY: `instance` is a valid Vulkan instance.
    let gpus = unsafe { instance.enumerate_physical_devices() }.expect("Failed to enumerate GPUs");

    if gpus.is_empty() {
        panic!("Failed to find any GPU.");
    }

    for gpu in gpus.iter() {
        log::debug!("Found GPU: {}", get_name(instance, *gpu));
    }
    let gpu = gpus[0];
    log::info!("Selected GPU: {}", get_name(instance, gpu));
    gpu
}

fn get_name(instance: &ash::Instance, gpu: vk::PhysicalDevice) -> String {
    // SAFETY: `gpu` is a valid physical device from `instance`.
    let props = unsafe { instance.get_physical_device_properties(gpu) };
    props
        .device_name_as_c_str()
        .unwrap()
        .to_owned()
        .into_string()
        .unwrap()
}

fn get_graphics_queue_idx(instance: &ash::Instance, gpu: vk::PhysicalDevice) -> u32 {
    // SAFETY: `gpu` is a valid physical device from `instance`.
    let queue_families = unsafe { instance.get_physical_device_queue_family_properties(gpu) };

    for (idx, queue_family) in queue_families.iter().enumerate() {
        if queue_family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
            return idx as u32;
        }
    }
    panic!("Could not find a graphics queue for selected GPU.");
}
