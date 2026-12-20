//! Single texture descriptor layout shared by various pipelines: a sampler and a texture array.
//! Shaders can reference a texture by indexing into the array.

use ash::vk;

use super::device::Device;

pub(super) const MAX_TEXTURES: u32 = 1024;

const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);

pub(super) struct Bindless {
    pub layout: vk::DescriptorSetLayout,
    pub set: vk::DescriptorSet,
    pool: vk::DescriptorPool,
    sampler: vk::Sampler,
}

impl Bindless {
    pub fn new(device: &Device) -> Self {
        let max_anisotropy = device.properties.limits.max_sampler_anisotropy.min(16.0);
        let sampler_ci = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .anisotropy_enable(max_anisotropy > 1.0)
            .max_anisotropy(max_anisotropy)
            .max_lod(vk::LOD_CLAMP_NONE);
        // SAFETY: `device` is a valid logical device with `samplerAnisotropy` enabled.
        let sampler = unsafe { device.raw.create_sampler(&sampler_ci, None) }
            .expect("Failed to create sampler.");
        // SAFETY: `sampler` was just created on `device`.
        unsafe { device.set_name(sampler, "linear sampler") };

        let samplers = [sampler];
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(STAGES)
                .immutable_samplers(&samplers),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(MAX_TEXTURES)
                .stage_flags(STAGES),
        ];
        let binding_flags = [
            vk::DescriptorBindingFlags::empty(),
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
                | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING
                | vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT,
        ];
        let mut flags_ci =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let layout_ci = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bindings)
            .push_next(&mut flags_ci);
        // SAFETY: `flags_ci`, `bindings`, `binding_flags`, and `samplers` stay alive across the
        // call, and required descriptor-indexing features/limits were verified in `Device::new`.
        let layout = unsafe { device.raw.create_descriptor_set_layout(&layout_ci, None) }
            .expect("Failed to create bindless descriptor set layout.");
        // SAFETY: `layout` was just created on `device`.
        unsafe { device.set_name(layout, "bindless set layout") };

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 1,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: MAX_TEXTURES,
            },
        ];
        let pool_ci = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: `pool_sizes` stays alive across the call; `UPDATE_AFTER_BIND` is supported.
        let pool = unsafe { device.raw.create_descriptor_pool(&pool_ci, None) }
            .expect("Failed to create bindless descriptor pool.");
        // SAFETY: `pool` was just created on `device`.
        unsafe { device.set_name(pool, "bindless descriptor pool") };

        let counts = [MAX_TEXTURES];
        let mut count_ai = vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
            .descriptor_counts(&counts);
        let layouts = [layout];
        let set_ai = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts)
            .push_next(&mut count_ai);
        // SAFETY: `pool` and `layout` belong to `device`, and `count_ai`/`counts`/`layouts` stay
        // alive across the call.
        let set = unsafe { device.raw.allocate_descriptor_sets(&set_ai) }
            .expect("Failed to allocate bindless descriptor set.")[0];
        // SAFETY: `set` was just allocated on `device`.
        unsafe { device.set_name(set, "bindless set") };

        Self {
            layout,
            set,
            pool,
            sampler,
        }
    }

    /// Writes `view` into the texture descriptor at `index`.
    ///
    /// # Safety
    /// `device` must own the descriptor set and `view`. The view must support sampling
    /// and stay alive while draws use it. The image must be in `READ_ONLY_OPTIMAL` when sampled.
    /// No in-flight draw may use the slot, and no other thread may update it concurrently.
    pub unsafe fn write_texture(&self, device: &Device, index: u32, view: vk::ImageView) {
        assert!(
            index < MAX_TEXTURES,
            "Texture slot {index} is out of range."
        );
        let image_info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::READ_ONLY_OPTIMAL)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(1)
            .dst_array_element(index)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&image_info);
        // SAFETY: Caller guarantees `device` owns `self.set` and `view`, `index < MAX_TEXTURES`
        // (asserted above), no in-flight draw uses this slot, and updates are externally synced.
        unsafe { device.raw.update_descriptor_sets(&[write], &[]) };
    }

    /// # Safety
    /// The GPU must be idle, `device` must own these handles, and this must be called at most once.
    pub unsafe fn destroy(&mut self, device: &Device) {
        // SAFETY: Caller guarantees GPU is idle and `device` owns these handles; destroying the
        // pool frees its descriptor set, and layout is destroyed before the immutable sampler.
        unsafe { device.raw.destroy_descriptor_pool(self.pool, None) };
        // SAFETY: Same as above.
        unsafe { device.raw.destroy_descriptor_set_layout(self.layout, None) };
        // SAFETY: Same as above.
        unsafe { device.raw.destroy_sampler(self.sampler, None) };
    }
}
