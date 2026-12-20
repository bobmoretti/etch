use std::borrow::Cow;
use std::ffi::{CStr, c_void};

use ash::{
    ext::debug_utils,
    vk::{self, make_api_version},
};
use raw_window_handle::DisplayHandle;

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

pub(super) struct Instance {
    // Keep the Vulkan library open until we've destroyed the device and instance
    pub entry: ash::Entry,
    pub raw: ash::Instance,
    /// Whether VK_EXT_debug_utils is enabled (object names, messenger).
    pub debug_utils_enabled: bool,
    debug: Option<(debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
}

impl Instance {
    pub fn new(display: DisplayHandle) -> Self {
        let entry = unsafe { ash::Entry::load() }.expect("Failed to load Vulkan loader.");
        let appinfo = vk::ApplicationInfo::default()
            .application_name(c"or-ng")
            .api_version(make_api_version(0, 1, 4, 0));

        let validation = cfg!(debug_assertions) && validation_layer_available(&entry);
        if validation {
            log::info!(target: "vulkan", "Vulkan validation enabled (VK_LAYER_KHRONOS_validation).");
        }
        if cfg!(debug_assertions) && !validation {
            log::warn!("Vulkan validation layer not found; install the Vulkan SDK to enable it.");
        }

        let required_extensions = ash_window::enumerate_required_extensions(display.as_raw())
            .expect("Failed to enumerate required Vulkan extensions for window.");
        // debug_utils for validation and for debugger labels
        let debug_utils_enabled = validation
            || (cfg!(debug_assertions) && instance_extension_available(&entry, debug_utils::NAME));

        let mut ext_names = required_extensions.to_vec();
        let mut layer_names = Vec::new();
        if debug_utils_enabled {
            ext_names.push(debug_utils::NAME.as_ptr());
        }
        if validation {
            layer_names.push(VALIDATION_LAYER.as_ptr());
        }

        // Chaining a messenger create info into the instance create info also reports
        // problems in vkCreateInstance / vkDestroyInstance themselves.
        let mut instance_messenger_ci = messenger_create_info();
        let mut ici = vk::InstanceCreateInfo::default()
            .application_info(&appinfo)
            .enabled_extension_names(&ext_names)
            .enabled_layer_names(&layer_names);
        if validation {
            ici = ici.push_next(&mut instance_messenger_ci);
        }

        let raw = unsafe { entry.create_instance(&ici, None) }
            .expect("Failed to create Vulkan instance.");

        let debug = validation.then(|| {
            let loader = debug_utils::Instance::new(&entry, &raw);
            let messenger =
                unsafe { loader.create_debug_utils_messenger(&messenger_create_info(), None) }
                    .expect("Failed to create debug messenger.");
            (loader, messenger)
        });

        Instance {
            entry,
            raw,
            debug_utils_enabled,
            debug,
        }
    }

    /// Destroys the debug messenger and the instance.
    ///
    /// # Safety
    /// Every object created from this instance (surface, device, ...) must already be destroyed.
    pub unsafe fn destroy(&mut self) {
        if let Some((loader, messenger)) = self.debug.take() {
            unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
        }
        unsafe { self.raw.destroy_instance(None) };
    }
}

fn validation_layer_available(entry: &ash::Entry) -> bool {
    let layers = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
    layers.iter().any(|layer| {
        layer
            .layer_name_as_c_str()
            .is_ok_and(|name| name == VALIDATION_LAYER)
    })
}

fn instance_extension_available(entry: &ash::Entry, name: &CStr) -> bool {
    let exts = unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
    exts.iter()
        .any(|ext| ext.extension_name_as_c_str().is_ok_and(|n| n == name))
}

fn messenger_create_info() -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    // Set the messenger log level to match the logging level to avoid unnecessary
    // message callback invocations
    let max = log::max_level();
    let mut severity = vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING;
    if max >= log::LevelFilter::Debug {
        severity |= vk::DebugUtilsMessageSeverityFlagsEXT::INFO;
    }
    if max >= log::LevelFilter::Trace {
        severity |= vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE;
    }

    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(severity)
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(debug_callback))
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user_data: *mut c_void,
) -> vk::Bool32 {
    let message = unsafe {
        if data.is_null() || (*data).p_message.is_null() {
            Cow::from("<no message>")
        } else {
            CStr::from_ptr((*data).p_message).to_string_lossy()
        }
    };
    let level = if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        log::Level::Error
    } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        log::Level::Warn
    } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::INFO) {
        log::Level::Debug
    } else {
        log::Level::Trace
    };
    log::log!(target: "vulkan", level, "[{message_type:?}] {message}");
    vk::FALSE
}
