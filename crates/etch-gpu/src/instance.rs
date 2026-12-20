use std::borrow::Cow;
use std::ffi::{CStr, c_void};
use std::panic::catch_unwind;

use ash::{
    ext::debug_utils,
    vk::{self, make_api_version},
};
use raw_window_handle::DisplayHandle;

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

/// Controls whether `etch-gpu` enables or disables the Khronos Vulkan validation layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Validation {
    /// Leave layer selection to standard OS Vulkan layer discovery (`vkconfig`,
    /// `VK_INSTANCE_LAYERS`, `VK_LOADER_LAYERS_ENABLE`, implicit layers).
    /// Neither enables nor suppresses `VK_LAYER_KHRONOS_validation`.
    #[default]
    Auto,
    /// Enable `VK_LAYER_KHRONOS_validation` if installed on the system, logging a warning if
    /// it is unavailable.
    Enabled,
    /// Disable validation checks (including if `VK_LAYER_KHRONOS_validation` is enabled
    /// independently via standard OS Vulkan layer discovery).
    Disabled,
}

pub(super) struct Instance {
    pub raw: ash::Instance,
    /// Whether VK_EXT_debug_utils is enabled (object names, messenger).
    pub debug_utils_enabled: bool,
    debug: Option<(debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    // Keep the Vulkan library open until after the device and instance are destroyed.
    pub entry: ash::Entry,
}

impl Instance {
    pub fn new(display: DisplayHandle, validation: Validation) -> Self {
        // SAFETY: Dynamically loads the system Vulkan loader library via ash.
        let entry = unsafe { ash::Entry::load() }.expect("Failed to load Vulkan loader.");
        let appinfo = vk::ApplicationInfo::default()
            .application_name(c"or-ng")
            .api_version(make_api_version(0, 1, 4, 0));

        let enable_validation_layer = match validation {
            Validation::Enabled => {
                if validation_layer_available(&entry) {
                    log::info!(
                        target: "vulkan",
                        "Vulkan validation enabled (VK_LAYER_KHRONOS_validation)."
                    );
                    true
                } else {
                    log::warn!(
                        "Vulkan validation layer not found; install the Vulkan SDK to enable it."
                    );
                    false
                }
            }
            Validation::Auto | Validation::Disabled => false,
        };

        let disable_validation_features = validation == Validation::Disabled
            && instance_extension_available(&entry, None, vk::EXT_VALIDATION_FEATURES_NAME);
        if disable_validation_features {
            log::info!(
                target: "vulkan",
                "Vulkan validation disabled (VK_EXT_validation_features)."
            );
        }

        let required_extensions = ash_window::enumerate_required_extensions(display.as_raw())
            .expect("Failed to enumerate required Vulkan extensions for window.");
        // Enable VK_EXT_debug_utils whenever available so debugger object labels work and
        // validation messages (whether enabled explicitly or via OS Vulkan layer discovery)
        // route through our logger, independent of `debug_assertions`.
        let debug_utils_enabled = instance_extension_available(&entry, None, debug_utils::NAME)
            || (enable_validation_layer
                && instance_extension_available(
                    &entry,
                    Some(VALIDATION_LAYER),
                    debug_utils::NAME,
                ));
        let attach_messenger = debug_utils_enabled && validation != Validation::Disabled;

        let mut ext_names = required_extensions.to_vec();
        let mut layer_names = Vec::new();
        if debug_utils_enabled {
            ext_names.push(debug_utils::NAME.as_ptr());
        }
        if disable_validation_features {
            ext_names.push(vk::EXT_VALIDATION_FEATURES_NAME.as_ptr());
        }
        if enable_validation_layer {
            layer_names.push(VALIDATION_LAYER.as_ptr());
        }

        // Chaining a messenger create info into the instance create info also reports
        // problems in vkCreateInstance / vkDestroyInstance themselves.
        let mut instance_messenger_ci = messenger_create_info();
        let disable_all = [vk::ValidationFeatureDisableEXT::ALL];
        let mut validation_features =
            vk::ValidationFeaturesEXT::default().disabled_validation_features(&disable_all);
        let mut ici = vk::InstanceCreateInfo::default()
            .application_info(&appinfo)
            .enabled_extension_names(&ext_names)
            .enabled_layer_names(&layer_names);
        if attach_messenger {
            ici = ici.push_next(&mut instance_messenger_ci);
        }
        if disable_validation_features {
            ici = ici.push_next(&mut validation_features);
        }

        // SAFETY: `ici` and its referenced extension/layer pointers, `instance_messenger_ci`,
        // and `validation_features` stay alive for the duration of `create_instance`.
        let raw = unsafe { entry.create_instance(&ici, None) }
            .expect("Failed to create Vulkan instance.");

        let debug = attach_messenger.then(|| {
            let loader = debug_utils::Instance::new(&entry, &raw);
            // SAFETY: `raw` was created with VK_EXT_debug_utils enabled and `debug_callback`
            // has the required `extern "system"` ABI and never unwinds.
            let messenger =
                unsafe { loader.create_debug_utils_messenger(&messenger_create_info(), None) }
                    .expect("Failed to create debug messenger.");
            (loader, messenger)
        });

        Instance {
            raw,
            debug_utils_enabled,
            debug,
            entry,
        }
    }

    /// Destroys the debug messenger and the instance.
    ///
    /// # Safety
    /// Every object created from this instance (surface, device, ...) must already be destroyed,
    /// and this method must be called at most once.
    pub unsafe fn destroy(&mut self) {
        if let Some((loader, messenger)) = self.debug.take() {
            // SAFETY: `messenger` was created from `self.raw` and has not been destroyed yet.
            unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
        }
        // SAFETY: Caller guarantees all child objects are already destroyed and this is called once.
        unsafe { self.raw.destroy_instance(None) };
    }
}

fn validation_layer_available(entry: &ash::Entry) -> bool {
    // SAFETY: `entry` is a valid loaded Vulkan entry point.
    let layers = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
    layers.iter().any(|layer| {
        layer
            .layer_name_as_c_str()
            .is_ok_and(|name| name == VALIDATION_LAYER)
    })
}

fn instance_extension_available(entry: &ash::Entry, layer: Option<&CStr>, name: &CStr) -> bool {
    // SAFETY: `entry` is a valid loaded Vulkan entry point and `layer` is an optional static CStr.
    let exts = unsafe { entry.enumerate_instance_extension_properties(layer) }.unwrap_or_default();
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
    let _ = catch_unwind(|| {
        // SAFETY: Vulkan passes either null or a valid pointer to callback data whose `p_message`
        // is either null or a NUL-terminated UTF-8/C string valid for the duration of this call.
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
    });
    vk::FALSE
}
