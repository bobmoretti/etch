//! Shader compilation for the build scripts of crates that draw with `etch-gpu`.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Compiles the Slang shaders in `dir` to SPIR-V in `OUT_DIR`, where `etch_gpu::shader!` finds
/// them by name. Shaders can `import etch_gpu;` when the crate depends on `etch-gpu`.
///
/// Needs `slangc`, from the Vulkan SDK (found through `VULKAN_SDK`) or on `PATH`.
pub fn compile_shaders(dir: impl AsRef<Path>) {
    let dir = dir.as_ref();
    println!("cargo::rerun-if-changed={}", dir.display());
    println!("cargo::rerun-if-env-changed=VULKAN_SDK");
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("Not in a build script."));
    let slangc = slangc();
    // Set by cargo from what etch-gpu's own build script printed.
    let modules = std::env::var_os("DEP_ETCH_GPU_SHADERS").map(PathBuf::from);
    if let Some(modules) = &modules {
        println!("cargo::rerun-if-changed={}", modules.display());
    }

    let mut shaders: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|err| panic!("Failed to read {}: {err}", dir.display()))
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "slang"))
        .collect();
    shaders.sort();
    for shader in shaders {
        let out = out_dir.join(shader.with_extension("spv").file_name().unwrap());
        let mut command = Command::new(&slangc);
        command
            .arg(&shader)
            .args(["-target", "spirv", "-profile", "spirv_1_5"])
            .arg("-fvk-use-entrypoint-name");
        if let Some(modules) = &modules {
            command.arg("-I").arg(modules);
        }
        let status = command.arg("-o").arg(&out).status().unwrap_or_else(|err| {
            panic!(
                "Couldn't run {}: {err}. Install the Vulkan SDK (which includes slangc) and \
                 set VULKAN_SDK, or put slangc on PATH.",
                slangc.display()
            )
        });
        assert!(status.success(), "slangc failed on {}", shader.display());
    }
}

fn slangc() -> PathBuf {
    let exe = format!("slangc{}", std::env::consts::EXE_SUFFIX);
    std::env::var_os("VULKAN_SDK")
        .map(PathBuf::from)
        .into_iter()
        .flat_map(|sdk| [sdk.join("Bin").join(&exe), sdk.join("bin").join(&exe)])
        .find(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from(exe))
}
