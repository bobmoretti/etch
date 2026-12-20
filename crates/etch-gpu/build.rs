//! Tells the build scripts of crates that depend on this one where its Slang modules are; they
//! see it as `DEP_ETCH_GPU_SHADERS`.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!(
        "cargo::metadata=shaders={}/shaders",
        env!("CARGO_MANIFEST_DIR")
    );
}
