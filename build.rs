use std::process::Command;

fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    for name in ["terrain.vert", "terrain.frag", "water.frag"] {
        let src = format!("shaders/{name}");
        println!("cargo:rerun-if-changed={src}");
        let status = Command::new("glslc")
            .args(["-O", "--target-env=vulkan1.3", &src, "-o", &format!("{out}/{name}.spv")])
            .status()
            .expect("glslc not found (install shaderc / vulkan SDK)");
        assert!(status.success(), "shader compilation failed: {src}");
    }
}
