use std::process::Command;

fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    println!("cargo:rerun-if-changed=shaders/common.glsl");
    println!("cargo:rerun-if-changed=shaders/frame.glsl");
    println!("cargo:rerun-if-changed=shaders/atmosphere.glsl");
    println!("cargo:rerun-if-changed=shaders/ap.glsl");
    println!("cargo:rerun-if-changed=shaders/sky_view.glsl");
    println!("cargo:rerun-if-changed=shaders/structure_mats.glsl");
    for name in ["terrain.vert", "terrain.frag", "water.frag", "sky.vert", "sky.frag", "ap.comp", "sky_view.comp", "structure.vert", "structure.frag", "structure_wire.frag", "hud.vert", "hud.frag"] {
        let src = format!("shaders/{name}");
        println!("cargo:rerun-if-changed={src}");
        let status = Command::new("glslc")
            .args(["-O", "--target-env=vulkan1.3", &src, "-o", &format!("{out}/{name}.spv")])
            .status()
            .expect("glslc not found (install shaderc / vulkan SDK)");
        assert!(status.success(), "shader compilation failed: {src}");
    }
}
