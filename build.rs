use std::process::Command;

fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    println!("cargo:rerun-if-changed=shaders/common.glsl");
    println!("cargo:rerun-if-changed=shaders/frame.glsl");
    println!("cargo:rerun-if-changed=shaders/atmosphere.glsl");
    println!("cargo:rerun-if-changed=shaders/shadow.glsl");
    println!("cargo:rerun-if-changed=shaders/water.glsl");
    println!("cargo:rerun-if-changed=shaders/waves.glsl");
    println!("cargo:rerun-if-changed=shaders/ap.glsl");
    println!("cargo:rerun-if-changed=shaders/sky_lut.glsl");
    println!("cargo:rerun-if-changed=shaders/clouds_lib.glsl");
    for name in ["terrain.vert", "terrain.tesc", "terrain.tese", "terrain.frag", "water.frag", "tree.vert", "tree.frag", "tree_shadow.frag", "sky.vert", "sky.frag", "rock.vert", "rock.frag", "clouds.vert", "clouds.frag", "ap.comp", "tree_depth.frag", "clouds_march.comp", "clouds_resolve.comp", "sky_lut.comp", "shadow_minmax.comp"] {
        let src = format!("shaders/{name}");
        println!("cargo:rerun-if-changed={src}");
        let status = Command::new("glslc")
            .args(["-O", "--target-env=vulkan1.3", &src, "-o", &format!("{out}/{name}.spv")])
            .status()
            .expect("glslc not found (install shaderc / vulkan SDK)");
        assert!(status.success(), "shader compilation failed: {src}");
    }
}
