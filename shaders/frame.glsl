// Per-frame data read by the fragment shaders (src/gpu.rs, `FrameUbo`): the haze of the
// atmosphere (atmosphere.glsl).
#ifndef FRAME_GLSL
#define FRAME_GLSL
layout(std140, set = 0, binding = 12) uniform FrameData {
    vec4 haze; // x: aerosol extinction at sea level (1/m), y: its scale height (m)
} frame;
#endif
