// Per-frame data read by the fragment shaders (src/shadow.rs, `ShadowUbo`): the sun
// shadow cascades (shadow.glsl) and the haze of the atmosphere (atmosphere.glsl).
#ifndef FRAME_GLSL
#define FRAME_GLSL
layout(std140, set = 0, binding = 12) uniform ShadowData {
    mat4 lightVP[4];  // camera-relative position -> light clip (xy in [-1, 1], z in [0, 1])
    vec4 texelWorld;  // metres per texel, per cascade
    vec4 depthRange;  // metres per unit of light depth, per cascade
    vec4 lightRight;  // light-space axes (world)
    vec4 lightUp;
    vec4 params;      // x: map size, y: fade start (m), z: shadow range (m), w: enabled
    vec4 haze;        // x: aerosol extinction at sea level (1/m), y: its scale height (m)
} sh;
#endif
