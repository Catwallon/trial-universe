#version 460

layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vGrid;
layout(location = 3) flat in ivec3 vOriginFace;

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params;
} pc;

layout(location = 0) out vec4 outColor;

uvec3 pcg3d(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

// Analytic, screen-space anti-aliased grid lines. Returns coverage of the lines at
// integer coordinates of g, faded out when cells get smaller than a few pixels
// (avoids moiré instead of drawing sub-pixel borders).
float gridLines(vec2 g, float widthPx) {
    vec2 fw = max(fwidth(g), vec2(1e-7));
    vec2 d = abs(fract(g + 0.5) - 0.5) / fw;
    float dist = min(d.x, d.y);
    float line = 1.0 - smoothstep(widthPx * 0.5 - 0.5, widthPx * 0.5 + 0.5, dist);
    float fade = 1.0 - smoothstep(0.08, 0.3, max(fw.x, fw.y));
    return line * fade;
}

void main() {
    vec3 n = normalize(vNormal);
    float ndl = max(dot(n, pc.sunDir.xyz), 0.0);

    vec2 g = vGrid;
    vec2 fw = fwidth(g);
    float detail = 1.0 - smoothstep(0.1, 0.5, max(fw.x, fw.y));

    // Per-voxel tint (exact integer voxel id, so it is stable at any distance).
    ivec2 cell = ivec2(floor(g)) + vOriginFace.xy;
    uint h = pcg3d(uvec3(uvec2(cell), uint(vOriginFace.z))).x;
    float hv = float(h & 0xffffu) / 65535.0;
    vec3 base = vec3(0.46, 0.43, 0.38) * mix(1.0, 0.86 + 0.28 * hv, detail);

    vec3 col = base * (0.10 + 0.90 * ndl);

    if (pc.params.z > 0.5) {
        // Voxel borders (every voxel), chunk borders (32), and coarse borders (1024).
        float l1 = gridLines(g, 1.25);
        float l32 = gridLines(g / 32.0, 1.6);
        // Tile origins are multiples of 32 but not of 1024: re-anchor on the absolute index.
        float l1k = gridLines((g + vec2(vOriginFace.xy & 1023)) / 1024.0, 1.8);
        col = mix(col, vec3(0.015, 0.015, 0.02), l1 * 0.85);
        col = mix(col, vec3(0.95, 0.55, 0.15), l32 * 0.75);
        col = mix(col, vec3(0.20, 0.75, 1.00), l1k * 0.75);
    }

    // Picked corner highlight.
    if (pc.target.w > 0.0) {
        float dt = length(vRel - pc.target.xyz);
        float dot_ = 1.0 - smoothstep(pc.target.w * 0.85, pc.target.w, dt);
        col = mix(col, vec3(1.0, 0.12, 0.08), dot_);
    }

    // Crosshair.
    vec2 c = abs(gl_FragCoord.xy - pc.params.xy * 0.5);
    if ((c.x < 1.0 && c.y < 9.0) || (c.y < 1.0 && c.x < 9.0)) col = vec3(1.0) - col;

    outColor = vec4(col, 1.0);
}
