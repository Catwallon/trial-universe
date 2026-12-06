#version 460

layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vGrid;
layout(location = 3) flat in ivec3 vOriginFace;
layout(location = 4) in float vAlt;
layout(location = 5) in vec3 vUp;
layout(location = 6) in float vSlope;

layout(push_constant) uniform PC {
    mat4 viewProj;
    vec4 sunDir;
    vec4 target;
    vec4 params;
    vec4 camPos;
} pc;

layout(location = 0) out vec4 outColor;

void main() {
    float depth = pc.params.w - vAlt; // water column above the ground (m)
    if (depth <= 0.0) discard;

    vec3 n = normalize(vUp);
    vec3 v = normalize(-vRel);
    vec3 l = pc.sunDir.xyz;
    if (dot(n, v) < 0.0) n = -n; // seen from below the surface

    // Colour by depth: clear turquoise on the shore, dark blue offshore.
    float d = 1.0 - exp(-depth / 25.0);
    vec3 shallow = vec3(0.05, 0.28, 0.30);
    vec3 deep = vec3(0.004, 0.025, 0.07);
    vec3 col = mix(shallow, deep, d) * (0.35 + 0.65 * max(dot(n, l), 0.0));

    // Sky reflection (Schlick Fresnel) + sun glint.
    float f = 0.02 + 0.98 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
    vec3 sky = vec3(0.30, 0.45, 0.70);
    col = mix(col, sky, f);
    vec3 h = normalize(l + v);
    col += vec3(1.0, 0.95, 0.85) * pow(max(dot(n, h), 0.0), 400.0) * 3.0;

    // Opaque offshore, see-through on the first few metres.
    float alpha = clamp(0.45 + 0.55 * (1.0 - exp(-depth / 3.0)) + f, 0.0, 1.0);
    // Same ACES tone mapping as the terrain.
    col = clamp((col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14), 0.0, 1.0);
    outColor = vec4(col, alpha);
}
