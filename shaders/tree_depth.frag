#version 460
// Tree depth prepass: the exact alpha test of tree.frag (same coverage, same depth).

layout(location = 2) in vec2 vUV;
layout(location = 3) flat in int vMat; // 0 bark, 1 needles, 2 + species: billboard

layout(set = 0, binding = 4) uniform sampler2DArray detAlbedo;
layout(set = 0, binding = 7) uniform sampler2DArray bbAlbedo;

void main() {
    bool bb = vMat >= 2;
    vec3 uvw = vec3(vUV, float(bb ? vMat - 2 : vMat));
    vec4 a = bb ? texture(bbAlbedo, uvw) : texture(detAlbedo, uvw);
    float lod = bb ? textureQueryLod(bbAlbedo, vUV).x : textureQueryLod(detAlbedo, vUV).x;
    a.a *= 1.0 + max(lod, 0.0) * 0.25;
    if (a.a < 0.5) discard;
}
