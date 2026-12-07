// Voxel materials of the structures (src/structure.rs, `pack_materials`): per level
// its dims and byte offset, the model box (origin, finest voxel), then the bytes.
layout(std430, set = 0, binding = 24) readonly buffer StructMats {
    uvec4 matLevels[8];
    vec4 matBox;
    uint matData[];
};

uint matAt(ivec3 c, uint l) {
    uvec4 L = matLevels[l];
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, ivec3(L.xyz)))) return 0u;
    uint i = L.w + uint(c.x) + L.x * (uint(c.y) + L.y * uint(c.z));
    return (matData[i >> 2] >> ((i & 3u) * 8u)) & 255u;
}

// Material of the first solid voxel of level `l` under the model-frame point `p`
// (normal `n`): the surface may lie up to a voxel outside its own voxels.
uint voxelUnder(vec3 p, vec3 n, uint l, out ivec3 vox) {
    float s = matBox.w * float(1u << l);
    vec3 g = (p - matBox.xyz) / s;
    n = normalize(n);
    const float STEPS[5] = float[](0.3, 0.7, 1.2, 1.7, 0.0);
    for (int k = 0; k < 5; k++) {
        vox = ivec3(floor(g - n * STEPS[k]));
        uint m = matAt(vox, l);
        if (m != 0u) return m;
    }
    vox = ivec3(floor(g));
    return 1u; // concrete
}
