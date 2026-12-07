#version 460
// Debug: the edges of the voxel structures' triangles (G cycles: off, over the shaded
// structures, edges only). Tinted by the main direction of the model-frame normal:
// x red, y green, up blue, down yellow.

layout(location = 3) in vec3 vModelN;
layout(location = 0) out vec4 outColor;

void main() {
    vec3 a = abs(vModelN);
    vec3 c = a.x > a.y && a.x > a.z ? vec3(1.0, 0.25, 0.2)
           : a.y > a.z ? vec3(0.3, 1.0, 0.3)
           : vModelN.z > 0.0 ? vec3(0.35, 0.6, 1.0) : vec3(1.0, 1.0, 0.2);
    outColor = vec4(c, 1.0);
}
