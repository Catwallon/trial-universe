// Aerial-perspective volume: air in-scattering and transmittance from the camera to
// AP_D distances along each of AP_W × AP_H screen directions (src/gpu.rs, ap.comp).
// Slice k lies at apDist(k), growing geometrically from AP_T0 to AP_TMAX; the shaders
// read the last slice in front of their point and march only the rest of the ray.
#ifndef AP_GLSL
#define AP_GLSL
const int AP_D = 128;
const float AP_T0 = 20.0, AP_TMAX = 600000.0; // m
const int AP_TAIL_SAMPLES = 3;
float apDist(float k) {
    return AP_T0 * (pow(1.0 + AP_TMAX / AP_T0, k / float(AP_D - 1)) - 1.0);
}
// Index of the last slice at or before distance t.
float apSliceBelow(float t) {
    float k = log2(1.0 + t / AP_T0) / log2(1.0 + AP_TMAX / AP_T0) * float(AP_D - 1);
    k = min(floor(k), float(AP_D - 1));
    // Guard against rounding: the slice must not lie beyond t.
    return apDist(k) > t ? max(k - 1.0, 0.0) : k;
}
#endif
