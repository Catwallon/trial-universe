// Sky-view table (src/gpu.rs, sky_view.comp): light in-scattered by both planets' air
// along every direction from the camera, recomputed once per frame at low resolution
// and read by sky.frag. Directions are stored around the local vertical of the nearer
// planet: u = azimuth, v = zenith angle, rows packed tightly toward the geometric
// horizon (v = 0.5), where the sky changes fastest. Requires atmosphere.glsl.
#ifndef SKY_VIEW_GLSL
#define SKY_VIEW_GLSL

struct SkyFrame {
    vec3 up, e1, e2;
    float thH; // zenith angle of the geometric horizon
};
SkyFrame skyFrame(vec3 cw) {
    vec3 center = length(cw - MARS_CENTER) < length(cw) ? MARS_CENTER : vec3(0.0);
    vec3 p = cw - center;
    float r = length(p);
    SkyFrame f;
    f.up = p / r;
    f.e1 = normalize(cross(f.up, abs(f.up.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    f.e2 = cross(f.up, f.e1);
    f.thH = PI - asin(clamp(PLANET_R / r, 0.0, 1.0));
    return f;
}
// Table coordinates (u wraps) -> direction.
vec3 skyViewDir(SkyFrame f, vec2 uv) {
    float th;
    if (uv.y < 0.5) {
        float c = 1.0 - 2.0 * uv.y;
        th = f.thH * (1.0 - c * c);
    } else {
        float c = 2.0 * uv.y - 1.0;
        th = f.thH + (PI - f.thH) * c * c;
    }
    float phi = uv.x * 2.0 * PI;
    return cos(th) * f.up + sin(th) * (cos(phi) * f.e1 + sin(phi) * f.e2);
}
// Direction -> table coordinates.
vec2 skyViewUV(SkyFrame f, vec3 v) {
    float th = acos(clamp(dot(v, f.up), -1.0, 1.0));
    float y = th < f.thH ? 0.5 * (1.0 - sqrt(max(1.0 - th / f.thH, 0.0)))
                         : 0.5 + 0.5 * sqrt(max((th - f.thH) / (PI - f.thH), 0.0));
    float x = atan(dot(v, f.e2), dot(v, f.e1)) / (2.0 * PI);
    return vec2(x, y);
}
#endif
