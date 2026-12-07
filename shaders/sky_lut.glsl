// Sea-level sky radiance table (sky_lut.comp): sun height muS in [-1, 1], view height
// muV in [0, 1] (reflections look up), cos of the azimuth between them nu in [-1, 1].
// Denser near the horizon (both heights) and toward the sun (its aerosol halo).
#ifndef SKY_LUT_GLSL
#define SKY_LUT_GLSL
const ivec3 SKY_LUT_SIZE = ivec3(32, 64, 64);

// u in [0, 1]^3 -> parameters.
void skyLutParams(vec3 u, out float muS, out float muV, out float nu) {
    float s = u.x * 2.0 - 1.0;
    muS = sign(s) * s * s;
    muV = u.y * u.y;
    nu = cos(PI * u.z * u.z);
}
#ifdef SKY_LUT_LOOKUP
// Radiance from the sea surface (local vertical `up`) toward v, sun l.
vec3 seaSky(vec3 up, vec3 v, vec3 l) {
    float muS = dot(up, l), muV = max(dot(up, v), 0.0);
    vec3 vp = v - up * muV, lp = l - up * muS;
    float d = sqrt(dot(vp, vp) * dot(lp, lp));
    float nu = d > 1e-8 ? clamp(dot(vp, lp) / d, -1.0, 1.0) : 1.0;
    vec3 u = vec3(0.5 + 0.5 * sign(muS) * sqrt(abs(muS)), sqrt(muV), sqrt(acos(nu) / PI));
    vec3 n = vec3(SKY_LUT_SIZE);
    return texture(skyLut, (u * (n - 1.0) + 0.5) / n).rgb;
}
#endif
#endif
