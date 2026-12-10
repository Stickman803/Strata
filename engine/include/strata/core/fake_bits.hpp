// research: STRATA_FAKE="name:bits,name:bits" rounds the dense tensors whose names contain a part to a coarser grid while they load (4: Q4_K's, 5: Q5_K's, 6: a symmetric
// 6-bit scale every 16) and keeps their storage type, so the quality of a smaller format can be measured before its kernels exist.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
namespace strata::core::fake {
inline int bits_for(const std::string& name) {
    static const std::string spec = [] { const char* e = std::getenv("STRATA_FAKE"); return std::string(e ? e : ""); }();
    for (size_t p = 0; p < spec.size();) { size_t q = spec.find(',', p); if (q == std::string::npos) q = spec.size(); const std::string s = spec.substr(p, q - p); const size_t c = s.rfind(':'); if (c != std::string::npos && name.find(s.substr(0, c)) != std::string::npos) return std::atoi(s.c_str() + c + 1); p = q + 1; }
    return 0;
}
inline float h2f(uint16_t h) { const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023; const float v = e ? std::ldexp((float) (m + 1024), e - 25) : std::ldexp((float) m, -24); return s ? -v : v; }
inline uint16_t f2h(float f) { uint32_t x; std::memcpy(&x, &f, 4); const uint32_t s = (x >> 16) & 0x8000u; const int e = (int) ((x >> 23) & 255) - 112; const uint32_t m = x & 0x7fffffu; if (e <= 0) { if (e < -10) return (uint16_t) s; const uint32_t M = m | 0x800000u; return (uint16_t) (s | ((M + (1u << (13 - e))) >> (14 - e))); } if (e > 30) return (uint16_t) (s | 0x7bffu); return (uint16_t) ((s | (uint32_t) e << 10 | m >> 13) + ((m >> 12) & 1u)); }
// ggml's make_qkx2_quants: 32 values as scale * L - min, L in 0 .. nmax
inline float fit(const float* x, int nmax, float rmin, int steps, float& lo) {
    float w[32], s2 = 0.f; for (int i = 0; i < 32; ++i) s2 += x[i] * x[i]; const float av = std::sqrt(s2 / 32.f); float mn = x[0], mx = x[0], sw = 0.f, sx = 0.f; for (int i = 0; i < 32; ++i) { w[i] = av + std::fabs(x[i]); mn = std::min(mn, x[i]); mx = std::max(mx, x[i]); sw += w[i]; sx += w[i] * x[i]; }
    if (mn > 0.f) mn = 0.f; if (mx == mn) { lo = -mn; return 0.f; }
    const float a = mn, r = mx - mn; float scale = r / nmax, best = 0.f; for (int i = 0; i < 32; ++i) { const float d = scale * std::clamp((float) std::nearbyint((x[i] - a) / scale), 0.f, (float) nmax) + a - x[i]; best += w[i] * d * d; }
    for (int k = 0; k <= steps; ++k) { const float is = (rmin + .1f * k + nmax) / r; float L[32], sl = 0.f, sl2 = 0.f, sxl = 0.f; for (int i = 0; i < 32; ++i) { L[i] = std::clamp((float) std::nearbyint(is * (x[i] - a)), 0.f, (float) nmax); sl += w[i] * L[i]; sl2 += w[i] * L[i] * L[i]; sxl += w[i] * L[i] * x[i]; }
        const float D = sw * sl2 - sl * sl; if (D <= 0.f) continue; float ts = (sw * sxl - sx * sl) / D, tm = (sl2 * sx - sl * sxl) / D; if (tm > 0.f) { tm = 0.f; ts = sxl / sl2; } float m = 0.f; for (int i = 0; i < 32; ++i) { const float d = ts * L[i] + tm - x[i]; m += w[i] * d * d; } if (m < best) { best = m; scale = ts; mn = tm; } }
    lo = -mn; return scale;
}
struct KQ { uint16_t d, dm; uint8_t ls[8], lm[8], L[256]; };
inline void kq(const float* x, int bits, KQ& q) {   // Q4_K / Q5_K of 256 values
    const int nmax = bits == 4 ? 15 : 31; float s[8], m[8], ms = 0.f, mm = 0.f; for (int j = 0; j < 8; ++j) { s[j] = fit(x + j * 32, nmax, bits == 4 ? -1.f : -.5f, bits == 4 ? 20 : 15, m[j]); ms = std::max(ms, s[j]); mm = std::max(mm, m[j]); }
    q.d = f2h(ms / 63.f); q.dm = f2h(mm / 63.f); const float d = h2f(q.d), dm = h2f(q.dm);
    for (int j = 0; j < 8; ++j) { q.ls[j] = (uint8_t) std::clamp(ms > 0.f ? (int) std::nearbyint(63.f / ms * s[j]) : 0, 0, 63); q.lm[j] = (uint8_t) std::clamp(mm > 0.f ? (int) std::nearbyint(63.f / mm * m[j]) : 0, 0, 63); const float a = d * q.ls[j], b = dm * q.lm[j]; for (int i = 0; i < 32; ++i) q.L[j * 32 + i] = (uint8_t) (a != 0.f ? std::clamp((int) std::nearbyint((x[j * 32 + i] + b) / a), 0, nmax) : 0); }
}
inline void unkq(const KQ& q, float* x) { const float d = h2f(q.d), dm = h2f(q.dm); for (int j = 0; j < 8; ++j) for (int i = 0; i < 32; ++i) x[j * 32 + i] = d * q.ls[j] * q.L[j * 32 + i] - dm * q.lm[j]; }
inline void sym(float* x, int bits) {   // 16 values, symmetric, the best of 19 scales
    const int hi = 1 << (bits - 1); float mx = 0.f; for (int i = 0; i < 16; ++i) if (std::fabs(x[i]) > std::fabs(mx)) mx = x[i]; if (mx == 0.f) return; float bs = 0.f, best = -1.f; for (int k = -9; k <= 9; ++k) { const float is = -(hi + .1f * k) / mx; float a = 0.f, b = 0.f; for (int i = 0; i < 16; ++i) { const float l = std::clamp((float) std::nearbyint(is * x[i]), (float) -hi, (float) hi - 1), w = x[i] * x[i]; a += w * x[i] * l; b += w * l * l; } if (b > 0.f && a * a > best * b) { best = a * a / b; bs = is; } }
    float a = 0.f, b = 0.f, L[16]; for (int i = 0; i < 16; ++i) { L[i] = std::clamp((float) std::nearbyint(bs * x[i]), (float) -hi, (float) hi - 1); const float w = x[i] * x[i]; a += w * x[i] * L[i]; b += w * L[i] * L[i]; } const float s = b > 0.f ? a / b : 0.f; for (int i = 0; i < 16; ++i) x[i] = s * L[i];
}
inline void round256(float* x, int bits) { if (bits == 4 || bits == 5) { KQ q; kq(x, bits, q); unkq(q, x); } else for (int i = 0; i < 256; i += 16) sym(x + i, bits); }
template <class F> void rows(size_t n, F&& f) { const int nt = 20; std::vector<std::thread> th; for (int t = 0; t < nt; ++t) th.emplace_back([&, t] { for (size_t i = n * t / nt; i < n * (t + 1) / nt; ++i) f(i); }); for (auto& t : th) t.join(); }
struct Tot { double e = 0, r = 0; };
// STRATA_FAKE_DIR/NAME.s4 (written by a GPTQ script): signed 4-bit codes, the first 16 of every 32 columns in the low nibbles, then an FP16 scale every 32 columns; .s5 and .s6 hold a byte a code
struct Coded { std::vector<int8_t> q; std::vector<float> s; int hi = 8; };
inline bool coded(const std::string& name, size_t n, Coded& c) {
    static const std::string dir = [] { const char* e = std::getenv("STRATA_FAKE_DIR"); return std::string(e ? e : ""); }(); if (dir.empty()) return false;
    for (int b = 4; b <= 8; ++b) { FILE* f = std::fopen((dir + "/" + name + ".s" + std::to_string(b)).c_str(), "rb"); if (!f) continue; std::vector<uint8_t> r((b == 4 ? n / 2 : n) + n / 16); const size_t got = std::fread(r.data(), 1, r.size(), f); std::fclose(f); if (got != r.size()) { std::fprintf(stderr, "strata fake: %s.s%d holds %zu of %zu bytes\n", name.c_str(), b, got, r.size()); std::exit(3); }
        c.hi = 1 << (std::min(b, 5) - 1); c.q.resize(n); c.s.resize(n / 32); const uint8_t* sp = &r[b == 4 ? n / 2 : n]; for (size_t g = 0; g < n / 32; ++g) { uint16_t h; std::memcpy(&h, sp + 2 * g, 2); c.s[g] = h2f(h); for (int i = 0; i < 32; ++i) c.q[g * 32 + i] = b == 4 ? (int8_t) ((int8_t) (i < 16 ? r[g * 16 + i] << 4 : r[g * 16 + i - 16] & 0xf0) >> 4) : (int8_t) r[g * 32 + i]; }
        static int said = 0; if (said++ < 3) std::fprintf(stderr, "strata fake: %s from %s.s%d\n", name.c_str(), name.c_str(), b); return true; }
    return false;
}
// NAME.k5 / NAME.k4 in a folder (written by a GPTQ script): Q5_K / Q4_K blocks made with GPTQ
inline std::vector<uint8_t> kfile(const char* env, const std::string& name, size_t n, int& type) {
    const char* e = std::getenv(env); if (!e || !*e) return {};
    for (int b = 5; b >= 4; --b) { FILE* f = std::fopen((std::string(e) + "/" + name + ".k" + std::to_string(b)).c_str(), "rb"); if (!f) continue; std::vector<uint8_t> r(n / 256 * (b == 5 ? 176 : 144)); const size_t got = std::fread(r.data(), 1, r.size(), f); std::fclose(f); if (got != r.size()) { std::fprintf(stderr, "strata: %s/%s.k%d holds %zu of %zu bytes\n", e, name.c_str(), b, got, r.size()); std::exit(3); }
        static int said = 0; if (said++ < 2) std::fprintf(stderr, "strata: %s from %s/%s.k%d\n", name.c_str(), e, name.c_str(), b); type = b == 5 ? 13 : 12; return r; }
    return {};
}
inline void unk(const uint8_t* p, int type, float* x) {
    KQ q; std::memcpy(&q.d, p, 2); std::memcpy(&q.dm, p + 2, 2); const uint8_t *s = p + 4, *c = p + (type == 13 ? 48 : 16); for (int j = 0; j < 4; ++j) { q.ls[j] = s[j] & 63; q.lm[j] = s[4 + j] & 63; q.ls[4 + j] = (uint8_t) ((s[8 + j] & 15) | (s[j] >> 6) << 4); q.lm[4 + j] = (uint8_t) ((s[8 + j] >> 4) | (s[4 + j] >> 6) << 4); }
    for (int j = 0; j < 8; ++j) for (int k = 0; k < 32; ++k) q.L[j * 32 + k] = (uint8_t) (((c[(j >> 1) * 32 + k] >> (4 * (j & 1))) & 15) | (type == 13 ? ((p[16 + k] >> j) & 1) << 4 : 0)); unkq(q, x);
}
inline void floats(const std::string& name, float* x, size_t n) { { int ty = 0; const std::vector<uint8_t> k = kfile("STRATA_FAKE_DIR", name, n, ty); if (!k.empty()) { rows(n / 256, [&](size_t i) { unk(&k[i * (ty == 13 ? 176 : 144)], ty, x + i * 256); }); return; } } Coded c; if (coded(name, n, c)) { double e = 0, r = 0; for (size_t i = 0; i < n; ++i) { const float v = c.s[i / 32] * c.q[i]; e += (double) (v - x[i]) * (v - x[i]); r += (double) x[i] * x[i]; x[i] = v; } if (name.find("blk.0.") == 0 || name.find("blk.3.") == 0) std::fprintf(stderr, "strata fake: %s from its file: %.2f%% off\n", name.c_str(), 100 * std::sqrt(e / r)); return; } const int b = bits_for(name); if (b == 0) return; std::vector<Tot> t(n / 256); rows(n / 256, [&](size_t i) { float o[256]; std::memcpy(o, x + i * 256, 1024); round256(x + i * 256, b); for (int k = 0; k < 256; ++k) { const double d = x[i * 256 + k] - o[k]; t[i].e += d * d; t[i].r += (double) o[k] * o[k]; } }); Tot s; for (auto& v : t) { s.e += v.e; s.r += v.r; } if (name.find("blk.0.") == 0 || name.find("blk.3.") == 0) std::fprintf(stderr, "strata fake: %s at %d bits: %.2f%% off\n", name.c_str(), b, 100 * std::sqrt(s.e / s.r)); }
// a Q8_0 (8) or Q5_K (13) tensor's bytes after the rounding; empty: not asked for
inline std::vector<uint8_t> tensor(const std::string& name, int type, const void* src, size_t bytes) {
    if (type != 8 && type != 13) return {}; const size_t bb = type == 8 ? 272 : 176, n = bytes / bb;
    { int ty = 0; const std::vector<uint8_t> kb = kfile("STRATA_FAKE_DIR", name, n * 256, ty); if (!kb.empty()) { std::vector<uint8_t> out(bytes); const size_t kbb = ty == 13 ? 176 : 144;   // today's storage, the new values: Q5_K exactly, Q8_0 to its own rounding
        rows(n, [&](size_t i) { uint8_t* p = &out[i * bb]; const uint8_t* k = &kb[i * kbb]; if (type == 13) { std::memcpy(p, k, 16); if (ty == 13) std::memcpy(p + 16, k + 16, 160); else { std::memset(p + 16, 0, 32); std::memcpy(p + 48, k + 16, 128); } return; }
            float v[256]; unk(k, ty, v); for (int g = 0; g < 8; ++g) { float m = 0.f; for (int j = 0; j < 32; ++j) m = std::max(m, std::fabs(v[g * 32 + j])); const uint16_t h = f2h(m / 127.f); const float d = h2f(h); std::memcpy(p + g * 34, &h, 2); for (int j = 0; j < 32; ++j) p[g * 34 + 2 + j] = (uint8_t) (int8_t) (d > 0.f ? std::clamp((int) std::nearbyint(v[g * 32 + j] / d), -127, 127) : 0); } }); return out; } }
    Coded c; const bool file = coded(name, n * 256, c);
    const auto put5 = [](uint8_t* p, const KQ& q) { std::memset(p, 0, 176); std::memcpy(p, &q.d, 2); std::memcpy(p + 2, &q.dm, 2); uint8_t* s = p + 4; for (int j = 0; j < 4; ++j) { s[j] = (uint8_t) (q.ls[j] | (q.ls[4 + j] >> 4) << 6); s[4 + j] = (uint8_t) (q.lm[j] | (q.lm[4 + j] >> 4) << 6); s[8 + j] = (uint8_t) ((q.ls[4 + j] & 15) | (q.lm[4 + j] & 15) << 4); } for (int j = 0; j < 8; ++j) for (int k = 0; k < 32; ++k) { p[48 + (j >> 1) * 32 + k] |= (uint8_t) ((q.L[j * 32 + k] & 15) << (4 * (j & 1))); p[16 + k] |= (uint8_t) ((q.L[j * 32 + k] >> 4) << j); } };
    if (file) { std::vector<uint8_t> out(bytes); rows(n, [&](size_t i) { uint8_t* p = &out[i * bb]; const int8_t* v = &c.q[i * 256]; const float* s = &c.s[i * 8];
        if (type == 8) { for (int k = 0; k < 8; ++k) { const uint16_t h = f2h(std::fabs(s[k])); std::memcpy(p + k * 34, &h, 2); for (int j = 0; j < 32; ++j) p[k * 34 + 2 + j] = (uint8_t) (s[k] < 0.f ? -v[k * 32 + j] : v[k * 32 + j]); } }   // (Q8_0's scales are never negative, and the prompt kernels rely on it)
        else { KQ q; float ms = 0.f; for (int j = 0; j < 8; ++j) ms = std::max(ms, std::fabs(s[j])); q.d = f2h(ms / 63.f); const float d = h2f(q.d); q.dm = f2h((float) c.hi * d); for (int j = 0; j < 8; ++j) { q.ls[j] = q.lm[j] = (uint8_t) std::clamp(d > 0.f ? (int) std::nearbyint(std::fabs(s[j]) / d) : 0, 0, 63); for (int k = 0; k < 32; ++k) q.L[j * 32 + k] = (uint8_t) std::clamp((s[j] < 0.f ? -v[j * 32 + k] : v[j * 32 + k]) + c.hi, 0, 31); } put5(p, q); } }); return out; }
    const int b = bits_for(name); if (b == 0) return {}; std::vector<uint8_t> out((const uint8_t*) src, (const uint8_t*) src + bytes); std::vector<float> x(n * 256);
    rows(n, [&](size_t i) { const uint8_t* p = &out[i * bb]; float* v = &x[i * 256]; if (type == 8) { for (int k = 0; k < 8; ++k) { uint16_t h; std::memcpy(&h, p + k * 34, 2); const float d = h2f(h); for (int j = 0; j < 32; ++j) v[k * 32 + j] = d * (int8_t) p[k * 34 + 2 + j]; } } else { KQ q; std::memcpy(&q.d, p, 2); std::memcpy(&q.dm, p + 2, 2); const uint8_t* s = p + 4; for (int j = 0; j < 4; ++j) { q.ls[j] = s[j] & 63; q.lm[j] = s[4 + j] & 63; q.ls[4 + j] = (uint8_t) ((s[8 + j] & 15) | (s[j] >> 6) << 4); q.lm[4 + j] = (uint8_t) ((s[8 + j] >> 4) | (s[4 + j] >> 6) << 4); } for (int j = 0; j < 8; ++j) for (int k = 0; k < 32; ++k) q.L[j * 32 + k] = (uint8_t) (((p[48 + (j >> 1) * 32 + k] >> (4 * (j & 1))) & 15) | ((p[16 + k] >> j) & 1) << 4); unkq(q, v); } });
    floats(name, x.data(), x.size());
    rows(n, [&](size_t i) { uint8_t* p = &out[i * bb]; const float* v = &x[i * 256]; if (type == 8) { for (int k = 0; k < 8; ++k) { float m = 0.f; for (int j = 0; j < 32; ++j) m = std::max(m, std::fabs(v[k * 32 + j])); const uint16_t h = f2h(m / 127.f); const float d = h2f(h); std::memcpy(p + k * 34, &h, 2); for (int j = 0; j < 32; ++j) p[k * 34 + 2 + j] = (uint8_t) (int8_t) (d > 0.f ? std::clamp((int) std::nearbyint(v[k * 32 + j] / d), -127, 127) : 0); } } else { KQ q; kq(v, 5, q); put5(p, q); } });
    return out;
}
}  // namespace strata::core::fake
