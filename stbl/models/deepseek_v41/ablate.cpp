// STBL_DS_ABLATE's reader (ablate.h): a host-only compile unit. Reads a Lucid edit .npz (an uncompressed zip of .npy arrays,
// as numpy.savez writes it) without other libraries: the zip's central directory, then each array's .npy header.
#include "models/deepseek_v41/ablate.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

namespace {

struct Npy {
    std::string descr;           // e.g. "<f4", "<f8", "<U5"
    bool fortran = false;
    std::vector<size_t> shape;
    const uint8_t *data = nullptr;
    size_t bytes = 0;
    size_t count() const {
        size_t c = 1;
        for (size_t d : shape) c *= d;
        return c;
    }
};

uint32_t rd32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }

// The zip's entries: name -> (offset of the data, size); stored entries only.
bool zip_entries(const std::vector<uint8_t> &z, std::map<std::string, std::pair<size_t, size_t>> &out, std::string &why) {
    if (z.size() < 22) return why = "not a zip file (too short)", false;
    size_t eocd = std::string::npos;
    for (size_t i = z.size() - 22 + 1; i-- > 0 && z.size() - i <= 22 + 65535;)
        if (rd32(&z[i]) == 0x06054b50) { eocd = i; break; }
    if (eocd == std::string::npos) return why = "not a zip file (no end of central directory): an .npz from numpy.savez is", false;
    const size_t n = rd16(&z[eocd + 10]);
    size_t p = rd32(&z[eocd + 16]);
    for (size_t e = 0; e < n; e++) {
        if (p + 46 > z.size() || rd32(&z[p]) != 0x02014b50) return why = "a damaged zip central directory", false;
        const unsigned method = rd16(&z[p + 10]);
        const size_t csize = rd32(&z[p + 20]), usize = rd32(&z[p + 24]);
        const size_t nl = rd16(&z[p + 28]), xl = rd16(&z[p + 30]), cl = rd16(&z[p + 32]);
        const size_t lo = rd32(&z[p + 42]);
        const std::string name((const char *)&z[p + 46], nl);
        if (csize == 0xffffffffu || usize == 0xffffffffu || lo == 0xffffffffu) return why = name + ": a zip64 entry (not supported)", false;
        if (method != 0)
            return why = name + ": compressed (zip method " + std::to_string(method) + "); save the edit with numpy.savez, not savez_compressed", false;
        if (lo + 30 > z.size() || rd32(&z[lo]) != 0x04034b50) return why = name + ": a damaged zip local header", false;
        const size_t data = lo + 30 + rd16(&z[lo + 26]) + rd16(&z[lo + 28]);
        if (data + csize > z.size()) return why = name + ": past the end of the file", false;
        out[name] = {data, csize};
        p += 46 + nl + xl + cl;
    }
    return true;
}

// An .npy's header: descr, fortran_order, shape.
bool npy_parse(const uint8_t *p, size_t len, Npy &a, const std::string &name, std::string &why) {
    if (len < 10 || memcmp(p, "\x93NUMPY", 6) != 0) return why = name + ": not an .npy array", false;
    const int major = p[6];
    size_t hl, h0;
    if (major == 1) hl = rd16(p + 8), h0 = 10;
    else if (major == 2 || major == 3) {
        if (len < 12) return why = name + ": a truncated .npy header", false;
        hl = rd32(p + 8), h0 = 12;
    } else return why = name + ": .npy version " + std::to_string(major), false;
    if (h0 + hl > len) return why = name + ": a truncated .npy header", false;
    const std::string h((const char *)p + h0, hl);
    auto field = [&](const char *key) -> std::string {
        const size_t k = h.find(std::string("'") + key + "'");
        if (k == std::string::npos) return "";
        size_t v = h.find(':', k);
        return v == std::string::npos ? "" : h.substr(v + 1);
    };
    std::string d = field("descr");
    const size_t q1 = d.find('\''), q2 = q1 == std::string::npos ? q1 : d.find('\'', q1 + 1);
    if (q2 == std::string::npos) return why = name + ": no descr in its .npy header", false;
    a.descr = d.substr(q1 + 1, q2 - q1 - 1);
    a.fortran = field("fortran_order").find("True") < field("fortran_order").find(',');
    std::string s = field("shape");
    const size_t o = s.find('('), c = s.find(')');
    if (o == std::string::npos || c == std::string::npos) return why = name + ": no shape in its .npy header", false;
    std::stringstream ss(s.substr(o + 1, c - o - 1));
    for (std::string t; std::getline(ss, t, ',');)
        if (t.find_first_not_of(" \t") != std::string::npos) a.shape.push_back((size_t)std::stoull(t));
    a.data = p + h0 + hl;
    a.bytes = len - h0 - hl;
    return true;
}

// float32 values of a numeric array (little-endian f4 or f8), in C order (a Fortran-ordered one, as numpy saves a transposed
// array, is reordered).
bool npy_floats(const Npy &a, const std::string &name, std::vector<float> &v, std::string &why) {
    const size_t n = a.count();
    if (a.descr == "<f4") {
        if (a.bytes < n * 4) return why = name + ": shorter than its shape", false;
        v.resize(n);
        memcpy(v.data(), a.data, n * 4);
    } else if (a.descr == "<f8") {
        if (a.bytes < n * 8) return why = name + ": shorter than its shape", false;
        v.resize(n);
        for (size_t i = 0; i < n; i++) {
            double x;
            memcpy(&x, a.data + i * 8, 8);
            v[i] = (float)x;
        }
    } else return why = name + ": dtype " + a.descr + " (float32 or float64, little-endian, expected)", false;
    for (float x : v)
        if (!std::isfinite(x)) return why = name + ": a value that is not finite", false;
    if (a.fortran && a.shape.size() > 1) {
        std::vector<float> c(n);
        const size_t nd = a.shape.size();
        std::vector<size_t> idx(nd, 0);
        for (size_t lin = 0; lin < n; lin++) {  // lin: the C-order position; idx: its index, last dimension fastest
            size_t off = 0, stride = 1;
            for (size_t d = 0; d < nd; d++) off += idx[d] * stride, stride *= a.shape[d];
            c[lin] = v[off];
            for (size_t d = nd; d-- > 0;) {
                if (++idx[d] < a.shape[d]) break;
                idx[d] = 0;
            }
        }
        v.swap(c);
    }
    return true;
}

// The strings of a fixed-width unicode array ("<U5": 5 UTF-32LE code units each, ASCII expected).
bool npy_strings(const Npy &a, const std::string &name, std::vector<std::string> &v, std::string &why) {
    if (a.descr.size() < 3 || a.descr[0] != '<' || a.descr[1] != 'U') return why = name + ": not a unicode array (" + a.descr + ")", false;
    const size_t w = (size_t)std::stoul(a.descr.substr(2)), n = a.count();
    if (a.bytes < n * w * 4) return why = name + ": shorter than its shape", false;
    for (size_t i = 0; i < n; i++) {
        std::string s;
        for (size_t j = 0; j < w; j++) {
            const uint32_t ch = rd32(a.data + (i * w + j) * 4);
            if (!ch) break;
            s.push_back(ch < 128 ? (char)ch : '?');
        }
        v.push_back(s);
    }
    return true;
}

}  // namespace

bool ds_ablate_read(const char *path, int layers, int dim, float alpha, DsAblateEdit &e, std::string &why) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return why = std::string("cannot read ") + path, false;
    std::vector<uint8_t> z((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    uint64_t h = 1469598103934665603ull;
    for (uint8_t b : z) h = (h ^ b) * 1099511628211ull;
    e.fingerprint = h;
    std::map<std::string, std::pair<size_t, size_t>> ent;
    if (!zip_entries(z, ent, why)) return false;
    auto get = [&](const char *nm, Npy &a) -> bool {
        auto it = ent.find(std::string(nm) + ".npy");
        if (it == ent.end()) return false;
        return npy_parse(z.data() + it->second.first, it->second.second, a, nm, why);
    };
    Npy aq, as, ac, ag;
    if (!get("Q", aq)) return why = why.empty() ? "no Q array: not a Lucid edit file" : why, false;
    if (!get("scales", as)) return why = why.empty() ? "no scales array: not a Lucid edit file" : why, false;
    if (get("G", ag)) return why = "post-norm gains (G): an edit for a sandwich-norm model, not for DeepSeek-V4.1's writers", false;
    if (!why.empty()) return false;
    std::vector<float> q, sc;
    if (!npy_floats(aq, "Q", q, why) || !npy_floats(as, "scales", sc, why)) return false;
    if (aq.shape.size() == 2 && aq.shape[0] == (size_t)dim) e.per_layer = false, e.k = (int)aq.shape[1];
    else if (aq.shape.size() == 3 && aq.shape[0] == (size_t)layers && aq.shape[1] == (size_t)dim) e.per_layer = true, e.k = (int)aq.shape[2];
    else if (aq.shape.size() == 2 && aq.shape[0] == (size_t)layers && aq.shape[1] == (size_t)dim) e.per_layer = true, e.k = 1;
    else {
        std::string s;
        for (size_t d : aq.shape) s += (s.empty() ? "" : ", ") + std::to_string(d);
        return why = "Q of shape (" + s + "): (" + std::to_string(dim) + ", k) or (" + std::to_string(layers) + ", " + std::to_string(dim) +
                     ", k) expected, for this model's " + std::to_string(layers) + " layers of width " + std::to_string(dim), false;
    }
    if (e.k < 1 || e.k > 8) return why = "a subspace of rank " + std::to_string(e.k) + " (1 to 8 supported)", false;
    e.q = std::move(q);
    // orthonormal columns: the projection removes exactly the subspace only then
    const size_t nb = e.per_layer ? (size_t)layers : 1;
    for (size_t b = 0; b < nb; b++)
        for (int i = 0; i < e.k; i++)
            for (int j = 0; j < e.k; j++) {
                double g = 0;
                for (int r = 0; r < dim; r++) g += (double)e.q[(b * dim + r) * e.k + i] * e.q[(b * dim + r) * e.k + j];
                if (std::fabs(g - (i == j)) > 1e-3)
                    return why = "Q's columns are not orthonormal (Q^T Q[" + std::to_string(i) + "][" + std::to_string(j) + "] = " +
                                 std::to_string(g) + (e.per_layer ? ", layer " + std::to_string(b) : "") + ")", false;
            }
    // the columns of scales: (attn, shexp) as Lucid's DeepSeek edits, or named by comps
    if (as.shape.size() != 2 || as.shape[0] != (size_t)layers)
        return why = "scales of " + std::to_string(as.shape.size()) + " dimensions or " + std::to_string(as.shape.empty() ? 0 : as.shape[0]) +
                     " rows: [" + std::to_string(layers) + "][components] expected", false;
    const size_t nc = as.shape[1];
    std::vector<std::string> comps;
    if (get("comps", ac)) {
        if (!npy_strings(ac, "comps", comps, why)) return false;
        if (comps.size() != nc) return why = "comps names " + std::to_string(comps.size()) + " components, scales has " + std::to_string(nc), false;
    } else if (!why.empty()) return false;
    else if (nc == 2) comps = {"attn", "shexp"};
    else return why = "scales with " + std::to_string(nc) + " columns and no comps array naming them", false;
    e.attn.assign(layers, 0.f), e.shexp.assign(layers, 0.f);
    for (size_t c = 0; c < nc; c++) {
        std::vector<float> *dst = comps[c] == "attn" ? &e.attn : (comps[c] == "mlp" || comps[c] == "shexp") ? &e.shexp : nullptr;
        for (int l = 0; l < layers; l++) {
            const float v = sc[(size_t)l * nc + c] * alpha;
            if (dst) (*dst)[l] = v;
            else if (v != 0.f)
                return why = "component '" + comps[c] + "' with a strength at layer " + std::to_string(l) +
                             ": only attn and the shared expert (mlp / shexp) are applied here", false;
        }
    }
    return true;
}
