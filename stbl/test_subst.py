"""STBL_SUBST (core/route_subst.h, docs/subst.md): the cache-aware routing's host side, without a GPU
(python3 stbl/test_subst.py).

core/route_subst.h is compiled with g++ into a small program (skipped, and said, when g++ is missing) with a copy of
core/moe_sched.cu's top_k, and fed random routers. Checked against an independent Python version of the rule, and for its
properties on every case:
  * every expert free: the rows are the model's, nothing counted as replaced;
  * a position whose experts are all free keeps the model's row (order included);
  * a row's experts are distinct, each from the position's top D; ranks below STBL_SUBST_KEEP stay; a changed row is in rank
    order (score + bias down, equal keys the lower expert first);
  * an expert that STBL_SUBST_READ or more positions route is never replaced; no more experts are left to read than the
    model's routing reads (need1 <= need0), and need1 counts them;
  * the counts (pairs, replaced, need0, need1) match the Python version.
serve.subst_identity (the settings key the prefix snapshots and sessions; nothing when off) and cli.subst_env (--subst,
--subst-in) are checked with Python 3.12 or later.
It also prints, for illustration only, what the rule does at DeepSeek-V4.1's shape (384 experts, top 6) with a random 39% of
the experts free: real routers and caches are correlated, so this is not a prediction of a run.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="stbl-subst-")
FAILED = []

HARNESS = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>
#include "core/route_subst.h"
// core/moe_sched.cu's top_k, repeated (that file is not a unit of its own)
std::vector<int> top_k(const float *s, const std::vector<float> &bias, int n, int k) {
    std::vector<int> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) {
        const float va = s[a] + bias[a], vb = s[b] + bias[b];
        return va > vb || (va == vb && a < b);
    });
    o.resize(k);
    return o;
}
int main() {
    int n, K, D, E;
    SubstSpec sp;
    if (scanf("%d %d %d %d %d %d", &n, &K, &D, &E, &sp.read_min, &sp.keep) != 6) return 1;
    std::vector<float> s((size_t)n * E), bias(E);
    std::vector<char> ok(E);
    for (auto &v : s) scanf("%f", &v);
    for (auto &v : bias) scanf("%f", &v);
    for (auto &v : ok) { int t; scanf("%d", &t); v = (char)t; }
    sp.depth = D;
    std::vector<int> rows((size_t)n * K), cand((size_t)n * D);
    for (int j = 0; j < n; j++) {
        auto r = top_k(s.data() + (size_t)j * E, bias, E, K), c = top_k(s.data() + (size_t)j * E, bias, E, D);
        std::copy(r.begin(), r.end(), rows.begin() + (size_t)j * K);
        std::copy(c.begin(), c.end(), cand.begin() + (size_t)j * D);
    }
    SubstCount st;
    auto key = [&](int j, int e) { return s[(size_t)j * E + e] + bias[e]; };
    auto rank = [&](int, int *) {};
    subst_rows(rows.data(), cand.data(), n, K, D, E, ok.data(), sp, key, rank, st);
    printf("{\"rows\": [");
    for (size_t q = 0; q < rows.size(); q++) printf("%s%d", q ? ", " : "", rows[q]);
    printf("], \"calls\": %llu, \"pairs\": %llu, \"swapped\": %llu, \"need0\": %llu, \"need1\": %llu}\n", (unsigned long long)st.calls,
           (unsigned long long)st.pairs, (unsigned long long)st.swapped, (unsigned long long)st.need0, (unsigned long long)st.need1);
    return 0;
}
"""


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if not ok else ""))
    if not ok:
        FAILED.append(name)


def topk(key, k):
    """Indices of the k largest keys, ties to the lower index (top_k); key is float32."""
    return sorted(range(len(key)), key=lambda e: (-float(key[e]), e))[:k]


def reference(s, bias, ok, K, D, read_min, keep):
    """The rule of core/route_subst.h, written out again from its description (numpy for the cover)."""
    n, E = s.shape
    key = (s + bias[None, :]).astype(np.float32)
    rows = [topk(key[j], K) for j in range(n)]
    cand = [topk(key[j], D) for j in range(n)]
    cnt = np.zeros(E, int)
    for r in rows:
        for e in r:
            cnt[e] += 1
    ok = np.asarray(ok, bool)
    need0 = int(((cnt > 0) & ~ok).sum())
    al = ok.copy()
    if read_min > 0:
        al |= cnt >= read_min
    for r in rows:
        for e in r[:keep]:
            al[e] = True
    M = np.zeros((n, E), bool)
    for j in range(n):
        M[j, cand[j]] = True
    best = np.full(E, -np.inf, np.float32)
    for j in range(n):
        for e in cand[j]:
            best[e] = max(best[e], key[j][e])
    while True:
        short = (K - (M & al[None, :]).sum(1)).clip(0) > 0
        cov = (M[short] & ~al[None, :]).sum(0)
        if cov.max(initial=0) == 0:
            break
        pick = min((e for e in range(E) if cov[e] > 0), key=lambda e: (-cov[e], -cnt[e], -float(best[e]), e))
        al[pick] = True
    reads = int((al & ~ok).sum())
    st = dict(pairs=n * K, swapped=0, need0=need0, need1=need0)
    if reads > need0:
        return rows, cand, [list(r) for r in rows], cnt, st
    st["need1"] = reads
    out = []
    for j in range(n):
        if all(al[e] for e in rows[j]):
            out.append(list(rows[j]))
            continue
        r = [e for e in cand[j] if al[e]][:K]
        st["swapped"] += sum(e not in rows[j] for e in r)
        out.append(r)
    return rows, cand, out, cnt, st


def run(exe, s, bias, ok, K, D, read_min, keep):
    n, E = s.shape
    text = f"{n} {K} {D} {E} {read_min} {keep}\n" + " ".join(f"{v:.9g}" for v in s.ravel()) + "\n"
    text += " ".join(f"{v:.9g}" for v in bias) + "\n" + " ".join(str(int(v)) for v in ok) + "\n"
    r = subprocess.run([exe], input=text, capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def case(exe, name, rng, n, E, K, D, frac, read_min=0, keep=0, ok=None, ties=False):
    s = rng.random((n, E), dtype=np.float32)
    if ties:
        s = np.round(s * 8).astype(np.float32) / 8
    bias = (rng.standard_normal(E) * 0.05).astype(np.float32)
    if ties:
        bias[:] = 0
    if ok is None:
        ok = (rng.random(E) < frac).astype(np.int8)
    got = run(exe, s, bias, ok, K, D, read_min, keep)
    rows, cand, want, cnt, cw = reference(s, bias, ok, K, D, read_min, keep)
    out = [got["rows"][j * K:(j + 1) * K] for j in range(n)]
    bad = []
    if out != want:
        bad.append("rows differ from the Python version")
    for f in ("pairs", "swapped", "need0", "need1"):
        if got[f] != cw[f]:
            bad.append(f"{f} {got[f]} != {cw[f]}")
    key = s + bias[None, :]
    for j in range(n):
        r = out[j]
        if len(set(r)) != K:
            bad.append(f"row {j} repeats an expert")
        if not set(r) <= set(cand[j]):
            bad.append(f"row {j} takes an expert outside its top D")
        if all(ok[e] or (read_min and cnt[e] >= read_min) for e in rows[j]) and r != rows[j]:
            bad.append(f"row {j} changed although all its experts were free")
        if r != rows[j]:
            if any(rows[j][i] not in r for i in range(keep)):
                bad.append(f"row {j} lost a kept rank")
            if r != sorted(r, key=lambda e: (-float(key[j][e]), e)):
                bad.append(f"row {j} not in rank order")
        for e in rows[j]:
            if read_min and cnt[e] >= read_min and e not in r:
                bad.append(f"row {j} replaced expert {e}, routed by {cnt[e]} >= {read_min} positions")
    if got["need1"] > got["need0"]:
        bad.append("more experts to read than before")
    left = {e for r in out for e in r if not ok[e]}
    if len(left) != got["need1"]:
        bad.append(f"need1 {got['need1']} but {len(left)} experts left to read")
    check(name, not bad, "; ".join(bad[:4]))
    return got


def test_python():
    """serve.subst_identity and cli.subst_env (Python 3.12 or later, as the package)."""
    if sys.version_info < (3, 12):
        print(f"skipped: serve / cli checks need Python 3.12 or later (this is {sys.version.split()[0]})")
        return
    sys.path.insert(0, HERE)
    import argparse
    import cli
    import serve
    saved = {k: os.environ.pop(k, None) for k in serve.SUBST_VARS}
    try:
        check("subst_identity: nothing when off", serve.subst_identity() == b"")
        os.environ["STBL_SUBST"] = "0"
        check("subst_identity: nothing at 0", serve.subst_identity() == b"")
        os.environ["STBL_SUBST"] = "12"
        one = serve.subst_identity()
        os.environ["STBL_SUBST_IN"] = "3"
        two = serve.subst_identity()
        check("subst_identity: on, and another with other settings", one and two and one != two)
        for k in serve.SUBST_VARS:
            os.environ.pop(k, None)
        ap = argparse.ArgumentParser()
        cli.subst_args(ap)
        cli.subst_env(ap, ap.parse_args(["--subst", "16", "--subst-in", "all"]))
        check("--subst sets STBL_SUBST and --subst-in STBL_SUBST_IN", os.environ.get("STBL_SUBST") == "16" and os.environ.get("STBL_SUBST_IN") == "3")
        for argv, name in ((["--subst-in", "decode"], "--subst-in alone"), (["--subst", "-1"], "a negative --subst")):
            try:
                cli.subst_env(ap, ap.parse_args(argv))
                check(f"--subst: {name} is an error", False, "no error")
            except SystemExit:
                check(f"--subst: {name} is an error", True)
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def main():
    test_python()
    gxx = shutil.which("g++")
    if not gxx:
        print("skipped: no g++")
        return 1 if FAILED else 0
    src = os.path.join(TMP, "h.cpp")
    exe = os.path.join(TMP, "h")
    with open(src, "w") as f:
        f.write(HARNESS)
    subprocess.run([gxx, "-std=c++17", "-O2", "-Wall", "-Wno-unused-result", "-I", HERE, src, "-o", exe], check=True)
    rng = np.random.default_rng(1)
    E, K = 40, 6
    g = case(exe, "every expert free: the model's rows", rng, 30, E, K, 12, 0, ok=np.ones(E, np.int8))
    check("every expert free: nothing replaced, nothing to read", g["swapped"] == 0 and g["need0"] == 0 and g["need1"] == 0, str(g))
    g = case(exe, "no expert free", rng, 30, E, K, 12, 0, ok=np.zeros(E, np.int8))
    check("no expert free: the cover reads no more experts than the model routes", g["need1"] <= g["need0"], str(g))
    g = case(exe, "one position, nothing free: the model's row", rng, 1, E, K, 12, 0, ok=np.zeros(E, np.int8))
    check("one position, nothing free: nothing replaced", g["swapped"] == 0 and g["need1"] == g["need0"] == K, str(g))
    for t in range(60):
        n = int(rng.integers(1, 40))
        D = int(rng.integers(K + 1, E))
        frac = float(rng.random())
        rm = int(rng.integers(0, 4)) if t % 3 == 0 else 0
        kp = int(rng.integers(0, K)) if t % 4 == 1 else 0
        case(exe, f"random {t}: n {n}, D {D}, free {frac:.2f}, read {rm}, keep {kp}", rng, n, E, K, D, frac, rm, kp, ties=t % 5 == 2)
    # DeepSeek-V4.1's shape, for illustration (a random cache: not a prediction)
    print("illustration, 384 experts, top 6, 39% of them free at random:")
    for n, D, rm in ((1, 12, 0), (8, 12, 0), (365, 12, 0), (365, 16, 0), (365, 16, 8)):
        g = case(exe, f"  n {n}, D {D}, read {rm}", rng, n, 384, 6, D, 0.39, rm)
        print(f"      replaced {100 * g['swapped'] / g['pairs']:.1f}% of pairs, experts to read {g['need0']} -> {g['need1']}")
    print("FAILED: " + ", ".join(FAILED) if FAILED else "all ok")
    return 1 if FAILED else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
