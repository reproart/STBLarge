"""STBL_DS_ABLATE (models/deepseek_v41/ablate.h): the Lucid edit's reader, the model check and the CLI options; with --gpu, the
kernel against numpy (python3 stbl/test_ds_ablate.py [--gpu]).

Without --gpu no GPU, no weights and no network are needed: the reader (models/deepseek_v41/ablate.cpp) is compiled with g++
into a small program (skipped, and said, when g++ is missing), and given edit files written here with numpy:
  * Lucid's own layout (Q [dim][k] saved in Fortran order, scales [layers][attn, shexp]) and the variants it accepts (a basis
    per layer, float64, a comps array naming the columns with a zero routed column): the strengths per layer, alpha and Q in
    C order as numpy has them;
  * what it refuses, each with its reason: a compressed .npz, a routed-expert strength, post-norm gains, a basis that is not
    orthonormal, another width or layer count, a rank above 8, a file without Q.
serve.ablate_check: on with DeepSeek-V4.1's config.json, refused with another architecture or a missing file; serve.ablate_match
on stand-in checkpoints: a published edit refused on another known release, any edit on one with an edit baked in, unknown ones
pass, STBL_DS_ABLATE_ANY=1 lets all pass; serve.ckpt_print reads the tensor through the index.
serve.ablate_identity: empty without the edit (the engine's identity stays the build's), another with each edit and alpha (so
prefix snapshots and saved sessions are not shared between them). cli.ablate_env:
--ablate sets STBL_DS_ABLATE (an absolute path) and --ablate-alpha STBL_DS_ABLATE_ALPHA; --ablate-alpha alone, a missing file
and a negative alpha are errors.
--gpu (a DGX Spark with libstbl.so built): stbl_ds_ablate_rows_host on random rows against y - s Q (Q^T y) in float64 then
rounded to BF16, within one BF16 step; and two runs bit for bit the same.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp(prefix="stbl-ds-ablate-")
FAILED = []
L, D, K = 6, 64, 2

HARNESS = r"""
#include "models/deepseek_v41/ablate.h"
#include <cstdio>
#include <cstdlib>
int main(int argc, char **argv) {
    DsAblateEdit e; std::string why;
    if (!ds_ablate_read(argv[1], atoi(argv[2]), atoi(argv[3]), (float)atof(argv[4]), e, why)) { printf("{\"refused\": \"%s\"}\n", why.c_str()); return 0; }
    printf("{\"k\": %d, \"per_layer\": %d, \"q\": [", e.k, e.per_layer ? 1 : 0);
    for (size_t i = 0; i < e.q.size(); i++) printf("%s%.9g", i ? ", " : "", e.q[i]);
    printf("], \"attn\": [");
    for (size_t i = 0; i < e.attn.size(); i++) printf("%s%.9g", i ? ", " : "", e.attn[i]);
    printf("], \"shexp\": [");
    for (size_t i = 0; i < e.shexp.size(); i++) printf("%s%.9g", i ? ", " : "", e.shexp[i]);
    printf("]}\n");
    return 0;
}
"""


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if not ok else ""))
    if not ok:
        FAILED.append(name)


def basis(rng, layers=None):
    shape = (D, K) if layers is None else (layers, D, K)
    q, _ = np.linalg.qr(rng.standard_normal((layers or 1, D, K)))
    return q.reshape(shape).astype(np.float32)


def scales(rng):
    s = rng.uniform(0.1, 2.0, (L, 2)).astype(np.float32)
    s[0, 1] = 0.0  # a layer whose shared expert is left alone, as in the published edit
    return s


def reader():
    gxx = shutil.which("g++")
    if not gxx:
        print("skipped the reader's checks: no g++")
        return None
    src, exe = os.path.join(TMP, "harness.cpp"), os.path.join(TMP, "harness")
    with open(src, "w") as f:
        f.write(HARNESS)
    r = subprocess.run([gxx, "-std=c++17", "-O1", f"-I{HERE}", src, os.path.join(HERE, "models/deepseek_v41/ablate.cpp"), "-o", exe],
                       capture_output=True, text=True)
    check("the reader compiles with g++ (no CUDA)", r.returncode == 0, r.stderr[-500:])
    return exe if r.returncode == 0 else None


def run(exe, path, layers=L, dim=D, alpha=1.0):
    out = subprocess.run([exe, path, str(layers), str(dim), repr(alpha)], capture_output=True, text=True).stdout
    return json.loads(out)


def test_reader():
    exe = reader()
    if not exe:
        return
    rng = np.random.default_rng(0)
    q, s = basis(rng), scales(rng)
    # Lucid's own layout: Q saved in Fortran order (np.asfortranarray, as its files hold it)
    p = os.path.join(TMP, "lucid.npz")
    np.savez(p, Q=np.asfortranarray(q), scales=s, params=np.array('{"k": 2}'), trial=np.array(3))
    r = run(exe, p)
    check("Lucid's layout read", "refused" not in r and r["k"] == K and not r["per_layer"], r)
    if "refused" not in r:
        check("Q in C order as numpy has it", np.allclose(np.array(r["q"]).reshape(D, K), q, atol=1e-7))
        check("attn and shexp strengths per layer", np.allclose(r["attn"], s[:, 0]) and np.allclose(r["shexp"], s[:, 1]))
    r = run(exe, p, alpha=0.5)
    check("alpha multiplies every strength", "refused" not in r and np.allclose(r["attn"], s[:, 0] * 0.5) and np.allclose(r["shexp"], s[:, 1] * 0.5))
    # a basis per layer, float64
    q3 = basis(rng, L)
    p = os.path.join(TMP, "perlayer.npz")
    np.savez(p, Q=q3.astype(np.float64), scales=s.astype(np.float64))
    r = run(exe, p)
    check("a basis per layer, float64", "refused" not in r and r["per_layer"] and np.allclose(np.array(r["q"]).reshape(L, D, K), q3, atol=1e-6), r)
    # comps naming the columns, the routed column zero
    p = os.path.join(TMP, "comps.npz")
    np.savez(p, Q=q, scales=np.stack([s[:, 1], s[:, 0], np.zeros(L, np.float32)], 1), comps=np.array(["mlp", "attn", "exp"]))
    r = run(exe, p)
    check("comps maps the columns (mlp, attn, a zero exp)", "refused" not in r and np.allclose(r["attn"], s[:, 0]) and np.allclose(r["shexp"], s[:, 1]), r)
    # the 1214 edit's layout: comps (attn, mlp), the families its directions came from, a flat strength
    p = os.path.join(TMP, "lucid1214.npz")
    flat = np.full((L, 2), 1.6, np.float32)
    np.savez(p, Q=np.asfortranarray(q), scales=flat, comps=np.array(["attn", "mlp"]), families=np.array(["chat", "think"]),
             params=np.array('{"k": 2, "attn_max": 1.6}'), trial=np.array(4))
    r = run(exe, p)
    check("the 1214 edit's layout (comps attn / mlp, families) read", "refused" not in r and np.allclose(r["attn"], 1.6)
          and np.allclose(r["shexp"], 1.6) and np.allclose(np.array(r["q"]).reshape(D, K), q, atol=1e-7), r)
    # refusals
    refusals = {
        "compressed": (lambda p: np.savez_compressed(p, Q=q, scales=s), "compressed"),
        "routed": (lambda p: np.savez(p, Q=q, scales=np.stack([s[:, 0], s[:, 1], s[:, 1]], 1), comps=np.array(["attn", "mlp", "exp"])), "'exp'"),
        "gains": (lambda p: np.savez(p, Q=q, scales=s, G=np.ones((L, 2, D), np.float32)), "gains"),
        "not orthonormal": (lambda p: np.savez(p, Q=np.stack([q[:, 0], q[:, 0]], 1), scales=s), "orthonormal"),
        "rank 9": (lambda p: np.savez(p, Q=np.linalg.qr(rng.standard_normal((D, 9)))[0].astype(np.float32), scales=s), "rank 9"),
        "no Q": (lambda p: np.savez(p, scales=s), "no Q"),
    }
    for name, (make, why) in refusals.items():
        p = os.path.join(TMP, name.replace(" ", "_") + ".npz")
        make(p)
        r = run(exe, p)
        check(f"refused: {name}", "refused" in r and why in r["refused"], r)
    r = run(exe, os.path.join(TMP, "lucid.npz"), dim=D * 2)
    check("refused: another width", "refused" in r and "Q of shape" in r["refused"], r)
    r = run(exe, os.path.join(TMP, "lucid.npz"), layers=L + 1)
    check("refused: another layer count", "refused" in r and "scales" in r["refused"], r)
    r = run(exe, os.path.join(TMP, "missing.npz"))
    check("refused: a missing file", "refused" in r and "cannot read" in r["refused"], r)
    with zipfile.ZipFile(os.path.join(TMP, "lucid.npz")) as z:  # (the files written here are what numpy.savez writes)
        check("numpy.savez stores its entries", all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist()))


def test_python():
    import serve
    import cli
    ds, other = os.path.join(TMP, "ds"), os.path.join(TMP, "other")
    for d, arch in ((ds, "DeepseekV41ForCausalLM"), (other, "Qwen4MoeForConditionalGeneration")):
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"architectures": [arch]}, f)
    edit = os.path.join(TMP, "lucid.npz")
    if not os.path.exists(edit):
        np.savez(edit, Q=np.zeros((D, K), np.float32), scales=np.zeros((L, 2), np.float32))
    saved = {k: os.environ.pop(k, None) for k in ("STBL_DS_ABLATE", "STBL_DS_ABLATE_ALPHA", "STBL_DS_ABLATE_ANY")}
    try:
        serve.ablate_check(other)
        check("ablate_check: off, any model", True)
        os.environ["STBL_DS_ABLATE"] = edit
        serve.ablate_check(ds)
        check("ablate_check: DeepSeek-V4.1 with an edit", True)
        for d, word, name in ((other, "Qwen4MoeForConditionalGeneration", "another architecture"),):
            try:
                serve.ablate_check(d)
                check(f"ablate_check refuses {name}", False, "no error")
            except RuntimeError as e:
                check(f"ablate_check refuses {name}", word in str(e), str(e))
        os.environ["STBL_DS_ABLATE"] = os.path.join(TMP, "missing.npz")
        try:
            serve.ablate_check(ds)
            check("ablate_check refuses a missing file", False, "no error")
        except RuntimeError as e:
            check("ablate_check refuses a missing file", "no such file" in str(e), str(e))
        os.environ.pop("STBL_DS_ABLATE")
        check("ablate_identity: nothing without the edit", serve.ablate_identity() == b"")
        os.environ["STBL_DS_ABLATE"] = edit
        one = serve.ablate_identity()
        os.environ["STBL_DS_ABLATE_ALPHA"] = "0.5"
        check("ablate_identity: the edit and alpha make another identity", one and serve.ablate_identity() not in (b"", one))
        os.environ.pop("STBL_DS_ABLATE"), os.environ.pop("STBL_DS_ABLATE_ALPHA")
        test_match(serve, ds, edit)
        import argparse
        ap = argparse.ArgumentParser()
        cli.ablate_args(ap)
        cli.ablate_env(ap, ap.parse_args(["--ablate", os.path.relpath(edit), "--ablate-alpha", "0.5"]))
        check("--ablate sets STBL_DS_ABLATE (absolute) and --ablate-alpha STBL_DS_ABLATE_ALPHA",
              os.environ.get("STBL_DS_ABLATE") == os.path.abspath(edit) and os.environ.get("STBL_DS_ABLATE_ALPHA") == "0.5")
        for argv, name in ((["--ablate-alpha", "0.5"], "--ablate-alpha alone"), (["--ablate", os.path.join(TMP, "missing.npz")], "a missing file"),
                           (["--ablate", edit, "--ablate-alpha", "-1"], "a negative alpha")):
            try:
                cli.ablate_env(ap, ap.parse_args(argv))
                check(f"--ablate: {name} is an error", False, "no error")
            except SystemExit:
                check(f"--ablate: {name} is an error", True)
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def fake_ckpt(name, data):
    """A checkpoint directory with DeepSeek's config.json, an index and one shard holding serve.PRINT_TENSOR's bytes."""
    import struct
    d = os.path.join(TMP, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"architectures": ["DeepseekV41ForCausalLM"]}, f)
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {"layers.0.attn.wo_b.weight": "model-00001-of-00001.safetensors"}}, f)
    head = json.dumps({"other": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]},
                       "layers.0.attn.wo_b.weight": {"dtype": "F8_E4M3", "shape": [len(data)], "data_offsets": [8, 8 + len(data)]}}).encode()
    with open(os.path.join(d, "model-00001-of-00001.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + b"\x00" * 8 + data)
    return d


def test_match(serve, plain, edit):
    """serve.ablate_match: a published edit refused on another known checkpoint and any edit on one with an edit baked in; unknown
    ones pass, STBL_DS_ABLATE_ANY=1 lets all pass; ckpt_print hashes the first 64 KiB of the tensor's data, None without an index."""
    import hashlib
    rng = np.random.default_rng(5)
    a, b, c = (rng.integers(0, 256, 70000, dtype=np.uint8).tobytes() for _ in range(3))
    A, B, C = fake_ckpt("ckA", a), fake_ckpt("ckB", b), fake_ckpt("ckC", c)
    check("ckpt_print: the first 64 KiB of the tensor's data", serve.ckpt_print(A) == hashlib.sha256(a[:65536]).hexdigest()[:32])
    check("ckpt_print: None without an index", serve.ckpt_print(plain) is None)
    with open(edit, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    saved = dict(serve.ABLATE_EDITS), dict(serve.CKPT_PRINTS)
    try:
        serve.ABLATE_EDITS.clear(), serve.CKPT_PRINTS.clear()
        serve.ABLATE_EDITS[sha] = ("someone/A-abliterated", "org/A")
        serve.CKPT_PRINTS.update({serve.ckpt_print(A): ("org/A", False), serve.ckpt_print(B): ("org/B", False),
                                  serve.ckpt_print(C): ("someone/A-abliterated", True)})
        os.environ["STBL_DS_ABLATE"] = edit
        for d, name, word in ((A, "the checkpoint it was made from", None), (plain, "an unknown checkpoint", None),
                              (B, "another release", "was made from org/A"), (C, "a checkpoint with an edit baked in", "baked in")):
            try:
                serve.ablate_check(d)
                check(f"ablate_match: {name} " + ("passes" if word is None else "refused"), word is None, "no error")
            except RuntimeError as e:
                check(f"ablate_match: {name} " + ("passes" if word is None else "refused"), word is not None and word in str(e), str(e))
        os.environ["STBL_DS_ABLATE_ANY"] = "1"
        try:
            serve.ablate_check(B), serve.ablate_check(C)
            check("ablate_match: STBL_DS_ABLATE_ANY=1 lets both pass", True)
        except RuntimeError as e:
            check("ablate_match: STBL_DS_ABLATE_ANY=1 lets both pass", False, str(e))
        os.environ.pop("STBL_DS_ABLATE_ANY")
        serve.ABLATE_EDITS.clear()
        try:
            serve.ablate_check(B)
            check("ablate_match: an unknown edit passes on any checkpoint", True)
        except RuntimeError as e:
            check("ablate_match: an unknown edit passes on any checkpoint", False, str(e))
    finally:
        serve.ABLATE_EDITS.clear(), serve.CKPT_PRINTS.clear()
        serve.ABLATE_EDITS.update(saved[0]), serve.CKPT_PRINTS.update(saved[1])
        os.environ.pop("STBL_DS_ABLATE", None), os.environ.pop("STBL_DS_ABLATE_ANY", None)
    check("the published edits and checkpoints are listed", len(serve.ABLATE_EDITS) == 2 and len(serve.CKPT_PRINTS) == 4
          and {v[1] for v in serve.ABLATE_EDITS.values()} <= {v[0] for v in serve.CKPT_PRINTS.values()})


def bf16(x):
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) >> 16 << 16  # round to nearest even
    return b.astype(np.uint32).view(np.float32)


def test_gpu():
    import ctypes
    lib_path = os.path.join(HERE, "libstbl.so")
    if not os.path.exists(lib_path):
        check("--gpu: libstbl.so built (make -C stbl)", False, lib_path)
        return
    lib = ctypes.CDLL(lib_path)
    f = lib.stbl_ds_ablate_rows_host
    P = ctypes.POINTER(ctypes.c_float)
    f.argtypes, f.restype = [P, P, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int], ctypes.c_int
    rng = np.random.default_rng(1)
    for dim, k, n, s in ((5120, 2, 9, 1.92), (4096, 1, 3, 0.5), (7168, 8, 2, 1.1)):
        q = np.linalg.qr(rng.standard_normal((dim, k)))[0].astype(np.float32)
        y = bf16(rng.standard_normal((n, dim)).astype(np.float32) * 0.05)
        want = bf16((y.astype(np.float64) - s * (y.astype(np.float64) @ q.astype(np.float64)) @ q.T.astype(np.float64)).astype(np.float32))
        outs = []
        for _ in range(2):
            got = np.ascontiguousarray(y.copy())
            rc = f(got.ctypes.data_as(P), np.ascontiguousarray(q).ctypes.data_as(P), k, s, n, dim)
            outs.append(got)
        step = np.abs(want).max() * 2.0**-7
        err = np.abs(outs[0] - want).max()
        check(f"--gpu: dim {dim}, rank {k}, {n} rows: y - s Q Q^T y within a BF16 step", rc == 0 and err <= step, f"max error {err:.3g}, step {step:.3g}")
        check(f"--gpu: dim {dim}: two runs bit for bit", np.array_equal(outs[0].view(np.uint32), outs[1].view(np.uint32)))
        proj = np.abs(outs[0].astype(np.float64) @ q).max() / max(np.abs(y.astype(np.float64) @ q).max(), 1e-30)
        if abs(s - 1.0) < 1e-6:
            check(f"--gpu: dim {dim}: s = 1 leaves no subspace component", proj < 1e-2, f"{proj:.3g}")


if __name__ == "__main__":
    test_reader()
    test_python()
    if "--gpu" in sys.argv[1:]:
        test_gpu()
    print(f"{len(FAILED)} failed" if FAILED else "all ok")
    sys.exit(1 if FAILED else 0)
