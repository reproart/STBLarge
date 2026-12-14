// STBL_DS_ABLATE (default off): DeepSeek-V4.1-Flash-1017 with a Lucid abliteration edit applied at run time. The weights keep the
// bits of the released checkpoint; the edit acts on what each edited writer computed.
//
// A Lucid edit (github.com/fakerybakery/lucid; e.g. mrfakename/DeepSeek-V4.1-Flash-1017-abliterated's abliteration-edit.npz) is a
// basis Q [dim][k] (or one per layer, [layers][dim][k]) with orthonormal columns and per-layer strengths scales [layers][2], column
// 0 for the attention's output projection (attn.wo_b) and column 1 for the shared expert's down projection (ffn.shared_experts.w2).
// Lucid publishes it as the weight edit W' = W - s Q Q^T W. Applied to the output instead, on each row y of the writer's product,
//     y' = y - s Q (Q^T y)
// is the same edit (the product is linear in W), without rounding the edited weight back to the checkpoint's format. The routed
// experts, the draft head (DSpark), the embeddings and Engram are not edited, as in the published edit.
//
// STBL_DS_ABLATE=<edit .npz> turns it on; STBL_DS_ABLATE_ALPHA (default 1) multiplies every strength. The .npz must be stored
// uncompressed (numpy.savez; Lucid's are), its arrays little-endian float32 or float64; an optional comps array names the
// columns of scales ("attn", and "mlp" or "shexp"); a component the engine cannot apply (routed experts "exp" with a strength
// above zero, post-norm gains G) stops the load with the reason. Off (unset or empty), no code of this file runs.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct DsAblateEdit {
    int k = 0;                 // the subspace's rank
    bool per_layer = false;    // Q [layers][dim][k] instead of one [dim][k]
    std::vector<float> q;      // Q, row-major as in the file ([dim][k], or [layers][dim][k])
    std::vector<float> attn;   // per layer: the strength on attn.wo_b's output (times STBL_DS_ABLATE_ALPHA)
    std::vector<float> shexp;  // per layer: the strength on ffn.shared_experts.w2's output
    uint64_t fingerprint = 0;  // FNV-1a over the file's bytes
};

// Reads and checks an edit for a model of `layers` layers and width `dim`; false with the reason in `why`.
bool ds_ablate_read(const char *path, int layers, int dim, float alpha, DsAblateEdit &e, std::string &why);

typedef struct CUstream_st *cudaStream_t;  // as cuda_runtime.h declares it (the reader compiles without CUDA)

// y [n][dim] (device, FP32) <- each row minus s Q (Q^T row), rounded to BF16 as the writer's own output is; q [dim][k] on the
// device. Deterministic: a fixed summation order per row.
void ds_ablate_rows(float *y, const float *q, int k, float s, int n, int dim, cudaStream_t st);
