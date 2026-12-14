// The DeepSeek-V4.1 fields behind the core's recipe pointers (models/deepseek_v41/state.h): ds_of(m) the DsState, ds_of(c)
// the DsCfg, ds_of(l) a layer's DsLayer. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after
// core/engine.h.
#define STBL_RECIPE_STATE 1  // (host-only checks tell the trees apart by it)

inline DsState *ds_of(const stbl_model *m) { return static_cast<DsState *>(m->rs.get()); }
inline DsCfg *ds_of(const Cfg &c) { return static_cast<DsCfg *>(c.rc); }
inline DsLayer *ds_of(const Layer &l) { return static_cast<DsLayer *>(l.rl); }
inline DsLayer *ds_of(const Layer *l) { return static_cast<DsLayer *>(l->rl); }

// STBL_DS_ABLATE (ablate.h): the edit on a writer's output y [n][dim] of main layer il, `which` 0 attn.wo_b, 1 the shared
// expert's w2. Nothing when the edit is off, for a draft block, or where the layer's strength is 0.
inline void ds_ablate(stbl_model *m, int il, int which, float *y, int n) {
    const DsState *s = ds_of(m);
    if (!s->abl_q || il < 0 || il >= (int)s->abl_attn.size()) return;
    const float a = which ? s->abl_shexp[il] : s->abl_attn[il];
    if (a == 0.f) return;
    ds_ablate_rows(y, s->abl_q + (s->abl_per_layer ? (size_t)il * m->c.dim * s->abl_k : 0), s->abl_k, a, n, m->c.dim, m->st);
}
