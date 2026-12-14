// STBL_SUBST: cache-aware routing (docs/subst.md). Opt-in and off by default; it is NOT the model's routing, so with it on
// nothing is bit for bit anything, and the output depends on what the expert cache holds.
//
// Each position may take its K experts from its router's top D (by score + bias, as the model ranks them) instead of the
// top K. An expert is free when it costs no read (cached, already being read, a cluster peer's). The experts to read are
// picked first, for the whole pass or forward at once: those a position keeps by STBL_SUBST_KEEP or that STBL_SUBST_READ
// positions route, then, greedily, the one in the most candidate lists of positions still short of K allowed candidates
// (ties: more positions route it, then its best score + bias, then the lower expert), until no position is short. Each
// position then takes the best K of its candidates that are free or read. A position whose routed experts are all
// allowed keeps the model's row exactly (order included). The weights are the model's rule on the set taken (route_sum /
// route_weight: the routed scores normalised over the experts taken), so they add up as the model's do. Should the pick
// need more reads than the model's own routing (a greedy cover is not optimal), the model's rows are kept.
//
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace after core/router.h (it includes nothing,
// so a host-only check can include it after <vector> and <algorithm>: stbl/test_subst.py).

struct SubstSpec {
    int depth = 0;      // STBL_SUBST=D: a position's candidates, the router's top D by score + bias (0: off; must exceed top k)
    int where = 1;      // STBL_SUBST_IN: bit 0 the layer-wise prefill (default), bit 1 the decode forwards (verify forwards too)
    int read_min = 0;   // STBL_SUBST_READ=T: an uncached expert that T or more positions of the pass route is read (0: none is)
    int keep = 0;       // STBL_SUBST_KEEP=R: a position's ranks 0 .. R - 1 (the model's order) are never replaced
    int pf_max = 4096;  // STBL_SUBST_PF_MAX=P: a prefill pass of more positions routes as the model does (0: no limit)
};

// Totals per kind (prefill passes, decode forwards), printed at close.
struct SubstCount {
    uint64_t calls = 0;    // passes / forwards that went through subst_rows
    uint64_t pairs = 0;    // routed (position, rank) pairs looked at
    uint64_t swapped = 0;  // pairs given another expert
    uint64_t need0 = 0;    // experts the model's routing would read (routed by some position, not free)
    uint64_t need1 = 0;    // experts read after the substitution
};

// rows [n][K]: each position's routed experts in the router's rank order (route_topk), rewritten in place; a row that
// changed is the position's candidates in their order, then rank(j, row) for a recipe's own order. cand [n][D]: each
// position's top D by score + bias, best first (top_k). ok [E]: 1 for an expert that costs no read. key(j, e): position j's
// score + bias of expert e.
template <class Key, class Rank>
void subst_rows(int *rows, const int *cand, int n, int K, int D, int E, const char *ok, const SubstSpec &sp, Key key, Rank rank,
                SubstCount &st) {
    std::vector<int> cnt(E, 0);
    for (size_t q = 0; q < (size_t)n * K; q++) cnt[rows[q]]++;
    std::vector<char> al(ok, ok + E);  // allowed: free, or to be read
    int need0 = 0;
    for (int e = 0; e < E; e++) need0 += cnt[e] > 0 && !ok[e];
    for (int e = 0; e < E; e++)
        if (!al[e] && sp.read_min > 0 && cnt[e] >= sp.read_min) al[e] = 1;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < sp.keep && i < K; i++) al[rows[(size_t)j * K + i]] = 1;
    // short[j]: allowed candidates position j still lacks; cov[e]: short positions whose candidates hold e (e not allowed)
    std::vector<int> short_(n, 0), cov(E, 0);
    std::vector<float> best(E, -3.4e38f);
    std::vector<std::vector<int>> at(E);
    for (int j = 0; j < n; j++) {
        int have = 0;
        for (int t = 0; t < D; t++) have += al[cand[(size_t)j * D + t]] != 0;
        short_[j] = have < K ? K - have : 0;
        for (int t = 0; t < D; t++) {
            const int c = cand[(size_t)j * D + t];
            const float v = key(j, c);
            if (v > best[c]) best[c] = v;
            if (al[c]) continue;
            at[c].push_back(j);
            if (short_[j]) cov[c]++;
        }
    }
    for (;;) {
        int pick = -1;
        for (int e = 0; e < E; e++) {
            if (al[e] || !cov[e]) continue;
            if (pick < 0 || cov[e] > cov[pick] || (cov[e] == cov[pick] && (cnt[e] > cnt[pick] || (cnt[e] == cnt[pick] && best[e] > best[pick]))))
                pick = e;  // (equal on all three: the lower expert, found first)
        }
        if (pick < 0) break;
        al[pick] = 1;
        for (int j : at[pick])
            if (short_[j] && !--short_[j])
                for (int t = 0; t < D; t++)
                    if (!al[cand[(size_t)j * D + t]]) cov[cand[(size_t)j * D + t]]--;
    }
    int reads = 0;
    for (int e = 0; e < E; e++) reads += al[e] && !ok[e];
    st.calls++, st.pairs += (uint64_t)n * K, st.need0 += need0;
    if (reads > need0) {  // more than the model's own routing reads: its rows
        st.need1 += need0;
        return;
    }
    st.need1 += reads;
    for (int j = 0; j < n; j++) {
        int *r = rows + (size_t)j * K;
        bool same = true;
        for (int i = 0; i < K; i++) same = same && al[r[i]];
        if (same) continue;
        int tmp[64], k = 0;  // (K <= 64: DeepSeek-V4.1 routes 6)
        for (int t = 0; t < D && k < K; t++)
            if (al[cand[(size_t)j * D + t]]) tmp[k++] = cand[(size_t)j * D + t];
        for (int i = 0; i < K; i++) {
            bool in = false;
            for (int u = 0; u < K; u++) in = in || r[u] == tmp[i];
            st.swapped += !in;
        }
        for (int i = 0; i < K; i++) r[i] = tmp[i];
        rank(j, r);
    }
}
