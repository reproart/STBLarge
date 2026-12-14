# Cache-aware routing (DeepSeek-V4.1-Flash-1017 and -1214; opt-in, changes the output)

`--subst D` lets the engine choose experts with its expert cache in view. A position may take its experts from the router's
top D instead of its top 6, so that fewer experts are read from the drive. The weights are not changed.

**This is not the model's routing.** With `--subst` on, nothing is bit for bit the model's, and the output depends on what
the cache holds at that moment. The output can therefore differ between runs of the same prompt. It is off by default, and
without it the engine is unchanged (the code paths only check the switch).

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017 --subst 16
stblarge serve deepseek-ai/DeepSeek-V4.1-Flash-1017 --subst 16 --subst-in prefill
```

| Option / variable | Meaning | Default |
|---|---|---|
| `--subst D` / `STBL_SUBST=D` | candidates per position: the router's top D by score + bias; must be above the top k (6) | off |
| `--subst-in prefill\|decode\|all` / `STBL_SUBST_IN=1\|2\|3` | where it acts: the layer-wise prefill, the decode forwards (verify forwards included), or both | prefill |
| `STBL_SUBST_READ=T` | an expert that T or more positions of the pass route is read as usual, never replaced (0: no such rule) | 0 |
| `STBL_SUBST_KEEP=R` | a position's ranks 0 .. R − 1 (the model's order) are never replaced | 0 |
| `STBL_SUBST_PF_MAX=P` | a prefill pass of more than P positions routes as the model does (0: no limit) | 4096 |

Only DeepSeek-V4.1 is accepted; another model, D ≤ 6, or a keep of 6 or more stops the load with the reason.

## Why

A short prompt reads most of the model's experts. On one DGX Spark, a 365-token prompt took 15.4 s to prefill, about 14 s of
it waiting for 8,690 expert reads (docs/cluster/09-prefill-limits.md). The GPU work is about 1.3 s. Decoding waits for
the drive in the same way whenever a token routes to an uncached expert. Fewer reads is the only lever for that time.

## The rule (`stbl/core/route_subst.h`)

For a prefill pass or a decode forward at once:

1. **Free experts**: cached, already being read into the cache (a prefetch, or the prefill's read-ahead), or held by a
   cluster peer.
2. **Experts that must be read**:
   - those a position keeps by `STBL_SUBST_KEEP`;
   - those that `STBL_SUBST_READ` or more positions route;
   - then, greedily, the expert in the most candidate lists of the positions that still have fewer than 6 free-or-read
     candidates. Ties go to the expert more positions route, then to its best score + bias, then to the lower expert.
     This repeats until no position is short.
3. **Rows**: each position takes the best 6 of its candidates that are free or read, in the router's order. A position whose
   own experts are all free or read keeps the model's row, order included.
4. **Weights**: the model's rule on the set taken. The routed scores are normalised over the experts taken and multiplied by
   1.5 (`route_sum`, `route_weight`), so the weights add up as the model's do.
5. **Fallback**: if the greedy choice would read more experts than the model's own routing, the model's rows are kept.

A decode forward of one position with no free expert keeps the model's row. The rule only replaces an expert when a free
one is among the candidates.

At close, the engine prints a line per kind:

```
stbl: STBL_SUBST prefill: P passes, N routed pairs, M replaced (x%); experts to read A -> B (y% fewer)
```

## What to expect

Not measured on a Spark yet. `python3 stbl/test_subst.py` prints what the rule does with random routers at DeepSeek's
shape (384 experts, top 6) and a random 39% of the experts cached, which is about the cache's share on a 128 GB Spark:

| Positions | D | Pairs replaced | Experts to read |
|---|---|---|---|
| 1 (decode) | 12 | 33% | 5 → 3 |
| 8 (verify forward) | 12 | 25% | 20 → 9 |
| 365 (short prompt, one layer) | 12 | 19% | 125 → 46 |
| 365 | 16 | 35% | 122 → 23 |
| 365, `STBL_SUBST_READ=8` | 16 | 9% | 114 → 59 |

Real routers and caches are correlated (the cache holds the experts that were used), so these numbers are only an
illustration. If a short prompt's prefill reads about a fifth of the experts it read before, its 14 s of waiting would
drop to about 3 s. That is an estimate, not a measurement.

## Measuring the cost

- **Speed:**
  - `stblarge run … --verbose` prints prefill and decode rates after each answer.
  - The close line above shows how many reads were avoided.
- **Quality:**
  - Run your own prompts greedily with and without `--subst` and compare the answers.
  - For a number, compare the last position's logits after the prefill (`scripts/cluster/pfgate.py` saves them) and compute
    KL against the exact run. A small D (8 to 12) changes less than a large one.
  - `STBL_SUBST_READ` and `STBL_SUBST_KEEP=1` trade speed for staying closer to the model.
- **Start with the prefill only** (the default). Decode forwards already overlap reads with prefetching, and a substitution
  there changes every generated token.

## Interactions

- **Prefix snapshots and saved sessions** (`serve`): the settings go into the engine's identity, so a state prefilled with
  the model's own routing is not reused with `--subst`, nor the other way round.
- **`--ablate`**: independent; both can be on.
- **`--prefill fast`**: independent; both can be on.
- **Draft head**: its own routing is unchanged (its drafts only steer verification).
- **Split prefill on two machines**: the head routes every row and sends the pairs, so the worker computes what the head
  chose.

## Files

| File | Change |
|---|---|
| `stbl/core/route_subst.h` (new) | `SubstSpec`, `SubstCount`, `subst_rows`: the rule, host only |
| `stbl/core/moe_sched.cu` | `subst_decode`; `moe()` routes, then substitutes (bit 1), then sums |
| `stbl/core/prefill_pass.cu` | the pass's rows built first when on (bit 0), then substituted |
| `stbl/core/engine.h`, `engine_load.cu`, `engine_api.cu` | the settings (`STBL_SUBST*`), the checks at load, the totals at close |
| `stbl/model.cu` | includes `core/route_subst.h` |
| `stbl/cli.py`, `stbl/serve.py` | `--subst`, `--subst-in`; `subst_identity` |
| `stbl/test_subst.py` (new) | the rule against an independent Python version, its properties, the CLI and the identity |
