# Abliteration at run time (DeepSeek-V4.1-Flash-1017 and -1214)

`--ablate` applies a [Lucid](https://github.com/fakerybakery/lucid) abliteration edit to DeepSeek-V4.1-Flash while it runs.
The weights keep the bits of the released checkpoint, and nothing is downloaded or converted again. The edit acts on what the
edited layers compute.

**An edit belongs to the weights it was made from**, so each release has its own (the edit files are 43 KB):

| Checkpoint | Edit (`abliteration-edit.npz`) | Its revision | Strengths | Refusals before → after (chat / think), KL |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1017 | [mrfakename/DeepSeek-V4.1-Flash-1017-abliterated](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1017-abliterated) | `3243710ae2f4f90262503ca27191ec4a73250c5b` | 0 to 1.93 by layer | 97 → 4 / 98 → 9, 0.067 |
| DeepSeek-V4.1-Flash-1214 | [mrfakename/DeepSeek-V4.1-Flash-1214-abliterated](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated) | `3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7` | 1.6 on every layer | 99 → 3 / 96 → 1, 0.052 |

(The last column is the publisher's, measured on Q8_0 GGUFs.) Both are rank 2 and edit the same writers. The two subspaces
are close but not the same: their principal angles are 21° and 35°.

```bash
# 1017
hf download mrfakename/DeepSeek-V4.1-Flash-1017-abliterated abliteration-edit.npz \
  --revision 3243710ae2f4f90262503ca27191ec4a73250c5b --local-dir ~/edits/ds41-1017
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017 --ablate ~/edits/ds41-1017/abliteration-edit.npz

# 1214
hf download mrfakename/DeepSeek-V4.1-Flash-1214-abliterated abliteration-edit.npz \
  --revision 3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7 --local-dir ~/edits/ds41-1214
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1214 --ablate ~/edits/ds41-1214/abliteration-edit.npz
stblarge serve deepseek-ai/DeepSeek-V4.1-Flash-1214 --ablate ~/edits/ds41-1214/abliteration-edit.npz
```

Download only `abliteration-edit.npz`: the rest of those repos is a full checkpoint with the edit baked into its weights.

**Which edit for which checkpoint is checked** (`serve.ablate_match`). The engine reads any edit of the right shapes, so one
made from 1017 would load on 1214 without an error. Before the load, the edit file's sha256 and a print of the checkpoint (the
sha256 of the first 64 KiB of `layers.0.attn.wo_b.weight`, an edited writer) are looked up among the published ones:
- a published edit on a known checkpoint it was not made from stops with the reason;
- any edit on a checkpoint whose weights have an edit baked in already (the two abliterated repos above) stops too, as the
  subspace would be removed twice.

Edits and checkpoints not in that list pass unchecked. `STBL_DS_ABLATE_ANY=1` lets everything pass.

`--ablate-alpha A` multiplies every strength of the edit (default 1, as published). The options set `STBL_DS_ABLATE` and
`STBL_DS_ABLATE_ALPHA`, which the engine reads when it loads.

## What it does

A Lucid edit holds:
- a basis `Q` of the refusal subspace, `[dim][k]` (or one per layer, `[layers][dim][k]`), with orthonormal columns;
- a strength per layer for each edited writer into the residual stream, `scales[layers][2]`: the attention's output projection
  (`attn.wo_b`) and the shared expert's down projection (`ffn.shared_experts.w2`).

Lucid publishes the edit as a change of those weights, `W' = W - s Q Qᵀ W`. The engine applies it to their outputs instead,
row by row:

```
y' = y - s Q (Qᵀ y)
```

That is the same edit, because the product is linear in `W`. The difference is that no edited weight is rounded back to the
checkpoint's FP8 blocks: the published abliterated checkpoint had to requantize its edited tensors, here they keep their bits.
The routed experts, the DSpark draft head, the embeddings and Engram are not edited, as in the published edit. The draft head
reads the edited model's hidden states, so its acceptance may change a little.

The edit runs in four places:
- after `attn.wo_b` in the decoding forward (`models/deepseek_v41/attn_dsa.cu`) and in the layer-wise prefill
  (`prefill_dense.cu`);
- after the shared expert's `w2` in the decoding forward (`recipe.cu`, before the routed experts' sum is added) and in the
  prefill (`prefill_dense.cu`).

In a cluster of two machines the routed experts on the worker are not edited (the edit does not touch them), but the split
prefill (`docs/cluster/07-split-prefill.md`) is turned off while the edit is on: the worker would compute its rows' attention
and shared expert without it. The head then runs the whole prefill itself.

Each is one small kernel (`models/deepseek_v41/kernels_ablate.cu`): a rank-k projection of each row, summed in a fixed order,
its result rounded to BF16 as the writer's own output is. With the edit off, none of this code runs, and the output is that of
`main`.

The edit and alpha are part of the engine's identity (the build's md5 in the logs), which keys the prefix snapshots on disk and
the saved sessions (`/save`, `/slots`): a state computed without the edit, or with another, is not reused with it, and a saved
session of another identity loads its conversation only, as one from another build does.

## Cost

Per token, the kernel reads and writes the rows it edits: two rows of the model's width per layer, plus `Q` (a few tens of KiB).
On the 40 layers that is a few MB a token, against the GiB that the model reads. Prefill runs the same kernel over every
position.

## Errors

The edit is read and checked when the model loads, and the load stops with the reason when the file does not fit:
- a model other than DeepSeek-V4.1-Flash (the edit is refused before the load);
- a published edit on a checkpoint it was not made from, or any edit on a checkpoint with one baked in (before the load; see
  above);
- a `Q` of another width, a `scales` with another number of layers, a rank above 8, columns that are not orthonormal;
- a component the engine does not apply: routed experts (`exp`) with a strength, post-norm gains (`G`, an edit for a
  sandwich-norm model);
- a compressed `.npz` (`numpy.savez_compressed`): save it with `numpy.savez`, as Lucid does.

One line on stderr says what is edited: the rank, the layers with a strength for each writer, alpha, and a fingerprint of the
file.

## Tests

`python3 stbl/test_ds_ablate.py` (no GPU): the reader on edit files of every accepted layout (1017's and 1214's included) and
every refusal, the model check, the edit-to-checkpoint check on stand-in checkpoints, and the options. `python3 stbl/test_ds_ablate.py --gpu` (a built library on a GPU): the kernel against numpy, within one BF16
step, and two runs bit for bit the same.
