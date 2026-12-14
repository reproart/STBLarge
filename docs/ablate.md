# Abliteration at run time (DeepSeek-V4.1-Flash-1017)

`--ablate` applies a [Lucid](https://github.com/fakerybakery/lucid) abliteration edit to DeepSeek-V4.1-Flash-1017 while it runs.
The weights keep the bits of the released checkpoint, and nothing is downloaded or converted again. The edit acts on what the
edited layers compute.

```bash
hf download mrfakename/DeepSeek-V4.1-Flash-1017-abliterated abliteration-edit.npz \
  --revision 3243710ae2f4f90262503ca27191ec4a73250c5b --local-dir ~/edits/ds41
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017 --ablate ~/edits/ds41/abliteration-edit.npz
stblarge serve deepseek-ai/DeepSeek-V4.1-Flash-1017 --ablate ~/edits/ds41/abliteration-edit.npz
```

**An edit belongs to the weights it was made from.** The published edit above was made from 1017. DeepSeek-V4.1-Flash-1214
has the same shapes, so that edit loads on it without an error, but its directions were found in 1017's activations and
nothing says how they act on 1214's: use an edit made from 1214.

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
- a `Q` of another width, a `scales` with another number of layers, a rank above 8, columns that are not orthonormal;
- a component the engine does not apply: routed experts (`exp`) with a strength, post-norm gains (`G`, an edit for a
  sandwich-norm model);
- a compressed `.npz` (`numpy.savez_compressed`): save it with `numpy.savez`, as Lucid does.

One line on stderr says what is edited: the rank, the layers with a strength for each writer, alpha, and a fingerprint of the
file.

## Tests

`python3 stbl/test_ds_ablate.py` (no GPU): the reader on edit files of every accepted layout and every refusal, the model check
and the options. `python3 stbl/test_ds_ablate.py --gpu` (a built library on a GPU): the kernel against numpy, within one BF16
step, and two runs bit for bit the same.
