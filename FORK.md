# Expertise fork of llama.cpp: the `expertise-main` branch

This file is about our fork only. It is not part of upstream llama.cpp.

## What `expertise-main` is

`expertise-main` is the official branch of our fork. It plays the same role for us that `master` plays for upstream (`ggml-org/llama.cpp`).

- It holds upstream llama.cpp plus every change we made on top of it.
- It is the only branch we build our servers from.
- It is the only branch that other work is merged into.

The branch is named after its role, not after what it contains or after an upstream version. Its content changes with time. Its role does not.

## Remotes

| Remote | URL | Use |
|---|---|---|
| `fork` | `https://github.com/expertisesolutions/llama.cpp.git` | Our fork. We push here. |
| `origin` | `https://github.com/ggml-org/llama.cpp.git` | Upstream. We only fetch from it. |

Some checkouts call the upstream remote `upstream` and the fork `origin`. Check with `git remote -v` before you push. We have no push rights on `ggml-org`.

`master` in our fork is reserved as a plain mirror of upstream `master`. It may be out of date. Never commit to it and never merge our work into it.

This fork is public. Do not commit host names, IP addresses, credentials, or any private data. Keep deploy details for our own hosts in the private repositories that hold them.

## Rules

1. Every change to llama.cpp that we run ends up in `expertise-main`. A change that is not in `expertise-main` is not part of our llama.cpp.
2. Start new work from `expertise-main`. Use a short-lived branch (for example `fix/slot-save-error`).
3. When the work is done and tested, merge the branch into `expertise-main` and push it to `fork`.
4. Do not build a production server from a feature branch. Build from a commit that is already in `expertise-main`.
5. Do not rewrite the history of `expertise-main` (no force push, no rebase of published commits). The deploy recipes pin commit IDs. The one exception is the Kmic rebase of 2026-10-31, see "Where we are now". It does not allow any other force push.
6. Build and run the tests for the code you touched before you merge. For the server, run the tests in `tools/server/tests`.
7. Keep our patches small and separate from upstream code where you can. A smaller patch conflicts less when we take a new upstream version.

## Normal workflow

```sh
git fetch fork
git switch -c fix/my-change fork/expertise-main
# work, commit, test
git switch expertise-main
git pull --ff-only fork expertise-main
git merge --no-ff fix/my-change
git push fork expertise-main
```

## Taking in upstream changes

We follow upstream on purpose, not automatically. Do this when we want a newer upstream version or a specific upstream fix.

```sh
git fetch origin
git switch -c sync/upstream-<date> expertise-main
git merge origin/master        # or a specific upstream commit
# resolve conflicts, build, run the tests
git switch expertise-main
git merge --no-ff sync/upstream-<date>
git push fork expertise-main
```

Merge upstream into our branch. Do not rebase our branch onto upstream.

llama.cpp moves fast. The files we change most are `tools/server/server-context.cpp` and the slot save and restore code. Expect conflicts there.

## Where we are now

On 2026-12-26 `expertise-main` took the line built for Muse Glimmer 1.5 with DFlash on 2x P100 under `--split-mode tensor`. The merge commit
`0418221b2` has the parents `cd31a80d0` (the previous `expertise-main`) and `57a687620`, and the tree of `57a687620`. The history of `expertise-main` is
kept (no force push). The line, in order:

- `rebase/kmic-4990369-20261224` (`20d9e3df9`): our patches re-applied on Kmic-68 `p100-optimizations` `4990369e6` (Kmic merged upstream `59b716523`),
  plus the fixes made inside our merge `6d492d245` that Kmic lacked (`e92bac6c3`) and RPC protocol 11.0.2.
- `3f0af8275`: merge of upstream `237d04487`. In `ggml-cuda.cu`, `fusion.cu`, `mmvq.cu`, `norm.cu`, `gated_delta_net.cu`, `fattn.cu` and
  `fattn-tile.cuh` Kmic's Pascal paths were kept and upstream's API re-applied, so some upstream CUDA features and fixes in those files are not in
  this tree. One visible case: `test-backend-ops` has new upstream `MUL_MAT` cases with bf16 results (`type_dst=bf16`); q4_K with
  bf16 src1 and dst writes past dst here. It is latent: no llama graph sets a bf16 compute type (`ggml_set_compute_type` is not
  called in `src/`, `common/` or `tools/server/`), and `cd31a80d0` has no such test case.
- `f9039cf78`: merge of ggml-org/llama.cpp PR #35579 (meta: cross-device `TOP_K` and `GET_ROWS`), so DFlash and DFlash2 drafts run under
  `--split-mode tensor`. Kmic's threaded dispatch (`GGML_META_THREADS=1`) handles the new syncs.
- `5f1abd108`: quantized K/V caches go to the F16 tile instances (a q4_0 K/V cache aborted after the upstream merge).
- `57a687620`: q4_K fp16 matvec with 8 rows per warp on large matrices (`GGML_CUDA_MMVQ_F16_Q4K_WIDE=0` turns it off).

Not included: `exp/dflash-tp-gather-20261225` (meta events, `ALL_GATHER` selector, DFlash step timing): no measured gain.

Fixes merged after the validation on ai-server1 (2026-12-26), each with `git merge --no-ff`:

- `fix/kv-rows-probe-20261226` (`1d6e3a741`, merge `d65335a26`): the K/V rows probe also builds the short-cache QSA graph. Before it,
  qwen4exp (Swift-Qwen4) under `-sm tensor` on 2x P100 aborted at startup (`ggml-backend-meta.cpp:610`): the row-list flash attention
  of upstream's QSA path (PR #33007) is not supported by CUDA on Pascal, ran on the CPU and left a mirrored result.
- `fix/hip-build-20261226` (merge `75338e939`): Kmic's Pascal-only units are left out of the HIP build with stubs, and HIP uses
  upstream `237d04487`'s radix top-k (about 200 lines under `GGML_USE_HIP` to keep in sync at the next upstream merge). CUDA code is
  unchanged. Compared with `cd31a80d0`, the HIP build has no AMD WMMA/MFMA path for the lightning indexer (lost in `3f0af8275`).
- `fix/inkling2-rt-20261226` (merge `16a8ab3b8`): only the rel-pos bias input (`build_inp_mem_hybrid_iswa_rel`) opts out of the
  compact KQ mask; qwen4exp host PLE input only for table types with a `to_float`; QSA pooled keys read in place only when the view
  covers `n_pool`.

Measured on 2x P100, Swift-Qwen4 production config (`-sm tensor -c 405504 -ctk/-ctv q4_0 --spec-type draft-mtp --spec-draft-n-max 2`):
decode 49.1 t/s on `cd31a80d0`, 58.8 to 60.4 t/s on this line (prefill -3%), same MTP acceptance. The gain is already in
`20d9e3df9` (our patches on Kmic `4990369e6`, before the upstream merge). The new line is more sensitive to host CPU load:
with compile jobs on the host its decode fell to about 50 t/s while `cd31a80d0` stayed near 48. Slot files saved by either
image restore on the other.

Until the production checks are done this line is not pushed and no production image is built from it: the 3090, XTX and dual
CUDA+HIP images on their GPUs and the KV handoff between the hybrid and the P100 backends. The RPC protocol is 12.0.2 and the op
numbering changed (`GGML_OP_KV_DEQ_ROWS` moved): do not mix RPC peers or persisted op ids with builds of `cd31a80d0` or older.

### 2026-10-31: the Kmic rebase

On 2026-10-31 we rebased `expertise-main` on Kmic. The new base is the Kmic-68 branch `p100-optimizations`, commit `7461904d` (upstream `d327bf1f0`, b11869, 2026-10-24). Our patches are cherry-picked on top of it.

- The old line of `expertise-main` is archived. It is the branch and the tag `expertise-main-pre-kmic-20261031` (commit `5ce6ae08b`).
- The owner approved this ONE force push on 2026-10-31. The rule "do not force push" stays in force for every other case.
- Patch 92 (`f9b76a521`) was dropped. The file it changes does not exist on Kmic.
- The 22 shinbunbun carries and the qwen4exp commits were dropped. Kmic replaces them.
- What we keep on top of Kmic: fail-closed handling of slot checkpoint storage errors, slot storage operations tracking and the `GET /storage-operations` endpoint, prefix pins, weight prefetch (patch 91), and the packaging recipes in `deploy/`.

## Qwen4 (2026-12-05)

On 2026-12-05 we merged upstream `74e7f4465` ("model: qwen4", ggml-org/llama.cpp#33626) into `expertise-main` with a `--no-ff` merge (merge commit `47f7686cd`, tag
`expertise-main-qwen4-shadow-20261205`). 39 conflicts were resolved by hand. On sm_60 the `test-backend-ops` run is clean for every op the fork uses; two gaps
remain in upstream-added test cases only: GDN `padded_v=1` (Xid 13) and nvfp4 `MUL_MAT` in batched GEMM (`convert_func` assert).

On top of the merge, one fork commit adds the f16 K/V shadow for `qwen4exp` (`LLAMA_KV_F16_SHADOW`, default off, new op `GGML_OP_KV_DEQ_ROWS`, RPC protocol
11.0.1). All production P100 decode images and the 3090 prefill image are built from `47f7686cd`, as the rule in `deploy/README.md` requires.

## Where we started

`expertise-main` was created on 2026-10-22 from the branch `storage-operations` (commit `6ed910655`), which was built on upstream commit `e70802a01`. That is the history before the Kmic rebase. The older branch name `storage-operations` is kept only so old references still work. Do not add new work to it.

## Not included

The branch `test/pr26004-slot-checkpoints` is an experiment. It is not part of `expertise-main`.
