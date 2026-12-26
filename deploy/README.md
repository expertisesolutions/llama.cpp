# Deploy recipes

This directory holds container recipes for the llama-server images of the P100, RTX 3090, and RX 7900 XTX hosts.

## Single source tree

The source of every image is the branch `expertise-main`.
Since the merge `0418221b2` (2026-12-26) its base is Kmic-68 `p100-optimizations` `4990369e6` with upstream `237d04487` and PR #35579 merged; see
"Where we are now" in `FORK.md`. Before it, the base was Kmic `7461904d` (upstream `d327bf1f0`, b11869, 2026-10-24).
The image and commit statements below describe the images built from `cd31a80d0` and older. Images of `0418221b2` or later are experiments until
the production checks listed in `FORK.md` are done.
The older branch `storage-operations` is not a build source anymore. See "Older build inputs".

The P100 image and the 3090 image compile the same tree. The recipes apply no patches: all patches are commits in the branch.

The two builds differ only in build parameters:

| Parameter | P100 | 3090 |
|---|---|---|
| `CMAKE_CUDA_ARCHITECTURES` | 60 | 86 |
| `GGML_RPC` | ON | OFF |
| `GGML_CUDA_NCCL` | ON | default |
| `GGML_CUDA_ALLREDUCE` (runtime environment) | `none` | upstream default (`nccl` on Linux) |
| `GGML_CUDA_FA_QUANTS` | all | default |
| `LLAMA_BUILD_TESTS` | ON | ON |
| Recipe | `deploy/p100/Dockerfile.cuda-12.p100-from-tree` | `deploy/3090/Containerfile.cuda-sm86.from-tree` |
| Image name | `llama-p100-qwen4-mtp` | `llama-cuda-3090` |

The P100 image compiles NCCL and keeps `GGML_CUDA_FA_QUANTS=all`. Its runtime stage sets `GGML_CUDA_ALLREDUCE=none`: on the P100 tensor-split decode path, NCCL was measured 11-12 percent slower than the P2P/butterfly route. Set `GGML_CUDA_ALLREDUCE=nccl` explicitly for an NCCL experiment.

`LLAMA_BUILD_TESTS=ON` builds `test-backend-ops`. The recipe runs `cmake --install`, and the runtime stage copies all of `/usr/local`, so `test-backend-ops` is in `/usr/local/bin` of both images. Use it to test the CUDA kernels on the real GPU, for example `test-backend-ops test -o MUL_MAT -b CUDA0`.

Both recipes use the base image `nvidia/cuda:12.2.2-devel-ubuntu22.04` for the build stage and `nvidia/cuda:12.2.2-runtime-ubuntu22.04` for the runtime stage.

## RX 7900 XTX (ROCm gfx1100)

`deploy/xtx/Containerfile.rocm-gfx1100.from-tree` builds an RX 7900 XTX image from the same `expertise-main` source archive as the CUDA recipes. It uses `rocm/dev-ubuntu-24.04:7.2.4-complete`, HIP, Ninja, and `GPU_TARGETS=gfx1100`. Pass the full source SHA with `--build-arg SOURCE_COMMIT=<full-sha>`; the recipe defaults `SOURCE_BRANCH` to `expertise-main` and records both values in `local.source-*` labels.

The XTX image deployed before this recipe was ported is historical evidence only: its `local.source-commit` label is `28c20ad0d`. Commit `245b1259` includes the HIP source compatibility carried from that image. Future XTX builds must archive a selected `expertise-main` commit and use this recipe; they are not builds from `storage-operations`.

## Build

Each build starts in a new, empty build directory. The recipe reads the source from a file named `src.tar` in the build context.

1. Make sure that the commit you want is the tip of `expertise-main` in your llama.cpp checkout. Write down its full SHA.
2. Create the new build directory and the target directory (`p100`, `3090`, or `xtx`) inside it.
3. Export the tree with `git archive`, without a `.git` directory:

       git archive <full-sha> > <new-build-dir>/<target>/src.tar

4. Copy the recipe for the target into `<new-build-dir>/<target>/`.
5. Run the build. For XTX, set `SOURCE_COMMIT` explicitly; the recipe records the branch label itself:

       timeout --signal=TERM --kill-after=120s 6h podman build --layers \
         --label local.source-commit=<full-sha> \
         --label local.source-branch=expertise-main \
         --build-arg SOURCE_COMMIT=<full-sha> \
         --iidfile <new-build-dir>/<target>.iid \
         -t localhost/<image>:expertise-main-<shortsha> \
         -f <new-build-dir>/<target>/<recipe> <new-build-dir>/<target>

The label `local.source-commit` is the build identity of the image. The build context has no `.git` directory, so `llama-server --version` and the `build_info` field print "unknown". Read the label to find the commit:

    podman image inspect <image> --format '{{ index .Labels "local.source-commit" }}'

## Hardware status

Qwen4-35B-A3B Q4_0 serves the decode ports and the prefill. The decode and prefill images are built from commit `47f7686cd` (tag
`expertise-main-qwen4-shadow-20261205`: upstream `74e7f4465` "model: qwen4" merged into `expertise-main`, plus the f16 K/V shadow). The
permission judge still runs the older image.

| Host | Image in use | Status |
|---|---|---|
| P100 Qwen (8081 to 8087) | `localhost/llama-p100-qwen4-mtp:expertise-main-47f7686cd` | container `llama-p100-qwen4-47f7686cd` (all seven ports, two P100 each) |
| 3090 prefill (9101) | `localhost/llama-cuda-3090:expertise-main-47f7686cd` | container `llama-3090-prefill` |
| P100 judge (8183/8185/8187) | `localhost/llama-p100-qwen4-mtp:expertise-main-eb5d302ac` | container `llama-p100-judge` |

The XTX prefill is stopped and disabled. The older containers `llama-p100-kmic-eb5d302ac` and `llama-p100-single-kmic-eb5d302ac` are not running anymore.

Decode port recipe (two P100): `-ngl 99 -sm tensor -ts 1,1 -c 524288 --parallel 1 --kv-unified -ctk q4_0 -ctv q4_0 -fa on --spec-type draft-mtp
--spec-draft-n-max 2 --jinja --mmproj <mmproj> --no-mmproj-offload`, with `GGML_CUDA_ALLREDUCE=nccl GGML_CUDA_GRAPHS_PRE_VOLTA=3`
(no `LLAMA_KV_F16_SHADOW`: the shadow is only used up to `-c 270336`). The image default is `GGML_CUDA_ALLREDUCE=none`; the Qwen4 numbers were all measured with `nccl`, so set it.
Validated with 300 MiB free per GPU: 557056 without the shadow and 270336 with it (ready 15367 to 15447 MiB per GPU at 524288 without it,
series max 15869 MiB up to 99% of a 553K-token prefill; with the shadow at 262144 the peak is 15689 MiB of 16269).

Prefill (3090) recipe: `-ngl 99 -c 204800 --parallel 1 --kv-unified -ctk q4_0 -ctv q4_0 -fa on -b 2048 -ub 1024 --jinja --spec-type draft-mtp
--spec-draft-n-max 2 --mmproj <mmproj> --no-mmproj-offload`, no `LLAMA_KV_F16_SHADOW`. MTP is required: a slot file saved without MTP cannot be
restored by a decode server that runs MTP (`state_read_data: mismatched layer count`). The slot restore does not check `-ub`, so the batch
sizes of the two sides are independent. Measured on the 3090 with MTP and the CPU projector (limit: keep 300 MiB free): `-ub 2048` validates
135168 tokens, `-ub 1024` 204800 and `-ub 512` 262144, at 3274, 2965 and 2566 tok/s for a cold 62.5K prefill.

The f16 K/V shadow (`LLAMA_KV_F16_SHADOW=1`, default off, `qwen4exp` only, K and V `q4_0`, FA on, `--kv-unified`) keeps an f16 copy of the K/V of the
trunk attention layers. It speeds up decode with MTP by about 8% at 62.5K and does nothing without MTP. It costs about twice the KV memory (19.5 MiB per
1K tokens against 9.5 per GPU) and the FA op still reserves its f16 scratch so that the output stays equal to the run without it. It was verified with
the output identical with and without the shadow, with and without an image in the context, and through a slot restore.

The 3090 also runs with two runtime workarounds for Kmic bugs not fixed in this commit; the P100 containers run without them:

- `GGML_CUDA_GDN_GATHER=0` avoids an illegal memory access (Xid 13/31/43) in the Kmic GDN state-gather near 166K tokens, until the fork takes Kmic 72a97be54.
- `LLAMA_KQ_MASK_COMPACT=0` avoids the compact KQ mask over-read on non-Pascal GPUs (Kmic 9f7b27a8f).

## Judge instance parameters (P100)

The permission judge runs one `llama-server` per P100 GPU with these parameters:

    -c 32768 -np 1 --kv-unified -ctk f16 -ctv f16 -fa on -b 2048 -ub 512
    --spec-type none --cache-ram 0 --checkpoint-min-step 0 --jinja --slots
    --prefix-pins 8

`--prefix-pins 8` is the value measured in the VRAM test (evidence file `task-19-vram.json`). On the Qwen hybrid model on a P100, each extra sequence costs a fixed 150.5 MiB, and the 8 pins cost 1204 MiB in total. All of that memory is in the recurrent state, which is sized by the number of sequences at startup. The KV cache itself does not grow.

`--prefix-pins 0` turns the feature off. Then the server behaves as before.

Creating a pin prefills it in one call that cannot be cancelled and blocks the server for its duration (about 6 s for a typical pin, up to about 60 s at the default `--prefix-pin-max-tokens`). See "Limitations" in the prefix pins section of `tools/server/README.md`.

See "Prefix pins" in `tools/server/README.md` for the flags, the startup rules, and the HTTP API.

Measured context per instance (KV f16, one slot):

- 8081: 4 P100, `-sm layer`, `-c 573440`.
- 8082 and 8083: 2 P100 each, `-sm tensor` with `GGML_CUDA_P2P=1`, `-c 215040`.
- judges 8183/8185/8187: Q2_K model, one P100 each, `-c 32768`.

## Older build inputs

Before the Kmic base, the images were built from the branch `storage-operations`. `deploy/storage-operations/` keeps the history of those builds. See `deploy/storage-operations/README.md`.
