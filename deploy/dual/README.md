# Deploy recipe: dual CUDA+HIP image

This directory holds the recipe for the dual-backend image: one llama-server over an
RTX 3090 (CUDA) and an RX 7900 XTX (HIP), with both backends as loadable modules
(`GGML_BACKEND_DL=ON`).

The recipe is a copy of the validated experiment recipe
`experiments/dual-backend-20261207/Containerfile.dual-cuda-hip`. The build flags are
unchanged: CUDA 12.9.1 (`nvidia/cuda:12.9.1-devel-ubuntu24.04`, copied into the ROCm
stage), ROCm 7.2.4 (`rocm/dev-ubuntu-24.04:7.2.4-complete`),
`CMAKE_CUDA_ARCHITECTURES="60;86"`, `GPU_TARGETS=gfx1100`, `GGML_BACKEND_DL=ON`, and
the label `local.source-commit=${SOURCE_COMMIT}`. Only the header comment and the
`summary` label text were adapted to this directory: the experiment recipe's summary
said "EXPERIMENT ... not for deploy"; the deploy summary names the production
3090+XTX instance. The recipe reads its source from `src.tar` in the build context, like the
P100, 3090 and XTX recipes.

## Build

The image is built from the tip of `expertise-main`, like every image in this repository.
The tip must equal `git rev-parse fork/expertise-main` at build time. Read the label back
after the build: `local.source-commit` must equal that tip sha.

1. Make sure that the commit you want is the tip of `expertise-main`. Write down its full SHA.
2. Create the new build directory and the target directory (`dual`) inside it.
3. Export the tree with `git archive`, without a `.git` directory:

       git archive <full-sha> > <new-build-dir>/dual/src.tar

4. Copy the recipe for the target into `<new-build-dir>/dual/`:

       git show <full-sha>:deploy/dual/Containerfile.cuda-hip > <new-build-dir>/dual/Containerfile.cuda-hip

5. Run the build:

       timeout --signal=TERM --kill-after=120s 6h podman build --layers \
         --label local.source-commit=<full-sha> \
         --label local.source-branch=expertise-main \
         --build-arg SOURCE_COMMIT=<full-sha> \
         --iidfile <new-build-dir>/dual.iid \
         -t localhost/llama-dual-cuda-hip:expertise-main-<shortsha> \
         -f <new-build-dir>/dual/Containerfile.cuda-hip <new-build-dir>/dual

The experimental image used the `SOURCE_COMMIT` build-arg; the label `local.source-commit`
must equal the tip sha. The build context has no `.git` directory, so the version prints
"unknown". Read the label to find the commit:

    podman image inspect <image> --format '{{ index .Labels "local.source-commit" }}'

## Runtime environment

Env vars passed at run time (e.g. `GGML_CUDA_ALLREDUCE`) are read by the compiled backend,
not set by this recipe. Do not assume any env var works. Verify it against the BUILT image
with `strings -a` on its libs before use, for example:

    strings -a /usr/local/lib/libggml-cuda.so | grep -i allreduce

The build itself is done by the plan's todo 2 (on ai-server1), not here.