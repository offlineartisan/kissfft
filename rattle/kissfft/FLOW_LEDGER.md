# FLOW_LEDGER — `kissfft` (`mborgerding/kissfft`)

- **Slug**: `kissfft`
- **Upstream**: `https://github.com/mborgerding/kissfft` @ `de93ec32a1bed6360d6c37a71bea4d984394bb42` (BSD-3-Clause)
- **Domain**: General Spectral / Mixed-Radix Complex, Real Hermitian, Fixed-Point Q15 & 2D FFT
- **GUI in scope**: No (headless DSP library + GEDK pure-Rust workspace pinning `gedk` with `default-features = false`)
- **Locked Contract**:
  - **Regime A** (`0 LSB` exact `i16` parity) for `q15` fixed-point complex butterflies (`FIXED_POINT=16`).
  - **Regime B** (`0 ULP` bit-exact IEEE-754 `f32` parity vs frozen oracle across all 16 fixtures) for mixed-radix complex (`bfly2`, `bfly3`, `bfly4`, `bfly5`, `bfly_generic`), real Hermitian (`fftr`/`fftri`), and 2D (`fftnd`).
- **Oracle**: Frozen in `dsp_flow/kissfft/oracle/` (`sha256sums.txt` verified twice, 14 test suites / 16 golden comparisons covering pow2, mixed-360, generic-210, impulse, silence, extreme, real-256/360, 2D 16×24, 64×1024 batch, and Q15 256/360).

## Stage Status
- **Stage 1 (Oracle & Contract)**: `done`
- **Stage 2 (GEDK Pure-Rust Engine + Baseline Floor)**: `done` — offline `kissfft_gedk` pinning `gedk` (`default-features = false`), untouched snapshot in `gedk_app/orig_snapshot/src/`, `0 ULP` / `0 LSB` across all 16 fixtures.
- **Stage 3 (Proved Baseline Rattle Kernels)**: `done` — 3 proved `#![total]` **0-axiom** crates (`prototypes/kissfft/{bfly_f32,fftr,bfly_q15}`), `build.rs` builds both `//kissfft:kissfft_bridge` and `//kissfft:libkissfft_rattle.so`, runtime selector `KISSFFT_RATTLE=rust|bfly_f32|fftr|bfly_q15|all|opt`.
- **Stage 4 (Optimized Proved Rattle Kernels + Planted-Bug + `objdump`)**: `done` — proved `#![total]` **0-axiom** `prototypes/kissfft/opt_fft` (`f32x8`/`f32x4` & `i16x8`/`i32x8` AVX2 butterflies, precomputed permutation + contiguous split stage twiddles, stack SoA buffers, coarse-grained batched/fused FFI).
  - **Zero-axiom check**: confirmed across all 4 crates (`bfly_f32`, `bfly_q15`, `fftr`, `opt_fft`) + bridge.
  - **Planted-bug rejections (`bazel build` exit `1`, then restored & `bazel test //kissfft/... --nocache_test_results` 4/4 PASSED)**:
    - `bfly_f32`: flipped `sub32(f0r, tr)` -> `add32(f0r, tr)` in `bfly2_step` -> rejected (`rc=1`)
    - `bfly_q15`: perturbed `16384i32` -> `16383i32` in `sround_q15` -> rejected (`rc=1`)
    - `fftr`: flipped `sub32(tw_i, f1ki)` -> `sub32(f1ki, tw_i)` in `fftr_step` -> rejected (`rc=1`)
    - `opt_fft`: flipped `ar * br - ai * bi` -> `ar * br + ai * bi` in `cmul_f32x8` -> rejected (`rc=1`)
  - **`objdump -d` audit (`libkissfft_rattle.so`)**: `8,947` `ymm` AVX2 ops, `31,261` `xmm` ops, `0` `call`s to `_panic`/`_overflow`, `0` `ud2` in any kernel (only dead `_overflow`/`_panic` runtime stubs).
- **Stage 5 (Pure-Rust Backport + 3-Way Pinned Benchmark)**: `done`
  - **Bucket A backported (`src/plan_opt.rs`)**: precomputed permutation + contiguous split stage-twiddle LUTs, stack-allocated split-complex SoA buffers (`N <= 1024`), iterative non-recursive radix 2/3/4/5/generic stages, fused `fftr` forward/inverse, fused 2D FFT, and iterative split-SoA Q15 FFT — zero `unsafe`, zero Rattle dependency, `0 ULP` / `0 LSB` / `0 diff_bytes` on all 16 fixtures.
  - **Bucket B gap attribution**: remaining speedup in `gedk-rattle-opt` comes from Rattle's verified explicit `core::simd::{f32x8,f32x4,i16x8,i32x8}` AVX2 `deinterleave`/`interleave` butterflies + proved bounds-check elimination (`from_slice_unchecked`/`copy_to_slice_unchecked` discharged statically under `#![total]`), unavailable in stable safe Rust without `unsafe` intrinsics.
  - **Unified seeded-shuffled 3-way benchmark (`taskset -c 0`, 15 rounds, seed `20261221`, saved in `dsp_flow/kissfft/bench/{timings.csv,run.json}`)**:

| Kernel | `gedk-rust-orig` (µs) | `gedk-rattle-opt` (µs) | `gedk-rust-backport` (µs) | Rattle Speedup | Backport Speedup | Capture % |
|---|---:|---:|---:|---:|---:|---:|
| `cpx_pow2_256` | 1.48 | 0.55 | 0.91 | **2.69×** | **1.63×** | 61.4% |
| `cpx_mixed_360` | 2.35 | 1.53 | 1.80 | **1.54×** | **1.31×** | 67.1% |
| `cpx_generic_210` | 2.26 | 2.01 | 2.07 | **1.12×** | **1.09×** | 76.0% |
| `cpx_batch_64x1024` | 446.94 | 119.61 | 272.02 | **3.74×** | **1.64×** | 53.4% |
| `real_256_fwd_inv` | 2.18 | 0.83 | 1.27 | **2.63×** | **1.72×** | 67.4% |
| `real_360_fwd` | 1.46 | 0.84 | 1.11 | **1.74×** | **1.31×** | 56.5% |
| `cpx_2d_16x24` | 3.78 | 2.67 | 3.42 | **1.41×** | **1.11×** | 32.8% |
| `q15_pow2_256` | 2.79 | 0.83 | 1.98 | **3.35×** | **1.40×** | 41.0% |
| `q15_mixed_360` | 4.72 | 2.99 | 3.31 | **1.58×** | **1.43×** | 81.5% |
| `e2e_suite` | 470.95 | 134.91 | 299.71 | **3.49×** | **1.57×** | 51.0% |

- **Stage 6 (End-to-End `check` + Cleanup)**: `done` — `./dsp_flow/kissfft/check` passed exit `0` across zero-axiom check, `bazel test //kissfft/... --nocache_test_results` (`4/4`), `cargo fmt --check`, default zero-Rattle `cargo test --offline --release`, all 6 `KISSFFT_RATTLE` selectors, and `0 diff_bytes` parity dump.
