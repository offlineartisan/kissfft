# Downstream Demo: `kissfft` → `kaldi-native-fbank` (`sherpa-onnx` Front-End)

**Headline:** Replacing only the FetchContent `kiss_fftr.c` backend inside unmodified [`kaldi-native-fbank` v1.24.0](https://github.com/csukuangfj/kaldi-native-fbank) (the exact release pinned by [`sherpa-onnx`](https://github.com/k2-fsa/sherpa-onnx), 16.7k★) increases end-to-end 80-bin `OnlineFbank` throughput on real LibriSpeech `test-clean` speech from **`418.6k` to `639.9k` frames/s (`1.53×`, `6,413×RT`)** with our formally proved 0-axiom Rattle AVX2 kernel — beating stock `kissfft` even though stock builds with `-ffast-math` while our kernels enforce strict IEEE-754 arithmetic — and **`1.15×`** (`479.4k` frames/s) via the zero-`unsafe` pure-Rust backport. On the 400-point mixed-radix `OnlineWhisperFbank` path, Rattle yields a modest **`1.07×`** while the pure-Rust backport is **`0.94×`** against `-ffast-math`. All **`11/11` upstream GoogleTests** pass on every arm.

## 1. Injection & Isolation

`kaldi-native-fbank` fetches `mborgerding/kissfft@febd4caeed32e33ad8b2e0bb5ea77542c40f18ec` via CMake FetchContent (`cmake/kissfft.cmake`) and renames all public symbols with a `knf_` prefix. Zero lines of `kaldi-native-fbank` were edited: we configure all builds with identical Release flags (`-O3 -DNDEBUG -std=gnu++17 -fPIC -Wno-psabi`, verified identical in `compile_commands.json`) and pass only `-DFETCHCONTENT_SOURCE_DIR_KISSFFT=<tree>`:

| Arm | `kissfft` Backend | Flags & Linkage | Dispatch |
|---|---|---|---|
| **Arm A (Stock)** | Unmodified `mborgerding/kissfft@febd4cae` | Upstream CMake `-O3 -DNDEBUG -ffast-math -fomit-frame-pointer` | Stock recursive scalar C |
| **Arm B1 (Rattle Opt)** | `adapter_kiss_fftr_rattle.c` → proved `libkissfft_rattle.so` (`0` axioms, strict IEEE-754) | Single-malloc `OptPlanF32` layout; `ldd`-verified dynamic link | `__builtin_cpu_supports("avx2")` + `ncfft ≤ 1024` + stock fallback |
| **Arm B2 (Backport)** | `adapter_kiss_fftr_backport.c` → pure-Rust `kissfft_gedk` staticlib (zero `unsafe` in DSP, zero Rattle dep) | Static link (`nm`-verified `kissfft_bp_fftr_forward`) | Safe iterative split-SoA Rust + stock fallback |

## 2. Dataset, Tests & Numerical Parity

- **Dataset:** First 400 sorted utterances from OpenSLR SLR12 LibriSpeech `test-clean` (`tarball sha256: 39fde525e59672dc...`, `51,554,802` samples = **`3,222.2 s` / `53.7 min`** of 16 kHz speech, pre-decoded once to float32 `[-1, 1]` PCM to eliminate disk/FLAC I/O from DSP timing).
- **Upstream tests:** `ctest` passes **`11/11`** (`test-rfft`, `test-fbank-eps`, `test-mel-computations`, `test-online-nemo-fbank`, `test-pitch`, `test-resample`, etc.) on **Stock**, **Rattle Opt**, and **Backport**.
- **Feature parity across the full 53.7-minute corpus:**
  - **Rattle Opt vs Backport:** **`0 ULP` (`0.00e+00`, `0` diff bytes)** across all `25,721,600` `OnlineFbank` floats, `25,785,600` `OnlineWhisperFbank` floats, and all `Rfft(512)`/`Rfft(400)` forward & inverse vectors.
  - **Rattle Opt / Backport vs Stock (`-ffast-math`):** Stock kissfft compiles with upstream `-ffast-math`, so outputs are not 0-ULP identical to strict IEEE-754 arithmetic:
    - `rfft512_fwd`: `max_abs = 1.53e-5`, `rmse = 1.32e-6`
    - `rfft400_fwd`: `max_abs = 4.41e-6`, `rmse = 1.02e-6`
    - `OnlineWhisperFbank` (linear mel power, 25.8M floats): `max_abs = 1.14e-5`, **`rmse = 2.11e-8`**
    - `OnlineFbank` (log-mel, 25.7M floats): `max_abs = 2.14e-3` (on near-floor silent bins amplified by `log`), **`rmse = 4.36e-6`**

## 3. Benchmark Results (Gates R, P, and M)

**Host:** AMD Ryzen 9 7900X3D (governor: `performance`), Linux `7.3.6-11-omarchy`, `c++ (GCC) 16.2.1`.  
**Protocol:** Seeded-shuffled interleaved execution (`seed=20261221`, 15 rounds) pinned to CPU 0 (`taskset -c 0`). Bootstrap 95% CIs (`10,000` resamples). Hardware PMU counters via Linux user-space `perf_event_open`.

### Gate R (Direct `knf::Rfft` Kernel vs Stock `-O3 -ffast-math`, 200k Iters/Round)

| Kernel | Stock (`-ffast-math`) | Rattle Opt (95% CI) | Backport (95% CI) | Instructions (Stock → Rattle) |
|---|---:|---:|---:|---:|
| `rfft_512_fwd` (`OnlineFbank` path) | 1.428 µs | **0.576 µs · 2.48×** `[2.45..2.50]` | **1.110 µs · 1.29×** `[1.27..1.29]` | 7.16B → **2.11B** (`3.40×` fewer) |
| `rfft_512_fwd_inv` (STFT/ISTFT) | 2.832 µs | **1.261 µs · 2.25×** `[2.20..2.26]` | **2.295 µs · 1.23×** `[1.23..1.24]` | 7.07B → **2.19B** (`3.22×` fewer) |
| `rfft_400_fwd` (`OnlineWhisperFbank`) | 1.097 µs | **0.974 µs · 1.13×** `[1.12..1.14]` | 1.180 µs · **0.93×** `[0.93..0.94]` | 5.73B → **3.61B** (`1.59×` fewer) |
| `rfft_400_fwd_inv` | 2.191 µs | **2.017 µs · 1.09×** `[1.08..1.09]` | 2.435 µs · **0.90×** `[0.89..0.90]` | 5.68B → **3.68B** (`1.54×` fewer) |

### Gate P (Profiled `knf_kiss_fftr` Share & Amdahl Prediction)

| Workload | Total Frames | `knf_kiss_fftr` Share `f` | Gate R `s` (Rattle / Backport) | Amdahl Prediction (Rattle / Backport) |
|---|---:|---:|---:|---:|
| `OnlineFbank` (80 bins, 512-pt RFFT) | 321,520 | **57.8%** | `2.48×` / `1.29×` | **`1.53×`** / **`1.15×`** |
| `OnlineWhisperFbank` (80 bins, 400-pt RFFT) | 322,320 | **72.9%** | `1.13×` / `0.93×` | **`1.09×`** / **`0.95×`** |

### Gate M (End-to-End `kaldi-native-fbank` Over 53.7 min LibriSpeech `test-clean`, CPU 0)

| Pipeline | Stock Median (frames/s · xRT) | Rattle Opt Median (95% CI) | Backport Median (95% CI) | Instructions (Stock → Rattle) |
|---|---:|---:|---:|---:|
| **`OnlineFbank` (80-bin, 512-pt)** | 768.1 ms (`418.6k` fr/s · 4,195×RT) | **502.5 ms · 1.53×** `[1.52..1.53]` (`639.9k` fr/s · 6,413×RT) | **670.6 ms · 1.15×** `[1.14..1.15]` (`479.4k` fr/s · 4,805×RT) | 16.67B → **8.54B** (`1.95×` fewer) |
| **`OnlineWhisperFbank` (80-bin, 400-pt)** | 468.0 ms (`688.8k` fr/s · 6,886×RT) | **439.0 ms · 1.07×** `[1.06..1.07]` (`734.3k` fr/s · 7,341×RT) | 497.7 ms · **0.94×** `[0.94..0.94]` (`647.7k` fr/s · 6,475×RT) | 11.80B → **8.39B** (`1.41×` fewer) |

**Prediction vs. measurement:** On `OnlineFbank`, measured Gate M matches Gate P Amdahl predictions to two decimal places (**`1.53×` measured vs `1.53×` predicted** for Rattle; **`1.15×` measured vs `1.15×` predicted** for Backport). Cutting `knf_kiss_fftr` instructions by `3.40×` cuts total end-to-end ASR feature-extraction instructions nearly in half (`16.67B → 8.54B`, `1.95×` fewer).

## 4. Caveats & Honest Limitations

- **Mixed-radix Whisper (`N=400`, `ncfft=200 = 4·2·5·5`):** Against GCC 16 `-O3 -ffast-math` (which contracts FMA and reassociates radix-5 butterflies aggressively), our strict IEEE-754 non-FMA safe-Rust backport runs at **`0.94×`**, while Rattle's AVX2 kernel retains **`1.07×`**. The main downstream win is the standard **512-point power-of-2 `OnlineFbank`** path (`1.53×` Rattle / `1.15×` backport).
- **Full `sherpa-onnx` ASR real-time factor:** `OnlineFbank` already runs at `4,195×RT → 6,413×RT` on one core, whereas ONNX neural-network inference dominates full transcription runtime (typically `10–50×RT`); therefore, the end-to-end `sherpa-onnx` transcription RTF change is small (~`1.00–1.05×`), while batch feature-extraction / voice-activity / streaming front-end pipelines realize the full **`1.53×`** throughput gain.
- **Baseline:** KNF's FetchContent build compiles `kissfft` with upstream `-ffast-math` (which differs from distro builds without `-ffast-math`). Our kernels beat this harder baseline while preserving strict IEEE-754 ordering.

## 5. Reproduce

```bash
./dsp_flow/kissfft/downstream/kaldi-native-fbank/build
./dsp_flow/kissfft/downstream/kaldi-native-fbank/run --rounds 15 --utts 400 --r-iters 200000
```

Full machine-readable measurements: [`results.json`](results.json). Fork with proved sources and backport: [offlineartisan/kissfft (`rattle/kissfft`)](https://github.com/offlineartisan/kissfft/tree/HEAD/rattle/kissfft).
