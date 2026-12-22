#!/usr/bin/env python3
"""
kaldi-native-fbank Downstream Benchmark Harness (Gates R, P, and M).

Runs unmodified kaldi-native-fbank v1.24.0 (the exact version pinned by
sherpa-onnx) over real LibriSpeech test-clean 16 kHz speech, swapping ONLY
the FetchContent kissfft backend across:
  - stock:    KNF-pinned mborgerding/kissfft@febd4cae (-O3 -ffast-math)
  - rattle:   proved 0-axiom libkissfft_rattle.so (AVX2, runtime-dispatched)
  - backport: pure-Rust Bucket-A backport staticlib (kissfft_gedk, zero Rattle dep)
  - profile:  stock + nanosecond timer inside knf_kiss_fftr for Gate P
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import platform
import random
import statistics
import struct
import subprocess
from pathlib import Path


def decode_flac_to_f32(flac_path: Path) -> bytes:
    """Decode a 16 kHz 16-bit mono LibriSpeech FLAC file into float32 [-1, 1] bytes."""
    import array
    raw = subprocess.check_output(
        ["flac", "-d", "-c", "-s", "--force-raw-format", "--endian=little", "--sign=signed", str(flac_path)]
    )
    i16 = array.array("h")
    i16.frombytes(raw)
    f32 = array.array("f", (x / 32768.0 for x in i16))
    return f32.tobytes()


def prepare_corpus(data_dir: Path, max_utts: int) -> tuple[Path, dict]:
    corpus_bin = data_dir / f"librispeech_test_clean_{max_utts}.bin"
    meta_json = data_dir / f"librispeech_test_clean_{max_utts}.meta.json"
    if corpus_bin.exists() and meta_json.exists():
        return corpus_bin, json.loads(meta_json.read_text())

    tc_dir = data_dir / "LibriSpeech" / "test-clean"
    if not tc_dir.is_dir():
        raise RuntimeError(f"LibriSpeech test-clean not found at {tc_dir}")

    flacs = sorted(tc_dir.rglob("*.flac"))
    selected = flacs[:max_utts] if max_utts > 0 else flacs
    print(f"[KNF Demo] Decoding {len(selected)}/{len(flacs)} LibriSpeech test-clean FLAC utterances...")

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        pcm_list = list(ex.map(decode_flac_to_f32, selected))

    total_samples = 0
    h_list = hashlib.sha256()
    with open(corpus_bin, "wb") as out:
        out.write(struct.pack("<II", 0x4B4E4631, len(selected)))
        for p, pcm in zip(selected, pcm_list):
            rel = str(p.relative_to(tc_dir))
            h_list.update((rel + "\n").encode("utf-8"))
            n = len(pcm) // 4
            total_samples += n
            out.write(struct.pack("<I", n))
            out.write(pcm)

    h_bin = hashlib.sha256(corpus_bin.read_bytes()).hexdigest()
    tar_sha = ""
    tar_p = data_dir / "test-clean.tar.gz"
    if tar_p.exists():
        tar_sha = subprocess.check_output(["sha256sum", str(tar_p)], text=True).split()[0]

    meta = {
        "dataset": "OpenSLR SLR12 LibriSpeech test-clean",
        "tarball_sha256": tar_sha,
        "total_available_utts": len(flacs),
        "selected_utts": len(selected),
        "utterance_list_sha256": h_list.hexdigest(),
        "corpus_bin_sha256": h_bin,
        "total_samples": total_samples,
        "audio_seconds": total_samples / 16000.0,
    }
    meta_json.write_text(json.dumps(meta, indent=2) + "\n")
    return corpus_bin, meta


def bootstrap_median_ci(samples, n_boot=10000, seed=20261221):
    rng = random.Random(seed)
    n = len(samples)
    meds = sorted(
        statistics.median([samples[rng.randrange(n)] for _ in range(n)])
        for _ in range(n_boot)
    )
    return statistics.median(samples), meds[int(0.025 * n_boot)], meds[int(0.975 * n_boot)]


def bootstrap_ratio_ci(num_samples, den_samples, n_boot=10000, seed=20261221):
    rng = random.Random(seed)
    n1, n2 = len(num_samples), len(den_samples)
    ratios = sorted(
        statistics.median([num_samples[rng.randrange(n1)] for _ in range(n1)])
        / statistics.median([den_samples[rng.randrange(n2)] for _ in range(n2)])
        for _ in range(n_boot)
    )
    med = statistics.median(num_samples) / statistics.median(den_samples)
    return med, ratios[int(0.025 * n_boot)], ratios[int(0.975 * n_boot)]


def compare_f32_files(path_a: Path, path_b: Path) -> dict:
    import numpy as np
    a = np.fromfile(path_a, dtype=np.float32)
    b = np.fromfile(path_b, dtype=np.float32)
    assert a.shape == b.shape, f"len mismatch: {a.shape} vs {b.shape}"
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    max_abs = float(np.max(diff)) if a.size else 0.0
    rmse = float(np.sqrt(np.mean(diff * diff))) if a.size else 0.0
    ai = a.view(np.int32).astype(np.int64)
    bi = b.view(np.int32).astype(np.int64)
    ao = np.where(ai < 0, 0x80000000 - ai, ai)
    bo = np.where(bi < 0, 0x80000000 - bi, bi)
    max_ulp = int(np.max(np.abs(ao - bo))) if a.size else 0
    diff_bytes = int(np.sum(a.view(np.uint8) != b.view(np.uint8)))
    non_finite = int(np.sum(~np.isfinite(b)))
    return {
        "count": int(a.size),
        "max_abs_diff": max_abs,
        "rmse": rmse,
        "max_ulp_diff": max_ulp,
        "diff_bytes": diff_bytes,
        "non_finite": non_finite,
    }


def run_bin(demo_dir: Path, arm: str, cli_args: list[str]) -> dict:
    exe = demo_dir / "work" / f"build-{arm}" / "bin" / "bench-knf"
    cmd = ["taskset", "-c", "0", str(exe)] + cli_args
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def pmu_summary(entries):
    cyc = [e["cycles"] for e in entries if e.get("cycles")]
    ins = [e["instructions"] for e in entries if e.get("instructions")]
    if not cyc or not ins:
        return None
    mc, mi = statistics.median(cyc), statistics.median(ins)
    return {"cycles_median": int(mc), "instructions_median": int(mi), "ipc": mi / mc if mc else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--utts", type=int, default=400)
    ap.add_argument("--r-iters", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()

    demo_dir = Path(__file__).resolve().parent
    work = demo_dir / "work"
    arms = ["stock", "rattle", "backport"]
    rng = random.Random(args.seed)

    corpus_bin, corpus_meta = prepare_corpus(work / "data", args.utts)
    print(
        f"[KNF Demo] Corpus ready: {corpus_meta['selected_utts']} utterances, "
        f"{corpus_meta['audio_seconds']:.1f} s ({corpus_meta['audio_seconds']/60:.1f} min) of 16 kHz speech."
    )

    # 1. Parity across all arms
    print("[KNF Demo] Checking numerical parity across stock (-ffast-math), rattle, backport...")
    pdir = work / "parity"
    pdir.mkdir(parents=True, exist_ok=True)
    parity_meta = {}
    for arm in arms:
        parity_meta[arm] = run_bin(
            demo_dir, arm, ["--mode", "parity", "--corpus", str(corpus_bin), "--dump", str(pdir / arm)]
        )

    parity = {}
    for key in ["fbank", "whisper", "rfft512_fwd", "rfft512_inv", "rfft400_fwd", "rfft400_inv"]:
        pa = pdir / f"stock_{key}.f32"
        pb1 = pdir / f"rattle_{key}.f32"
        pb2 = pdir / f"backport_{key}.f32"
        parity[key] = {
            "rattle_vs_stock": compare_f32_files(pa, pb1),
            "backport_vs_stock": compare_f32_files(pa, pb2),
            "rattle_vs_backport": compare_f32_files(pb1, pb2),
        }
        rs = parity[key]["rattle_vs_stock"]
        bs = parity[key]["backport_vs_stock"]
        rb = parity[key]["rattle_vs_backport"]
        print(
            f"  parity {key:12s}: rattle-vs-stock max_abs={rs['max_abs_diff']:.2e} rmse={rs['rmse']:.2e} | "
            f"backport-vs-stock max_abs={bs['max_abs_diff']:.2e} | "
            f"rattle-vs-backport ulp={rb['max_ulp_diff']}"
        )

    # 2. Gate R: Direct knf::Rfft(512) & knf::Rfft(400) vs KNF stock (-O3 -ffast-math)
    print(f"[KNF Demo] Gate R: {args.rounds} interleaved rounds on CPU 0...")
    raw_r = {arm: {} for arm in arms}
    for _ in range(args.rounds):
        order = arms[:]
        rng.shuffle(order)
        for arm in order:
            out = run_bin(demo_dir, arm, ["--mode", "gate_r", "--r-iters", str(args.r_iters)])
            for k, v in out.items():
                raw_r[arm].setdefault(k, []).append(v)

    gate_r = {}
    for k in ["rfft_512_fwd", "rfft_512_fwd_inv", "rfft_400_fwd", "rfft_400_fwd_inv"]:
        s_a = [m["us_per_call"] for m in raw_r["stock"][k]]
        s_b1 = [m["us_per_call"] for m in raw_r["rattle"][k]]
        s_b2 = [m["us_per_call"] for m in raw_r["backport"][k]]
        a_med, a_lo, a_hi = bootstrap_median_ci(s_a)
        b1_med, b1_lo, b1_hi = bootstrap_median_ci(s_b1)
        b2_med, b2_lo, b2_hi = bootstrap_median_ci(s_b2)
        sp1, sp1_lo, sp1_hi = bootstrap_ratio_ci(s_a, s_b1)
        sp2, sp2_lo, sp2_hi = bootstrap_ratio_ci(s_a, s_b2)
        gate_r[k] = {
            "stock_us": {"median": a_med, "ci95": [a_lo, a_hi], "pmu": pmu_summary(raw_r["stock"][k])},
            "rattle_us": {"median": b1_med, "ci95": [b1_lo, b1_hi], "pmu": pmu_summary(raw_r["rattle"][k])},
            "backport_us": {"median": b2_med, "ci95": [b2_lo, b2_hi], "pmu": pmu_summary(raw_r["backport"][k])},
            "rattle_speedup": {"median": sp1, "ci95": [sp1_lo, sp1_hi]},
            "backport_speedup": {"median": sp2, "ci95": [sp2_lo, sp2_hi]},
        }
        print(
            f"  Gate R {k:16s}: stock={a_med:.3f}us | "
            f"rattle={b1_med:.3f}us ({sp1:.2f}x) | "
            f"backport={b2_med:.3f}us ({sp2:.2f}x)"
        )

    # 3. Gate P: Profile exact knf_kiss_fftr share f inside OnlineFbank & OnlineWhisperFbank
    print("[KNF Demo] Gate P: profiling stock knf_kiss_fftr share inside OnlineFbank & OnlineWhisperFbank...")
    prof_runs = [run_bin(demo_dir, "profile", ["--mode", "profile", "--corpus", str(corpus_bin)]) for _ in range(5)]
    gate_p = {}
    mapping = {"fbank_80": "rfft_512_fwd", "whisper_80": "rfft_400_fwd"}
    for wk, rk in mapping.items():
        tot_med = statistics.median([p[wk]["total_s"] for p in prof_runs])
        kern_med = statistics.median([p[wk]["kernel_s"] for p in prof_runs])
        f = kern_med / tot_med if tot_med > 0 else 0.0
        s1 = gate_r[rk]["rattle_speedup"]["median"]
        s2 = gate_r[rk]["backport_speedup"]["median"]
        pred1 = 1.0 / ((1.0 - f) + f / s1)
        pred2 = 1.0 / ((1.0 - f) + f / s2)
        gate_p[wk] = {
            "frames": prof_runs[0][wk]["frames"],
            "calls": prof_runs[0][wk]["calls"],
            "total_s_median": tot_med,
            "kernel_s_median": kern_med,
            "kernel_share_f": f,
            "gate_r_key": rk,
            "gate_r_s_rattle": s1,
            "gate_r_s_backport": s2,
            "amdahl_pred_rattle": pred1,
            "amdahl_pred_backport": pred2,
        }
        print(
            f"  Gate P {wk:10s}: f={f*100:5.1f}% (s_rattle={s1:.2f}x, s_backport={s2:.2f}x) -> "
            f"Amdahl pred rattle={pred1:.2f}x, backport={pred2:.2f}x"
        )

    # 4. Gate M: End-to-End OnlineFbank & OnlineWhisperFbank (interleaved on CPU 0)
    print(f"[KNF Demo] Gate M: {args.rounds} interleaved rounds on CPU 0...")
    raw_m = {arm: {"fbank_80": [], "whisper_80": []} for arm in arms}
    for _ in range(args.rounds):
        order = arms[:]
        rng.shuffle(order)
        for arm in order:
            out = run_bin(demo_dir, arm, ["--mode", "gate_m", "--corpus", str(corpus_bin)])
            raw_m[arm]["fbank_80"].append(out["fbank_80"])
            raw_m[arm]["whisper_80"].append(out["whisper_80"])

    gate_m = {}
    audio_s = corpus_meta["audio_seconds"]
    for wk in ["fbank_80", "whisper_80"]:
        frames = raw_m["stock"][wk][0]["frames"]
        s_a = [m["wall_s"] for m in raw_m["stock"][wk]]
        s_b1 = [m["wall_s"] for m in raw_m["rattle"][wk]]
        s_b2 = [m["wall_s"] for m in raw_m["backport"][wk]]
        a_med, a_lo, a_hi = bootstrap_median_ci(s_a)
        b1_med, b1_lo, b1_hi = bootstrap_median_ci(s_b1)
        b2_med, b2_lo, b2_hi = bootstrap_median_ci(s_b2)
        sp1, sp1_lo, sp1_hi = bootstrap_ratio_ci(s_a, s_b1)
        sp2, sp2_lo, sp2_hi = bootstrap_ratio_ci(s_a, s_b2)
        gate_m[wk] = {
            "frames": frames,
            "audio_s": audio_s,
            "stock": {
                "wall_s": {"median": a_med, "ci95": [a_lo, a_hi]},
                "frames_per_s": frames / a_med,
                "xrt": audio_s / a_med,
                "pmu": pmu_summary(raw_m["stock"][wk]),
            },
            "rattle": {
                "wall_s": {"median": b1_med, "ci95": [b1_lo, b1_hi]},
                "frames_per_s": frames / b1_med,
                "xrt": audio_s / b1_med,
                "speedup": {"median": sp1, "ci95": [sp1_lo, sp1_hi]},
                "pmu": pmu_summary(raw_m["rattle"][wk]),
            },
            "backport": {
                "wall_s": {"median": b2_med, "ci95": [b2_lo, b2_hi]},
                "frames_per_s": frames / b2_med,
                "xrt": audio_s / b2_med,
                "speedup": {"median": sp2, "ci95": [sp2_lo, sp2_hi]},
                "pmu": pmu_summary(raw_m["backport"][wk]),
            },
        }
        print(
            f"  Gate M {wk:10s}: stock={frames/a_med:9.0f} fr/s ({audio_s/a_med:6.0f}xRT) | "
            f"rattle={frames/b1_med:9.0f} fr/s ({sp1:.2f}x [{sp1_lo:.2f}..{sp1_hi:.2f}]) | "
            f"backport={frames/b2_med:9.0f} fr/s ({sp2:.2f}x [{sp2_lo:.2f}..{sp2_hi:.2f}])"
        )

    cpu_model = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    governor = ""
    try:
        governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        pass
    cxx_ver = subprocess.check_output(["c++", "--version"], text=True).splitlines()[0]

    # Verify KNF core compile flags match identically between stock and rattle
    def core_flags(arm: str) -> str:
        cc_json = work / f"build-{arm}" / "compile_commands.json"
        if not cc_json.exists():
            return ""
        for entry in json.loads(cc_json.read_text()):
            if entry["file"].endswith("feature-fbank.cc"):
                return entry["command"]
        return ""

    results = {
        "demo": "kissfft -> kaldi-native-fbank (sherpa-onnx front-end)",
        "upstream_knf_repo": "https://github.com/csukuangfj/kaldi-native-fbank",
        "upstream_knf_tag": "v1.24.0",
        "upstream_knf_sha": "35c3c6ac94eac133c8accd1f8a49f05baee550fa",
        "upstream_kissfft_sha": "febd4caeed32e33ad8b2e0bb5ea77542c40f18ec",
        "host": {
            "kernel": platform.platform(),
            "cpu_model": cpu_model,
            "governor": governor,
            "compiler": cxx_ver,
            "stock_kissfft_flags": "-O3 -DNDEBUG -ffast-math -fomit-frame-pointer (upstream kissfft CMakeLists.txt)",
            "knf_core_compile_cmd_stock": core_flags("stock"),
            "knf_core_compile_cmd_rattle": core_flags("rattle"),
        },
        "corpus": corpus_meta,
        "protocol": {
            "rounds": args.rounds,
            "r_iters": args.r_iters,
            "seed": args.seed,
            "pin": "taskset -c 0",
            "interleaved": True,
        },
        "parity": parity,
        "gate_r": gate_r,
        "gate_p": gate_p,
        "gate_m": gate_m,
    }
    out_path = demo_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[KNF Demo] Wrote {out_path}")


if __name__ == "__main__":
    main()
