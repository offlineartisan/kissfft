/*
 * kaldi-native-fbank Downstream Benchmark Driver (Gates R, P, and M).
 *
 * Links against unmodified kaldi-native-fbank-core (v1.24.0) with ONLY the
 * FetchContent kissfft backend swapped across Arms A (stock -ffast-math),
 * B1 (proved 0-axiom libkissfft_rattle.so), and B2 (pure-Rust backport).
 *
 * Uses Linux user-space perf_event_open hardware counters (cycles + instructions)
 * and CLOCK_MONOTONIC_RAW for crisp timing over pre-decoded real LibriSpeech
 * test-clean 16 kHz waveforms.
 */

#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "kaldi-native-fbank/csrc/feature-fbank.h"
#include "kaldi-native-fbank/csrc/online-feature.h"
#include "kaldi-native-fbank/csrc/rfft.h"
#include "kaldi-native-fbank/csrc/whisper-feature.h"

#ifdef KNF_DEMO_PROFILE
extern "C" {
void knf_kissfft_prof_reset(void);
uint64_t knf_kissfft_prof_fwd_ns(void);
uint64_t knf_kissfft_prof_inv_ns(void);
uint64_t knf_kissfft_prof_fwd_calls(void);
uint64_t knf_kissfft_prof_inv_calls(void);
}
#endif

static inline uint64_t now_ns() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
         static_cast<uint64_t>(ts.tv_nsec);
}

struct PerfPair {
  int fd_cyc = -1;
  int fd_ins = -1;

  PerfPair() {
    fd_cyc = open_counter(PERF_COUNT_HW_CPU_CYCLES);
    fd_ins = open_counter(PERF_COUNT_HW_INSTRUCTIONS);
  }
  ~PerfPair() {
    if (fd_cyc >= 0) close(fd_cyc);
    if (fd_ins >= 0) close(fd_ins);
  }

  static int open_counter(uint64_t cfg) {
    struct perf_event_attr pe;
    std::memset(&pe, 0, sizeof(pe));
    pe.type = PERF_TYPE_HARDWARE;
    pe.size = sizeof(pe);
    pe.config = cfg;
    pe.disabled = 1;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    return static_cast<int>(syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0));
  }

  void start() {
    if (fd_cyc >= 0) {
      ioctl(fd_cyc, PERF_EVENT_IOC_RESET, 0);
      ioctl(fd_cyc, PERF_EVENT_IOC_ENABLE, 0);
    }
    if (fd_ins >= 0) {
      ioctl(fd_ins, PERF_EVENT_IOC_RESET, 0);
      ioctl(fd_ins, PERF_EVENT_IOC_ENABLE, 0);
    }
  }

  void stop(uint64_t &cycles, uint64_t &insns) {
    cycles = 0;
    insns = 0;
    if (fd_cyc >= 0) {
      ioctl(fd_cyc, PERF_EVENT_IOC_DISABLE, 0);
      if (read(fd_cyc, &cycles, sizeof(cycles)) != sizeof(cycles)) cycles = 0;
    }
    if (fd_ins >= 0) {
      ioctl(fd_ins, PERF_EVENT_IOC_DISABLE, 0);
      if (read(fd_ins, &insns, sizeof(insns)) != sizeof(insns)) insns = 0;
    }
  }
};

struct Corpus {
  std::vector<std::vector<float>> utts;
  uint64_t total_samples = 0;
};

static Corpus load_corpus(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::cerr << "ERROR: cannot open corpus file " << path << "\n";
    std::exit(2);
  }
  uint32_t magic = 0, n_utts = 0;
  in.read(reinterpret_cast<char *>(&magic), 4);
  in.read(reinterpret_cast<char *>(&n_utts), 4);
  if (magic != 0x4B4E4631u) {
    std::cerr << "ERROR: bad corpus magic\n";
    std::exit(2);
  }
  Corpus c;
  c.utts.resize(n_utts);
  for (uint32_t i = 0; i < n_utts; ++i) {
    uint32_t n = 0;
    in.read(reinterpret_cast<char *>(&n), 4);
    c.utts[i].resize(n);
    in.read(reinterpret_cast<char *>(c.utts[i].data()),
            static_cast<std::streamsize>(n * sizeof(float)));
    c.total_samples += n;
  }
  return c;
}

static knf::FbankOptions make_fbank_opts() {
  knf::FbankOptions opts;
  opts.frame_opts.samp_freq = 16000;
  opts.frame_opts.frame_length_ms = 25.0f;
  opts.frame_opts.frame_shift_ms = 10.0f;
  opts.frame_opts.dither = 0.0f;
  opts.frame_opts.snip_edges = true;
  opts.frame_opts.round_to_power_of_two = true;
  opts.mel_opts.num_bins = 80;
  return opts;
}

static knf::WhisperFeatureOptions make_whisper_opts() {
  knf::WhisperFeatureOptions opts;
  opts.dim = 80;
  return opts;
}

static uint64_t run_fbank_corpus(const Corpus &c, std::vector<float> *dump,
                                 double &sink) {
  auto opts = make_fbank_opts();
  uint64_t total_frames = 0;
  double acc = 0.0;
  for (const auto &wav : c.utts) {
    knf::OnlineFbank fbank(opts);
    fbank.AcceptWaveform(16000.0f, wav.data(), static_cast<int32_t>(wav.size()));
    fbank.InputFinished();
    int32_t n = fbank.NumFramesReady();
    total_frames += static_cast<uint64_t>(n);
    for (int32_t i = 0; i < n; ++i) {
      const float *f = fbank.GetFrame(i);
      acc += f[0] + f[79];
      if (dump) {
        dump->insert(dump->end(), f, f + 80);
      }
    }
  }
  sink = acc;
  return total_frames;
}

static uint64_t run_whisper_corpus(const Corpus &c, std::vector<float> *dump,
                                   double &sink) {
  auto opts = make_whisper_opts();
  uint64_t total_frames = 0;
  double acc = 0.0;
  for (const auto &wav : c.utts) {
    knf::OnlineWhisperFbank wf(opts);
    wf.AcceptWaveform(16000.0f, wav.data(), static_cast<int32_t>(wav.size()));
    wf.InputFinished();
    int32_t n = wf.NumFramesReady();
    total_frames += static_cast<uint64_t>(n);
    for (int32_t i = 0; i < n; ++i) {
      const float *f = wf.GetFrame(i);
      acc += f[0] + f[79];
      if (dump) {
        dump->insert(dump->end(), f, f + 80);
      }
    }
  }
  sink = acc;
  return total_frames;
}

static void run_gate_r_one(int32_t nfft, int iters, PerfPair &perf,
                           const char *label, bool comma) {
  knf::Rfft fwd(nfft, false);
  knf::Rfft inv(nfft, true);
  std::vector<float> base(nfft);
  for (int32_t i = 0; i < nfft; ++i) {
    base[i] = std::sin(0.037f * i) + 0.5f * std::cos(0.113f * i);
  }
  std::vector<float> buf(nfft);

  // Warmup
  for (int w = 0; w < 2000; ++w) {
    std::memcpy(buf.data(), base.data(), nfft * sizeof(float));
    fwd.Compute(buf.data());
  }

  // Forward-only (what OnlineFbank and OnlineWhisperFbank call)
  double sink_fwd = 0.0;
  uint64_t cyc_f = 0, ins_f = 0;
  perf.start();
  uint64_t t0 = now_ns();
  for (int it = 0; it < iters; ++it) {
    std::memcpy(buf.data(), base.data(), nfft * sizeof(float));
    fwd.Compute(buf.data());
    sink_fwd += buf[it & 7];
  }
  uint64_t dt_f = now_ns() - t0;
  perf.stop(cyc_f, ins_f);

  // Forward + Inverse round-trip (STFT + ISTFT)
  double sink_rt = 0.0;
  uint64_t cyc_rt = 0, ins_rt = 0;
  perf.start();
  t0 = now_ns();
  for (int it = 0; it < iters / 2; ++it) {
    std::memcpy(buf.data(), base.data(), nfft * sizeof(float));
    fwd.Compute(buf.data());
    inv.Compute(buf.data());
    sink_rt += buf[it & 7];
  }
  uint64_t dt_rt = now_ns() - t0;
  perf.stop(cyc_rt, ins_rt);

  std::printf(
      "  \"%s_fwd\": {\"iters\": %d, \"wall_s\": %.9f, \"us_per_call\": %.6f, "
      "\"cycles\": %llu, \"instructions\": %llu, \"sink\": %.6f},\n"
      "  \"%s_fwd_inv\": {\"iters\": %d, \"wall_s\": %.9f, \"us_per_call\": %.6f, "
      "\"cycles\": %llu, \"instructions\": %llu, \"sink\": %.6f}%s\n",
      label, iters, dt_f / 1e9, (dt_f / 1e3) / iters,
      static_cast<unsigned long long>(cyc_f),
      static_cast<unsigned long long>(ins_f), sink_fwd,
      label, iters / 2, dt_rt / 1e9, (dt_rt / 1e3) / (iters / 2),
      static_cast<unsigned long long>(cyc_rt),
      static_cast<unsigned long long>(ins_rt), sink_rt,
      comma ? "," : "");
}

int main(int argc, char **argv) {
  std::string mode = "gate_m";
  std::string corpus_path;
  std::string dump_prefix;
  int r_iters = 200000;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--corpus" && i + 1 < argc) corpus_path = argv[++i];
    else if (a == "--dump" && i + 1 < argc) dump_prefix = argv[++i];
    else if (a == "--r-iters" && i + 1 < argc) r_iters = std::stoi(argv[++i]);
  }

  PerfPair perf;

  if (mode == "gate_r") {
    std::printf("{\n");
    run_gate_r_one(512, r_iters, perf, "rfft_512", true);
    run_gate_r_one(400, r_iters, perf, "rfft_400", false);
    std::printf("}\n");
    return 0;
  }

  Corpus corpus = load_corpus(corpus_path);
  double audio_s = static_cast<double>(corpus.total_samples) / 16000.0;

  if (mode == "parity") {
    std::vector<float> fb_dump, wh_dump;
    double s1 = 0, s2 = 0;
    uint64_t n_fb = run_fbank_corpus(corpus, &fb_dump, s1);
    uint64_t n_wh = run_whisper_corpus(corpus, &wh_dump, s2);

    // Also dump deterministic 512-pt and 400-pt Rfft forward & round-trip outputs
    auto dump_vec = [](const std::string &p, const std::vector<float> &v) {
      std::ofstream out(p, std::ios::binary);
      out.write(reinterpret_cast<const char *>(v.data()),
                static_cast<std::streamsize>(v.size() * sizeof(float)));
    };
    dump_vec(dump_prefix + "_fbank.f32", fb_dump);
    dump_vec(dump_prefix + "_whisper.f32", wh_dump);

    for (int32_t nfft : {512, 400}) {
      knf::Rfft fwd(nfft, false), inv(nfft, true);
      std::vector<float> buf(nfft);
      for (int32_t i = 0; i < nfft; ++i) {
        buf[i] = std::sin(0.037f * i) + 0.5f * std::cos(0.113f * i);
      }
      fwd.Compute(buf.data());
      dump_vec(dump_prefix + "_rfft" + std::to_string(nfft) + "_fwd.f32", buf);
      inv.Compute(buf.data());
      dump_vec(dump_prefix + "_rfft" + std::to_string(nfft) + "_inv.f32", buf);
    }

    std::printf(
        "{\"utts\": %zu, \"audio_s\": %.6f, \"fbank_frames\": %llu, "
        "\"whisper_frames\": %llu}\n",
        corpus.utts.size(), audio_s,
        static_cast<unsigned long long>(n_fb),
        static_cast<unsigned long long>(n_wh));
    return 0;
  }

#ifdef KNF_DEMO_PROFILE
  if (mode == "profile") {
    double sink = 0.0;
    // Warmup
    run_fbank_corpus(corpus, nullptr, sink);
    knf_kissfft_prof_reset();
    uint64_t t0 = now_ns();
    uint64_t fb_frames = run_fbank_corpus(corpus, nullptr, sink);
    uint64_t fb_tot = now_ns() - t0;
    uint64_t fb_kern = knf_kissfft_prof_fwd_ns();
    uint64_t fb_calls = knf_kissfft_prof_fwd_calls();

    run_whisper_corpus(corpus, nullptr, sink);
    knf_kissfft_prof_reset();
    t0 = now_ns();
    uint64_t wh_frames = run_whisper_corpus(corpus, nullptr, sink);
    uint64_t wh_tot = now_ns() - t0;
    uint64_t wh_kern = knf_kissfft_prof_fwd_ns();
    uint64_t wh_calls = knf_kissfft_prof_fwd_calls();

    std::printf(
        "{\n"
        "  \"fbank_80\": {\"frames\": %llu, \"total_s\": %.9f, \"kernel_s\": %.9f, "
        "\"kernel_share_f\": %.6f, \"calls\": %llu},\n"
        "  \"whisper_80\": {\"frames\": %llu, \"total_s\": %.9f, \"kernel_s\": %.9f, "
        "\"kernel_share_f\": %.6f, \"calls\": %llu}\n"
        "}\n",
        static_cast<unsigned long long>(fb_frames), fb_tot / 1e9, fb_kern / 1e9,
        static_cast<double>(fb_kern) / static_cast<double>(fb_tot),
        static_cast<unsigned long long>(fb_calls),
        static_cast<unsigned long long>(wh_frames), wh_tot / 1e9, wh_kern / 1e9,
        static_cast<double>(wh_kern) / static_cast<double>(wh_tot),
        static_cast<unsigned long long>(wh_calls));
    return 0;
  }
#endif

  // Gate M: end-to-end OnlineFbank + OnlineWhisperFbank over LibriSpeech test-clean
  double sink_fb = 0.0, sink_wh = 0.0;
  // Warmup
  run_fbank_corpus(corpus, nullptr, sink_fb);
  run_whisper_corpus(corpus, nullptr, sink_wh);

  uint64_t cyc_fb = 0, ins_fb = 0;
  perf.start();
  uint64_t t0 = now_ns();
  uint64_t fb_frames = run_fbank_corpus(corpus, nullptr, sink_fb);
  uint64_t dt_fb = now_ns() - t0;
  perf.stop(cyc_fb, ins_fb);

  uint64_t cyc_wh = 0, ins_wh = 0;
  perf.start();
  t0 = now_ns();
  uint64_t wh_frames = run_whisper_corpus(corpus, nullptr, sink_wh);
  uint64_t dt_wh = now_ns() - t0;
  perf.stop(cyc_wh, ins_wh);

  double fb_s = dt_fb / 1e9;
  double wh_s = dt_wh / 1e9;
  std::printf(
      "{\n"
      "  \"audio_s\": %.6f,\n"
      "  \"fbank_80\": {\"frames\": %llu, \"wall_s\": %.9f, \"frames_per_s\": %.3f, "
      "\"xrt\": %.3f, \"cycles\": %llu, \"instructions\": %llu, \"sink\": %.6f},\n"
      "  \"whisper_80\": {\"frames\": %llu, \"wall_s\": %.9f, \"frames_per_s\": %.3f, "
      "\"xrt\": %.3f, \"cycles\": %llu, \"instructions\": %llu, \"sink\": %.6f}\n"
      "}\n",
      audio_s,
      static_cast<unsigned long long>(fb_frames), fb_s, fb_frames / fb_s, audio_s / fb_s,
      static_cast<unsigned long long>(cyc_fb), static_cast<unsigned long long>(ins_fb), sink_fb,
      static_cast<unsigned long long>(wh_frames), wh_s, wh_frames / wh_s, audio_s / wh_s,
      static_cast<unsigned long long>(cyc_wh), static_cast<unsigned long long>(ins_wh), sink_wh);
  return 0;
}
