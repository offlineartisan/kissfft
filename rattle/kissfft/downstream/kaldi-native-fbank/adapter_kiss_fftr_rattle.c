/*
 * Drop-in replacement for kiss_fftr.c inside kaldi-native-fbank's FetchContent
 * kissfft@febd4cae tree. Preserves all KNF knf_* macro renames and single-buffer
 * malloc/free ABI while dispatching real FFTs (ncfft <= 1024, radices <= 64)
 * with runtime AVX2 detection to the proved 0-axiom libkissfft_rattle.so.
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "kiss_fftr.h"
#include "_kiss_fft_guts.h"

extern void kf_rattle_opt_fftr_forward(
    const float* timedata, size_t timedata_len,
    kiss_fft_cpx* freqdata, size_t freqdata_len,
    const size_t* perm, size_t perm_len,
    const size_t* stage_p, size_t stage_p_len,
    const size_t* stage_m, size_t stage_m_len,
    const size_t* stage_fstride, size_t stage_fstride_len,
    const size_t* stage_tw_off, size_t stage_tw_off_len,
    const float* stage_tw_re, size_t stage_tw_re_len,
    const float* stage_tw_im, size_t stage_tw_im_len,
    const float* base_tw_re, size_t base_tw_re_len,
    const float* base_tw_im, size_t base_tw_im_len,
    const float* super_tw_re, size_t super_tw_re_len,
    const float* super_tw_im, size_t super_tw_im_len);

extern void kf_rattle_opt_fftr_inverse(
    const kiss_fft_cpx* freqdata, size_t freqdata_len,
    float* timedata, size_t timedata_len,
    const size_t* perm, size_t perm_len,
    const size_t* stage_p, size_t stage_p_len,
    const size_t* stage_m, size_t stage_m_len,
    const size_t* stage_fstride, size_t stage_fstride_len,
    const size_t* stage_tw_off, size_t stage_tw_off_len,
    const float* stage_tw_re, size_t stage_tw_re_len,
    const float* stage_tw_im, size_t stage_tw_im_len,
    const float* base_tw_re, size_t base_tw_re_len,
    const float* base_tw_im, size_t base_tw_im_len,
    const float* super_tw_re, size_t super_tw_re_len,
    const float* super_tw_im, size_t super_tw_im_len);

#define RATTLE_MAX_STACK_N 1024
#define RATTLE_MAX_GENERIC_P 64

static inline size_t align_up8(size_t n) {
    return (n + 7u) & ~(size_t)7u;
}

static inline int has_avx2(void) {
#if defined(__x86_64__) || defined(_M_X64)
    return __builtin_cpu_supports("avx2");
#else
    return 0;
#endif
}

struct kiss_fftr_state {
    kiss_fft_cfg substate;
    kiss_fft_cpx* tmpbuf;
    kiss_fft_cpx* super_twiddles;
    int use_opt;
    size_t ncfft;
    size_t nstages;
    size_t stw_len;
    size_t* perm;
    size_t* stage_p;
    size_t* stage_m;
    size_t* stage_fstride;
    size_t* stage_tw_off;
    float* stage_tw_re;
    float* stage_tw_im;
    float* base_tw_re;
    float* base_tw_im;
    float* super_tw_re;
    float* super_tw_im;
};

static void build_perm_rec(const int* fac, int idx, size_t f_off,
                           size_t fstride, size_t* out, size_t* pos) {
    int p = fac[2 * idx];
    int m = fac[2 * idx + 1];
    if (m == 1) {
        for (int j = 0; j < p; ++j) {
            out[(*pos)++] = f_off + (size_t)j * fstride;
        }
    } else {
        for (int j = 0; j < p; ++j) {
            build_perm_rec(fac, idx + 1, f_off + (size_t)j * fstride,
                           fstride * (size_t)p, out, pos);
        }
    }
}

static int analyze_factors(int ncfft, const int* fac, size_t* out_nstages,
                           size_t* out_stw_len) {
    if (ncfft < 2 || ncfft > RATTLE_MAX_STACK_N) return 0;
    size_t nstages = 0;
    size_t stw_len = 0;
    while (nstages < MAXFACTORS) {
        int p = fac[2 * nstages];
        int m = fac[2 * nstages + 1];
        if (p < 2 || p > RATTLE_MAX_GENERIC_P || m < 1) return 0;
        if (p == 2 || p == 3 || p == 4 || p == 5) {
            stw_len += (size_t)(p - 1) * (size_t)m;
        }
        nstages++;
        if (m == 1) break;
    }
    if (nstages == 0) return 0;
    *out_nstages = nstages;
    *out_stw_len = stw_len;
    return 1;
}

const char* knf_kissfft_demo_variant(void) {
    return "rattle-opt";
}

kiss_fftr_cfg kiss_fftr_alloc(int nfft, int inverse_fft, void* mem,
                              size_t* lenmem) {
    KISS_FFT_ALIGN_CHECK(mem)

    int i;
    kiss_fftr_cfg st = NULL;
    size_t subsize = 0;

    if (nfft <= 0 || (nfft & 1)) {
        KISS_FFT_ERROR("Real FFT optimization must be even and positive.");
        return NULL;
    }
    nfft >>= 1; /* ncfft */

    kiss_fft_alloc(nfft, inverse_fft, NULL, &subsize);
    size_t base_bytes = align_up8(sizeof(struct kiss_fftr_state)) +
                        align_up8(subsize) +
                        align_up8(sizeof(kiss_fft_cpx) * ((size_t)nfft * 3 / 2));

    /* Compute generous upper bound for OptPlanF32 flat arrays packed in same block */
    size_t max_stages = MAXFACTORS;
    size_t max_stw = (size_t)nfft * 4;
    size_t opt_extra = 0;
    int eligible_size = (nfft >= 2 && nfft <= RATTLE_MAX_STACK_N);
    if (eligible_size) {
        opt_extra += align_up8((size_t)nfft * sizeof(size_t));         /* perm */
        opt_extra += 4 * align_up8(max_stages * sizeof(size_t));       /* stage_{p,m,fstride,tw_off} */
        opt_extra += 2 * align_up8(max_stw * sizeof(float));           /* stage_tw_{re,im} */
        opt_extra += 2 * align_up8((size_t)nfft * sizeof(float));      /* base_tw_{re,im} */
        opt_extra += 2 * align_up8(((size_t)nfft / 2 + 1) * sizeof(float)); /* super_tw_{re,im} */
    }
    size_t memneeded = base_bytes + opt_extra;

    if (lenmem == NULL) {
        st = (kiss_fftr_cfg)KISS_FFT_MALLOC(memneeded);
    } else {
        if (*lenmem >= memneeded)
            st = (kiss_fftr_cfg)mem;
        *lenmem = memneeded;
    }
    if (!st)
        return NULL;

    char* cursor = (char*)st;
    cursor += align_up8(sizeof(struct kiss_fftr_state));
    st->substate = (kiss_fft_cfg)cursor;
    cursor += align_up8(subsize);
    st->tmpbuf = (kiss_fft_cpx*)cursor;
    st->super_twiddles = st->tmpbuf + nfft;
    cursor += align_up8(sizeof(kiss_fft_cpx) * ((size_t)nfft * 3 / 2));

    kiss_fft_alloc(nfft, inverse_fft, st->substate, &subsize);

    for (i = 0; i < nfft / 2; ++i) {
        double phase =
            -3.14159265358979323846264338327 * ((double)(i + 1) / nfft + 0.5);
        if (inverse_fft)
            phase *= -1;
        kf_cexp(st->super_twiddles + i, phase);
    }

    st->use_opt = 0;
    st->ncfft = (size_t)nfft;
    st->nstages = 0;
    st->stw_len = 0;

    size_t nstages = 0, stw_len = 0;
    if (eligible_size && has_avx2() &&
        analyze_factors(nfft, st->substate->factors, &nstages, &stw_len) &&
        stw_len <= max_stw) {
        st->perm = (size_t*)cursor; cursor += align_up8((size_t)nfft * sizeof(size_t));
        st->stage_p = (size_t*)cursor; cursor += align_up8(max_stages * sizeof(size_t));
        st->stage_m = (size_t*)cursor; cursor += align_up8(max_stages * sizeof(size_t));
        st->stage_fstride = (size_t*)cursor; cursor += align_up8(max_stages * sizeof(size_t));
        st->stage_tw_off = (size_t*)cursor; cursor += align_up8(max_stages * sizeof(size_t));
        st->stage_tw_re = (float*)cursor; cursor += align_up8(max_stw * sizeof(float));
        st->stage_tw_im = (float*)cursor; cursor += align_up8(max_stw * sizeof(float));
        st->base_tw_re = (float*)cursor; cursor += align_up8((size_t)nfft * sizeof(float));
        st->base_tw_im = (float*)cursor; cursor += align_up8((size_t)nfft * sizeof(float));
        st->super_tw_re = (float*)cursor; cursor += align_up8(((size_t)nfft / 2 + 1) * sizeof(float));
        st->super_tw_im = (float*)cursor;

        size_t perm_pos = 0;
        build_perm_rec(st->substate->factors, 0, 0, 1, st->perm, &perm_pos);

        size_t tw_pos = 0;
        for (size_t o = 0; o < nstages; ++o) {
            size_t s = nstages - 1 - o;
            size_t p = (size_t)st->substate->factors[2 * s];
            size_t m = (size_t)st->substate->factors[2 * s + 1];
            size_t fstride = (size_t)nfft / (p * m);
            st->stage_p[o] = p;
            st->stage_m[o] = m;
            st->stage_fstride[o] = fstride;
            st->stage_tw_off[o] = tw_pos;
            if (p == 2 || p == 3 || p == 4 || p == 5) {
                for (size_t mult = 1; mult < p; ++mult) {
                    for (size_t k = 0; k < m; ++k) {
                        kiss_fft_cpx tw = st->substate->twiddles[mult * k * fstride];
                        st->stage_tw_re[tw_pos] = tw.r;
                        st->stage_tw_im[tw_pos] = tw.i;
                        tw_pos++;
                    }
                }
            }
        }
        for (size_t k = 0; k < (size_t)nfft; ++k) {
            st->base_tw_re[k] = st->substate->twiddles[k].r;
            st->base_tw_im[k] = st->substate->twiddles[k].i;
        }
        for (size_t k = 0; k < (size_t)nfft / 2; ++k) {
            st->super_tw_re[k] = st->super_twiddles[k].r;
            st->super_tw_im[k] = st->super_twiddles[k].i;
        }
        st->nstages = nstages;
        st->stw_len = tw_pos;
        st->use_opt = (perm_pos == (size_t)nfft);
    }

    return st;
}

void kiss_fftr(kiss_fftr_cfg st, const kiss_fft_scalar* timedata,
               kiss_fft_cpx* freqdata) {
    int k, ncfft;
    kiss_fft_cpx fpnk, fpk, f1k, f2k, tw, tdc;

    if (st->substate->inverse) {
        KISS_FFT_ERROR("kiss fft usage error: improper alloc");
        return;
    }

    if (st->use_opt) {
        kf_rattle_opt_fftr_forward(
            timedata, 2 * st->ncfft,
            freqdata, st->ncfft + 1,
            st->perm, st->ncfft,
            st->stage_p, st->nstages,
            st->stage_m, st->nstages,
            st->stage_fstride, st->nstages,
            st->stage_tw_off, st->nstages,
            st->stage_tw_re, st->stw_len,
            st->stage_tw_im, st->stw_len,
            st->base_tw_re, st->ncfft,
            st->base_tw_im, st->ncfft,
            st->super_tw_re, st->ncfft / 2,
            st->super_tw_im, st->ncfft / 2);
        return;
    }

    ncfft = st->substate->nfft;
    kiss_fft(st->substate, (const kiss_fft_cpx*)timedata, st->tmpbuf);

    tdc.r = st->tmpbuf[0].r;
    tdc.i = st->tmpbuf[0].i;
    C_FIXDIV(tdc, 2);
    freqdata[0].r = tdc.r + tdc.i;
    freqdata[ncfft].r = tdc.r - tdc.i;
    freqdata[ncfft].i = freqdata[0].i = 0;

    for (k = 1; k <= ncfft / 2; ++k) {
        fpk = st->tmpbuf[k];
        fpnk.r = st->tmpbuf[ncfft - k].r;
        fpnk.i = -st->tmpbuf[ncfft - k].i;
        C_FIXDIV(fpk, 2);
        C_FIXDIV(fpnk, 2);

        C_ADD(f1k, fpk, fpnk);
        C_SUB(f2k, fpk, fpnk);
        C_MUL(tw, f2k, st->super_twiddles[k - 1]);

        freqdata[k].r = HALF_OF(f1k.r + tw.r);
        freqdata[k].i = HALF_OF(f1k.i + tw.i);
        freqdata[ncfft - k].r = HALF_OF(f1k.r - tw.r);
        freqdata[ncfft - k].i = HALF_OF(tw.i - f1k.i);
    }
}

void kiss_fftri(kiss_fftr_cfg st, const kiss_fft_cpx* freqdata,
                kiss_fft_scalar* timedata) {
    int k, ncfft;

    if (st->substate->inverse == 0) {
        KISS_FFT_ERROR("kiss fft usage error: improper alloc");
        return;
    }

    if (st->use_opt) {
        kf_rattle_opt_fftr_inverse(
            freqdata, st->ncfft + 1,
            timedata, 2 * st->ncfft,
            st->perm, st->ncfft,
            st->stage_p, st->nstages,
            st->stage_m, st->nstages,
            st->stage_fstride, st->nstages,
            st->stage_tw_off, st->nstages,
            st->stage_tw_re, st->stw_len,
            st->stage_tw_im, st->stw_len,
            st->base_tw_re, st->ncfft,
            st->base_tw_im, st->ncfft,
            st->super_tw_re, st->ncfft / 2,
            st->super_tw_im, st->ncfft / 2);
        return;
    }

    ncfft = st->substate->nfft;
    st->tmpbuf[0].r = freqdata[0].r + freqdata[ncfft].r;
    st->tmpbuf[0].i = freqdata[0].r - freqdata[ncfft].r;
    C_FIXDIV(st->tmpbuf[0], 2);

    for (k = 1; k <= ncfft / 2; ++k) {
        kiss_fft_cpx fk, fnkc, fek, fok, tmp;
        fk = freqdata[k];
        fnkc.r = freqdata[ncfft - k].r;
        fnkc.i = -freqdata[ncfft - k].i;
        C_FIXDIV(fk, 2);
        C_FIXDIV(fnkc, 2);

        C_ADD(fek, fk, fnkc);
        C_SUB(tmp, fk, fnkc);
        C_MUL(fok, tmp, st->super_twiddles[k - 1]);
        C_ADD(st->tmpbuf[k], fek, fok);
        C_SUB(st->tmpbuf[ncfft - k], fek, fok);
        st->tmpbuf[ncfft - k].i *= -1;
    }
    kiss_fft(st->substate, st->tmpbuf, (kiss_fft_cpx*)timedata);
}
