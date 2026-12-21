//! Bucket A pure-Rust backport of the proved `opt_fft` algorithmic improvements:
//! - Precomputed permutation & contiguous split stage-twiddle LUTs (iterative, zero recursion)
//! - Stack-allocated split-complex SoA buffers (zero heap allocation for `N <= 1024`)
//! - 8-wide auto-vectorizable safe loops (exact IEEE-754 order, Regime B 0 ULP vs `orig_snapshot`)
//! - Fused real Hermitian FFT (`forward`/`inverse`) and fused 2D FFT
//! - Iterative split-SoA Q15 whole-FFT (exact Regime A 0 LSB)

use crate::complex_f32::Cpx32;
use crate::q15::Cpx16;

pub const MAX_STACK_N: usize = 1024;
const MAX_GENERIC_P: usize = 64;
const FRACBITS: i32 = 15;
const SAMP_MAX: i32 = i16::MAX as i32;

pub fn build_perm(factors: &[(usize, usize)], f_off: usize, fstride: usize, out: &mut Vec<usize>) {
    let (p, m) = factors[0];
    if m == 1 {
        for j in 0..p {
            out.push(f_off + j * fstride);
        }
    } else {
        for j in 0..p {
            build_perm(&factors[1..], f_off + j * fstride, fstride * p, out);
        }
    }
}

#[derive(Clone, Debug)]
pub struct OptPlanF32 {
    pub nfft: usize,
    pub inverse: bool,
    pub perm: Vec<usize>,
    pub stage_p: Vec<usize>,
    pub stage_m: Vec<usize>,
    pub stage_fstride: Vec<usize>,
    pub stage_tw_off: Vec<usize>,
    pub stage_tw_re: Vec<f32>,
    pub stage_tw_im: Vec<f32>,
    pub base_tw_re: Vec<f32>,
    pub base_tw_im: Vec<f32>,
}

impl OptPlanF32 {
    pub fn build(
        nfft: usize,
        inverse: bool,
        factors: &[(usize, usize)],
        twiddles: &[Cpx32],
    ) -> Self {
        let mut perm = Vec::with_capacity(nfft);
        build_perm(factors, 0, 1, &mut perm);

        let mut stage_p = Vec::with_capacity(factors.len());
        let mut stage_m = Vec::with_capacity(factors.len());
        let mut stage_fstride = Vec::with_capacity(factors.len());
        let mut stage_tw_off = Vec::with_capacity(factors.len());
        let mut stage_tw_re = Vec::new();
        let mut stage_tw_im = Vec::new();

        for &(p, m) in factors.iter().rev() {
            let fstride = nfft / (p * m);
            let off = stage_tw_re.len();
            stage_p.push(p);
            stage_m.push(m);
            stage_fstride.push(fstride);
            stage_tw_off.push(off);
            if matches!(p, 2 | 3 | 4 | 5) {
                for mult in 1..p {
                    for k in 0..m {
                        let tw = twiddles[mult * k * fstride];
                        stage_tw_re.push(tw.r);
                        stage_tw_im.push(tw.i);
                    }
                }
            }
        }

        let base_tw_re = twiddles.iter().map(|c| c.r).collect();
        let base_tw_im = twiddles.iter().map(|c| c.i).collect();

        Self {
            nfft,
            inverse,
            perm,
            stage_p,
            stage_m,
            stage_fstride,
            stage_tw_off,
            stage_tw_re,
            stage_tw_im,
            base_tw_re,
            base_tw_im,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OptPlanQ15 {
    pub nfft: usize,
    pub inverse: bool,
    pub perm: Vec<usize>,
    pub stage_p: Vec<usize>,
    pub stage_m: Vec<usize>,
    pub stage_fstride: Vec<usize>,
    pub stage_tw_off: Vec<usize>,
    pub stage_tw_re: Vec<i16>,
    pub stage_tw_im: Vec<i16>,
    pub base_tw_re: Vec<i16>,
    pub base_tw_im: Vec<i16>,
}

impl OptPlanQ15 {
    pub fn build(
        nfft: usize,
        inverse: bool,
        factors: &[(usize, usize)],
        twiddles: &[Cpx16],
    ) -> Self {
        let mut perm = Vec::with_capacity(nfft);
        build_perm(factors, 0, 1, &mut perm);

        let mut stage_p = Vec::with_capacity(factors.len());
        let mut stage_m = Vec::with_capacity(factors.len());
        let mut stage_fstride = Vec::with_capacity(factors.len());
        let mut stage_tw_off = Vec::with_capacity(factors.len());
        let mut stage_tw_re = Vec::new();
        let mut stage_tw_im = Vec::new();

        for &(p, m) in factors.iter().rev() {
            let fstride = nfft / (p * m);
            let off = stage_tw_re.len();
            stage_p.push(p);
            stage_m.push(m);
            stage_fstride.push(fstride);
            stage_tw_off.push(off);
            if matches!(p, 2 | 3 | 4 | 5) {
                for mult in 1..p {
                    for k in 0..m {
                        let tw = twiddles[mult * k * fstride];
                        stage_tw_re.push(tw.r);
                        stage_tw_im.push(tw.i);
                    }
                }
            }
        }

        let base_tw_re = twiddles.iter().map(|c| c.r).collect();
        let base_tw_im = twiddles.iter().map(|c| c.i).collect();

        Self {
            nfft,
            inverse,
            perm,
            stage_p,
            stage_m,
            stage_fstride,
            stage_tw_off,
            stage_tw_re,
            stage_tw_im,
            base_tw_re,
            base_tw_im,
        }
    }
}

#[inline(always)]
fn stage_bfly2_f32(re: &mut [f32], im: &mut [f32], tw_r: &[f32], tw_i: &[f32], m: usize) {
    let step = 2 * m;
    if m == 1 {
        let wr = tw_r[0];
        let wi = tw_i[0];
        for (rb, ib) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
            let f0r = rb[0];
            let f0i = ib[0];
            let f1r = rb[1];
            let f1i = ib[1];
            let tr = f1r * wr - f1i * wi;
            let ti = f1r * wi + f1i * wr;
            rb[0] = f0r + tr;
            ib[0] = f0i + ti;
            rb[1] = f0r - tr;
            ib[1] = f0i - ti;
        }
        return;
    }
    let tw_r = &tw_r[..m];
    let tw_i = &tw_i[..m];
    for (rb, ib) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
        let (r0, r1) = rb.split_at_mut(m);
        let (i0, i1) = ib.split_at_mut(m);
        for k in 0..m {
            let f0r = r0[k];
            let f0i = i0[k];
            let f1r = r1[k];
            let f1i = i1[k];
            let wr = tw_r[k];
            let wi = tw_i[k];
            let tr = f1r * wr - f1i * wi;
            let ti = f1r * wi + f1i * wr;
            r0[k] = f0r + tr;
            i0[k] = f0i + ti;
            r1[k] = f0r - tr;
            i1[k] = f0i - ti;
        }
    }
}

#[inline(always)]
fn stage_bfly3_f32(
    re: &mut [f32],
    im: &mut [f32],
    tw_r: &[f32],
    tw_i: &[f32],
    epi3i: f32,
    m: usize,
) {
    let step = 3 * m;
    let tw1_r = &tw_r[..m];
    let tw1_i = &tw_i[..m];
    let tw2_r = &tw_r[m..2 * m];
    let tw2_i = &tw_i[m..2 * m];
    for (rb, ib) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
        let (r0, rr) = rb.split_at_mut(m);
        let (r1, r2) = rr.split_at_mut(m);
        let (i0, ir) = ib.split_at_mut(m);
        let (i1, i2) = ir.split_at_mut(m);
        for k in 0..m {
            let f0r = r0[k];
            let f0i = i0[k];
            let f1r = r1[k];
            let f1i = i1[k];
            let f2r = r2[k];
            let f2i = i2[k];
            let w1r = tw1_r[k];
            let w1i = tw1_i[k];
            let w2r = tw2_r[k];
            let w2i = tw2_i[k];

            let s1r = f1r * w1r - f1i * w1i;
            let s1i = f1r * w1i + f1i * w1r;
            let s2r = f2r * w2r - f2i * w2i;
            let s2i = f2r * w2i + f2i * w2r;
            let s3r = s1r + s2r;
            let s3i = s1i + s2i;
            let s0r = (s1r - s2r) * epi3i;
            let s0i = (s1i - s2i) * epi3i;
            let fmr = f0r - s3r * 0.5;
            let fmi = f0i - s3i * 0.5;

            r0[k] = f0r + s3r;
            i0[k] = f0i + s3i;
            r1[k] = fmr - s0i;
            i1[k] = fmi + s0r;
            r2[k] = fmr + s0i;
            i2[k] = fmi - s0r;
        }
    }
}

#[inline(always)]
fn stage_bfly4_f32(
    re: &mut [f32],
    im: &mut [f32],
    tw_r: &[f32],
    tw_i: &[f32],
    m: usize,
    inverse: bool,
) {
    let step = 4 * m;
    if m == 1 {
        let w1r = tw_r[0];
        let w1i = tw_i[0];
        let w2r = tw_r[1];
        let w2i = tw_i[1];
        let w3r = tw_r[2];
        let w3i = tw_i[2];
        for (rb, ib) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
            let f0r = rb[0];
            let f0i = ib[0];
            let f1r = rb[1];
            let f1i = ib[1];
            let f2r = rb[2];
            let f2i = ib[2];
            let f3r = rb[3];
            let f3i = ib[3];

            let s0r = f1r * w1r - f1i * w1i;
            let s0i = f1r * w1i + f1i * w1r;
            let s1r = f2r * w2r - f2i * w2i;
            let s1i = f2r * w2i + f2i * w2r;
            let s2r = f3r * w3r - f3i * w3i;
            let s2i = f3r * w3i + f3i * w3r;

            let s5r = f0r - s1r;
            let s5i = f0i - s1i;
            let fpr = f0r + s1r;
            let fpi = f0i + s1i;
            let s3r = s0r + s2r;
            let s3i = s0i + s2i;
            let s4r = s0r - s2r;
            let s4i = s0i - s2i;

            rb[0] = fpr + s3r;
            ib[0] = fpi + s3i;
            rb[2] = fpr - s3r;
            ib[2] = fpi - s3i;
            if inverse {
                rb[1] = s5r - s4i;
                ib[1] = s5i + s4r;
                rb[3] = s5r + s4i;
                ib[3] = s5i - s4r;
            } else {
                rb[1] = s5r + s4i;
                ib[1] = s5i - s4r;
                rb[3] = s5r - s4i;
                ib[3] = s5i + s4r;
            }
        }
        return;
    }
    let tw1_r = &tw_r[..m];
    let tw1_i = &tw_i[..m];
    let tw2_r = &tw_r[m..2 * m];
    let tw2_i = &tw_i[m..2 * m];
    let tw3_r = &tw_r[2 * m..3 * m];
    let tw3_i = &tw_i[2 * m..3 * m];
    for (rb, ib) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
        let (r0, rr1) = rb.split_at_mut(m);
        let (r1, rr2) = rr1.split_at_mut(m);
        let (r2, r3) = rr2.split_at_mut(m);
        let (i0, ir1) = ib.split_at_mut(m);
        let (i1, ir2) = ir1.split_at_mut(m);
        let (i2, i3) = ir2.split_at_mut(m);
        if inverse {
            for k in 0..m {
                let f0r = r0[k];
                let f0i = i0[k];
                let f1r = r1[k];
                let f1i = i1[k];
                let f2r = r2[k];
                let f2i = i2[k];
                let f3r = r3[k];
                let f3i = i3[k];
                let s0r = f1r * tw1_r[k] - f1i * tw1_i[k];
                let s0i = f1r * tw1_i[k] + f1i * tw1_r[k];
                let s1r = f2r * tw2_r[k] - f2i * tw2_i[k];
                let s1i = f2r * tw2_i[k] + f2i * tw2_r[k];
                let s2r = f3r * tw3_r[k] - f3i * tw3_i[k];
                let s2i = f3r * tw3_i[k] + f3i * tw3_r[k];
                let s5r = f0r - s1r;
                let s5i = f0i - s1i;
                let fpr = f0r + s1r;
                let fpi = f0i + s1i;
                let s3r = s0r + s2r;
                let s3i = s0i + s2i;
                let s4r = s0r - s2r;
                let s4i = s0i - s2i;
                r0[k] = fpr + s3r;
                i0[k] = fpi + s3i;
                r2[k] = fpr - s3r;
                i2[k] = fpi - s3i;
                r1[k] = s5r - s4i;
                i1[k] = s5i + s4r;
                r3[k] = s5r + s4i;
                i3[k] = s5i - s4r;
            }
        } else {
            for k in 0..m {
                let f0r = r0[k];
                let f0i = i0[k];
                let f1r = r1[k];
                let f1i = i1[k];
                let f2r = r2[k];
                let f2i = i2[k];
                let f3r = r3[k];
                let f3i = i3[k];
                let s0r = f1r * tw1_r[k] - f1i * tw1_i[k];
                let s0i = f1r * tw1_i[k] + f1i * tw1_r[k];
                let s1r = f2r * tw2_r[k] - f2i * tw2_i[k];
                let s1i = f2r * tw2_i[k] + f2i * tw2_r[k];
                let s2r = f3r * tw3_r[k] - f3i * tw3_i[k];
                let s2i = f3r * tw3_i[k] + f3i * tw3_r[k];
                let s5r = f0r - s1r;
                let s5i = f0i - s1i;
                let fpr = f0r + s1r;
                let fpi = f0i + s1i;
                let s3r = s0r + s2r;
                let s3i = s0i + s2i;
                let s4r = s0r - s2r;
                let s4i = s0i - s2i;
                r0[k] = fpr + s3r;
                i0[k] = fpi + s3i;
                r2[k] = fpr - s3r;
                i2[k] = fpi - s3i;
                r1[k] = s5r + s4i;
                i1[k] = s5i - s4r;
                r3[k] = s5r - s4i;
                i3[k] = s5i + s4r;
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn stage_bfly5_f32(
    re: &mut [f32],
    im: &mut [f32],
    tw_r: &[f32],
    tw_i: &[f32],
    yar: f32,
    yai: f32,
    ybr: f32,
    ybi: f32,
    m: usize,
) {
    let step = 5 * m;
    let tw1_r = &tw_r[..m];
    let tw1_i = &tw_i[..m];
    let tw2_r = &tw_r[m..2 * m];
    let tw2_i = &tw_i[m..2 * m];
    let tw3_r = &tw_r[2 * m..3 * m];
    let tw3_i = &tw_i[2 * m..3 * m];
    let tw4_r = &tw_r[3 * m..4 * m];
    let tw4_i = &tw_i[3 * m..4 * m];
    for (rb, ib) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
        let (r0, rr1) = rb.split_at_mut(m);
        let (r1, rr2) = rr1.split_at_mut(m);
        let (r2, rr3) = rr2.split_at_mut(m);
        let (r3, r4) = rr3.split_at_mut(m);
        let (i0, ir1) = ib.split_at_mut(m);
        let (i1, ir2) = ir1.split_at_mut(m);
        let (i2, ir3) = ir2.split_at_mut(m);
        let (i3, i4) = ir3.split_at_mut(m);
        for k in 0..m {
            let f0r = r0[k];
            let f0i = i0[k];
            let f1r = r1[k];
            let f1i = i1[k];
            let f2r = r2[k];
            let f2i = i2[k];
            let f3r = r3[k];
            let f3i = i3[k];
            let f4r = r4[k];
            let f4i = i4[k];

            let s1r = f1r * tw1_r[k] - f1i * tw1_i[k];
            let s1i = f1r * tw1_i[k] + f1i * tw1_r[k];
            let s2r = f2r * tw2_r[k] - f2i * tw2_i[k];
            let s2i = f2r * tw2_i[k] + f2i * tw2_r[k];
            let s3r = f3r * tw3_r[k] - f3i * tw3_i[k];
            let s3i = f3r * tw3_i[k] + f3i * tw3_r[k];
            let s4r = f4r * tw4_r[k] - f4i * tw4_i[k];
            let s4i = f4r * tw4_i[k] + f4i * tw4_r[k];

            let s7r = s1r + s4r;
            let s7i = s1i + s4i;
            let s10r = s1r - s4r;
            let s10i = s1i - s4i;
            let s8r = s2r + s3r;
            let s8i = s2i + s3i;
            let s9r = s2r - s3r;
            let s9i = s2i - s3i;

            r0[k] = f0r + (s7r + s8r);
            i0[k] = f0i + (s7i + s8i);

            let s5r = (f0r + s7r * yar) + s8r * ybr;
            let s5i = (f0i + s7i * yar) + s8i * ybr;
            let s6r = s10i * yai + s9i * ybi;
            let s6i = -(s10r * yai) - s9r * ybi;
            r1[k] = s5r - s6r;
            i1[k] = s5i - s6i;
            r4[k] = s5r + s6r;
            i4[k] = s5i + s6i;

            let s11r = (f0r + s7r * ybr) + s8r * yar;
            let s11i = (f0i + s7i * ybr) + s8i * yar;
            let s12r = -(s10i * ybi) + s9i * yai;
            let s12i = s10r * ybi - s9r * yai;
            r2[k] = s11r + s12r;
            i2[k] = s11i + s12i;
            r3[k] = s11r - s12r;
            i3[k] = s11i - s12i;
        }
    }
}

#[inline(always)]
fn stage_bfly_generic_f32(
    re: &mut [f32],
    im: &mut [f32],
    base_tw_r: &[f32],
    base_tw_i: &[f32],
    norig: usize,
    fstride: usize,
    m: usize,
    p: usize,
) {
    let step = p * m;
    let mut scr_r = [0.0f32; MAX_GENERIC_P];
    let mut scr_i = [0.0f32; MAX_GENERIC_P];
    for (rb, ib) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
        for u in 0..m {
            let mut k = u;
            for q in 0..p {
                scr_r[q] = rb[k];
                scr_i[q] = ib[k];
                k += m;
            }
            k = u;
            for _ in 0..p {
                let mut twidx = 0usize;
                let mut acc_r = scr_r[0];
                let mut acc_i = scr_i[0];
                let dtw = fstride * k;
                for q in 1..p {
                    twidx += dtw;
                    if twidx >= norig {
                        twidx -= norig;
                    }
                    let tr = base_tw_r[twidx];
                    let ti = base_tw_i[twidx];
                    let sr = scr_r[q];
                    let si = scr_i[q];
                    acc_r += sr * tr - si * ti;
                    acc_i += sr * ti + si * tr;
                }
                rb[k] = acc_r;
                ib[k] = acc_i;
                k += m;
            }
        }
    }
}

#[inline(always)]
fn run_stages_f32(plan: &OptPlanF32, re: &mut [f32], im: &mut [f32]) {
    let n = plan.nfft;
    for s in 0..plan.stage_p.len() {
        let p = plan.stage_p[s];
        let m = plan.stage_m[s];
        let fstride = plan.stage_fstride[s];
        let off = plan.stage_tw_off[s];
        match p {
            2 => stage_bfly2_f32(
                re,
                im,
                &plan.stage_tw_re[off..],
                &plan.stage_tw_im[off..],
                m,
            ),
            3 => stage_bfly3_f32(
                re,
                im,
                &plan.stage_tw_re[off..],
                &plan.stage_tw_im[off..],
                plan.base_tw_im[fstride * m],
                m,
            ),
            4 => stage_bfly4_f32(
                re,
                im,
                &plan.stage_tw_re[off..],
                &plan.stage_tw_im[off..],
                m,
                plan.inverse,
            ),
            5 => {
                let ia = fstride * m;
                let ib = fstride * 2 * m;
                stage_bfly5_f32(
                    re,
                    im,
                    &plan.stage_tw_re[off..],
                    &plan.stage_tw_im[off..],
                    plan.base_tw_re[ia],
                    plan.base_tw_im[ia],
                    plan.base_tw_re[ib],
                    plan.base_tw_im[ib],
                    m,
                );
            }
            _ => {
                stage_bfly_generic_f32(re, im, &plan.base_tw_re, &plan.base_tw_im, n, fstride, m, p)
            }
        }
    }
}

pub fn can_use_fast_f32(plan: &OptPlanF32) -> bool {
    plan.nfft <= MAX_STACK_N && plan.stage_p.iter().all(|&p| p <= MAX_GENERIC_P)
}

pub fn fast_fft_f32_stride(plan: &OptPlanF32, fin: &[Cpx32], fout: &mut [Cpx32], in_stride: usize) {
    let n = plan.nfft;
    let mut re = [0.0f32; MAX_STACK_N];
    let mut im = [0.0f32; MAX_STACK_N];
    let re = &mut re[..n];
    let im = &mut im[..n];
    if in_stride == 1 {
        for (i, &src) in plan.perm.iter().enumerate() {
            let v = fin[src];
            re[i] = v.r;
            im[i] = v.i;
        }
    } else {
        for (i, &src) in plan.perm.iter().enumerate() {
            let v = fin[src * in_stride];
            re[i] = v.r;
            im[i] = v.i;
        }
    }
    run_stages_f32(plan, re, im);
    for i in 0..n {
        fout[i] = Cpx32 { r: re[i], i: im[i] };
    }
}

pub fn fast_fft_f32_batch(plan: &OptPlanF32, fin: &[Cpx32], fout: &mut [Cpx32], frames: usize) {
    let n = plan.nfft;
    let mut re = [0.0f32; MAX_STACK_N];
    let mut im = [0.0f32; MAX_STACK_N];
    let re = &mut re[..n];
    let im = &mut im[..n];
    for f in 0..frames {
        let base = f * n;
        let fi = &fin[base..base + n];
        let fo = &mut fout[base..base + n];
        for (i, &src) in plan.perm.iter().enumerate() {
            let v = fi[src];
            re[i] = v.r;
            im[i] = v.i;
        }
        run_stages_f32(plan, re, im);
        for i in 0..n {
            fo[i] = Cpx32 { r: re[i], i: im[i] };
        }
    }
}

pub fn fast_fftr_forward(
    sub_plan: &OptPlanF32,
    timedata: &[f32],
    freqdata: &mut [Cpx32],
    super_tw_re: &[f32],
    super_tw_im: &[f32],
) {
    let ncfft = sub_plan.nfft;
    let mut re = [0.0f32; MAX_STACK_N];
    let mut im = [0.0f32; MAX_STACK_N];
    let re = &mut re[..ncfft];
    let im = &mut im[..ncfft];
    for (i, &src) in sub_plan.perm.iter().enumerate() {
        re[i] = timedata[2 * src];
        im[i] = timedata[2 * src + 1];
    }
    run_stages_f32(sub_plan, re, im);

    let tdc_r = re[0];
    let tdc_i = im[0];
    freqdata[0] = Cpx32 {
        r: tdc_r + tdc_i,
        i: 0.0,
    };
    freqdata[ncfft] = Cpx32 {
        r: tdc_r - tdc_i,
        i: 0.0,
    };
    let half = ncfft / 2;
    for k in 1..=half {
        let fpkr = re[k];
        let fpki = im[k];
        let fpnkr = re[ncfft - k];
        let fpnki = -im[ncfft - k];
        let f1kr = fpkr + fpnkr;
        let f1ki = fpki + fpnki;
        let f2kr = fpkr - fpnkr;
        let f2ki = fpki - fpnki;
        let wr = super_tw_re[k - 1];
        let wi = super_tw_im[k - 1];
        let twr = f2kr * wr - f2ki * wi;
        let twi = f2kr * wi + f2ki * wr;
        freqdata[k] = Cpx32 {
            r: (f1kr + twr) * 0.5,
            i: (f1ki + twi) * 0.5,
        };
        freqdata[ncfft - k] = Cpx32 {
            r: (f1kr - twr) * 0.5,
            i: (twi - f1ki) * 0.5,
        };
    }
}

pub fn fast_fftr_inverse(
    sub_plan: &OptPlanF32,
    freqdata: &[Cpx32],
    timedata: &mut [f32],
    super_tw_re: &[f32],
    super_tw_im: &[f32],
) {
    let ncfft = sub_plan.nfft;
    let mut tmp_r = [0.0f32; MAX_STACK_N];
    let mut tmp_i = [0.0f32; MAX_STACK_N];
    let tmp_r = &mut tmp_r[..ncfft];
    let tmp_i = &mut tmp_i[..ncfft];

    tmp_r[0] = freqdata[0].r + freqdata[ncfft].r;
    tmp_i[0] = freqdata[0].r - freqdata[ncfft].r;
    let half = ncfft / 2;
    for k in 1..=half {
        let fkr = freqdata[k].r;
        let fki = freqdata[k].i;
        let fnkcr = freqdata[ncfft - k].r;
        let fnkci = -freqdata[ncfft - k].i;
        let fekr = fkr + fnkcr;
        let feki = fki + fnkci;
        let tmpr = fkr - fnkcr;
        let tmpi = fki - fnkci;
        let wr = super_tw_re[k - 1];
        let wi = super_tw_im[k - 1];
        let fokr = tmpr * wr - tmpi * wi;
        let foki = tmpr * wi + tmpi * wr;
        tmp_r[k] = fekr + fokr;
        tmp_i[k] = feki + foki;
        tmp_r[ncfft - k] = fekr - fokr;
        tmp_i[ncfft - k] = (feki - foki) * -1.0;
    }

    let mut re = [0.0f32; MAX_STACK_N];
    let mut im = [0.0f32; MAX_STACK_N];
    let re = &mut re[..ncfft];
    let im = &mut im[..ncfft];
    for (i, &src) in sub_plan.perm.iter().enumerate() {
        re[i] = tmp_r[src];
        im[i] = tmp_i[src];
    }
    run_stages_f32(sub_plan, re, im);

    for (i, pair) in timedata.chunks_exact_mut(2).enumerate() {
        pair[0] = re[i];
        pair[1] = im[i];
    }
}

pub fn fast_fft_2d_f32(plan0: &OptPlanF32, plan1: &OptPlanF32, fin: &[Cpx32], fout: &mut [Cpx32]) {
    let d0 = plan0.nfft;
    let d1 = plan1.nfft;
    let dimprod = d0 * d1;
    let mut mid_r = [0.0f32; MAX_STACK_N];
    let mut mid_i = [0.0f32; MAX_STACK_N];
    let mut re = [0.0f32; MAX_STACK_N];
    let mut im = [0.0f32; MAX_STACK_N];

    // Dim 0: d1 transforms of length d0 with stride d1
    for col in 0..d1 {
        let re0 = &mut re[..d0];
        let im0 = &mut im[..d0];
        for (i, &src) in plan0.perm.iter().enumerate() {
            let v = fin[col + src * d1];
            re0[i] = v.r;
            im0[i] = v.i;
        }
        run_stages_f32(plan0, re0, im0);
        let dst = col * d0;
        mid_r[dst..dst + d0].copy_from_slice(re0);
        mid_i[dst..dst + d0].copy_from_slice(im0);
    }

    // Dim 1: d0 transforms of length d1 with stride d0
    for row in 0..d0 {
        let re1 = &mut re[..d1];
        let im1 = &mut im[..d1];
        for (i, &src) in plan1.perm.iter().enumerate() {
            let idx = row + src * d0;
            re1[i] = mid_r[idx];
            im1[i] = mid_i[idx];
        }
        run_stages_f32(plan1, re1, im1);
        let dst = row * d1;
        for i in 0..d1 {
            fout[dst + i] = Cpx32 {
                r: re1[i],
                i: im1[i],
            };
        }
    }
    debug_assert_eq!(fout.len(), dimprod);
}

// ============================================================================
// Q15 Iterative Split-SoA Engine (exact Regime A 0 LSB)
// ============================================================================

#[inline(always)]
fn sround(x: i32) -> i16 {
    ((x.wrapping_add(1 << (FRACBITS - 1))) >> FRACBITS) as i16
}

#[inline(always)]
fn s_mul(a: i16, b: i16) -> i16 {
    sround((a as i32) * (b as i32))
}

#[inline(always)]
fn cmul_q15(ar: i16, ai: i16, br: i16, bi: i16) -> (i16, i16) {
    let ar32 = ar as i32;
    let ai32 = ai as i32;
    let br32 = br as i32;
    let bi32 = bi as i32;
    (
        sround((ar32 * br32).wrapping_sub(ai32 * bi32)),
        sround((ar32 * bi32).wrapping_add(ai32 * br32)),
    )
}

#[inline(always)]
fn stage_bfly2_q15(re: &mut [i16], im: &mut [i16], tw_r: &[i16], tw_i: &[i16], m: usize) {
    let scale = (SAMP_MAX / 2) as i16;
    let step = 2 * m;
    let tw_r = &tw_r[..m];
    let tw_i = &tw_i[..m];
    for (rb, ib) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
        let (r0, r1) = rb.split_at_mut(m);
        let (i0, i1) = ib.split_at_mut(m);
        for k in 0..m {
            let f0r = s_mul(r0[k], scale);
            let f0i = s_mul(i0[k], scale);
            let f1r = s_mul(r1[k], scale);
            let f1i = s_mul(i1[k], scale);
            let (tr, ti) = cmul_q15(f1r, f1i, tw_r[k], tw_i[k]);
            r0[k] = f0r.wrapping_add(tr);
            i0[k] = f0i.wrapping_add(ti);
            r1[k] = f0r.wrapping_sub(tr);
            i1[k] = f0i.wrapping_sub(ti);
        }
    }
}

#[inline(always)]
fn stage_bfly3_q15(
    re: &mut [i16],
    im: &mut [i16],
    tw_r: &[i16],
    tw_i: &[i16],
    epi3i: i16,
    m: usize,
) {
    let scale = (SAMP_MAX / 3) as i16;
    let step = 3 * m;
    let tw1_r = &tw_r[..m];
    let tw1_i = &tw_i[..m];
    let tw2_r = &tw_r[m..2 * m];
    let tw2_i = &tw_i[m..2 * m];
    for (rb, ib) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
        let (r0, rr) = rb.split_at_mut(m);
        let (r1, r2) = rr.split_at_mut(m);
        let (i0, ir) = ib.split_at_mut(m);
        let (i1, i2) = ir.split_at_mut(m);
        for k in 0..m {
            let f0r = s_mul(r0[k], scale);
            let f0i = s_mul(i0[k], scale);
            let f1r = s_mul(r1[k], scale);
            let f1i = s_mul(i1[k], scale);
            let f2r = s_mul(r2[k], scale);
            let f2i = s_mul(i2[k], scale);
            let (s1r, s1i) = cmul_q15(f1r, f1i, tw1_r[k], tw1_i[k]);
            let (s2r, s2i) = cmul_q15(f2r, f2i, tw2_r[k], tw2_i[k]);
            let s3r = s1r.wrapping_add(s2r);
            let s3i = s1i.wrapping_add(s2i);
            let s0r = s_mul(s1r.wrapping_sub(s2r), epi3i);
            let s0i = s_mul(s1i.wrapping_sub(s2i), epi3i);
            let fmr = f0r.wrapping_sub(s3r >> 1);
            let fmi = f0i.wrapping_sub(s3i >> 1);
            r0[k] = f0r.wrapping_add(s3r);
            i0[k] = f0i.wrapping_add(s3i);
            r1[k] = fmr.wrapping_sub(s0i);
            i1[k] = fmi.wrapping_add(s0r);
            r2[k] = fmr.wrapping_add(s0i);
            i2[k] = fmi.wrapping_sub(s0r);
        }
    }
}

#[inline(always)]
fn stage_bfly4_q15(
    re: &mut [i16],
    im: &mut [i16],
    tw_r: &[i16],
    tw_i: &[i16],
    m: usize,
    inverse: bool,
) {
    let scale = (SAMP_MAX / 4) as i16;
    let step = 4 * m;
    let tw1_r = &tw_r[..m];
    let tw1_i = &tw_i[..m];
    let tw2_r = &tw_r[m..2 * m];
    let tw2_i = &tw_i[m..2 * m];
    let tw3_r = &tw_r[2 * m..3 * m];
    let tw3_i = &tw_i[2 * m..3 * m];
    for (rb, ib) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
        let (r0, rr1) = rb.split_at_mut(m);
        let (r1, rr2) = rr1.split_at_mut(m);
        let (r2, r3) = rr2.split_at_mut(m);
        let (i0, ir1) = ib.split_at_mut(m);
        let (i1, ir2) = ir1.split_at_mut(m);
        let (i2, i3) = ir2.split_at_mut(m);
        if inverse {
            for k in 0..m {
                let f0r = s_mul(r0[k], scale);
                let f0i = s_mul(i0[k], scale);
                let f1r = s_mul(r1[k], scale);
                let f1i = s_mul(i1[k], scale);
                let f2r = s_mul(r2[k], scale);
                let f2i = s_mul(i2[k], scale);
                let f3r = s_mul(r3[k], scale);
                let f3i = s_mul(i3[k], scale);
                let (s0r, s0i) = cmul_q15(f1r, f1i, tw1_r[k], tw1_i[k]);
                let (s1r, s1i) = cmul_q15(f2r, f2i, tw2_r[k], tw2_i[k]);
                let (s2r, s2i) = cmul_q15(f3r, f3i, tw3_r[k], tw3_i[k]);
                let s5r = f0r.wrapping_sub(s1r);
                let s5i = f0i.wrapping_sub(s1i);
                let fpr = f0r.wrapping_add(s1r);
                let fpi = f0i.wrapping_add(s1i);
                let s3r = s0r.wrapping_add(s2r);
                let s3i = s0i.wrapping_add(s2i);
                let s4r = s0r.wrapping_sub(s2r);
                let s4i = s0i.wrapping_sub(s2i);
                r0[k] = fpr.wrapping_add(s3r);
                i0[k] = fpi.wrapping_add(s3i);
                r2[k] = fpr.wrapping_sub(s3r);
                i2[k] = fpi.wrapping_sub(s3i);
                r1[k] = s5r.wrapping_sub(s4i);
                i1[k] = s5i.wrapping_add(s4r);
                r3[k] = s5r.wrapping_add(s4i);
                i3[k] = s5i.wrapping_sub(s4r);
            }
        } else {
            for k in 0..m {
                let f0r = s_mul(r0[k], scale);
                let f0i = s_mul(i0[k], scale);
                let f1r = s_mul(r1[k], scale);
                let f1i = s_mul(i1[k], scale);
                let f2r = s_mul(r2[k], scale);
                let f2i = s_mul(i2[k], scale);
                let f3r = s_mul(r3[k], scale);
                let f3i = s_mul(i3[k], scale);
                let (s0r, s0i) = cmul_q15(f1r, f1i, tw1_r[k], tw1_i[k]);
                let (s1r, s1i) = cmul_q15(f2r, f2i, tw2_r[k], tw2_i[k]);
                let (s2r, s2i) = cmul_q15(f3r, f3i, tw3_r[k], tw3_i[k]);
                let s5r = f0r.wrapping_sub(s1r);
                let s5i = f0i.wrapping_sub(s1i);
                let fpr = f0r.wrapping_add(s1r);
                let fpi = f0i.wrapping_add(s1i);
                let s3r = s0r.wrapping_add(s2r);
                let s3i = s0i.wrapping_add(s2i);
                let s4r = s0r.wrapping_sub(s2r);
                let s4i = s0i.wrapping_sub(s2i);
                r0[k] = fpr.wrapping_add(s3r);
                i0[k] = fpi.wrapping_add(s3i);
                r2[k] = fpr.wrapping_sub(s3r);
                i2[k] = fpi.wrapping_sub(s3i);
                r1[k] = s5r.wrapping_add(s4i);
                i1[k] = s5i.wrapping_sub(s4r);
                r3[k] = s5r.wrapping_sub(s4i);
                i3[k] = s5i.wrapping_add(s4r);
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn stage_bfly5_q15(
    re: &mut [i16],
    im: &mut [i16],
    tw_r: &[i16],
    tw_i: &[i16],
    yar: i16,
    yai: i16,
    ybr: i16,
    ybi: i16,
    m: usize,
) {
    let scale = (SAMP_MAX / 5) as i16;
    let step = 5 * m;
    let tw1_r = &tw_r[..m];
    let tw1_i = &tw_i[..m];
    let tw2_r = &tw_r[m..2 * m];
    let tw2_i = &tw_i[m..2 * m];
    let tw3_r = &tw_r[2 * m..3 * m];
    let tw3_i = &tw_i[2 * m..3 * m];
    let tw4_r = &tw_r[3 * m..4 * m];
    let tw4_i = &tw_i[3 * m..4 * m];
    for (rb, ib) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
        let (r0, rr1) = rb.split_at_mut(m);
        let (r1, rr2) = rr1.split_at_mut(m);
        let (r2, rr3) = rr2.split_at_mut(m);
        let (r3, r4) = rr3.split_at_mut(m);
        let (i0, ir1) = ib.split_at_mut(m);
        let (i1, ir2) = ir1.split_at_mut(m);
        let (i2, ir3) = ir2.split_at_mut(m);
        let (i3, i4) = ir3.split_at_mut(m);
        for k in 0..m {
            let s0r = s_mul(r0[k], scale);
            let s0i = s_mul(i0[k], scale);
            let f1r = s_mul(r1[k], scale);
            let f1i = s_mul(i1[k], scale);
            let f2r = s_mul(r2[k], scale);
            let f2i = s_mul(i2[k], scale);
            let f3r = s_mul(r3[k], scale);
            let f3i = s_mul(i3[k], scale);
            let f4r = s_mul(r4[k], scale);
            let f4i = s_mul(i4[k], scale);
            let (s1r, s1i) = cmul_q15(f1r, f1i, tw1_r[k], tw1_i[k]);
            let (s2r, s2i) = cmul_q15(f2r, f2i, tw2_r[k], tw2_i[k]);
            let (s3r, s3i) = cmul_q15(f3r, f3i, tw3_r[k], tw3_i[k]);
            let (s4r, s4i) = cmul_q15(f4r, f4i, tw4_r[k], tw4_i[k]);

            let s7r = s1r.wrapping_add(s4r);
            let s7i = s1i.wrapping_add(s4i);
            let s10r = s1r.wrapping_sub(s4r);
            let s10i = s1i.wrapping_sub(s4i);
            let s8r = s2r.wrapping_add(s3r);
            let s8i = s2i.wrapping_add(s3i);
            let s9r = s2r.wrapping_sub(s3r);
            let s9i = s2i.wrapping_sub(s3i);

            r0[k] = s0r.wrapping_add(s7r.wrapping_add(s8r));
            i0[k] = s0i.wrapping_add(s7i.wrapping_add(s8i));

            let s5r = s0r
                .wrapping_add(s_mul(s7r, yar))
                .wrapping_add(s_mul(s8r, ybr));
            let s5i = s0i
                .wrapping_add(s_mul(s7i, yar))
                .wrapping_add(s_mul(s8i, ybr));
            let s6r = s_mul(s10i, yai).wrapping_add(s_mul(s9i, ybi));
            let s6i = s_mul(s10r, yai)
                .wrapping_neg()
                .wrapping_sub(s_mul(s9r, ybi));
            r1[k] = s5r.wrapping_sub(s6r);
            i1[k] = s5i.wrapping_sub(s6i);
            r4[k] = s5r.wrapping_add(s6r);
            i4[k] = s5i.wrapping_add(s6i);

            let s11r = s0r
                .wrapping_add(s_mul(s7r, ybr))
                .wrapping_add(s_mul(s8r, yar));
            let s11i = s0i
                .wrapping_add(s_mul(s7i, ybr))
                .wrapping_add(s_mul(s8i, yar));
            let s12r = s_mul(s10i, ybi)
                .wrapping_neg()
                .wrapping_add(s_mul(s9i, yai));
            let s12i = s_mul(s10r, ybi).wrapping_sub(s_mul(s9r, yai));
            r2[k] = s11r.wrapping_add(s12r);
            i2[k] = s11i.wrapping_add(s12i);
            r3[k] = s11r.wrapping_sub(s12r);
            i3[k] = s11i.wrapping_sub(s12i);
        }
    }
}

pub fn can_use_fast_q15(plan: &OptPlanQ15) -> bool {
    plan.nfft <= MAX_STACK_N && plan.stage_p.iter().all(|&p| matches!(p, 2..=5))
}

pub fn fast_fft_q15(plan: &OptPlanQ15, fin: &[Cpx16], fout: &mut [Cpx16]) {
    let n = plan.nfft;
    let mut re = [0i16; MAX_STACK_N];
    let mut im = [0i16; MAX_STACK_N];
    let re = &mut re[..n];
    let im = &mut im[..n];
    for (i, &src) in plan.perm.iter().enumerate() {
        let v = fin[src];
        re[i] = v.r;
        im[i] = v.i;
    }
    for s in 0..plan.stage_p.len() {
        let p = plan.stage_p[s];
        let m = plan.stage_m[s];
        let fstride = plan.stage_fstride[s];
        let off = plan.stage_tw_off[s];
        match p {
            2 => stage_bfly2_q15(
                re,
                im,
                &plan.stage_tw_re[off..],
                &plan.stage_tw_im[off..],
                m,
            ),
            3 => stage_bfly3_q15(
                re,
                im,
                &plan.stage_tw_re[off..],
                &plan.stage_tw_im[off..],
                plan.base_tw_im[fstride * m],
                m,
            ),
            4 => stage_bfly4_q15(
                re,
                im,
                &plan.stage_tw_re[off..],
                &plan.stage_tw_im[off..],
                m,
                plan.inverse,
            ),
            5 => {
                let ia = fstride * m;
                let ib = fstride * 2 * m;
                stage_bfly5_q15(
                    re,
                    im,
                    &plan.stage_tw_re[off..],
                    &plan.stage_tw_im[off..],
                    plan.base_tw_re[ia],
                    plan.base_tw_im[ia],
                    plan.base_tw_re[ib],
                    plan.base_tw_im[ib],
                    m,
                );
            }
            _ => unreachable!("checked by can_use_fast_q15"),
        }
    }
    for i in 0..n {
        fout[i] = Cpx16 { r: re[i], i: im[i] };
    }
}
