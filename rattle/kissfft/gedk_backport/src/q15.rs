//! Fixed-point Q15 (`FIXED_POINT=16`, `i16`) complex FFT ported from `kiss_fft.c`.

use crate::complex_f32::kf_factor;
use std::f64::consts::PI;

const FRACBITS: i32 = 15;
const SAMP_MAX: i32 = i16::MAX as i32; // 32767

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cpx16 {
    pub r: i16,
    pub i: i16,
}

impl Cpx16 {
    #[inline(always)]
    pub const fn new(r: i16, i: i16) -> Self {
        Self { r, i }
    }
}

#[inline(always)]
fn smul(a: i16, b: i16) -> i32 {
    (a as i32) * (b as i32)
}

#[inline(always)]
fn sround(x: i32) -> i16 {
    ((x.wrapping_add(1 << (FRACBITS - 1))) >> FRACBITS) as i16
}

#[inline(always)]
fn s_mul(a: i16, b: i16) -> i16 {
    sround(smul(a, b))
}

#[inline(always)]
fn c_mul_q15(a: Cpx16, b: Cpx16) -> Cpx16 {
    Cpx16 {
        r: sround(smul(a.r, b.r).wrapping_sub(smul(a.i, b.i))),
        i: sround(smul(a.r, b.i).wrapping_add(smul(a.i, b.r))),
    }
}

#[inline(always)]
fn c_add_q15(a: Cpx16, b: Cpx16) -> Cpx16 {
    Cpx16 {
        r: a.r.wrapping_add(b.r),
        i: a.i.wrapping_add(b.i),
    }
}

#[inline(always)]
fn c_sub_q15(a: Cpx16, b: Cpx16) -> Cpx16 {
    Cpx16 {
        r: a.r.wrapping_sub(b.r),
        i: a.i.wrapping_sub(b.i),
    }
}

#[inline(always)]
fn c_fixdiv(c: Cpx16, div: i32) -> Cpx16 {
    let scale = (SAMP_MAX / div) as i16;
    Cpx16 {
        r: sround(smul(c.r, scale)),
        i: sround(smul(c.i, scale)),
    }
}

#[derive(Clone, Debug)]
pub struct FftPlanQ15 {
    pub nfft: usize,
    pub inverse: bool,
    pub factors: Vec<(usize, usize)>,
    pub twiddles: Vec<Cpx16>,
    pub(crate) opt: crate::plan_opt::OptPlanQ15,
}

impl FftPlanQ15 {
    pub fn new(nfft: usize, inverse: bool) -> Self {
        assert!(nfft > 0, "nfft must be positive");
        let mut twiddles = Vec::with_capacity(nfft);
        for i in 0..nfft {
            let mut phase = -2.0 * PI * (i as f64) / (nfft as f64);
            if inverse {
                phase = -phase;
            }
            let r = (0.5 + (SAMP_MAX as f64) * phase.cos()).floor() as i16;
            let im = (0.5 + (SAMP_MAX as f64) * phase.sin()).floor() as i16;
            twiddles.push(Cpx16 { r, i: im });
        }
        let factors = kf_factor(nfft);
        let opt = crate::plan_opt::OptPlanQ15::build(nfft, inverse, &factors, &twiddles);
        Self {
            nfft,
            inverse,
            factors,
            twiddles,
            opt,
        }
    }

    pub fn process(&self, fin: &[Cpx16], fout: &mut [Cpx16]) {
        #[cfg(feature = "rattle")]
        if crate::rattle::Kernel::use_opt()
            && self.nfft <= 1024
            && self.factors.iter().all(|&(p, _)| matches!(p, 2..=5))
        {
            assert_eq!(fin.len(), self.nfft);
            assert_eq!(fout.len(), self.nfft);
            crate::rattle::opt_fft_q15(&self.opt, fin, fout);
            return;
        }
        #[cfg(feature = "rattle")]
        let use_baseline_rattle = crate::rattle::Kernel::use_bfly_q15();
        #[cfg(not(feature = "rattle"))]
        let use_baseline_rattle = false;
        if !use_baseline_rattle && crate::plan_opt::can_use_fast_q15(&self.opt) {
            assert_eq!(fin.len(), self.nfft);
            assert_eq!(fout.len(), self.nfft);
            crate::plan_opt::fast_fft_q15(&self.opt, fin, fout);
            return;
        }
        self.process_stride(fin, fout, 1);
    }

    pub fn process_stride(&self, fin: &[Cpx16], fout: &mut [Cpx16], in_stride: usize) {
        assert_eq!(fout.len(), self.nfft);
        assert!(fin.len() >= (self.nfft - 1) * in_stride + 1);
        kf_work_q15(
            fout,
            fin,
            0,
            1,
            in_stride,
            &self.factors,
            &self.twiddles,
            self.nfft,
            self.inverse,
        );
    }
}

pub fn kf_bfly2_q15(fout: &mut [Cpx16], fstride: usize, twiddles: &[Cpx16], m: usize) {
    let mut tw_idx = 0usize;
    for k in 0..m {
        let f0 = c_fixdiv(fout[k], 2);
        let f1 = c_fixdiv(fout[k + m], 2);
        let t = c_mul_q15(f1, twiddles[tw_idx]);
        tw_idx += fstride;
        fout[k + m] = c_sub_q15(f0, t);
        fout[k] = c_add_q15(f0, t);
    }
}

pub fn kf_bfly3_q15(fout: &mut [Cpx16], fstride: usize, twiddles: &[Cpx16], m: usize) {
    let m2 = 2 * m;
    let epi3 = twiddles[fstride * m];
    let mut tw1 = 0usize;
    let mut tw2 = 0usize;
    for k in 0..m {
        let f0 = c_fixdiv(fout[k], 3);
        let f1 = c_fixdiv(fout[k + m], 3);
        let f2 = c_fixdiv(fout[k + m2], 3);

        let s1 = c_mul_q15(f1, twiddles[tw1]);
        let s2 = c_mul_q15(f2, twiddles[tw2]);
        let s3 = c_add_q15(s1, s2);
        let s0_raw = c_sub_q15(s1, s2);
        tw1 += fstride;
        tw2 += fstride * 2;

        let mut fm = Cpx16 {
            r: f0.r.wrapping_sub(s3.r >> 1),
            i: f0.i.wrapping_sub(s3.i >> 1),
        };
        let s0 = Cpx16 {
            r: s_mul(s0_raw.r, epi3.i),
            i: s_mul(s0_raw.i, epi3.i),
        };

        fout[k] = c_add_q15(f0, s3);
        fout[k + m2] = Cpx16 {
            r: fm.r.wrapping_add(s0.i),
            i: fm.i.wrapping_sub(s0.r),
        };
        fm.r = fm.r.wrapping_sub(s0.i);
        fm.i = fm.i.wrapping_add(s0.r);
        fout[k + m] = fm;
    }
}

pub fn kf_bfly4_q15(
    fout: &mut [Cpx16],
    fstride: usize,
    twiddles: &[Cpx16],
    m: usize,
    inverse: bool,
) {
    let m2 = 2 * m;
    let m3 = 3 * m;
    let mut tw1 = 0usize;
    let mut tw2 = 0usize;
    let mut tw3 = 0usize;
    for k in 0..m {
        let f0 = c_fixdiv(fout[k], 4);
        let f1 = c_fixdiv(fout[k + m], 4);
        let f2 = c_fixdiv(fout[k + m2], 4);
        let f3 = c_fixdiv(fout[k + m3], 4);

        let s0 = c_mul_q15(f1, twiddles[tw1]);
        let s1 = c_mul_q15(f2, twiddles[tw2]);
        let s2 = c_mul_q15(f3, twiddles[tw3]);

        let s5 = c_sub_q15(f0, s1);
        let f0_plus_s1 = c_add_q15(f0, s1);
        let s3 = c_add_q15(s0, s2);
        let s4 = c_sub_q15(s0, s2);
        fout[k + m2] = c_sub_q15(f0_plus_s1, s3);
        tw1 += fstride;
        tw2 += fstride * 2;
        tw3 += fstride * 3;
        fout[k] = c_add_q15(f0_plus_s1, s3);

        if inverse {
            fout[k + m] = Cpx16 {
                r: s5.r.wrapping_sub(s4.i),
                i: s5.i.wrapping_add(s4.r),
            };
            fout[k + m3] = Cpx16 {
                r: s5.r.wrapping_add(s4.i),
                i: s5.i.wrapping_sub(s4.r),
            };
        } else {
            fout[k + m] = Cpx16 {
                r: s5.r.wrapping_add(s4.i),
                i: s5.i.wrapping_sub(s4.r),
            };
            fout[k + m3] = Cpx16 {
                r: s5.r.wrapping_sub(s4.i),
                i: s5.i.wrapping_add(s4.r),
            };
        }
    }
}

pub fn kf_bfly5_q15(fout: &mut [Cpx16], fstride: usize, twiddles: &[Cpx16], m: usize) {
    let ya = twiddles[fstride * m];
    let yb = twiddles[fstride * 2 * m];

    for u in 0..m {
        let s0 = c_fixdiv(fout[u], 5);
        let f1 = c_fixdiv(fout[u + m], 5);
        let f2 = c_fixdiv(fout[u + 2 * m], 5);
        let f3 = c_fixdiv(fout[u + 3 * m], 5);
        let f4 = c_fixdiv(fout[u + 4 * m], 5);

        let s1 = c_mul_q15(f1, twiddles[u * fstride]);
        let s2 = c_mul_q15(f2, twiddles[2 * u * fstride]);
        let s3 = c_mul_q15(f3, twiddles[3 * u * fstride]);
        let s4 = c_mul_q15(f4, twiddles[4 * u * fstride]);

        let s7 = c_add_q15(s1, s4);
        let s10 = c_sub_q15(s1, s4);
        let s8 = c_add_q15(s2, s3);
        let s9 = c_sub_q15(s2, s3);

        fout[u] = Cpx16 {
            r: s0.r.wrapping_add(s7.r.wrapping_add(s8.r)),
            i: s0.i.wrapping_add(s7.i.wrapping_add(s8.i)),
        };

        let s5 = Cpx16 {
            r: s0
                .r
                .wrapping_add(s_mul(s7.r, ya.r))
                .wrapping_add(s_mul(s8.r, yb.r)),
            i: s0
                .i
                .wrapping_add(s_mul(s7.i, ya.r))
                .wrapping_add(s_mul(s8.i, yb.r)),
        };
        let s6 = Cpx16 {
            r: s_mul(s10.i, ya.i).wrapping_add(s_mul(s9.i, yb.i)),
            i: s_mul(s10.r, ya.i)
                .wrapping_neg()
                .wrapping_sub(s_mul(s9.r, yb.i)),
        };

        fout[u + m] = c_sub_q15(s5, s6);
        fout[u + 4 * m] = c_add_q15(s5, s6);

        let s11 = Cpx16 {
            r: s0
                .r
                .wrapping_add(s_mul(s7.r, yb.r))
                .wrapping_add(s_mul(s8.r, ya.r)),
            i: s0
                .i
                .wrapping_add(s_mul(s7.i, yb.r))
                .wrapping_add(s_mul(s8.i, ya.r)),
        };
        let s12 = Cpx16 {
            r: s_mul(s10.i, yb.i)
                .wrapping_neg()
                .wrapping_add(s_mul(s9.i, ya.i)),
            i: s_mul(s10.r, yb.i).wrapping_sub(s_mul(s9.r, ya.i)),
        };

        fout[u + 2 * m] = c_add_q15(s11, s12);
        fout[u + 3 * m] = c_sub_q15(s11, s12);
    }
}

pub fn kf_bfly_generic_q15(
    fout: &mut [Cpx16],
    fstride: usize,
    twiddles: &[Cpx16],
    norig: usize,
    m: usize,
    p: usize,
) {
    let mut scratch = vec![Cpx16::default(); p];
    let p_i32 = p as i32;
    for u in 0..m {
        let mut k = u;
        for sq in scratch.iter_mut() {
            *sq = c_fixdiv(fout[k], p_i32);
            k += m;
        }
        k = u;
        for _ in 0..p {
            let mut twidx = 0usize;
            fout[k] = scratch[0];
            for sq in scratch.iter().skip(1) {
                twidx += fstride * k;
                if twidx >= norig {
                    twidx -= norig;
                }
                let t = c_mul_q15(*sq, twiddles[twidx]);
                fout[k] = c_add_q15(fout[k], t);
            }
            k += m;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn kf_work_q15(
    fout: &mut [Cpx16],
    fin: &[Cpx16],
    mut f_off: usize,
    fstride: usize,
    in_stride: usize,
    factors: &[(usize, usize)],
    twiddles: &[Cpx16],
    norig: usize,
    inverse: bool,
) {
    let (p, m) = factors[0];
    let rest = &factors[1..];
    let step = fstride * in_stride;

    if m == 1 {
        for slot in fout.iter_mut().take(p) {
            *slot = fin[f_off];
            f_off += step;
        }
    } else {
        for chunk in fout[..p * m].chunks_exact_mut(m) {
            kf_work_q15(
                chunk,
                fin,
                f_off,
                fstride * p,
                in_stride,
                rest,
                twiddles,
                norig,
                inverse,
            );
            f_off += step;
        }
    }

    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_bfly_q15() {
        match p {
            2 => crate::rattle::bfly2_q15(fout, fstride, twiddles, m),
            3 => crate::rattle::bfly3_q15(fout, fstride, twiddles, m),
            4 => crate::rattle::bfly4_q15(fout, fstride, twiddles, m, inverse),
            5 => crate::rattle::bfly5_q15(fout, fstride, twiddles, m),
            _ => {
                let mut scratch = vec![Cpx16::default(); p];
                crate::rattle::bfly_generic_q15(fout, fstride, twiddles, norig, m, p, &mut scratch);
            }
        }
        return;
    }

    match p {
        2 => kf_bfly2_q15(fout, fstride, twiddles, m),
        3 => kf_bfly3_q15(fout, fstride, twiddles, m),
        4 => kf_bfly4_q15(fout, fstride, twiddles, m, inverse),
        5 => kf_bfly5_q15(fout, fstride, twiddles, m),
        _ => kf_bfly_generic_q15(fout, fstride, twiddles, norig, m, p),
    }
}
