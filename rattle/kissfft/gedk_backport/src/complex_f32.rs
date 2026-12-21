//! Mixed-radix complex `f32` FFT ported from `kiss_fft.c`.

use std::f64::consts::PI;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cpx32 {
    pub r: f32,
    pub i: f32,
}

impl Cpx32 {
    #[inline(always)]
    pub const fn new(r: f32, i: f32) -> Self {
        Self { r, i }
    }
}

#[inline(always)]
pub(crate) fn c_mul(a: Cpx32, b: Cpx32) -> Cpx32 {
    Cpx32 {
        r: a.r * b.r - a.i * b.i,
        i: a.r * b.i + a.i * b.r,
    }
}

#[inline(always)]
pub(crate) fn c_add(a: Cpx32, b: Cpx32) -> Cpx32 {
    Cpx32 {
        r: a.r + b.r,
        i: a.i + b.i,
    }
}

#[inline(always)]
pub(crate) fn c_sub(a: Cpx32, b: Cpx32) -> Cpx32 {
    Cpx32 {
        r: a.r - b.r,
        i: a.i - b.i,
    }
}

/// Factor `n` identically to `kf_factor` in `kiss_fft.c`:
/// factors out 4, then 2, then odd primes 3, 5, 7, ...
pub fn kf_factor(mut n: usize) -> Vec<(usize, usize)> {
    assert!(n > 0, "nfft must be positive");
    let mut factors = Vec::new();
    let mut p = 4usize;
    let floor_sqrt = (n as f64).sqrt().floor() as usize;
    loop {
        while !n.is_multiple_of(p) {
            p = match p {
                4 => 2,
                2 => 3,
                _ => p + 2,
            };
            if p > floor_sqrt {
                p = n;
            }
        }
        n /= p;
        factors.push((p, n));
        if n <= 1 {
            break;
        }
    }
    factors
}

pub fn kiss_fft_next_fast_size(mut n: i32) -> i32 {
    if n <= 0 {
        return 1;
    }
    if n > 2_125_764_000 {
        return n;
    }
    loop {
        let mut m = n;
        while (m % 2) == 0 {
            m /= 2;
        }
        while (m % 3) == 0 {
            m /= 3;
        }
        while (m % 5) == 0 {
            m /= 5;
        }
        if m <= 1 {
            break;
        }
        n += 1;
    }
    n
}

#[derive(Clone, Debug)]
pub struct FftPlanF32 {
    pub nfft: usize,
    pub inverse: bool,
    pub factors: Vec<(usize, usize)>,
    pub twiddles: Vec<Cpx32>,
    pub(crate) opt: crate::plan_opt::OptPlanF32,
}

impl FftPlanF32 {
    pub fn new(nfft: usize, inverse: bool) -> Self {
        assert!(nfft > 0, "nfft must be positive");
        let mut twiddles = Vec::with_capacity(nfft);
        for i in 0..nfft {
            let mut phase = -2.0 * PI * (i as f64) / (nfft as f64);
            if inverse {
                phase = -phase;
            }
            twiddles.push(Cpx32 {
                r: phase.cos() as f32,
                i: phase.sin() as f32,
            });
        }
        let factors = kf_factor(nfft);
        let opt = crate::plan_opt::OptPlanF32::build(nfft, inverse, &factors, &twiddles);
        Self {
            nfft,
            inverse,
            factors,
            twiddles,
            opt,
        }
    }

    pub fn process(&self, fin: &[Cpx32], fout: &mut [Cpx32]) {
        self.process_stride(fin, fout, 1);
    }

    pub fn process_batch(&self, fin: &[Cpx32], fout: &mut [Cpx32], frames: usize) {
        assert_eq!(fin.len(), frames * self.nfft);
        assert_eq!(fout.len(), frames * self.nfft);
        #[cfg(feature = "rattle")]
        if crate::rattle::Kernel::use_opt() && self.nfft <= 1024 {
            crate::rattle::opt_fft_f32_batch(&self.opt, fin, fout, frames);
            return;
        }
        #[cfg(feature = "rattle")]
        if crate::rattle::Kernel::use_bfly_f32() {
            for f in 0..frames {
                self.process(
                    &fin[f * self.nfft..(f + 1) * self.nfft],
                    &mut fout[f * self.nfft..(f + 1) * self.nfft],
                );
            }
            return;
        }
        if crate::plan_opt::can_use_fast_f32(&self.opt) {
            crate::plan_opt::fast_fft_f32_batch(&self.opt, fin, fout, frames);
            return;
        }
        for f in 0..frames {
            self.process(
                &fin[f * self.nfft..(f + 1) * self.nfft],
                &mut fout[f * self.nfft..(f + 1) * self.nfft],
            );
        }
    }

    pub fn process_in_place(&self, buf: &mut [Cpx32]) {
        assert_eq!(buf.len(), self.nfft);
        let mut tmp = vec![Cpx32::default(); self.nfft];
        self.process_stride(buf, &mut tmp, 1);
        buf.copy_from_slice(&tmp);
    }

    pub fn process_stride(&self, fin: &[Cpx32], fout: &mut [Cpx32], in_stride: usize) {
        assert_eq!(fout.len(), self.nfft);
        assert!(fin.len() >= (self.nfft - 1) * in_stride + 1);
        #[cfg(feature = "rattle")]
        if crate::rattle::Kernel::use_opt() && self.nfft <= 1024 {
            crate::rattle::opt_fft_f32(&self.opt, fin, fout, in_stride);
            return;
        }
        #[cfg(feature = "rattle")]
        let use_baseline_rattle = crate::rattle::Kernel::use_bfly_f32();
        #[cfg(not(feature = "rattle"))]
        let use_baseline_rattle = false;
        if !use_baseline_rattle && crate::plan_opt::can_use_fast_f32(&self.opt) {
            crate::plan_opt::fast_fft_f32_stride(&self.opt, fin, fout, in_stride);
            return;
        }
        kf_work(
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

pub fn kf_bfly2(fout: &mut [Cpx32], fstride: usize, twiddles: &[Cpx32], m: usize) {
    let mut tw_idx = 0usize;
    for k in 0..m {
        let t = c_mul(fout[k + m], twiddles[tw_idx]);
        tw_idx += fstride;
        let f0 = fout[k];
        fout[k + m] = c_sub(f0, t);
        fout[k] = c_add(f0, t);
    }
}

pub fn kf_bfly3(fout: &mut [Cpx32], fstride: usize, twiddles: &[Cpx32], m: usize) {
    let m2 = 2 * m;
    let epi3 = twiddles[fstride * m];
    let mut tw1 = 0usize;
    let mut tw2 = 0usize;
    for k in 0..m {
        let s1 = c_mul(fout[k + m], twiddles[tw1]);
        let s2 = c_mul(fout[k + m2], twiddles[tw2]);
        let s3 = c_add(s1, s2);
        let mut s0 = c_sub(s1, s2);
        tw1 += fstride;
        tw2 += fstride * 2;

        let f0 = fout[k];
        let mut fm = Cpx32 {
            r: f0.r - s3.r * 0.5,
            i: f0.i - s3.i * 0.5,
        };
        s0.r *= epi3.i;
        s0.i *= epi3.i;

        fout[k] = c_add(f0, s3);

        fout[k + m2] = Cpx32 {
            r: fm.r + s0.i,
            i: fm.i - s0.r,
        };
        fm.r -= s0.i;
        fm.i += s0.r;
        fout[k + m] = fm;
    }
}

pub fn kf_bfly4(fout: &mut [Cpx32], fstride: usize, twiddles: &[Cpx32], m: usize, inverse: bool) {
    let m2 = 2 * m;
    let m3 = 3 * m;
    let mut tw1 = 0usize;
    let mut tw2 = 0usize;
    let mut tw3 = 0usize;

    for k in 0..m {
        let s0 = c_mul(fout[k + m], twiddles[tw1]);
        let s1 = c_mul(fout[k + m2], twiddles[tw2]);
        let s2 = c_mul(fout[k + m3], twiddles[tw3]);

        let f0 = fout[k];
        let s5 = c_sub(f0, s1);
        let f0_plus_s1 = c_add(f0, s1);
        let s3 = c_add(s0, s2);
        let s4 = c_sub(s0, s2);
        fout[k + m2] = c_sub(f0_plus_s1, s3);
        tw1 += fstride;
        tw2 += fstride * 2;
        tw3 += fstride * 3;
        fout[k] = c_add(f0_plus_s1, s3);

        if inverse {
            fout[k + m] = Cpx32 {
                r: s5.r - s4.i,
                i: s5.i + s4.r,
            };
            fout[k + m3] = Cpx32 {
                r: s5.r + s4.i,
                i: s5.i - s4.r,
            };
        } else {
            fout[k + m] = Cpx32 {
                r: s5.r + s4.i,
                i: s5.i - s4.r,
            };
            fout[k + m3] = Cpx32 {
                r: s5.r - s4.i,
                i: s5.i + s4.r,
            };
        }
    }
}

pub fn kf_bfly5(fout: &mut [Cpx32], fstride: usize, twiddles: &[Cpx32], m: usize) {
    let ya = twiddles[fstride * m];
    let yb = twiddles[fstride * 2 * m];

    for u in 0..m {
        let s0 = fout[u];
        let s1 = c_mul(fout[u + m], twiddles[u * fstride]);
        let s2 = c_mul(fout[u + 2 * m], twiddles[2 * u * fstride]);
        let s3 = c_mul(fout[u + 3 * m], twiddles[3 * u * fstride]);
        let s4 = c_mul(fout[u + 4 * m], twiddles[4 * u * fstride]);

        let s7 = c_add(s1, s4);
        let s10 = c_sub(s1, s4);
        let s8 = c_add(s2, s3);
        let s9 = c_sub(s2, s3);

        fout[u].r += s7.r + s8.r;
        fout[u].i += s7.i + s8.i;

        let s5 = Cpx32 {
            r: s0.r + s7.r * ya.r + s8.r * yb.r,
            i: s0.i + s7.i * ya.r + s8.i * yb.r,
        };
        let s6 = Cpx32 {
            r: s10.i * ya.i + s9.i * yb.i,
            i: -(s10.r * ya.i) - s9.r * yb.i,
        };

        fout[u + m] = c_sub(s5, s6);
        fout[u + 4 * m] = c_add(s5, s6);

        let s11 = Cpx32 {
            r: s0.r + s7.r * yb.r + s8.r * ya.r,
            i: s0.i + s7.i * yb.r + s8.i * ya.r,
        };
        let s12 = Cpx32 {
            r: -(s10.i * yb.i) + s9.i * ya.i,
            i: s10.r * yb.i - s9.r * ya.i,
        };

        fout[u + 2 * m] = c_add(s11, s12);
        fout[u + 3 * m] = c_sub(s11, s12);
    }
}

pub fn kf_bfly_generic(
    fout: &mut [Cpx32],
    fstride: usize,
    twiddles: &[Cpx32],
    norig: usize,
    m: usize,
    p: usize,
) {
    let mut scratch = vec![Cpx32::default(); p];
    for u in 0..m {
        let mut k = u;
        for sq in scratch.iter_mut() {
            *sq = fout[k];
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
                let t = c_mul(*sq, twiddles[twidx]);
                fout[k] = c_add(fout[k], t);
            }
            k += m;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn kf_work(
    fout: &mut [Cpx32],
    fin: &[Cpx32],
    mut f_off: usize,
    fstride: usize,
    in_stride: usize,
    factors: &[(usize, usize)],
    twiddles: &[Cpx32],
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
            kf_work(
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
    if crate::rattle::Kernel::use_bfly_f32() {
        match p {
            2 => crate::rattle::bfly2(fout, fstride, twiddles, m),
            3 => crate::rattle::bfly3(fout, fstride, twiddles, m),
            4 => crate::rattle::bfly4(fout, fstride, twiddles, m, inverse),
            5 => crate::rattle::bfly5(fout, fstride, twiddles, m),
            _ => {
                let mut scratch = vec![Cpx32::default(); p];
                crate::rattle::bfly_generic(fout, fstride, twiddles, norig, m, p, &mut scratch);
            }
        }
        return;
    }

    match p {
        2 => kf_bfly2(fout, fstride, twiddles, m),
        3 => kf_bfly3(fout, fstride, twiddles, m),
        4 => kf_bfly4(fout, fstride, twiddles, m, inverse),
        5 => kf_bfly5(fout, fstride, twiddles, m),
        _ => kf_bfly_generic(fout, fstride, twiddles, norig, m, p),
    }
}
