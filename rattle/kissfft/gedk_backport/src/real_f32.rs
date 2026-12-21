//! Real-to-complex and complex-to-real Hermitian FFT ported from `kiss_fftr.c`.

use crate::complex_f32::{Cpx32, FftPlanF32, c_add, c_mul, c_sub};
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct FftrPlanF32 {
    pub nfft: usize,
    pub ncfft: usize,
    pub inverse: bool,
    pub substate: FftPlanF32,
    pub super_twiddles: Vec<Cpx32>,
    super_tw_re: Vec<f32>,
    super_tw_im: Vec<f32>,
}

impl FftrPlanF32 {
    pub fn new(nfft: usize, inverse: bool) -> Self {
        assert!(
            nfft > 0 && nfft.is_multiple_of(2),
            "Real FFT size must be positive and even"
        );
        let ncfft = nfft / 2;
        let substate = FftPlanF32::new(ncfft, inverse);
        let mut super_twiddles = Vec::with_capacity(ncfft / 2);
        for i in 0..(ncfft / 2) {
            let mut phase = -PI * (((i + 1) as f64) / (ncfft as f64) + 0.5);
            if inverse {
                phase = -phase;
            }
            super_twiddles.push(Cpx32 {
                r: phase.cos() as f32,
                i: phase.sin() as f32,
            });
        }
        let super_tw_re = super_twiddles.iter().map(|c| c.r).collect();
        let super_tw_im = super_twiddles.iter().map(|c| c.i).collect();
        Self {
            nfft,
            ncfft,
            inverse,
            substate,
            super_twiddles,
            super_tw_re,
            super_tw_im,
        }
    }

    pub fn forward(&self, timedata: &[f32], freqdata: &mut [Cpx32]) {
        assert!(!self.inverse, "FftrPlanF32 was allocated for inverse");
        assert_eq!(timedata.len(), self.nfft);
        assert_eq!(freqdata.len(), self.ncfft + 1);

        #[cfg(feature = "rattle")]
        if crate::rattle::Kernel::use_opt() && self.ncfft <= 1024 {
            crate::rattle::opt_fftr_forward(
                &self.substate.opt,
                timedata,
                freqdata,
                &self.super_tw_re,
                &self.super_tw_im,
            );
            return;
        }
        #[cfg(feature = "rattle")]
        let use_baseline_rattle =
            crate::rattle::Kernel::use_fftr() || crate::rattle::Kernel::use_bfly_f32();
        #[cfg(not(feature = "rattle"))]
        let use_baseline_rattle = false;
        if !use_baseline_rattle && crate::plan_opt::can_use_fast_f32(&self.substate.opt) {
            crate::plan_opt::fast_fftr_forward(
                &self.substate.opt,
                timedata,
                freqdata,
                &self.super_tw_re,
                &self.super_tw_im,
            );
            return;
        }

        let mut packed = Vec::with_capacity(self.ncfft);
        for pair in timedata.chunks_exact(2) {
            packed.push(Cpx32 {
                r: pair[0],
                i: pair[1],
            });
        }
        let mut tmpbuf = vec![Cpx32::default(); self.ncfft];
        self.substate.process(&packed, &mut tmpbuf);

        #[cfg(feature = "rattle")]
        if crate::rattle::Kernel::use_fftr() {
            crate::rattle::fftr_unpack(&tmpbuf, &self.super_twiddles, freqdata);
            return;
        }
        fftr_unpack_f32(&tmpbuf, &self.super_twiddles, freqdata);
    }

    pub fn inverse(&self, freqdata: &[Cpx32], timedata: &mut [f32]) {
        assert!(self.inverse, "FftrPlanF32 was allocated for forward");
        assert_eq!(freqdata.len(), self.ncfft + 1);
        assert_eq!(timedata.len(), self.nfft);

        #[cfg(feature = "rattle")]
        if crate::rattle::Kernel::use_opt() && self.ncfft <= 1024 {
            crate::rattle::opt_fftr_inverse(
                &self.substate.opt,
                freqdata,
                timedata,
                &self.super_tw_re,
                &self.super_tw_im,
            );
            return;
        }
        #[cfg(feature = "rattle")]
        let use_baseline_rattle =
            crate::rattle::Kernel::use_fftr() || crate::rattle::Kernel::use_bfly_f32();
        #[cfg(not(feature = "rattle"))]
        let use_baseline_rattle = false;
        if !use_baseline_rattle && crate::plan_opt::can_use_fast_f32(&self.substate.opt) {
            crate::plan_opt::fast_fftr_inverse(
                &self.substate.opt,
                freqdata,
                timedata,
                &self.super_tw_re,
                &self.super_tw_im,
            );
            return;
        }

        let mut tmpbuf = vec![Cpx32::default(); self.ncfft];
        #[cfg(feature = "rattle")]
        if crate::rattle::Kernel::use_fftr() {
            crate::rattle::fftri_pack(freqdata, &self.super_twiddles, &mut tmpbuf);
        } else {
            fftri_pack_f32(freqdata, &self.super_twiddles, &mut tmpbuf);
        }
        #[cfg(not(feature = "rattle"))]
        fftri_pack_f32(freqdata, &self.super_twiddles, &mut tmpbuf);

        let mut out_cpx = vec![Cpx32::default(); self.ncfft];
        self.substate.process(&tmpbuf, &mut out_cpx);

        for (dst, c) in timedata.chunks_exact_mut(2).zip(out_cpx.iter()) {
            dst[0] = c.r;
            dst[1] = c.i;
        }
    }
}

pub fn fftr_unpack_f32(tmpbuf: &[Cpx32], super_twiddles: &[Cpx32], freqdata: &mut [Cpx32]) {
    let ncfft = tmpbuf.len();
    assert_eq!(freqdata.len(), ncfft + 1);
    assert!(super_twiddles.len() >= ncfft / 2);

    let tdc = tmpbuf[0];
    freqdata[0] = Cpx32 {
        r: tdc.r + tdc.i,
        i: 0.0,
    };
    freqdata[ncfft] = Cpx32 {
        r: tdc.r - tdc.i,
        i: 0.0,
    };

    for k in 1..=(ncfft / 2) {
        let fpk = tmpbuf[k];
        let fpnk = Cpx32 {
            r: tmpbuf[ncfft - k].r,
            i: -tmpbuf[ncfft - k].i,
        };
        let f1k = c_add(fpk, fpnk);
        let f2k = c_sub(fpk, fpnk);
        let tw = c_mul(f2k, super_twiddles[k - 1]);

        freqdata[k] = Cpx32 {
            r: (f1k.r + tw.r) * 0.5,
            i: (f1k.i + tw.i) * 0.5,
        };
        freqdata[ncfft - k] = Cpx32 {
            r: (f1k.r - tw.r) * 0.5,
            i: (tw.i - f1k.i) * 0.5,
        };
    }
}

pub fn fftri_pack_f32(freqdata: &[Cpx32], super_twiddles: &[Cpx32], tmpbuf: &mut [Cpx32]) {
    let ncfft = tmpbuf.len();
    assert_eq!(freqdata.len(), ncfft + 1);
    assert!(super_twiddles.len() >= ncfft / 2);

    tmpbuf[0] = Cpx32 {
        r: freqdata[0].r + freqdata[ncfft].r,
        i: freqdata[0].r - freqdata[ncfft].r,
    };

    for k in 1..=(ncfft / 2) {
        let fk = freqdata[k];
        let fnkc = Cpx32 {
            r: freqdata[ncfft - k].r,
            i: -freqdata[ncfft - k].i,
        };
        let fek = c_add(fk, fnkc);
        let tmp = c_sub(fk, fnkc);
        let fok = c_mul(tmp, super_twiddles[k - 1]);
        tmpbuf[k] = c_add(fek, fok);
        let diff = c_sub(fek, fok);
        tmpbuf[ncfft - k] = Cpx32 {
            r: diff.r,
            i: diff.i * -1.0,
        };
    }
}
