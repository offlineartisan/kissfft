//! Opt-in Rattle kernels with runtime selector `KISSFFT_RATTLE=rust|bfly_f32|fftr|bfly_q15|all|opt`.
//! Default Cargo builds omit this module and have zero Rattle/Bazel dependency.

use crate::complex_f32::Cpx32;
pub use crate::plan_opt::{OptPlanF32, OptPlanQ15};
use crate::q15::Cpx16;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Rust,
    BflyF32,
    Fftr,
    BflyQ15,
    All,
    Opt,
}

impl Kernel {
    pub fn active() -> Self {
        static SELECTED: OnceLock<Kernel> = OnceLock::new();
        *SELECTED.get_or_init(|| match std::env::var("KISSFFT_RATTLE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("all") => Self::All,
            Ok("rust") => Self::Rust,
            Ok("bfly_f32") => Self::BflyF32,
            Ok("fftr") => Self::Fftr,
            Ok("bfly_q15") => Self::BflyQ15,
            Ok("opt") => Self::Opt,
            Ok(other) => panic!(
                "KISSFFT_RATTLE must be rust, bfly_f32, fftr, bfly_q15, all, or opt (got {other:?})"
            ),
            Err(e) => panic!("invalid KISSFFT_RATTLE env var: {e}"),
        })
    }

    #[inline]
    pub fn use_bfly_f32() -> bool {
        matches!(Self::active(), Self::BflyF32 | Self::All)
    }

    #[inline]
    pub fn use_fftr() -> bool {
        matches!(Self::active(), Self::Fftr | Self::All)
    }

    #[inline]
    pub fn use_bfly_q15() -> bool {
        matches!(Self::active(), Self::BflyQ15 | Self::All)
    }

    #[inline]
    pub fn use_opt() -> bool {
        Self::active() == Self::Opt
    }
}

unsafe extern "C" {
    fn kf_rattle_bfly2(
        fout: *mut Cpx32,
        fout_len: usize,
        fstride: usize,
        twiddles: *const Cpx32,
        tw_len: usize,
        m: usize,
    );
    fn kf_rattle_bfly3(
        fout: *mut Cpx32,
        fout_len: usize,
        fstride: usize,
        twiddles: *const Cpx32,
        tw_len: usize,
        m: usize,
    );
    fn kf_rattle_bfly4(
        fout: *mut Cpx32,
        fout_len: usize,
        fstride: usize,
        twiddles: *const Cpx32,
        tw_len: usize,
        m: usize,
        inverse: bool,
    );
    fn kf_rattle_bfly5(
        fout: *mut Cpx32,
        fout_len: usize,
        fstride: usize,
        twiddles: *const Cpx32,
        tw_len: usize,
        m: usize,
    );
    fn kf_rattle_bfly_generic(
        fout: *mut Cpx32,
        fout_len: usize,
        fstride: usize,
        twiddles: *const Cpx32,
        tw_len: usize,
        norig: usize,
        m: usize,
        p: usize,
        scratch: *mut Cpx32,
        scratch_len: usize,
    );

    fn kf_rattle_fftr_unpack(
        tmpbuf: *const Cpx32,
        tmpbuf_len: usize,
        super_twiddles: *const Cpx32,
        tw_len: usize,
        freqdata: *mut Cpx32,
        freqdata_len: usize,
    );
    fn kf_rattle_fftri_pack(
        freqdata: *const Cpx32,
        freqdata_len: usize,
        super_twiddles: *const Cpx32,
        tw_len: usize,
        tmpbuf: *mut Cpx32,
        tmpbuf_len: usize,
    );

    fn kf_rattle_bfly2_q15(
        fout: *mut Cpx16,
        fout_len: usize,
        fstride: usize,
        twiddles: *const Cpx16,
        tw_len: usize,
        m: usize,
    );
    fn kf_rattle_bfly3_q15(
        fout: *mut Cpx16,
        fout_len: usize,
        fstride: usize,
        twiddles: *const Cpx16,
        tw_len: usize,
        m: usize,
    );
    fn kf_rattle_bfly4_q15(
        fout: *mut Cpx16,
        fout_len: usize,
        fstride: usize,
        twiddles: *const Cpx16,
        tw_len: usize,
        m: usize,
        inverse: bool,
    );
    fn kf_rattle_bfly5_q15(
        fout: *mut Cpx16,
        fout_len: usize,
        fstride: usize,
        twiddles: *const Cpx16,
        tw_len: usize,
        m: usize,
    );
    fn kf_rattle_bfly_generic_q15(
        fout: *mut Cpx16,
        fout_len: usize,
        fstride: usize,
        twiddles: *const Cpx16,
        tw_len: usize,
        norig: usize,
        m: usize,
        p: usize,
        scratch: *mut Cpx16,
        scratch_len: usize,
    );

    fn kf_rattle_opt_fft_f32(
        fin: *const Cpx32,
        fin_len: usize,
        fout: *mut Cpx32,
        fout_len: usize,
        in_stride: usize,
        perm: *const usize,
        perm_len: usize,
        stage_p: *const usize,
        stage_p_len: usize,
        stage_m: *const usize,
        stage_m_len: usize,
        stage_fstride: *const usize,
        stage_fstride_len: usize,
        stage_tw_off: *const usize,
        stage_tw_off_len: usize,
        stage_tw_re: *const f32,
        stage_tw_re_len: usize,
        stage_tw_im: *const f32,
        stage_tw_im_len: usize,
        base_tw_re: *const f32,
        base_tw_re_len: usize,
        base_tw_im: *const f32,
        base_tw_im_len: usize,
        inverse: bool,
    );

    fn kf_rattle_opt_fft_f32_batch(
        fin: *const Cpx32,
        fin_len: usize,
        fout: *mut Cpx32,
        fout_len: usize,
        frames: usize,
        n: usize,
        perm: *const usize,
        perm_len: usize,
        stage_p: *const usize,
        stage_p_len: usize,
        stage_m: *const usize,
        stage_m_len: usize,
        stage_fstride: *const usize,
        stage_fstride_len: usize,
        stage_tw_off: *const usize,
        stage_tw_off_len: usize,
        stage_tw_re: *const f32,
        stage_tw_re_len: usize,
        stage_tw_im: *const f32,
        stage_tw_im_len: usize,
        base_tw_re: *const f32,
        base_tw_re_len: usize,
        base_tw_im: *const f32,
        base_tw_im_len: usize,
        inverse: bool,
    );

    fn kf_rattle_opt_fftr_forward(
        timedata: *const f32,
        timedata_len: usize,
        freqdata: *mut Cpx32,
        freqdata_len: usize,
        perm: *const usize,
        perm_len: usize,
        stage_p: *const usize,
        stage_p_len: usize,
        stage_m: *const usize,
        stage_m_len: usize,
        stage_fstride: *const usize,
        stage_fstride_len: usize,
        stage_tw_off: *const usize,
        stage_tw_off_len: usize,
        stage_tw_re: *const f32,
        stage_tw_re_len: usize,
        stage_tw_im: *const f32,
        stage_tw_im_len: usize,
        base_tw_re: *const f32,
        base_tw_re_len: usize,
        base_tw_im: *const f32,
        base_tw_im_len: usize,
        super_tw_re: *const f32,
        super_tw_re_len: usize,
        super_tw_im: *const f32,
        super_tw_im_len: usize,
    );

    fn kf_rattle_opt_fftr_inverse(
        freqdata: *const Cpx32,
        freqdata_len: usize,
        timedata: *mut f32,
        timedata_len: usize,
        perm: *const usize,
        perm_len: usize,
        stage_p: *const usize,
        stage_p_len: usize,
        stage_m: *const usize,
        stage_m_len: usize,
        stage_fstride: *const usize,
        stage_fstride_len: usize,
        stage_tw_off: *const usize,
        stage_tw_off_len: usize,
        stage_tw_re: *const f32,
        stage_tw_re_len: usize,
        stage_tw_im: *const f32,
        stage_tw_im_len: usize,
        base_tw_re: *const f32,
        base_tw_re_len: usize,
        base_tw_im: *const f32,
        base_tw_im_len: usize,
        super_tw_re: *const f32,
        super_tw_re_len: usize,
        super_tw_im: *const f32,
        super_tw_im_len: usize,
    );

    fn kf_rattle_opt_fft_2d_f32(
        fin: *const Cpx32,
        fin_len: usize,
        fout: *mut Cpx32,
        fout_len: usize,
        d0: usize,
        d1: usize,
        perm0: *const usize,
        perm0_len: usize,
        stage_p0: *const usize,
        stage_p0_len: usize,
        stage_m0: *const usize,
        stage_m0_len: usize,
        stage_fstride0: *const usize,
        stage_fstride0_len: usize,
        stage_tw_off0: *const usize,
        stage_tw_off0_len: usize,
        stage_tw_re0: *const f32,
        stage_tw_re0_len: usize,
        stage_tw_im0: *const f32,
        stage_tw_im0_len: usize,
        base_tw_re0: *const f32,
        base_tw_re0_len: usize,
        base_tw_im0: *const f32,
        base_tw_im0_len: usize,
        perm1: *const usize,
        perm1_len: usize,
        stage_p1: *const usize,
        stage_p1_len: usize,
        stage_m1: *const usize,
        stage_m1_len: usize,
        stage_fstride1: *const usize,
        stage_fstride1_len: usize,
        stage_tw_off1: *const usize,
        stage_tw_off1_len: usize,
        stage_tw_re1: *const f32,
        stage_tw_re1_len: usize,
        stage_tw_im1: *const f32,
        stage_tw_im1_len: usize,
        base_tw_re1: *const f32,
        base_tw_re1_len: usize,
        base_tw_im1: *const f32,
        base_tw_im1_len: usize,
        inverse: bool,
    );

    fn kf_rattle_opt_fft_q15(
        fin: *const Cpx16,
        fin_len: usize,
        fout: *mut Cpx16,
        fout_len: usize,
        perm: *const usize,
        perm_len: usize,
        stage_p: *const usize,
        stage_p_len: usize,
        stage_m: *const usize,
        stage_m_len: usize,
        stage_fstride: *const usize,
        stage_fstride_len: usize,
        stage_tw_off: *const usize,
        stage_tw_off_len: usize,
        stage_tw_re: *const i16,
        stage_tw_re_len: usize,
        stage_tw_im: *const i16,
        stage_tw_im_len: usize,
        base_tw_re: *const i16,
        base_tw_re_len: usize,
        base_tw_im: *const i16,
        base_tw_im_len: usize,
        inverse: bool,
    );
}

#[inline]
pub fn bfly2(fout: &mut [Cpx32], fstride: usize, twiddles: &[Cpx32], m: usize) {
    unsafe {
        kf_rattle_bfly2(
            fout.as_mut_ptr(),
            fout.len(),
            fstride,
            twiddles.as_ptr(),
            twiddles.len(),
            m,
        );
    }
}

#[inline]
pub fn bfly3(fout: &mut [Cpx32], fstride: usize, twiddles: &[Cpx32], m: usize) {
    unsafe {
        kf_rattle_bfly3(
            fout.as_mut_ptr(),
            fout.len(),
            fstride,
            twiddles.as_ptr(),
            twiddles.len(),
            m,
        );
    }
}

#[inline]
pub fn bfly4(fout: &mut [Cpx32], fstride: usize, twiddles: &[Cpx32], m: usize, inverse: bool) {
    unsafe {
        kf_rattle_bfly4(
            fout.as_mut_ptr(),
            fout.len(),
            fstride,
            twiddles.as_ptr(),
            twiddles.len(),
            m,
            inverse,
        );
    }
}

#[inline]
pub fn bfly5(fout: &mut [Cpx32], fstride: usize, twiddles: &[Cpx32], m: usize) {
    unsafe {
        kf_rattle_bfly5(
            fout.as_mut_ptr(),
            fout.len(),
            fstride,
            twiddles.as_ptr(),
            twiddles.len(),
            m,
        );
    }
}

#[inline]
pub fn bfly_generic(
    fout: &mut [Cpx32],
    fstride: usize,
    twiddles: &[Cpx32],
    norig: usize,
    m: usize,
    p: usize,
    scratch: &mut [Cpx32],
) {
    unsafe {
        kf_rattle_bfly_generic(
            fout.as_mut_ptr(),
            fout.len(),
            fstride,
            twiddles.as_ptr(),
            twiddles.len(),
            norig,
            m,
            p,
            scratch.as_mut_ptr(),
            scratch.len(),
        );
    }
}

#[inline]
pub fn fftr_unpack(tmpbuf: &[Cpx32], super_twiddles: &[Cpx32], freqdata: &mut [Cpx32]) {
    unsafe {
        kf_rattle_fftr_unpack(
            tmpbuf.as_ptr(),
            tmpbuf.len(),
            super_twiddles.as_ptr(),
            super_twiddles.len(),
            freqdata.as_mut_ptr(),
            freqdata.len(),
        );
    }
}

#[inline]
pub fn fftri_pack(freqdata: &[Cpx32], super_twiddles: &[Cpx32], tmpbuf: &mut [Cpx32]) {
    unsafe {
        kf_rattle_fftri_pack(
            freqdata.as_ptr(),
            freqdata.len(),
            super_twiddles.as_ptr(),
            super_twiddles.len(),
            tmpbuf.as_mut_ptr(),
            tmpbuf.len(),
        );
    }
}

#[inline]
pub fn bfly2_q15(fout: &mut [Cpx16], fstride: usize, twiddles: &[Cpx16], m: usize) {
    unsafe {
        kf_rattle_bfly2_q15(
            fout.as_mut_ptr(),
            fout.len(),
            fstride,
            twiddles.as_ptr(),
            twiddles.len(),
            m,
        );
    }
}

#[inline]
pub fn bfly3_q15(fout: &mut [Cpx16], fstride: usize, twiddles: &[Cpx16], m: usize) {
    unsafe {
        kf_rattle_bfly3_q15(
            fout.as_mut_ptr(),
            fout.len(),
            fstride,
            twiddles.as_ptr(),
            twiddles.len(),
            m,
        );
    }
}

#[inline]
pub fn bfly4_q15(fout: &mut [Cpx16], fstride: usize, twiddles: &[Cpx16], m: usize, inverse: bool) {
    unsafe {
        kf_rattle_bfly4_q15(
            fout.as_mut_ptr(),
            fout.len(),
            fstride,
            twiddles.as_ptr(),
            twiddles.len(),
            m,
            inverse,
        );
    }
}

#[inline]
pub fn bfly5_q15(fout: &mut [Cpx16], fstride: usize, twiddles: &[Cpx16], m: usize) {
    unsafe {
        kf_rattle_bfly5_q15(
            fout.as_mut_ptr(),
            fout.len(),
            fstride,
            twiddles.as_ptr(),
            twiddles.len(),
            m,
        );
    }
}

#[inline]
pub fn bfly_generic_q15(
    fout: &mut [Cpx16],
    fstride: usize,
    twiddles: &[Cpx16],
    norig: usize,
    m: usize,
    p: usize,
    scratch: &mut [Cpx16],
) {
    unsafe {
        kf_rattle_bfly_generic_q15(
            fout.as_mut_ptr(),
            fout.len(),
            fstride,
            twiddles.as_ptr(),
            twiddles.len(),
            norig,
            m,
            p,
            scratch.as_mut_ptr(),
            scratch.len(),
        );
    }
}

#[inline]
pub fn opt_fft_f32(plan: &OptPlanF32, fin: &[Cpx32], fout: &mut [Cpx32], in_stride: usize) {
    unsafe {
        kf_rattle_opt_fft_f32(
            fin.as_ptr(),
            fin.len(),
            fout.as_mut_ptr(),
            fout.len(),
            in_stride,
            plan.perm.as_ptr(),
            plan.perm.len(),
            plan.stage_p.as_ptr(),
            plan.stage_p.len(),
            plan.stage_m.as_ptr(),
            plan.stage_m.len(),
            plan.stage_fstride.as_ptr(),
            plan.stage_fstride.len(),
            plan.stage_tw_off.as_ptr(),
            plan.stage_tw_off.len(),
            plan.stage_tw_re.as_ptr(),
            plan.stage_tw_re.len(),
            plan.stage_tw_im.as_ptr(),
            plan.stage_tw_im.len(),
            plan.base_tw_re.as_ptr(),
            plan.base_tw_re.len(),
            plan.base_tw_im.as_ptr(),
            plan.base_tw_im.len(),
            plan.inverse,
        );
    }
}

#[inline]
pub fn opt_fft_f32_batch(plan: &OptPlanF32, fin: &[Cpx32], fout: &mut [Cpx32], frames: usize) {
    unsafe {
        kf_rattle_opt_fft_f32_batch(
            fin.as_ptr(),
            fin.len(),
            fout.as_mut_ptr(),
            fout.len(),
            frames,
            plan.nfft,
            plan.perm.as_ptr(),
            plan.perm.len(),
            plan.stage_p.as_ptr(),
            plan.stage_p.len(),
            plan.stage_m.as_ptr(),
            plan.stage_m.len(),
            plan.stage_fstride.as_ptr(),
            plan.stage_fstride.len(),
            plan.stage_tw_off.as_ptr(),
            plan.stage_tw_off.len(),
            plan.stage_tw_re.as_ptr(),
            plan.stage_tw_re.len(),
            plan.stage_tw_im.as_ptr(),
            plan.stage_tw_im.len(),
            plan.base_tw_re.as_ptr(),
            plan.base_tw_re.len(),
            plan.base_tw_im.as_ptr(),
            plan.base_tw_im.len(),
            plan.inverse,
        );
    }
}

#[inline]
pub fn opt_fftr_forward(
    plan: &OptPlanF32,
    timedata: &[f32],
    freqdata: &mut [Cpx32],
    super_tw_re: &[f32],
    super_tw_im: &[f32],
) {
    unsafe {
        kf_rattle_opt_fftr_forward(
            timedata.as_ptr(),
            timedata.len(),
            freqdata.as_mut_ptr(),
            freqdata.len(),
            plan.perm.as_ptr(),
            plan.perm.len(),
            plan.stage_p.as_ptr(),
            plan.stage_p.len(),
            plan.stage_m.as_ptr(),
            plan.stage_m.len(),
            plan.stage_fstride.as_ptr(),
            plan.stage_fstride.len(),
            plan.stage_tw_off.as_ptr(),
            plan.stage_tw_off.len(),
            plan.stage_tw_re.as_ptr(),
            plan.stage_tw_re.len(),
            plan.stage_tw_im.as_ptr(),
            plan.stage_tw_im.len(),
            plan.base_tw_re.as_ptr(),
            plan.base_tw_re.len(),
            plan.base_tw_im.as_ptr(),
            plan.base_tw_im.len(),
            super_tw_re.as_ptr(),
            super_tw_re.len(),
            super_tw_im.as_ptr(),
            super_tw_im.len(),
        );
    }
}

#[inline]
pub fn opt_fftr_inverse(
    plan: &OptPlanF32,
    freqdata: &[Cpx32],
    timedata: &mut [f32],
    super_tw_re: &[f32],
    super_tw_im: &[f32],
) {
    unsafe {
        kf_rattle_opt_fftr_inverse(
            freqdata.as_ptr(),
            freqdata.len(),
            timedata.as_mut_ptr(),
            timedata.len(),
            plan.perm.as_ptr(),
            plan.perm.len(),
            plan.stage_p.as_ptr(),
            plan.stage_p.len(),
            plan.stage_m.as_ptr(),
            plan.stage_m.len(),
            plan.stage_fstride.as_ptr(),
            plan.stage_fstride.len(),
            plan.stage_tw_off.as_ptr(),
            plan.stage_tw_off.len(),
            plan.stage_tw_re.as_ptr(),
            plan.stage_tw_re.len(),
            plan.stage_tw_im.as_ptr(),
            plan.stage_tw_im.len(),
            plan.base_tw_re.as_ptr(),
            plan.base_tw_re.len(),
            plan.base_tw_im.as_ptr(),
            plan.base_tw_im.len(),
            super_tw_re.as_ptr(),
            super_tw_re.len(),
            super_tw_im.as_ptr(),
            super_tw_im.len(),
        );
    }
}

#[inline]
pub fn opt_fft_2d_f32(plan0: &OptPlanF32, plan1: &OptPlanF32, fin: &[Cpx32], fout: &mut [Cpx32]) {
    unsafe {
        kf_rattle_opt_fft_2d_f32(
            fin.as_ptr(),
            fin.len(),
            fout.as_mut_ptr(),
            fout.len(),
            plan0.nfft,
            plan1.nfft,
            plan0.perm.as_ptr(),
            plan0.perm.len(),
            plan0.stage_p.as_ptr(),
            plan0.stage_p.len(),
            plan0.stage_m.as_ptr(),
            plan0.stage_m.len(),
            plan0.stage_fstride.as_ptr(),
            plan0.stage_fstride.len(),
            plan0.stage_tw_off.as_ptr(),
            plan0.stage_tw_off.len(),
            plan0.stage_tw_re.as_ptr(),
            plan0.stage_tw_re.len(),
            plan0.stage_tw_im.as_ptr(),
            plan0.stage_tw_im.len(),
            plan0.base_tw_re.as_ptr(),
            plan0.base_tw_re.len(),
            plan0.base_tw_im.as_ptr(),
            plan0.base_tw_im.len(),
            plan1.perm.as_ptr(),
            plan1.perm.len(),
            plan1.stage_p.as_ptr(),
            plan1.stage_p.len(),
            plan1.stage_m.as_ptr(),
            plan1.stage_m.len(),
            plan1.stage_fstride.as_ptr(),
            plan1.stage_fstride.len(),
            plan1.stage_tw_off.as_ptr(),
            plan1.stage_tw_off.len(),
            plan1.stage_tw_re.as_ptr(),
            plan1.stage_tw_re.len(),
            plan1.stage_tw_im.as_ptr(),
            plan1.stage_tw_im.len(),
            plan1.base_tw_re.as_ptr(),
            plan1.base_tw_re.len(),
            plan1.base_tw_im.as_ptr(),
            plan1.base_tw_im.len(),
            plan0.inverse,
        );
    }
}

#[inline]
pub fn opt_fft_q15(plan: &OptPlanQ15, fin: &[Cpx16], fout: &mut [Cpx16]) {
    unsafe {
        kf_rattle_opt_fft_q15(
            fin.as_ptr(),
            fin.len(),
            fout.as_mut_ptr(),
            fout.len(),
            plan.perm.as_ptr(),
            plan.perm.len(),
            plan.stage_p.as_ptr(),
            plan.stage_p.len(),
            plan.stage_m.as_ptr(),
            plan.stage_m.len(),
            plan.stage_fstride.as_ptr(),
            plan.stage_fstride.len(),
            plan.stage_tw_off.as_ptr(),
            plan.stage_tw_off.len(),
            plan.stage_tw_re.as_ptr(),
            plan.stage_tw_re.len(),
            plan.stage_tw_im.as_ptr(),
            plan.stage_tw_im.len(),
            plan.base_tw_re.as_ptr(),
            plan.base_tw_re.len(),
            plan.base_tw_im.as_ptr(),
            plan.base_tw_im.len(),
            plan.inverse,
        );
    }
}
