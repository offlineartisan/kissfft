//! C ABI staticlib wrapper exposing the pure-Rust Bucket-A backport in
//! `kissfft_gedk` (`FftrPlanF32`, zero `unsafe` in DSP kernels, zero Rattle dep).

use kissfft_gedk::complex_f32::Cpx32;
use kissfft_gedk::real_f32::FftrPlanF32;
use std::slice;

#[unsafe(no_mangle)]
pub extern "C" fn kissfft_bp_fftr_new(nfft: i32, inverse: i32) -> *mut FftrPlanF32 {
    if nfft < 2 || (nfft & 1) != 0 {
        return std::ptr::null_mut();
    }
    let plan = FftrPlanF32::new(nfft as usize, inverse != 0);
    Box::into_raw(Box::new(plan))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kissfft_bp_fftr_free(ptr: *mut FftrPlanF32) {
    if !ptr.is_null() {
        drop(unsafe { Box::from_raw(ptr) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kissfft_bp_fftr_forward(
    plan: *const FftrPlanF32,
    timedata: *const f32,
    freqdata: *mut Cpx32,
) {
    let plan = unsafe { &*plan };
    let td = unsafe { slice::from_raw_parts(timedata, plan.nfft) };
    let fd = unsafe { slice::from_raw_parts_mut(freqdata, plan.ncfft + 1) };
    plan.forward(td, fd);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kissfft_bp_fftr_inverse(
    plan: *const FftrPlanF32,
    freqdata: *const Cpx32,
    timedata: *mut f32,
) {
    let plan = unsafe { &*plan };
    let fd = unsafe { slice::from_raw_parts(freqdata, plan.ncfft + 1) };
    let td = unsafe { slice::from_raw_parts_mut(timedata, plan.nfft) };
    plan.inverse(fd, td);
}
