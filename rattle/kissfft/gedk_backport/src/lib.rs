//! Pure-Rust GEDK port of `mborgerding/kissfft`.
//!
//! Covers mixed-radix complex f32 FFT (`bfly2`, `bfly3`, `bfly4`, `bfly5`, `bfly_generic`),
//! real Hermitian FFT (`fftr`/`fftri`), multi-dimensional FFT (`fftnd`), and Q15 fixed-point
//! (`i16`) complex FFT.

pub mod complex_f32;
pub mod fftnd_f32;
pub mod plan_opt;
pub mod q15;
#[cfg(feature = "rattle")]
pub mod rattle;
pub mod real_f32;

pub use complex_f32::{Cpx32, FftPlanF32, kiss_fft_next_fast_size};
pub use fftnd_f32::FftNdPlanF32;
pub use q15::{Cpx16, FftPlanQ15};
pub use real_f32::FftrPlanF32;

/// Touch the pinned `gedk` dependency so the headless workspace verifies linkage.
pub fn gedk_app_anchor() -> gedk::Size {
    gedk::Size::new(gedk::Pixels(0.0), gedk::Pixels(0.0))
}
