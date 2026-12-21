//! Multi-dimensional complex `f32` FFT ported from `kiss_fftnd.c`.

use crate::complex_f32::{Cpx32, FftPlanF32};

#[derive(Clone, Debug)]
pub struct FftNdPlanF32 {
    pub dims: Vec<usize>,
    pub dimprod: usize,
    pub states: Vec<FftPlanF32>,
}

impl FftNdPlanF32 {
    pub fn new(dims: &[usize], inverse: bool) -> Self {
        let mut dimprod = 1usize;
        let mut states = Vec::with_capacity(dims.len());
        for &d in dims {
            assert!(d > 0, "dimension must be positive");
            dimprod = dimprod.checked_mul(d).expect("dimprod overflow");
            states.push(FftPlanF32::new(d, inverse));
        }
        Self {
            dims: dims.to_vec(),
            dimprod,
            states,
        }
    }

    pub fn process(&self, fin: &[Cpx32], fout: &mut [Cpx32]) {
        assert_eq!(fin.len(), self.dimprod);
        assert_eq!(fout.len(), self.dimprod);

        if self.dims.is_empty() {
            fout[0] = fin[0];
            return;
        }

        #[cfg(feature = "rattle")]
        if crate::rattle::Kernel::use_opt() && self.dims.len() == 2 && self.dimprod <= 1024 {
            crate::rattle::opt_fft_2d_f32(&self.states[0].opt, &self.states[1].opt, fin, fout);
            return;
        }
        #[cfg(feature = "rattle")]
        let use_baseline_rattle = crate::rattle::Kernel::use_bfly_f32();
        #[cfg(not(feature = "rattle"))]
        let use_baseline_rattle = false;
        if !use_baseline_rattle
            && self.dims.len() == 2
            && self.dimprod <= crate::plan_opt::MAX_STACK_N
            && crate::plan_opt::can_use_fast_f32(&self.states[0].opt)
            && crate::plan_opt::can_use_fast_f32(&self.states[1].opt)
        {
            crate::plan_opt::fast_fft_2d_f32(&self.states[0].opt, &self.states[1].opt, fin, fout);
            return;
        }

        let mut tmpbuf = vec![Cpx32::default(); self.dimprod];
        let ndims = self.dims.len();

        // Match kiss_fftnd.c ping-pong buffer selection so final stage writes into `fout`.
        let mut write_to_fout = (ndims & 1) == 1;
        for k in 0..ndims {
            let curdim = self.dims[k];
            let stride = self.dimprod / curdim;
            let plan = &self.states[k];

            if k == 0 {
                if write_to_fout {
                    for i in 0..stride {
                        plan.process_stride(
                            &fin[i..],
                            &mut fout[i * curdim..(i + 1) * curdim],
                            stride,
                        );
                    }
                } else {
                    for i in 0..stride {
                        plan.process_stride(
                            &fin[i..],
                            &mut tmpbuf[i * curdim..(i + 1) * curdim],
                            stride,
                        );
                    }
                }
            } else if write_to_fout {
                for i in 0..stride {
                    plan.process_stride(
                        &tmpbuf[i..],
                        &mut fout[i * curdim..(i + 1) * curdim],
                        stride,
                    );
                }
            } else {
                for i in 0..stride {
                    plan.process_stride(
                        &fout[i..],
                        &mut tmpbuf[i * curdim..(i + 1) * curdim],
                        stride,
                    );
                }
            }
            write_to_fout = !write_to_fout;
        }
    }
}
