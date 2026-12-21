use kissfft_gedk::{
    Cpx16, Cpx32, FftNdPlanF32, FftPlanF32, FftPlanQ15, FftrPlanF32, gedk_app_anchor,
};
use std::fs;
use std::path::PathBuf;

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn read_cpx32(rel: &str) -> Vec<Cpx32> {
    let bytes = fs::read(oracle_dir().join(rel)).expect("read oracle cpx32");
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .chunks_exact(8)
        .map(|c| Cpx32 {
            r: f32::from_le_bytes(c[0..4].try_into().unwrap()),
            i: f32::from_le_bytes(c[4..8].try_into().unwrap()),
        })
        .collect()
}

fn read_f32(rel: &str) -> Vec<f32> {
    let bytes = fs::read(oracle_dir().join(rel)).expect("read oracle f32");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_cpx16(rel: &str) -> Vec<Cpx16> {
    let bytes = fs::read(oracle_dir().join(rel)).expect("read oracle cpx16");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| Cpx16 {
            r: i16::from_le_bytes(c[0..2].try_into().unwrap()),
            i: i16::from_le_bytes(c[2..4].try_into().unwrap()),
        })
        .collect()
}

fn assert_cpx32_match(name: &str, got: &[Cpx32], exp: &[Cpx32]) {
    assert_eq!(got.len(), exp.len(), "{name}: len mismatch");
    let mut max_abs = 0.0f32;
    let mut max_ulp = 0u32;
    for (idx, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
        assert!(
            g.r.is_finite() && g.i.is_finite(),
            "{name}[{idx}] non-finite"
        );
        let dr = (g.r - e.r).abs();
        let di = (g.i - e.i).abs();
        max_abs = max_abs.max(dr).max(di);
        if g.r.to_bits() != e.r.to_bits() {
            let ur = (g.r.to_bits() as i64 - e.r.to_bits() as i64).unsigned_abs() as u32;
            max_ulp = max_ulp.max(ur);
        }
        if g.i.to_bits() != e.i.to_bits() {
            let ui = (g.i.to_bits() as i64 - e.i.to_bits() as i64).unsigned_abs() as u32;
            max_ulp = max_ulp.max(ui);
        }
    }
    assert!(
        max_abs <= 1e-5,
        "{name}: max_abs={max_abs:e} (max_ulp={max_ulp}) exceeded 1e-5"
    );
}

fn assert_f32_match(name: &str, got: &[f32], exp: &[f32]) {
    assert_eq!(got.len(), exp.len(), "{name}: len mismatch");
    let mut max_abs = 0.0f32;
    for (idx, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        assert!(g.is_finite(), "{name}[{idx}] non-finite");
        max_abs = max_abs.max((g - e).abs());
    }
    assert!(max_abs <= 1e-5, "{name}: max_abs={max_abs:e} exceeded 1e-5");
}

fn assert_cpx16_exact(name: &str, got: &[Cpx16], exp: &[Cpx16]) {
    assert_eq!(got.len(), exp.len(), "{name}: len mismatch");
    for (idx, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
        assert_eq!(
            g, e,
            "{name}[{idx}]: Q15 Regime A mismatch got={g:?} exp={e:?}"
        );
    }
}

#[test]
fn all_14_oracle_fixtures_match() {
    let _ = gedk_app_anchor();

    // 1-8: Complex f32 cases
    let cpx_cases: &[(&str, usize, bool)] = &[
        ("cpx_pow2_256_fwd", 256, false),
        ("cpx_pow2_256_inv", 256, true),
        ("cpx_mixed_360_fwd", 360, false),
        ("cpx_mixed_360_inv", 360, true),
        ("cpx_generic_210_fwd", 210, false),
        ("cpx_impulse_120", 120, false),
        ("cpx_silence_120", 120, false),
        ("cpx_extreme_120", 120, false),
    ];
    for &(name, n, inv) in cpx_cases {
        let inp = read_cpx32(&format!("inputs/{name}.cpx32.bin"));
        let exp = read_cpx32(&format!("golden/{name}.cpx32.bin"));
        assert_eq!(inp.len(), n);
        let plan = FftPlanF32::new(n, inv);
        let mut out = vec![Cpx32::default(); n];
        plan.process(&inp, &mut out);
        assert_cpx32_match(name, &out, &exp);
    }

    // 9-10: Real f32 cases (fwd + inv)
    for &(name, n) in &[("real_256", 256usize), ("real_360", 360usize)] {
        let inp = read_f32(&format!("inputs/{name}.f32.bin"));
        let exp_fwd = read_cpx32(&format!("golden/{name}_fwd.cpx32.bin"));
        let exp_inv = read_f32(&format!("golden/{name}_inv.f32.bin"));
        let plan_fwd = FftrPlanF32::new(n, false);
        let plan_inv = FftrPlanF32::new(n, true);
        let mut freq = vec![Cpx32::default(); n / 2 + 1];
        let mut recon = vec![0.0f32; n];
        plan_fwd.forward(&inp, &mut freq);
        plan_inv.inverse(&freq, &mut recon);
        assert_cpx32_match(&format!("{name}_fwd"), &freq, &exp_fwd);
        assert_f32_match(&format!("{name}_inv"), &recon, &exp_inv);
    }

    // 11: 2D complex f32 (16 x 24)
    {
        let inp = read_cpx32("inputs/cpx_2d_16x24.cpx32.bin");
        let exp = read_cpx32("golden/cpx_2d_16x24.cpx32.bin");
        let plan = FftNdPlanF32::new(&[16, 24], false);
        let mut out = vec![Cpx32::default(); 16 * 24];
        plan.process(&inp, &mut out);
        assert_cpx32_match("cpx_2d_16x24", &out, &exp);
    }

    // 12: Batched 64 x 1024 complex f32
    {
        let inp = read_cpx32("inputs/cpx_batch_64x1024.cpx32.bin");
        let exp = read_cpx32("golden/cpx_batch_64x1024.cpx32.bin");
        let plan = FftPlanF32::new(1024, false);
        let mut out = vec![Cpx32::default(); 64 * 1024];
        for f in 0..64 {
            plan.process(
                &inp[f * 1024..(f + 1) * 1024],
                &mut out[f * 1024..(f + 1) * 1024],
            );
        }
        assert_cpx32_match("cpx_batch_64x1024", &out, &exp);
    }

    // 13-14: Q15 fixed-point complex (exact 0 LSB!)
    for &(name, n) in &[
        ("q15_pow2_256_fwd", 256usize),
        ("q15_mixed_360_fwd", 360usize),
    ] {
        let inp = read_cpx16(&format!("inputs/{name}.cpx16.bin"));
        let exp = read_cpx16(&format!("golden/{name}.cpx16.bin"));
        let plan = FftPlanQ15::new(n, false);
        let mut out = vec![Cpx16::default(); n];
        plan.process(&inp, &mut out);
        assert_cpx16_exact(name, &out, &exp);
    }
}
