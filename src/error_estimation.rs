//! Error estimation: Richardson extrapolation, error bounds, convergence order

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RichardsonResult {
    pub coarse: f64,
    pub fine: f64,
    pub extrapolated: f64,
    pub error_estimate: f64,
    pub convergence_order: f64,
}

pub fn richardson_extrapolate(coarse: f64, fine: f64, order: usize) -> RichardsonResult {
    let factor = 2.0_f64.powi(order as i32);
    let extrapolated = (factor * fine - coarse) / (factor - 1.0);
    let err = ((fine - coarse) / (factor - 1.0)).abs();
    RichardsonResult { coarse, fine, extrapolated, error_estimate: err, convergence_order: order as f64 }
}

pub fn estimate_convergence_order(f_h: f64, f_h2: f64, f_h4: f64) -> Option<f64> {
    let denom = (f_h - f_h2).abs();
    if denom < 1e-15 { return None; }
    let ratio = (f_h2 - f_h4).abs() / denom;
    if ratio <= 0.0 { return None; }
    Some(-ratio.log2())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorMetrics {
    pub absolute_error: f64,
    pub relative_error: f64,
    pub significant_digits: f64,
}

pub fn compute_error(approx: f64, exact: f64) -> ErrorMetrics {
    let abs_err = (approx - exact).abs();
    let rel_err = if exact.abs() > 1e-15 { abs_err / exact.abs() } else { f64::INFINITY };
    let sig = if rel_err > 0.0 && rel_err.is_finite() { -rel_err.log10() } else if rel_err == 0.0 { f64::INFINITY } else { 0.0 };
    ErrorMetrics { absolute_error: abs_err, relative_error: rel_err, significant_digits: sig }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConvergenceStudy {
    pub step_sizes: Vec<f64>,
    pub errors: Vec<f64>,
    pub estimated_order: Option<f64>,
}

pub fn convergence_study(step_sizes: &[f64], approximations: &[f64], exact: f64) -> ConvergenceStudy {
    let errors: Vec<f64> = approximations.iter().map(|a| (a - exact).abs()).collect();
    let order = if errors.len() >= 3 { estimate_convergence_order(errors[0], errors[1], errors[2]) } else { None };
    ConvergenceStudy { step_sizes: step_sizes.to_vec(), errors, estimated_order: order }
}

pub fn richardson_integrate(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize, order: usize) -> RichardsonResult {
    let coarse = crate::integration::trapezoid(&f, a, b, n);
    let fine = crate::integration::trapezoid(&f, a, b, 2 * n);
    richardson_extrapolate(coarse, fine, order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_richardson_basic() {
        let r = richardson_extrapolate(1.1, 1.025, 2);
        assert_relative_eq!(r.extrapolated, (4.0 * 1.025 - 1.1) / 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_richardson_improves() {
        let r = richardson_extrapolate(4.0, 1.0, 2);
        assert!(r.extrapolated.abs() < 1.0);
    }

    #[test]
    fn test_conv_order_quadratic() {
        // Errors for h, h/2, h/4 with quadratic convergence: e_h ~ C*h^2
        let o = estimate_convergence_order(4.0, 1.0, 0.25).unwrap();
        assert!((o - 2.0).abs() < 0.5);
    }

    #[test]
    fn test_conv_order_linear() {
        // Errors with linear convergence: e_h ~ C*h
        let o = estimate_convergence_order(4.0, 2.0, 1.0).unwrap();
        assert!((o - 1.0).abs() < 0.5);
    }

    #[test]
    fn test_error_metrics() {
        let m = compute_error(1.01, 1.0);
        assert_relative_eq!(m.absolute_error, 0.01);
        assert_relative_eq!(m.relative_error, 0.01);
        assert!(m.significant_digits > 1.0);
    }

    #[test]
    fn test_error_metrics_exact() { assert_relative_eq!(compute_error(1.0, 1.0).absolute_error, 0.0); }

    #[test]
    fn test_error_zero_exact() {
        let m = compute_error(0.001, 0.0);
        assert_relative_eq!(m.absolute_error, 0.001);
    }

    #[test]
    fn test_conv_study() {
        let s = convergence_study(&[0.1, 0.05, 0.025], &[1.01, 1.0025, 1.000625], 1.0);
        assert_eq!(s.errors.len(), 3);
        assert!(s.estimated_order.is_some());
    }

    #[test]
    fn test_richardson_integrate() {
        let r = richardson_integrate(|x| x * x, 0.0, 1.0, 10, 2);
        assert_relative_eq!(r.extrapolated, 1.0 / 3.0, epsilon = 1e-6);
    }

    #[test]
    fn test_richardson_err() {
        let r = richardson_extrapolate(0.34, 0.334, 2);
        assert!(r.error_estimate < 0.01);
    }

    #[test]
    fn test_conv_order_zero_denom() { assert!(estimate_convergence_order(1.0, 1.0, 1.0).is_none()); }
}
