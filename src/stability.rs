//! Stability analysis: CFL condition, A-stability checks

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CFLResult {
    pub cfl_number: f64,
    pub stable: bool,
    pub max_dt: f64,
}

pub fn cfl_check(c: f64, dx: f64, dt: f64) -> CFLResult {
    let cfl = c * dt / dx;
    CFLResult { cfl_number: cfl, stable: cfl <= 1.0, max_dt: dx / c }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffusionStabilityResult {
    pub stable: bool,
    pub stability_parameter: f64,
    pub max_dt: f64,
}

pub fn diffusion_stability(alpha: f64, dx: f64, dt: f64) -> DiffusionStabilityResult {
    let r = alpha * dt / (dx * dx);
    DiffusionStabilityResult { stable: r <= 0.5, stability_parameter: r, max_dt: dx * dx / (2.0 * alpha) }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AStabilityResult {
    pub method: String,
    pub a_stable: bool,
    pub stability_function: String,
}

pub fn check_a_stability(method: &str) -> AStabilityResult {
    match method {
        "euler" => AStabilityResult { method: "Forward Euler".into(), a_stable: false, stability_function: "|1+z|<=1".into() },
        "backward_euler" => AStabilityResult { method: "Backward Euler".into(), a_stable: true, stability_function: "|1/(1-z)|<=1".into() },
        "trapezoid" | "crank_nicolson" => AStabilityResult { method: "Crank-Nicolson".into(), a_stable: true, stability_function: "|(1+z/2)/(1-z/2)|<=1".into() },
        "rk4" => AStabilityResult { method: "RK4".into(), a_stable: false, stability_function: "|1+z+z²/2+z³/6+z⁴/24|<=1".into() },
        "midpoint" => AStabilityResult { method: "Midpoint".into(), a_stable: false, stability_function: "|1+z+z²/2|<=1".into() },
        _ => AStabilityResult { method: method.into(), a_stable: false, stability_function: "Unknown".into() },
    }
}

pub fn euler_stability_boundary(n_points: usize) -> Vec<(f64, f64)> {
    (0..n_points).map(|i| {
        let theta = 2.0 * std::f64::consts::PI * i as f64 / n_points as f64;
        (theta.cos() - 1.0, theta.sin())
    }).collect()
}

pub fn is_stable_at(method: &str, zr: f64, zi: f64) -> bool {
    let z = num_complex::Complex64::new(zr, zi);
    let amp = match method {
        "euler" => 1.0 + z,
        "backward_euler" => 1.0 / (1.0 - z),
        "trapezoid" | "crank_nicolson" => (1.0 + z / 2.0) / (1.0 - z / 2.0),
        "rk4" => 1.0 + z + z*z/2.0 + z*z*z/6.0 + z*z*z*z/24.0,
        "midpoint" => 1.0 + z + z*z/2.0,
        _ => return false,
    };
    amp.norm() <= 1.0 + 1e-10
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cfl_stable() { let r = cfl_check(1.0, 0.1, 0.05); assert!(r.stable); assert!((r.cfl_number - 0.5).abs() < 1e-10); }

    #[test]
    fn test_cfl_unstable() { assert!(!cfl_check(1.0, 0.1, 0.2).stable); }

    #[test]
    fn test_cfl_max_dt() { let r = cfl_check(2.0, 0.1, 0.05); assert!((r.max_dt - 0.05).abs() < 1e-10); }

    #[test]
    fn test_diffusion_stable() { assert!(diffusion_stability(0.01, 0.1, 0.1).stable); }

    #[test]
    fn test_diffusion_unstable() { assert!(!diffusion_stability(0.1, 0.1, 1.0).stable); }

    #[test]
    fn test_a_stability_euler() { assert!(!check_a_stability("euler").a_stable); }

    #[test]
    fn test_a_stability_backward_euler() { assert!(check_a_stability("backward_euler").a_stable); }

    #[test]
    fn test_a_stability_rk4() { assert!(!check_a_stability("rk4").a_stable); }

    #[test]
    fn test_a_stability_cn() { assert!(check_a_stability("crank_nicolson").a_stable); }

    #[test]
    fn test_euler_boundary() {
        let pts = euler_stability_boundary(100);
        for (x, y) in &pts { assert!((((x+1.0).powi(2) + y.powi(2)).sqrt() - 1.0).abs() < 1e-10); }
    }

    #[test]
    fn test_stable_euler_neg() { assert!(is_stable_at("euler", -0.5, 0.0)); }

    #[test]
    fn test_stable_euler_far() { assert!(!is_stable_at("euler", -3.0, 0.0)); }

    #[test]
    fn test_stable_backward_far() { assert!(is_stable_at("backward_euler", -100.0, 0.0)); }
}
