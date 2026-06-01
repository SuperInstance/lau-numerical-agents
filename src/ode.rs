//! ODE solvers: Euler, Midpoint, RK4, Adaptive RK45

use nalgebra::DVector;
use serde::{Deserialize, Serialize};

pub type OdeFn = Box<dyn Fn(f64, &DVector<f64>) -> DVector<f64>>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OdeResult {
    pub ts: Vec<f64>,
    pub ys: Vec<DVector<f64>>,
}

pub fn euler(f: &dyn Fn(f64, &DVector<f64>) -> DVector<f64>, t0: f64, tf: f64, y0: &DVector<f64>, dt: f64) -> OdeResult {
    let mut ts = vec![t0];
    let mut ys = vec![y0.clone()];
    let mut t = t0;
    let mut y = y0.clone();
    while t < tf {
        let h = dt.min(tf - t);
        let dy = f(t, &y);
        y = y + h * dy;
        t += h;
        ts.push(t);
        ys.push(y.clone());
    }
    OdeResult { ts, ys }
}

pub fn midpoint(f: &dyn Fn(f64, &DVector<f64>) -> DVector<f64>, t0: f64, tf: f64, y0: &DVector<f64>, dt: f64) -> OdeResult {
    let mut ts = vec![t0];
    let mut ys = vec![y0.clone()];
    let mut t = t0;
    let mut y = y0.clone();
    while t < tf {
        let h = dt.min(tf - t);
        let k1 = f(t, &y);
        let y_mid = &y + 0.5 * h * &k1;
        let k2 = f(t + 0.5 * h, &y_mid);
        y = y + h * k2;
        t += h;
        ts.push(t);
        ys.push(y.clone());
    }
    OdeResult { ts, ys }
}

pub fn rk4(f: &dyn Fn(f64, &DVector<f64>) -> DVector<f64>, t0: f64, tf: f64, y0: &DVector<f64>, dt: f64) -> OdeResult {
    let mut ts = vec![t0];
    let mut ys = vec![y0.clone()];
    let mut t = t0;
    let mut y = y0.clone();
    while t < tf {
        let h = dt.min(tf - t);
        let k1 = f(t, &y);
        let k2 = f(t + 0.5 * h, &(&y + 0.5 * h * &k1));
        let k3 = f(t + 0.5 * h, &(&y + 0.5 * h * &k2));
        let k4 = f(t + h, &(&y + h * &k3));
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        t += h;
        ts.push(t);
        ys.push(y.clone());
    }
    OdeResult { ts, ys }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptiveResult {
    pub ts: Vec<f64>,
    pub ys: Vec<DVector<f64>>,
    pub steps: usize,
    pub rejected: usize,
}

pub fn rk45_adaptive(f: &dyn Fn(f64, &DVector<f64>) -> DVector<f64>, t0: f64, tf: f64, y0: &DVector<f64>, mut dt: f64, tol: f64) -> AdaptiveResult {
    let mut ts = vec![t0];
    let mut ys = vec![y0.clone()];
    let mut t = t0;
    let mut y = y0.clone();
    let mut steps = 0;
    let mut rejected = 0;

    // Dormand-Prince coefficients (simplified subset)
    let a21 = 1.0 / 5.0;
    let a31 = 3.0 / 40.0; let a32 = 9.0 / 40.0;
    let a41 = 44.0 / 45.0; let a42 = -56.0 / 15.0; let a43 = 32.0 / 9.0;
    let a51 = 1932.0 / 2197.0; let a52 = -7200.0 / 2197.0; let a53 = 7296.0 / 2197.0;

    // 4th and 5th order weights for error estimation
    let b4 = [25.0 / 216.0, 0.0, 1408.0 / 2565.0, 2197.0 / 4104.0, -1.0 / 5.0];
    let b5 = [16.0 / 135.0, 0.0, 6656.0 / 12825.0, 28561.0 / 56430.0, -9.0 / 50.0, 2.0 / 55.0];

    while t < tf {
        let h = dt.min(tf - t);
        if h < 1e-15 { break; }

        let k1 = f(t, &y);
        let k2 = f(t + a21 * h, &(&y + h * a21 * &k1));
        let k3 = f(t + 0.3 * h, &(&y + h * (a31 * &k1 + a32 * &k2)));
        let k4 = f(t + 0.8 * h, &(&y + h * (a41 * &k1 + a42 * &k2 + a43 * &k3)));
        let k5 = f(t + h, &(&y + h * (a51 * &k1 + a52 * &k2 + a53 * &k3 + (-11.0 / 54.0) * &k4)));
        let k6 = f(t + h, &(&y + h * (1631.0 / 55296.0 * &k1 + 175.0 / 512.0 * &k2
            + 575.0 / 13824.0 * &k3 + 44275.0 / 110592.0 * &k4 + 253.0 / 4096.0 * &k5)));

        let y4 = &y + h * (b4[0] * &k1 + b4[2] * &k3 + b4[3] * &k4 + b4[4] * &k5);
        let y5 = &y + h * (b5[0] * &k1 + b5[2] * &k3 + b5[3] * &k4 + b5[4] * &k5 + b5[5] * &k6);

        let err = (&y5 - &y4).norm();

        if err < tol || h <= 1e-14 {
            y = y5;
            t += h;
            ts.push(t);
            ys.push(y.clone());
            steps += 1;
        } else {
            rejected += 1;
        }

        if err > 1e-15 {
            let factor = (tol / err).sqrt().min(2.0);
            dt = (h * factor).max(1e-15);
        } else {
            dt = (h * 2.0).min(tf - t);
        }
    }
    AdaptiveResult { ts, ys, steps, rejected }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::dvector;

    fn linear_ode(_t: f64, y: &DVector<f64>) -> DVector<f64> { dvector![-y[0]] }

    #[test]
    fn test_euler_linear() {
        let r = euler(&linear_ode, 0.0, 1.0, &dvector![1.0], 0.001);
        assert_relative_eq!(r.ys.last().unwrap()[0], (-1.0_f64).exp(), epsilon = 0.01);
    }

    #[test]
    fn test_midpoint_linear() {
        let r = midpoint(&linear_ode, 0.0, 1.0, &dvector![1.0], 0.01);
        assert_relative_eq!(r.ys.last().unwrap()[0], (-1.0_f64).exp(), epsilon = 1e-4);
    }

    #[test]
    fn test_rk4_linear() {
        let r = rk4(&linear_ode, 0.0, 1.0, &dvector![1.0], 0.1);
        assert_relative_eq!(r.ys.last().unwrap()[0], (-1.0_f64).exp(), epsilon = 1e-6);
    }

    #[test]
    fn test_rk4_accuracy_vs_euler() {
        let e = euler(&linear_ode, 0.0, 1.0, &dvector![1.0], 0.1);
        let r = rk4(&linear_ode, 0.0, 1.0, &dvector![1.0], 0.1);
        let exact = (-1.0_f64).exp();
        assert!((r.ys.last().unwrap()[0] - exact).abs() < (e.ys.last().unwrap()[0] - exact).abs());
    }

    #[test]
    fn test_rk4_quadratic() {
        let r = rk4(&|t, _| dvector![2.0 * t], 0.0, 2.0, &dvector![0.0], 0.1);
        assert_relative_eq!(r.ys.last().unwrap()[0], 4.0, epsilon = 1e-10);
    }

    #[test]
    fn test_adaptive_converges() {
        let r = rk45_adaptive(&linear_ode, 0.0, 1.0, &dvector![1.0], 0.1, 1e-6);
        assert_relative_eq!(r.ys.last().unwrap()[0], (-1.0_f64).exp(), epsilon = 1e-3);
        assert!(r.steps > 0);
    }

    #[test]
    fn test_adaptive_fewer_points() {
        let a = rk45_adaptive(&linear_ode, 0.0, 1.0, &dvector![1.0], 0.1, 1e-6);
        let f = rk4(&linear_ode, 0.0, 1.0, &dvector![1.0], 0.001);
        assert!(a.ts.len() < f.ts.len());
    }

    #[test]
    fn test_midpoint_second_order_exact() {
        let r = midpoint(&|t, _| dvector![2.0 * t], 0.0, 2.0, &dvector![0.0], 0.1);
        assert_relative_eq!(r.ys.last().unwrap()[0], 4.0, epsilon = 1e-8);
    }

    #[test]
    fn test_euler_system_2d() {
        let r = euler(&|_, y| dvector![y[1], -y[0]], 0.0, 0.1, &dvector![1.0, 0.0], 0.001);
        assert_relative_eq!(r.ys.last().unwrap()[0], 0.1_f64.cos(), epsilon = 0.001);
    }
}
