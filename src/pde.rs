//! PDE solvers: finite differences for heat, wave, and Laplace equations

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PdeResult {
    pub grid: DMatrix<f64>,
    pub nx: usize,
    pub ny: usize,
}

pub fn heat_1d<IC: Fn(f64) -> f64>(
    nx: usize, nt: usize, l: f64, t_final: f64, alpha: f64, left_bc: f64, right_bc: f64, ic: IC,
) -> DVector<f64> {
    let dx = l / nx as f64;
    let dt = t_final / nt as f64;
    let r = alpha * dt / (dx * dx);
    let mut u = DVector::from_fn(nx + 1, |i, _| {
        if i == 0 { left_bc } else if i == nx { right_bc } else { ic(i as f64 * dx) }
    });
    for _ in 0..nt {
        let mut u_new = u.clone();
        for i in 1..nx {
            u_new[i] = u[i] + r * (u[i + 1] - 2.0 * u[i] + u[i - 1]);
        }
        u_new[0] = left_bc;
        u_new[nx] = right_bc;
        u = u_new;
    }
    u
}

pub fn laplace_2d<B: Fn(usize, usize, usize, usize) -> f64>(
    nx: usize, ny: usize, max_iter: usize, tol: f64, boundary: B,
) -> PdeResult {
    let mut grid = DMatrix::from_fn(ny, nx, |i, j| boundary(i, j, ny - 1, nx - 1));
    for _ in 0..max_iter {
        let mut max_diff = 0.0_f64;
        let old = grid.clone();
        for i in 1..ny - 1 {
            for j in 1..nx - 1 {
                let val = (old[(i - 1, j)] + old[(i + 1, j)] + old[(i, j - 1)] + old[(i, j + 1)]) / 4.0;
                let diff = (val - old[(i, j)]).abs();
                if diff > max_diff { max_diff = diff; }
                grid[(i, j)] = val;
            }
        }
        if max_diff < tol { break; }
    }
    PdeResult { grid, nx, ny }
}

pub fn wave_1d<IC: Fn(f64) -> f64, VEL: Fn(f64) -> f64>(
    nx: usize, nt: usize, l: f64, t_final: f64, c: f64, ic: IC, vel: VEL, left_bc: f64, right_bc: f64,
) -> DVector<f64> {
    let dx = l / nx as f64;
    let dt = t_final / nt as f64;
    let r2 = (c * dt / dx).powi(2);

    let mut u_prev = DVector::from_fn(nx + 1, |i, _| {
        if i == 0 { left_bc } else if i == nx { right_bc } else { ic(i as f64 * dx) }
    });
    let mut u_curr = DVector::zeros(nx + 1);
    u_curr[0] = left_bc;
    u_curr[nx] = right_bc;
    for i in 1..nx {
        let x = i as f64 * dx;
        u_curr[i] = u_prev[i] + dt * vel(x) + r2 / 2.0 * (u_prev[i + 1] - 2.0 * u_prev[i] + u_prev[i - 1]);
    }
    for _ in 1..nt {
        let mut u_next = DVector::zeros(nx + 1);
        u_next[0] = left_bc;
        u_next[nx] = right_bc;
        for i in 1..nx {
            u_next[i] = 2.0 * u_curr[i] - u_prev[i] + r2 * (u_curr[i + 1] - 2.0 * u_curr[i] + u_curr[i - 1]);
        }
        u_prev = u_curr;
        u_curr = u_next;
    }
    u_curr
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_heat_steady_state() {
        let r = heat_1d(20, 20000, 1.0, 5.0, 0.1, 0.0, 1.0, |_x| 0.0);
        assert_relative_eq!(r[10], 0.5, epsilon = 0.05);
    }

    #[test]
    fn test_heat_boundary() {
        let r = heat_1d(10, 100, 1.0, 0.1, 0.01, 0.0, 1.0, |_| 0.5);
        assert_relative_eq!(r[0], 0.0);
        assert_relative_eq!(r[10], 1.0);
    }

    #[test]
    fn test_laplace_homogeneous() {
        let r = laplace_2d(10, 10, 1000, 1e-10, |_, _, _, _| 0.0);
        for i in 0..10 { for j in 0..10 { assert_relative_eq!(r.grid[(i, j)], 0.0, epsilon = 1e-8); } }
    }

    #[test]
    fn test_laplace_converges() {
        let r = laplace_2d(5, 5, 10000, 1e-10, |_i, j, _ny, nx| if j == nx { 1.0 } else { 0.0 });
        for i in 1..4 { for j in 1..4 { assert!(r.grid[(i, j)] >= 0.0 && r.grid[(i, j)] <= 1.0); } }
    }

    #[test]
    fn test_wave_zero() {
        let r = wave_1d(10, 100, 1.0, 0.5, 1.0, |_| 0.0, |_| 0.0, 0.0, 0.0);
        for i in 0..=10 { assert_relative_eq!(r[i], 0.0, epsilon = 1e-10); }
    }

    #[test]
    fn test_wave_boundary() {
        let r = wave_1d(20, 200, 1.0, 1.0, 1.0, |_| 1.0, |_| 0.0, 0.0, 0.0);
        assert_relative_eq!(r[0], 0.0);
        assert_relative_eq!(r[20], 0.0);
    }

    #[test]
    fn test_heat_preserves_max() {
        let r = heat_1d(20, 100, 1.0, 0.5, 0.01, 0.0, 0.0, |_| 1.0);
        assert!(r.iter().cloned().fold(0.0_f64, f64::max) <= 1.0 + 1e-10);
    }
}
