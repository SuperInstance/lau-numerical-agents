//! Linear solvers: direct and iterative methods (Jacobi, Gauss-Seidel, CG)

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

pub fn solve_direct(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<DVector<f64>> {
    crate::decompositions::lu_solve(a, b)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IterativeResult {
    pub x: DVector<f64>,
    pub iterations: usize,
    pub residual_norm: f64,
    pub converged: bool,
}

pub fn jacobi(a: &DMatrix<f64>, b: &DVector<f64>, max_iter: usize, tol: f64) -> Option<IterativeResult> {
    let n = a.nrows();
    if n != a.ncols() || n != b.nrows() { return None; }
    let mut x = DVector::zeros(n);
    let mut x_new = DVector::zeros(n);

    for iter in 0..max_iter {
        for i in 0..n {
            let sigma: f64 = (0..n).filter(|&j| j != i).map(|j| a[(i, j)] * x[j]).sum();
            if a[(i, i)].abs() < 1e-15 { return None; }
            x_new[i] = (b[i] - sigma) / a[(i, i)];
        }
        let diff = (&x_new - &x).norm();
        x = x_new.clone();
        if diff < tol {
            let residual = (a * &x - b).norm();
            return Some(IterativeResult { x, iterations: iter + 1, residual_norm: residual, converged: true });
        }
    }
    let residual = (a * &x - b).norm();
    Some(IterativeResult { x, iterations: max_iter, residual_norm: residual, converged: false })
}

pub fn gauss_seidel(a: &DMatrix<f64>, b: &DVector<f64>, max_iter: usize, tol: f64) -> Option<IterativeResult> {
    let n = a.nrows();
    if n != a.ncols() || n != b.nrows() { return None; }
    let mut x = DVector::zeros(n);

    for iter in 0..max_iter {
        let x_old = x.clone();
        for i in 0..n {
            let sigma: f64 = (0..n).filter(|&j| j != i).map(|j| a[(i, j)] * x[j]).sum();
            if a[(i, i)].abs() < 1e-15 { return None; }
            x[i] = (b[i] - sigma) / a[(i, i)];
        }
        let diff = (&x - &x_old).norm();
        if diff < tol {
            let residual = (a * &x - b).norm();
            return Some(IterativeResult { x, iterations: iter + 1, residual_norm: residual, converged: true });
        }
    }
    let residual = (a * &x - b).norm();
    Some(IterativeResult { x, iterations: max_iter, residual_norm: residual, converged: false })
}

pub fn conjugate_gradient(a: &DMatrix<f64>, b: &DVector<f64>, max_iter: usize, tol: f64) -> Option<IterativeResult> {
    let n = a.nrows();
    if n != a.ncols() || n != b.nrows() { return None; }
    let mut x = DVector::zeros(n);
    let mut r = b - a * &x;
    let mut p = r.clone();
    let mut rs_old = r.dot(&r);

    for iter in 0..max_iter {
        let ap = a * &p;
        let alpha = rs_old / p.dot(&ap);
        x = x + alpha * &p;
        r = r - alpha * &ap;
        let rs_new = r.dot(&r);
        if rs_new.sqrt() < tol {
            return Some(IterativeResult { x, iterations: iter + 1, residual_norm: r.norm(), converged: true });
        }
        p = &r + (rs_new / rs_old) * &p;
        rs_old = rs_new;
    }
    Some(IterativeResult { x, iterations: max_iter, residual_norm: r.norm(), converged: false })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::{dmatrix, dvector};

    #[test]
    fn test_direct_solve() {
        let a = dmatrix![2.0, 1.0; 5.0, 7.0];
        let b = dvector![11.0, 13.0];
        let x = solve_direct(&a, &b).unwrap();
        assert_relative_eq!(x[0], 7.11111111, epsilon = 1e-4);
        assert_relative_eq!(x[1], -3.22222222, epsilon = 1e-4);
    }

    #[test]
    fn test_jacobi_diagonal() {
        let a = dmatrix![4.0, 0.0; 0.0, 3.0];
        let b = dvector![8.0, 9.0];
        let r = jacobi(&a, &b, 100, 1e-10).unwrap();
        assert!(r.converged);
        assert_relative_eq!(r.x[0], 2.0, epsilon = 1e-8);
        assert_relative_eq!(r.x[1], 3.0, epsilon = 1e-8);
    }

    #[test]
    fn test_jacobi_dominant() {
        let a = dmatrix![4.0, 1.0; 1.0, 3.0];
        let b = dvector![5.0, 4.0];
        let r = jacobi(&a, &b, 1000, 1e-10).unwrap();
        assert!(r.converged);
        assert_relative_eq!(r.x[0], 1.0, epsilon = 1e-6);
        assert_relative_eq!(r.x[1], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_gs_diagonal() {
        let a = dmatrix![5.0, 0.0; 0.0, 4.0];
        let b = dvector![10.0, 12.0];
        let r = gauss_seidel(&a, &b, 100, 1e-10).unwrap();
        assert!(r.converged);
        assert_relative_eq!(r.x[0], 2.0, epsilon = 1e-8);
        assert_relative_eq!(r.x[1], 3.0, epsilon = 1e-8);
    }

    #[test]
    fn test_gs_dominant() {
        let a = dmatrix![4.0, 1.0; 1.0, 3.0];
        let b = dvector![5.0, 4.0];
        let r = gauss_seidel(&a, &b, 1000, 1e-10).unwrap();
        assert!(r.converged);
        assert_relative_eq!(r.x[0], 1.0, epsilon = 1e-6);
        assert_relative_eq!(r.x[1], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_cg_spd() {
        let a = dmatrix![4.0, 1.0; 1.0, 3.0];
        let b = dvector![1.0, 2.0];
        let r = conjugate_gradient(&a, &b, 100, 1e-10).unwrap();
        assert!(r.converged);
        let expected = solve_direct(&a, &b).unwrap();
        assert_relative_eq!(r.x[0], expected[0], epsilon = 1e-8);
        assert_relative_eq!(r.x[1], expected[1], epsilon = 1e-8);
    }

    #[test]
    fn test_cg_larger() {
        let a = dmatrix![4.0, 1.0, 0.0; 1.0, 3.0, 1.0; 0.0, 1.0, 2.0];
        let b = dvector![1.0, 2.0, 3.0];
        let r = conjugate_gradient(&a, &b, 200, 1e-12).unwrap();
        assert!(r.converged);
        let expected = solve_direct(&a, &b).unwrap();
        assert_relative_eq!(r.x[0], expected[0], epsilon = 1e-6);
        assert_relative_eq!(r.x[1], expected[1], epsilon = 1e-6);
        assert_relative_eq!(r.x[2], expected[2], epsilon = 1e-6);
    }

    #[test]
    fn test_non_square() {
        let a = dmatrix![1.0, 2.0, 3.0; 4.0, 5.0, 6.0];
        let b = dvector![1.0, 2.0];
        assert!(jacobi(&a, &b, 100, 1e-10).is_none());
    }

    #[test]
    fn test_gs_faster_than_jacobi() {
        let a = dmatrix![4.0, 1.0, 0.0; 1.0, 3.0, 1.0; 0.0, 1.0, 2.0];
        let b = dvector![1.0, 2.0, 3.0];
        let gs = gauss_seidel(&a, &b, 1000, 1e-10).unwrap();
        let jac = jacobi(&a, &b, 1000, 1e-10).unwrap();
        assert!(gs.converged);
        assert!(jac.converged);
        assert!(gs.iterations <= jac.iterations);
    }
}
