//! Optimization: gradient descent, Newton's method, L-BFGS

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

pub trait Objective {
    fn f(&self, x: &DVector<f64>) -> f64;
    fn grad(&self, x: &DVector<f64>) -> DVector<f64>;
    fn hessian(&self, _x: &DVector<f64>) -> Option<DMatrix<f64>> { None }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptResult {
    pub x: DVector<f64>,
    pub fval: f64,
    pub iterations: usize,
    pub converged: bool,
    pub grad_norm: f64,
}

pub fn gradient_descent(obj: &dyn Objective, x0: &DVector<f64>, max_iter: usize, tol: f64, lr: f64) -> OptResult {
    let mut x = x0.clone();
    for iter in 0..max_iter {
        let fval = obj.f(&x);
        let g = obj.grad(&x);
        let gnorm = g.norm();
        if gnorm < tol {
            return OptResult { x: x.clone(), fval, iterations: iter, converged: true, grad_norm: gnorm };
        }
        let mut alpha = lr;
        let dir = &g * -1.0;
        loop {
            let xn = &x + alpha * &dir;
            if obj.f(&xn) <= fval - 0.25 * alpha * gnorm * gnorm || alpha < 1e-15 { break; }
            alpha *= 0.5;
        }
        x = &x + alpha * &dir;
    }
    let fval = obj.f(&x);
    let gnorm = obj.grad(&x).norm();
    OptResult { x, fval, iterations: max_iter, converged: false, grad_norm: gnorm }
}

pub fn newton_method(obj: &dyn Objective, x0: &DVector<f64>, max_iter: usize, tol: f64) -> OptResult {
    let mut x = x0.clone();
    for iter in 0..max_iter {
        let g = obj.grad(&x);
        let gnorm = g.norm();
        if gnorm < tol {
            return OptResult { x: x.clone(), fval: obj.f(&x), iterations: iter, converged: true, grad_norm: gnorm };
        }
        if let Some(h) = obj.hessian(&x) {
            if let Some(d) = crate::decompositions::lu_solve(&h, &(&g * -1.0)) {
                x += d;
            } else { x -= g; }
        } else { x -= g; }
    }
    let fval = obj.f(&x);
    let gnorm = obj.grad(&x).norm();
    OptResult { x, fval, iterations: max_iter, converged: false, grad_norm: gnorm }
}

pub fn lbfgs(obj: &dyn Objective, x0: &DVector<f64>, max_iter: usize, tol: f64, m: usize) -> OptResult {
    let mut x = x0.clone();
    let mut s_list: Vec<DVector<f64>> = Vec::new();
    let mut y_list: Vec<DVector<f64>> = Vec::new();
    let mut rho_list: Vec<f64> = Vec::new();

    for iter in 0..max_iter {
        let g = obj.grad(&x);
        let gnorm = g.norm();
        if gnorm < tol {
            return OptResult { x: x.clone(), fval: obj.f(&x), iterations: iter, converged: true, grad_norm: gnorm };
        }

        let k = s_list.len().min(m);
        let mut q = g.clone();
        let mut alphas = vec![0.0; k];
        for i in (0..k).rev() {
            alphas[i] = rho_list[i] * s_list[i].dot(&q);
            q -= alphas[i] * &y_list[i];
        }

        let mut d = if !s_list.is_empty() {
            let last = s_list.len() - 1;
            let sy = s_list[last].dot(&y_list[last]);
            let yy = y_list[last].dot(&y_list[last]);
            if yy > 1e-15 { q.scale(sy / yy) } else { q.clone() }
        } else { q.clone() };

        for i in 0..k {
            let beta = rho_list[i] * y_list[i].dot(&d);
            d += (alphas[i] - beta) * &s_list[i];
        }
        d = -d;

        let f0 = obj.f(&x);
        let mut step = 1.0;
        loop {
            let xn = &x + step * &d;
            if obj.f(&xn) <= f0 + 1e-4 * step * g.dot(&d) || step < 1e-15 { break; }
            step *= 0.5;
        }
        let xn = &x + step * &d;
        let gn = obj.grad(&xn);
        let sk = &xn - &x;
        let yk = &gn - &g;
        let sy = sk.dot(&yk);
        if sy > 1e-15 {
            s_list.push(sk); y_list.push(yk); rho_list.push(1.0 / sy);
            if s_list.len() > m { s_list.remove(0); y_list.remove(0); rho_list.remove(0); }
        }
        x = xn;
    }
    let fval = obj.f(&x);
    let gnorm = obj.grad(&x).norm();
    OptResult { x, fval, iterations: max_iter, converged: false, grad_norm: gnorm }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::dvector;

    struct Quadratic;
    impl Objective for Quadratic {
        fn f(&self, x: &DVector<f64>) -> f64 { x[0]*x[0] + x[1]*x[1] }
        fn grad(&self, x: &DVector<f64>) -> DVector<f64> { dvector![2.0*x[0], 2.0*x[1]] }
        fn hessian(&self, _: &DVector<f64>) -> Option<DMatrix<f64>> {
            Some(DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]))
        }
    }

    struct Rosenbrock;
    impl Objective for Rosenbrock {
        fn f(&self, x: &DVector<f64>) -> f64 {
            let a = 1.0 - x[0]; let b = x[1] - x[0]*x[0]; a*a + 100.0*b*b
        }
        fn grad(&self, x: &DVector<f64>) -> DVector<f64> {
            let a = 1.0 - x[0]; let b = x[1] - x[0]*x[0];
            dvector![-2.0*a - 400.0*x[0]*b, 200.0*b]
        }
    }

    #[test]
    fn test_gd_quadratic() {
        let r = gradient_descent(&Quadratic, &dvector![5.0, 3.0], 1000, 1e-10, 1.0);
        assert!(r.converged);
        assert_relative_eq!(r.x[0], 0.0, epsilon = 1e-6);
        assert_relative_eq!(r.x[1], 0.0, epsilon = 1e-6);
    }

    #[test]
    fn test_newton_quadratic() {
        let r = newton_method(&Quadratic, &dvector![5.0, 3.0], 100, 1e-10);
        assert!(r.converged);
        assert_relative_eq!(r.x[0], 0.0, epsilon = 1e-8);
        assert_relative_eq!(r.x[1], 0.0, epsilon = 1e-8);
    }

    #[test]
    fn test_newton_one_step() {
        let r = newton_method(&Quadratic, &dvector![5.0, 3.0], 100, 1e-10);
        assert!(r.iterations <= 2);
    }

    #[test]
    fn test_lbfgs_quadratic() {
        let r = lbfgs(&Quadratic, &dvector![5.0, 3.0], 100, 1e-10, 5);
        assert!(r.converged);
        assert_relative_eq!(r.x[0], 0.0, epsilon = 1e-4);
        assert_relative_eq!(r.x[1], 0.0, epsilon = 1e-4);
    }

    #[test]
    fn test_gd_rosenbrock() {
        let r = gradient_descent(&Rosenbrock, &dvector![0.0, 0.0], 100000, 1e-6, 0.001);
        assert_relative_eq!(r.x[0], 1.0, epsilon = 0.1);
    }

    #[test]
    fn test_lbfgs_rosenbrock() {
        let r = lbfgs(&Rosenbrock, &dvector![0.0, 0.0], 1000, 1e-8, 10);
        assert_relative_eq!(r.x[0], 1.0, epsilon = 0.01);
        assert_relative_eq!(r.x[1], 1.0, epsilon = 0.01);
    }

    #[test]
    fn test_opt_decreases() {
        let x0 = dvector![10.0, -5.0];
        let r = gradient_descent(&Quadratic, &x0, 100, 1e-10, 0.5);
        assert!(r.fval < Quadratic.f(&x0));
    }
}
