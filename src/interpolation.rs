//! Interpolation: polynomial, cubic spline, Lagrange

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterpResult {
    pub coefficients: Vec<f64>,
}

pub fn lagrange_interp(xs: &[f64], ys: &[f64], x: f64) -> Option<f64> {
    if xs.len() != ys.len() || xs.is_empty() { return None; }
    let n = xs.len();
    let mut result = 0.0;
    for i in 0..n {
        let mut basis = ys[i];
        for j in 0..n {
            if i != j {
                let denom = xs[i] - xs[j];
                if denom.abs() < 1e-15 { return None; }
                basis *= (x - xs[j]) / denom;
            }
        }
        result += basis;
    }
    Some(result)
}

pub fn newton_interp(xs: &[f64], ys: &[f64]) -> Option<InterpResult> {
    if xs.len() != ys.len() || xs.is_empty() { return None; }
    let n = xs.len();
    let mut table = vec![ys.to_vec()];
    for k in 1..n {
        let mut row = Vec::new();
        let prev = &table[k - 1];
        for i in 0..(n - k) {
            let denom = xs[i + k] - xs[i];
            if denom.abs() < 1e-15 { return None; }
            row.push((prev[i + 1] - prev[i]) / denom);
        }
        table.push(row);
    }
    Some(InterpResult { coefficients: table.iter().map(|r| r[0]).collect() })
}

pub fn eval_newton(xs: &[f64], coeffs: &[f64], x: f64) -> f64 {
    let mut result = coeffs[0];
    let mut product = 1.0;
    for i in 1..coeffs.len() {
        product *= x - xs[i - 1];
        result += coeffs[i] * product;
    }
    result
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CubicSpline {
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub d: Vec<f64>,
}

impl CubicSpline {
    pub fn new(xs: Vec<f64>, ys: Vec<f64>) -> Option<Self> {
        let n = xs.len();
        if n < 2 || xs.len() != ys.len() { return None; }
        for i in 1..n { if xs[i] <= xs[i - 1] { return None; } }

        if n == 2 {
            let h = xs[1] - xs[0];
            return Some(CubicSpline {
                xs, ys: ys.clone(), a: vec![ys[0]], b: vec![(ys[1] - ys[0]) / h],
                c: vec![0.0], d: vec![0.0],
            });
        }

        let nm1 = n - 1;
        let h: Vec<f64> = (0..nm1).map(|i| xs[i + 1] - xs[i]).collect();
        let mut alpha = vec![0.0; nm1];
        for i in 1..nm1 {
            alpha[i] = 3.0 / h[i] * (ys[i + 1] - ys[i]) - 3.0 / h[i - 1] * (ys[i] - ys[i - 1]);
        }
        let mut l = vec![0.0; n]; let mut mu = vec![0.0; n]; let mut z = vec![0.0; n];
        l[0] = 1.0;
        for i in 1..nm1 {
            l[i] = 2.0 * (xs[i + 1] - xs[i - 1]) - h[i - 1] * mu[i - 1];
            if l[i].abs() < 1e-15 { return None; }
            mu[i] = h[i] / l[i];
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
        }
        l[nm1] = 1.0;
        let mut cc = vec![0.0; n];
        let mut b = vec![0.0; nm1];
        let mut d = vec![0.0; nm1];
        for j in (0..nm1).rev() {
            cc[j] = z[j] - mu[j] * cc[j + 1];
            b[j] = (ys[j + 1] - ys[j]) / h[j] - h[j] * (cc[j + 1] + 2.0 * cc[j]) / 3.0;
            d[j] = (cc[j + 1] - cc[j]) / (3.0 * h[j]);
        }
        let a_vals: Vec<f64> = (0..nm1).map(|i| ys[i]).collect();
        Some(CubicSpline { xs, ys, a: a_vals, b, c: cc[..nm1].to_vec(), d })
    }

    pub fn eval(&self, x: f64) -> f64 {
        let n = self.xs.len();
        if n < 2 { return self.ys[0]; }
        let mut i = 0;
        if x <= self.xs[0] { i = 0; }
        else if x >= self.xs[n - 1] { i = n - 2; }
        else { for j in 0..(n - 1) { if x >= self.xs[j] && x < self.xs[j + 1] { i = j; break; } } }
        let dx = x - self.xs[i];
        self.a[i] + self.b[i] * dx + self.c[i] * dx * dx + self.d[i] * dx * dx * dx
    }
}

pub fn polyfit(xs: &[f64], ys: &[f64], degree: usize) -> Option<Vec<f64>> {
    if xs.len() != ys.len() || xs.is_empty() { return None; }
    let n = xs.len();
    let m = degree + 1;
    // Build Vandermonde matrix row-major, then convert
    let mut rows = Vec::new();
    for &x in xs {
        let mut row = Vec::with_capacity(m);
        let mut v = 1.0;
        for _ in 0..m { row.push(v); v *= x; }
        rows.push(row);
    }
    let mut vand_data = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            vand_data[j * n + i] = rows[i][j]; // column-major
        }
    }
    let vand = DMatrix::from_vec(n, m, vand_data);
    let y_vec = DVector::from_vec(ys.to_vec());
    let ata = vand.transpose() * &vand;
    let aty = vand.transpose() * y_vec;
    let coeffs = crate::decompositions::lu_solve(&ata, &aty)?;
    Some(coeffs.iter().cloned().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_lagrange_linear() {
        assert_relative_eq!(lagrange_interp(&[0.0, 1.0], &[0.0, 2.0], 0.5).unwrap(), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_lagrange_quadratic() {
        assert_relative_eq!(lagrange_interp(&[0.0, 1.0, 2.0], &[0.0, 1.0, 4.0], 1.5).unwrap(), 2.25, epsilon = 1e-10);
    }

    #[test]
    fn test_lagrange_at_nodes() {
        let xs = [0.0, 1.0, 2.0, 3.0]; let ys = [1.0, 0.0, 1.0, 0.0];
        for (i, &x) in xs.iter().enumerate() {
            assert_relative_eq!(lagrange_interp(&xs, &ys, x).unwrap(), ys[i], epsilon = 1e-10);
        }
    }

    #[test]
    fn test_newton_linear() {
        let r = newton_interp(&[0.0, 1.0], &[1.0, 3.0]).unwrap();
        assert_relative_eq!(r.coefficients[0], 1.0);
        assert_relative_eq!(r.coefficients[1], 2.0);
    }

    #[test]
    fn test_newton_eval() {
        let r = newton_interp(&[0.0, 1.0, 2.0], &[0.0, 1.0, 4.0]).unwrap();
        assert_relative_eq!(eval_newton(&[0.0, 1.0, 2.0], &r.coefficients, 1.5), 2.25, epsilon = 1e-10);
    }

    #[test]
    fn test_spline_linear() {
        let s = CubicSpline::new(vec![0.0, 1.0], vec![0.0, 2.0]).unwrap();
        assert_relative_eq!(s.eval(0.5), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_spline_at_nodes() {
        let s = CubicSpline::new(vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 0.0, 1.0]).unwrap();
        for (i, &x) in s.xs.iter().enumerate() {
            assert_relative_eq!(s.eval(x), s.ys[i], epsilon = 1e-8);
        }
    }

    #[test]
    fn test_spline_smooth() {
        let s = CubicSpline::new(vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 4.0, 9.0]).unwrap();
        assert_relative_eq!(s.eval(1.5), 2.25, epsilon = 0.1);
    }

    #[test]
    fn test_polyfit_linear() {
        let c = polyfit(&[0.0, 1.0, 2.0, 3.0], &[1.0, 3.0, 5.0, 7.0], 1).unwrap();
        assert_relative_eq!(c[0], 1.0, epsilon = 1e-8);
        assert_relative_eq!(c[1], 2.0, epsilon = 1e-8);
    }

    #[test]
    fn test_polyfit_quadratic() {
        let c = polyfit(&[0.0, 1.0, 2.0, 3.0], &[0.0, 1.0, 4.0, 9.0], 2).unwrap();
        assert_relative_eq!(c[0], 0.0, epsilon = 1e-8);
        assert_relative_eq!(c[1], 0.0, epsilon = 1e-8);
        assert_relative_eq!(c[2], 1.0, epsilon = 1e-8);
    }

    #[test]
    fn test_lagrange_mismatched() { assert!(lagrange_interp(&[0.0], &[0.0, 1.0], 0.5).is_none()); }

    #[test]
    fn test_spline_unsorted() { assert!(CubicSpline::new(vec![1.0, 0.0], vec![1.0, 0.0]).is_none()); }
}
