//! Numerical integration: trapezoid, Simpson, Gaussian quadrature

use serde::{Deserialize, Serialize};

pub fn trapezoid(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    if n == 0 { return 0.0; }
    let h = (b - a) / n as f64;
    let mut sum = (f(a) + f(b)) / 2.0;
    for i in 1..n { sum += f(a + i as f64 * h); }
    h * sum
}

pub fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    if n < 2 || n % 2 != 0 { return 0.0; }
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n { sum += if i % 2 == 0 { 2.0 } else { 4.0 } * f(a + i as f64 * h); }
    h / 3.0 * sum
}

pub fn gauss_legendre(f: impl Fn(f64) -> f64, a: f64, b: f64, n_points: usize) -> f64 {
    let mid = (a + b) / 2.0;
    let half = (b - a) / 2.0;
    let (nodes, weights) = match n_points {
        2 => (vec![-0.5773502691896257, 0.5773502691896257], vec![1.0, 1.0]),
        3 => (vec![-0.7745966692414834, 0.0, 0.7745966692414834],
               vec![0.5555555555555556, 0.8888888888888888, 0.5555555555555556]),
        4 => (vec![-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526],
               vec![0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538]),
        5 => (vec![-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640],
               vec![0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891]),
        _ => (vec![-0.7745966692414834, 0.0, 0.7745966692414834],
              vec![0.5555555555555556, 0.8888888888888888, 0.5555555555555556]),
    };
    half * nodes.iter().zip(weights.iter()).map(|(&t, &w)| w * f(mid + half * t)).sum::<f64>()
}

pub fn composite_simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, tol: f64) -> f64 {
    let mut n = 10;
    let mut prev = simpson(&f, a, b, n);
    loop {
        n *= 2;
        let curr = simpson(&f, a, b, n);
        if (curr - prev).abs() < tol || n > 1_000_000 { return curr; }
        prev = curr;
    }
}

pub fn trapezoid_2d(f: impl Fn(f64, f64) -> f64, ax: f64, bx: f64, ay: f64, by: f64, nx: usize, ny: usize) -> f64 {
    let hx = (bx - ax) / nx as f64;
    let hy = (by - ay) / ny as f64;
    let mut sum = 0.0;
    for i in 0..=ny {
        let y = ay + i as f64 * hy;
        let cy = if i == 0 || i == ny { 1.0 } else { 2.0 };
        for j in 0..=nx {
            let x = ax + j as f64 * hx;
            let cx = if j == 0 || j == nx { 1.0 } else { 2.0 };
            sum += cx * cy * f(x, y);
        }
    }
    hx * hy / 4.0 * sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_trap_constant() { assert_relative_eq!(trapezoid(|_| 5.0, 0.0, 1.0, 100), 5.0, epsilon = 1e-8); }

    #[test]
    fn test_trap_linear() { assert_relative_eq!(trapezoid(|x| x, 0.0, 1.0, 100), 0.5, epsilon = 1e-8); }

    #[test]
    fn test_trap_quadratic() { assert_relative_eq!(trapezoid(|x| x*x, 0.0, 1.0, 1000), 1.0/3.0, epsilon = 1e-6); }

    #[test]
    fn test_simp_constant() { assert_relative_eq!(simpson(|_| 3.0, 0.0, 1.0, 10), 3.0, epsilon = 1e-10); }

    #[test]
    fn test_simp_linear() { assert_relative_eq!(simpson(|x| x, 0.0, 1.0, 10), 0.5, epsilon = 1e-10); }

    #[test]
    fn test_simp_cubic() { assert_relative_eq!(simpson(|x| x*x*x, 0.0, 1.0, 10), 0.25, epsilon = 1e-10); }

    #[test]
    fn test_simp_quartic() { assert_relative_eq!(simpson(|x| x*x*x*x, 0.0, 1.0, 100), 0.2, epsilon = 1e-8); }

    #[test]
    fn test_gauss2_linear() { assert_relative_eq!(gauss_legendre(|x| x, 0.0, 1.0, 2), 0.5, epsilon = 1e-10); }

    #[test]
    fn test_gauss3_quadratic() { assert_relative_eq!(gauss_legendre(|x| x*x, 0.0, 1.0, 3), 1.0/3.0, epsilon = 1e-10); }

    #[test]
    fn test_gauss5_sin() { assert_relative_eq!(gauss_legendre(|x: f64| x.sin(), 0.0, std::f64::consts::PI, 5), 2.0, epsilon = 1e-6); }

    #[test]
    fn test_composite_simp() { assert_relative_eq!(composite_simpson(|x: f64| x.sin(), 0.0, std::f64::consts::PI, 1e-8), 2.0, epsilon = 1e-6); }

    #[test]
    fn test_trap2d_constant() { assert_relative_eq!(trapezoid_2d(|_, _| 1.0, 0.0, 1.0, 0.0, 1.0, 10, 10), 1.0, epsilon = 1e-4); }

    #[test]
    fn test_simp_odd() { assert_relative_eq!(simpson(|x| x, 0.0, 1.0, 3), 0.0); }

    #[test]
    fn test_trap_sin() { assert_relative_eq!(trapezoid(|x: f64| x.sin(), 0.0, std::f64::consts::PI, 1000), 2.0, epsilon = 1e-4); }
}
