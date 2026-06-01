# lau-numerical-agents

> **Numerical methods for agent systems** — matrix decompositions, ODE/PDE solvers, optimization, quadrature, interpolation, and stability analysis in pure Rust.

## What This Does

This crate provides a self-contained numerical methods library covering the core toolkit of computational mathematics: linear algebra (LU, QR, Cholesky, SVD, eigenvalues), ODE integration (Euler through adaptive Dormand-Prince RK45), PDE solvers (heat, wave, Laplace via finite differences), optimization (gradient descent, Newton, L-BFGS), interpolation (Lagrange, Newton divided differences, cubic splines), numerical quadrature (trapezoid, Simpson, Gauss-Legendre), iterative linear solvers (Jacobi, Gauss-Seidel, conjugate gradient), stability analysis (CFL conditions, A-stability regions), and error estimation (Richardson extrapolation, convergence order detection).

Part of the **PLATO/LAU ecosystem** — a mathematically rigorous framework for building educational agents that learn, teach, and evolve.

## Key Idea

Numerical methods are the bridge between continuous mathematics and discrete computation. This crate implements that bridge from scratch — no LAPACK bindings, no external solvers. Every algorithm is readable Rust that you can step through, modify, and understand.

The implementations prioritize **clarity and correctness** over raw performance. This makes them ideal for:
- **Education**: See exactly how LU pivoting works, how Runge-Kutta stages combine, how L-BFGS approximates the Hessian
- **Prototyping**: Get something working fast, then swap in optimized libraries for production
- **Embedding**: Agents that need to reason about numerical computation can introspect the algorithms themselves

## Install

```bash
cargo add lau-numerical-agents
```

Dependencies: `nalgebra` (matrix/vector types), `serde` (serialization), `num-traits`, `num-complex`.

## Quick Start

```rust
use lau_numerical_agents::*;
use nalgebra::{dmatrix, dvector};

// ── Matrix Decompositions ──

let a = dmatrix![2.0, 1.0, 1.0; 4.0, 3.0, 3.0; 8.0, 7.0, 9.0];

// LU decomposition with partial pivoting: PA = LU
let lu = decompositions::lu_decompose(&a).unwrap();
assert!((lu.l * lu.u - lu.p * a).norm() < 1e-10);

// Solve Ax = b via LU
let b = dvector![1.0, 2.0, 3.0];
let x = decompositions::lu_solve(&a, &b).unwrap();

// QR decomposition (Modified Gram-Schmidt): A = QR
let qr = decompositions::qr_decompose(&dmatrix![1.0, 1.0; 1.0, 2.0; 1.0, 3.0]).unwrap();
// Q is orthonormal, R is upper triangular

// Cholesky for SPD matrices: A = LL^T
let spd = dmatrix![4.0, 2.0; 2.0, 3.0];
let chol = decompositions::cholesky_decompose(&spd).unwrap();

// ── ODE Solvers ──

// Solve y' = -y, y(0) = 1 (solution: e^{-t})
let f = |_: f64, y: &DVector<f64>| dvector![-y[0]];
let y0 = dvector![1.0];

let r1 = ode::euler(&f, 0.0, 1.0, &y0, 0.001);        // O(h)
let r2 = ode::midpoint(&f, 0.0, 1.0, &y0, 0.01);       // O(h²)
let r3 = ode::rk4(&f, 0.0, 1.0, &y0, 0.1);              // O(h⁴)
let r4 = ode::rk45_adaptive(&f, 0.0, 1.0, &y0, 0.1, 1e-6); // adaptive step

// ── Optimization ──

struct Quadratic;
impl optimization::Objective for Quadratic {
    fn f(&self, x: &DVector<f64>) -> f64 { x[0]*x[0] + x[1]*x[1] }
    fn grad(&self, x: &DVector<f64>) -> DVector<f64> { dvector![2.0*x[0], 2.0*x[1]] }
    fn hessian(&self, _: &DVector<f64>) -> Option<DMatrix<f64>> {
        Some(DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]))
    }
}

let x0 = dvector![5.0, 3.0];
let res = optimization::gradient_descent(&Quadratic, &x0, 1000, 1e-10, 1.0);
assert!(res.converged);

// ── Numerical Integration ──

let integral = integration::gauss_legendre(|x| x * x, 0.0, 1.0, 5);
// Exact: 1/3 ≈ 0.3333...

// ── Stability Check ──

let cfl = stability::cfl_check(1.0, 0.1, 0.05);
assert!(cfl.stable); // CFL number = 0.5 ≤ 1.0

// ── Error Estimation ──

let rich = error_estimation::richardson_extrapolate(0.34, 0.334, 2);
// Extrapolated value has O(h⁴) accuracy from two O(h²) estimates
```

## API Reference

### Matrix Decompositions (`decompositions`)

```rust
// LU with partial pivoting: PA = LU
pub struct LUResult { pub l: DMatrix<f64>, pub u: DMatrix<f64>, pub p: DMatrix<f64> }
pub fn lu_decompose(a: &DMatrix<f64>) -> Option<LUResult>;
pub fn lu_solve(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<DVector<f64>>;

// QR via Modified Gram-Schmidt: A = QR
pub struct QRResult { pub q: DMatrix<f64>, pub r: DMatrix<f64> }
pub fn qr_decompose(a: &DMatrix<f64>) -> Option<QRResult>;

// Cholesky for SPD matrices: A = LL^T
pub struct CholeskyResult { pub l: DMatrix<f64> }
pub fn cholesky_decompose(a: &DMatrix<f64>) -> Option<CholeskyResult>;

// Eigenvalues via power iteration + deflation
pub struct EigenResult { pub values: DVector<f64>, pub vectors: DMatrix<f64> }
pub fn eigen_power_iteration(a: &DMatrix<f64>, k: usize, max_iter: usize, tol: f64) -> Option<EigenResult>;

// SVD via eigendecomposition of A^T A
pub struct SVDResult { pub u: DMatrix<f64>, pub s: DVector<f64>, pub vt: DMatrix<f64> }
pub fn svd_decompose(a: &DMatrix<f64>) -> Option<SVDResult>;
```

### Linear Solvers (`linear_solvers`)

```rust
// Direct solve via LU
pub fn solve_direct(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<DVector<f64>>;

pub struct IterativeResult {
    pub x: DVector<f64>,
    pub iterations: usize,
    pub residual_norm: f64,
    pub converged: bool,
}

// Iterative methods (for sparse/large systems)
pub fn jacobi(a: &DMatrix<f64>, b: &DVector<f64>, max_iter: usize, tol: f64) -> Option<IterativeResult>;
pub fn gauss_seidel(a: &DMatrix<f64>, b: &DVector<f64>, max_iter: usize, tol: f64) -> Option<IterativeResult>;
pub fn conjugate_gradient(a: &DMatrix<f64>, b: &DVector<f64>, max_iter: usize, tol: f64) -> Option<IterativeResult>;
```

### ODE Solvers (`ode`)

```rust
pub struct OdeResult { pub ts: Vec<f64>, pub ys: Vec<DVector<f64>> }

pub fn euler(f, t0, tf, y0, dt) -> OdeResult;              // Forward Euler, O(h)
pub fn midpoint(f, t0, tf, y0, dt) -> OdeResult;            // Midpoint method, O(h²)
pub fn rk4(f, t0, tf, y0, dt) -> OdeResult;                 // Classical RK4, O(h⁴)

pub struct AdaptiveResult { pub ts, ys, steps, rejected }
pub fn rk45_adaptive(f, t0, tf, y0, dt, tol) -> AdaptiveResult;  // Dormand-Prince, adaptive step
```

### PDE Solvers (`pde`)

```rust
// 1D heat equation: u_t = α u_xx (explicit finite differences)
pub fn heat_1d(nx, nt, length, t_final, alpha, left_bc, right_bc, initial_condition) -> DVector<f64>;

// 2D Laplace equation: u_xx + u_yy = 0 (Jacobi iteration)
pub fn laplace_2d(nx, ny, max_iter, tol, boundary_fn) -> PdeResult;

// 1D wave equation: u_tt = c² u_xx (central differences)
pub fn wave_1d(nx, nt, length, t_final, c, initial_condition, initial_velocity, left_bc, right_bc) -> DVector<f64>;
```

### Optimization (`optimization`)

```rust
pub trait Objective {
    fn f(&self, x: &DVector<f64>) -> f64;
    fn grad(&self, x: &DVector<f64>) -> DVector<f64>;
    fn hessian(&self, x: &DVector<f64>) -> Option<DMatrix<f64>> { None }
}

pub struct OptResult { pub x, fval, iterations, converged, grad_norm }

// Gradient descent with backtracking line search (Armijo condition)
pub fn gradient_descent(obj, x0, max_iter, tol, learning_rate) -> OptResult;

// Newton's method (uses Hessian if available, falls back to gradient)
pub fn newton_method(obj, x0, max_iter, tol) -> OptResult;

// L-BFGS (quasi-Newton, memory-m with two-loop recursion)
pub fn lbfgs(obj, x0, max_iter, tol, m) -> OptResult;
```

### Interpolation (`interpolation`)

```rust
// Point evaluation via Lagrange basis
pub fn lagrange_interp(xs: &[f64], ys: &[f64], x: f64) -> Option<f64>;

// Newton divided differences (build once, evaluate many points)
pub fn newton_interp(xs: &[f64], ys: &[f64]) -> Option<InterpResult>;
pub fn eval_newton(xs: &[f64], coeffs: &[f64], x: f64) -> f64;

// Natural cubic spline with tridiagonal solve
pub struct CubicSpline { pub xs, ys, a, b, c, d }
impl CubicSpline {
    pub fn new(xs: Vec<f64>, ys: Vec<f64>) -> Option<Self>;
    pub fn eval(&self, x: f64) -> f64;
}

// Least-squares polynomial fit
pub fn polyfit(xs: &[f64], ys: &[f64], degree: usize) -> Option<Vec<f64>>;
```

### Numerical Integration (`integration`)

```rust
pub fn trapezoid(f, a, b, n) -> f64;          // O(h²), composite trapezoid
pub fn simpson(f, a, b, n) -> f64;            // O(h⁴), composite Simpson's rule
pub fn gauss_legendre(f, a, b, n_points) -> f64;  // 2-5 point Gauss-Legendre quadrature
```

### Stability Analysis (`stability`)

```rust
// CFL condition for hyperbolic PDEs
pub struct CFLResult { pub cfl_number, stable, max_dt }
pub fn cfl_check(c, dx, dt) -> CFLResult;

// Diffusion stability: r = αΔt/Δx² ≤ 0.5
pub struct DiffusionStabilityResult { pub stable, stability_parameter, max_dt }
pub fn diffusion_stability(alpha, dx, dt) -> DiffusionStabilityResult;

// A-stability classification for ODE methods
pub fn check_a_stability(method: &str) -> AStabilityResult;
pub fn euler_stability_boundary(n_points: usize) -> Vec<(f64, f64)>;
pub fn is_stable_at(method: &str, z_real: f64, z_imag: f64) -> bool;
```

### Error Estimation (`error_estimation`)

```rust
pub struct RichardsonResult { pub coarse, fine, extrapolated, error_estimate, convergence_order }
pub fn richardson_extrapolate(coarse, fine, order: usize) -> RichardsonResult;
pub fn estimate_convergence_order(f_h, f_h2, f_h4) -> Option<f64>;

pub struct ErrorMetrics { pub absolute_error, relative_error, significant_digits }
pub fn compute_error(approx, exact) -> ErrorMetrics;

pub struct ConvergenceStudy { pub step_sizes, errors, estimated_order }
pub fn convergence_study(step_sizes, approximations, exact) -> ConvergenceStudy;

// Richardson-accelerated trapezoidal integration
pub fn richardson_integrate(f, a, b, n, order) -> RichardsonResult;
```

## How It Works

### LU Decomposition

Partial pivoting with row swaps. The permutation matrix P tracks swaps. Forward substitution solves Ly = Pb, then back substitution solves Ux = y. O(n³) for decomposition, O(n²) per solve.

### QR Decomposition

Modified Gram-Schmidt orthogonalization. Each column is normalized to unit length, then its projection is subtracted from all subsequent columns. This is more numerically stable than classical Gram-Schmidt. Q is m×n with orthonormal columns, R is n×n upper triangular.

### Cholesky Decomposition

For symmetric positive definite matrices only. Computes L such that LL^T = A by direct Cholesky algorithm. Fails (returns None) if any diagonal becomes non-positive, indicating the matrix is not SPD.

### Eigenvalues

Power iteration finds the dominant eigenvalue: repeatedly multiply by A and normalize. Deflation removes the found eigenvalue/vector to find the next one. Works well for symmetric matrices with well-separated eigenvalues.

### SVD

Computed via eigendecomposition of A^T A. The eigenvalues of A^T A are σ² (squared singular values). Right singular vectors are the eigenvectors of A^T A; left singular vectors are Av/σ.

### ODE Solvers

- **Euler**: y_{n+1} = y_n + h·f(t_n, y_n). First-order, conditionally stable.
- **Midpoint**: One evaluation at the midpoint of the interval. Second-order.
- **RK4**: Classical four-stage Runge-Kutta. Fourth-order, excellent accuracy-to-cost ratio.
- **RK45 Adaptive**: Dormand-Prince method with embedded 4th/5th order pair for error estimation. Step size doubles on easy regions, halves on stiff ones.

### PDE Solvers

All use explicit finite differences on uniform grids:
- **Heat**: Forward Euler in time, central differences in space. Stability requires r = αΔt/Δx² ≤ 0.5.
- **Wave**: Central differences in both time and space. Stability requires CFL ≤ 1.
- **Laplace**: Jacobi iteration (average of 4 neighbors) until convergence.

### Optimization

- **Gradient descent**: Negative gradient direction with Armijo backtracking line search.
- **Newton**: Solve Hd = -g where H is the Hessian, g is the gradient. Quadratic convergence near the minimum.
- **L-BFGS**: Quasi-Newton method that stores the last m (s, y) pairs instead of the full Hessian. Two-loop recursion approximates H^{-1}g.

### Iterative Linear Solvers

- **Jacobi**: Update each x_i independently using values from the previous iteration. Converges for diagonally dominant or SPD matrices.
- **Gauss-Seidel**: Like Jacobi but uses updated values immediately. Typically converges faster.
- **Conjugate Gradient**: Optimal for SPD systems. Minimizes the A-norm of the error at each step. Converges in at most n iterations (exact arithmetic).

## The Math

### LU Decomposition

Any square matrix A can be factored as PA = LU where P is a permutation matrix, L is lower triangular with 1s on the diagonal, and U is upper triangular. Pivoting (swapping rows to bring the largest element to the diagonal) avoids division by zero and improves numerical stability.

### QR Decomposition

Any m×n matrix (m ≥ n) can be written A = QR where Q is m×n with orthonormal columns and R is n×n upper triangular. The Gram-Schmidt process constructs Q column by column:

```
u_k = a_k - Σ_{j<k} (q_j · a_k) q_j
q_k = u_k / ||u_k||
```

### Cholesky Decomposition

For a symmetric positive definite matrix A, the unique lower triangular matrix L with positive diagonal satisfies A = LL^T. The algorithm computes each entry directly:

```
L_{jj} = √(A_{jj} - Σ_{k<j} L_{jk}²)
L_{ij} = (A_{ij} - Σ_{k<j} L_{ik} L_{jk}) / L_{jj}
```

### Runge-Kutta Methods

A general s-stage Runge-Kutta method computes intermediate stages:

```
k_i = f(t_n + c_i h, y_n + h Σ_{j<i} a_{ij} k_j)
y_{n+1} = y_n + h Σ_i b_i k_i
```

RK4 uses 4 stages with coefficients that cancel error terms through O(h⁴). The Dormand-Prince RK45 pair uses 6 function evaluations to produce both 4th and 5th order solutions; their difference estimates the local error.

### Finite Difference PDE Solvers

The **heat equation** u_t = α u_xx is discretized as:

```
u_i^{n+1} = u_i^n + r(u_{i+1}^n - 2u_i^n + u_{i-1}^n),  r = αΔt/Δx²
```

The **wave equation** u_tt = c² u_xx uses the leapfrog scheme:

```
u_i^{n+1} = 2u_i^n - u_i^{n-1} + r²(u_{i+1}^n - 2u_i^n + u_{i-1}^n),  r = cΔt/Δx
```

The **Laplace equation** u_xx + u_yy = 0 is solved by Jacobi iteration:

```
u_{i,j} = (u_{i-1,j} + u_{i+1,j} + u_{i,j-1} + u_{i,j+1}) / 4
```

### CFL Condition

The Courant-Friedrichs-Lewy condition requires that the numerical domain of dependence contains the physical domain of dependence. For the wave equation: cΔt/Δx ≤ 1. For the heat equation: αΔt/Δx² ≤ 0.5.

### A-Stability

A method is A-stable if it converges for all Δt when applied to the test equation y' = λy with Re(λ) < 0. The amplification factor must satisfy |R(z)| ≤ 1 for all z with Re(z) < 0, where R is the method's stability function.

- Euler: R(z) = 1 + z → **not A-stable** (circle of radius 1 centered at -1)
- Backward Euler: R(z) = 1/(1-z) → **A-stable**
- Crank-Nicolson: R(z) = (1+z/2)/(1-z/2) → **A-stable**
- RK4: R(z) = 1+z+z²/2+z³/6+z⁴/24 → **not A-stable** (but large stability region)

### Richardson Extrapolation

Given two approximations at step sizes h and h/2 with known convergence order p:

```
F_improved = (2^p · F(h/2) - F(h)) / (2^p - 1)
```

This cancels the leading error term, upgrading O(h^p) to O(h^{p+1}).

### Cubic Splines

A natural cubic spline S(x) on knots x_0 < ... < x_n is a piecewise cubic that is C² continuous with S''(x_0) = S''(x_n) = 0. The coefficients are found by solving a tridiagonal system for the second derivatives c_i, then computing b_i and d_i from c_i and the data.

## Testing

**95 tests** across 9 modules:

| Module | Tests | Coverage |
|---|---|---|
| `decompositions` | 13 | LU (identity, simple, solve, non-square), QR (reconstruction, orthogonality, upper triangular), Cholesky (SPD, non-SPD, 3×3), eigenvalue, SVD |
| `linear_solvers` | 9 | Direct solve, Jacobi (diagonal, dominant), Gauss-Seidel, conjugate gradient, edge cases |
| `ode` | 9 | Euler/midpoint/RK4 on y'=-y, accuracy comparison, quadratic ODE, adaptive convergence, 2D system |
| `pde` | 7 | Heat (steady state, boundary, max principle), Laplace (homogeneous, convergence), wave (zero, boundary) |
| `optimization` | 7 | Gradient descent/Newton/L-BFGS on quadratic, Rosenbrock, monotone decrease |
| `interpolation` | 12 | Lagrange, Newton, cubic spline, polyfit accuracy and edge cases |
| `integration` | 14 | Trapezoid, Simpson, Gauss-Legendre on polynomials and transcendental functions |
| `stability` | 13 | CFL, diffusion stability, A-stability for all methods, boundary curves, point checks |
| `error_estimation` | 11 | Richardson extrapolation, convergence order, error metrics, convergence study |

Run with:

```bash
cargo test
```

## License

MIT
