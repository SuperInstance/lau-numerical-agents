# lau-numerical-agents

Numerical methods for agent systems. Built with Rust, powered by `nalgebra` and `serde`.

## Modules

- **decompositions** — LU, QR, SVD, Cholesky, Eigenvalue decompositions
- **linear_solvers** — Direct solve + iterative: Jacobi, Gauss-Seidel, Conjugate Gradient
- **ode** — Euler, Midpoint, RK4, Adaptive RK45 (Dormand-Prince)
- **pde** — Finite differences for 1D heat, 2D Laplace, 1D wave equations
- **optimization** — Gradient descent, Newton's method, L-BFGS
- **interpolation** — Lagrange, Newton divided differences, Cubic spline, Polyfit
- **integration** — Trapezoid, Simpson, Gauss-Legendre quadrature, 2D trapezoid
- **stability** — CFL condition, diffusion stability, A-stability analysis
- **error_estimation** — Richardson extrapolation, convergence order estimation, error metrics

## Usage

```toml
[dependencies]
lau-numerical-agents = "0.1.0"
```

## Running Tests

```bash
cargo test
```

95 tests covering all modules.
