//! # lau-numerical-agents
//!
//! Numerical methods for agent systems. Provides matrix decompositions,
//! linear solvers, ODE/PDE solvers, optimization, interpolation,
//! numerical integration, stability analysis, and error estimation.

pub mod decompositions;
pub mod linear_solvers;
pub mod ode;
pub mod pde;
pub mod optimization;
pub mod interpolation;
pub mod integration;
pub mod stability;
pub mod error_estimation;

pub use nalgebra::{DMatrix, DVector};
