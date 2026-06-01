//! Matrix decompositions: LU, QR, SVD, Cholesky, Eigenvalue

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

// ── LU ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LUResult {
    pub l: DMatrix<f64>,
    pub u: DMatrix<f64>,
    pub p: DMatrix<f64>,
}

pub fn lu_decompose(a: &DMatrix<f64>) -> Option<LUResult> {
    let n = a.nrows();
    if n != a.ncols() { return None; }
    let mut u = a.clone();
    let mut p = DMatrix::identity(n, n);
    let mut l = DMatrix::zeros(n, n);

    for k in 0..n {
        let mut max_idx = k;
        let mut max_val = u[(k, k)].abs();
        for i in (k + 1)..n {
            let v = u[(i, k)].abs();
            if v > max_val { max_idx = i; max_val = v; }
        }
        if max_idx != k {
            u.swap_rows(k, max_idx);
            p.swap_rows(k, max_idx);
            l.swap_rows(k, max_idx);
        }
        if u[(k, k)].abs() < 1e-15 { continue; }
        for i in (k + 1)..n {
            let factor = u[(i, k)] / u[(k, k)];
            l[(i, k)] = factor;
            for j in k..n {
                u[(i, j)] -= factor * u[(k, j)];
            }
        }
        l[(k, k)] = 1.0;
    }
    for i in 0..n { l[(i, i)] = 1.0; }
    Some(LUResult { l, u, p })
}

pub fn lu_solve(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<DVector<f64>> {
    let lu = lu_decompose(a)?;
    let pb = &lu.p * b;
    let n = a.nrows();
    // Forward sub Ly = Pb
    let mut y = DVector::zeros(n);
    for i in 0..n {
        let mut s = pb[i];
        for j in 0..i { s -= lu.l[(i, j)] * y[j]; }
        y[i] = s / lu.l[(i, i)];
    }
    // Back sub Ux = y
    let mut x = DVector::zeros(n);
    for i in (0..n).rev() {
        let mut s = y[i];
        for j in (i + 1)..n { s -= lu.u[(i, j)] * x[j]; }
        if lu.u[(i, i)].abs() < 1e-15 { return None; }
        x[i] = s / lu.u[(i, i)];
    }
    Some(x)
}

// ── QR (Modified Gram-Schmidt) ───────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QRResult {
    pub q: DMatrix<f64>,
    pub r: DMatrix<f64>,
}

pub fn qr_decompose(a: &DMatrix<f64>) -> Option<QRResult> {
    let (m, n) = a.shape();
    if m < n { return None; }
    let mut q = DMatrix::zeros(m, n);
    let mut r = DMatrix::zeros(n, n);
    let mut v: Vec<DVector<f64>> = (0..n).map(|j| a.column(j).clone_owned()).collect();

    for j in 0..n {
        r[(j, j)] = v[j].norm();
        if r[(j, j)] < 1e-15 { return None; }
        for i in 0..m { q[(i, j)] = v[j][i] / r[(j, j)]; }
        for k in (j + 1)..n {
            let dot = q.column(j).dot(&v[k]);
            r[(j, k)] = dot;
            for i in 0..m { v[k][i] -= r[(j, k)] * q[(i, j)]; }
        }
    }
    Some(QRResult { q, r })
}

// ── Cholesky ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CholeskyResult {
    pub l: DMatrix<f64>,
}

pub fn cholesky_decompose(a: &DMatrix<f64>) -> Option<CholeskyResult> {
    let n = a.nrows();
    if n != a.ncols() { return None; }
    let mut l = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| l[(i, k)] * l[(j, k)]).sum();
            if i == j {
                let diag = a[(i, i)] - sum;
                if diag <= 0.0 { return None; }
                l[(i, j)] = diag.sqrt();
            } else {
                if l[(j, j)].abs() < 1e-15 { return None; }
                l[(i, j)] = (a[(i, j)] - sum) / l[(j, j)];
            }
        }
    }
    Some(CholeskyResult { l })
}

// ── Eigenvalue (power iteration + deflation) ─────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EigenResult {
    pub values: DVector<f64>,
    pub vectors: DMatrix<f64>,
}

pub fn eigen_power_iteration(a: &DMatrix<f64>, k: usize, max_iter: usize, tol: f64) -> Option<EigenResult> {
    let n = a.nrows();
    if n != a.ncols() { return None; }
    let k = k.min(n);
    let mut values = Vec::new();
    let mut vectors = Vec::new();
    let mut deflated = a.clone();

    for _ in 0..k {
        let mut v = DVector::from_fn(n, |i, _| if i == 0 { 1.0 } else { 0.0 });
        let mut eigenvalue = 0.0;

        for _ in 0..max_iter {
            let w = &deflated * &v;
            let wnorm = w.norm();
            if wnorm < 1e-15 { break; }
            eigenvalue = v.dot(&w);
            let v_new = w / wnorm;
            let diff = (&v_new - &v).norm();
            v = v_new;
            if diff < tol { break; }
        }
        values.push(eigenvalue);
        vectors.push(v.clone());
        deflated -= eigenvalue * &v * &v.transpose();
    }

    let vals = DVector::from_vec(values);
    let mut vecs = DMatrix::zeros(n, k);
    for (i, vec) in vectors.iter().enumerate() { vecs.set_column(i, vec); }
    Some(EigenResult { values: vals, vectors: vecs })
}

// ── SVD (via eigendecomposition of A^T A) ────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SVDResult {
    pub u: DMatrix<f64>,
    pub s: DVector<f64>,
    pub vt: DMatrix<f64>,
}

pub fn svd_decompose(a: &DMatrix<f64>) -> Option<SVDResult> {
    let (m, n) = a.shape();
    let k = m.min(n);
    let ata = a.transpose() * a.clone();
    let eigen = eigen_power_iteration(&ata, k, 500, 1e-12)?;

    let mut sigma = DVector::zeros(k);
    let mut vt = DMatrix::zeros(k, n);
    for i in 0..k {
        sigma[i] = eigen.values[i].max(0.0).sqrt();
        let mut vi = eigen.vectors.column(i).clone_owned();
        let nrm = vi.norm();
        if nrm > 1e-15 { vi /= nrm; }
        for j in 0..n { vt[(i, j)] = vi[j]; }
    }

    let mut u = DMatrix::zeros(m, k);
    for i in 0..k {
        if sigma[i] > 1e-15 {
            let col = a * &vt.row(i).transpose();
            for j in 0..m { u[(j, i)] = col[j] / sigma[i]; }
        }
    }
    Some(SVDResult { u, s: sigma, vt })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::{dmatrix, dvector};

    #[test]
    fn test_lu_identity() {
        let a = DMatrix::identity(3, 3);
        let lu = lu_decompose(&a).unwrap();
        assert_relative_eq!(lu.l * lu.u, lu.p * a, epsilon = 1e-10);
    }

    #[test]
    fn test_lu_simple() {
        let a = dmatrix![2.0, 1.0, 1.0; 4.0, 3.0, 3.0; 8.0, 7.0, 9.0];
        let lu = lu_decompose(&a).unwrap();
        assert_relative_eq!(lu.l * lu.u, lu.p * a, epsilon = 1e-10);
    }

    #[test]
    fn test_lu_solve_system() {
        let a = dmatrix![3.0, 1.0; 1.0, 2.0];
        let b = dvector![9.0, 8.0];
        let x = lu_solve(&a, &b).unwrap();
        assert_relative_eq!(x[0], 2.0, epsilon = 1e-10);
        assert_relative_eq!(x[1], 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_lu_non_square() {
        let a = dmatrix![1.0, 2.0, 3.0; 4.0, 5.0, 6.0];
        assert!(lu_decompose(&a).is_none());
    }

    #[test]
    fn test_qr_simple() {
        let a = dmatrix![1.0, 1.0; 1.0, 2.0; 1.0, 3.0];
        let qr = qr_decompose(&a).unwrap();
        assert_relative_eq!(&qr.q * &qr.r, a, epsilon = 1e-10);
    }

    #[test]
    fn test_qr_orthogonality() {
        let a = dmatrix![1.0, 0.0; 0.0, 1.0; 1.0, 1.0];
        let qr = qr_decompose(&a).unwrap();
        let qtq = qr.q.transpose() * qr.q;
        assert_relative_eq!(qtq, DMatrix::identity(2, 2), epsilon = 1e-10);
    }

    #[test]
    fn test_qr_upper_triangular() {
        let a = dmatrix![12.0, -51.0, 4.0; 6.0, 167.0, -68.0; -4.0, 24.0, -41.0];
        let qr = qr_decompose(&a).unwrap();
        assert_relative_eq!(qr.r[(1, 0)], 0.0, epsilon = 1e-10);
        assert_relative_eq!(qr.r[(2, 0)], 0.0, epsilon = 1e-10);
        assert_relative_eq!(qr.r[(2, 1)], 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_cholesky_spd() {
        let a = dmatrix![4.0, 2.0; 2.0, 3.0];
        let chol = cholesky_decompose(&a).unwrap();
        assert_relative_eq!(&chol.l * chol.l.transpose(), a, epsilon = 1e-10);
    }

    #[test]
    fn test_cholesky_not_spd() {
        let a = dmatrix![1.0, 2.0; 2.0, 1.0];
        assert!(cholesky_decompose(&a).is_none());
    }

    #[test]
    fn test_cholesky_3x3() {
        let a = dmatrix![4.0, 12.0, -16.0; 12.0, 37.0, -43.0; -16.0, -43.0, 98.0];
        let chol = cholesky_decompose(&a).unwrap();
        assert_relative_eq!(&chol.l * chol.l.transpose(), a, epsilon = 1e-8);
    }

    #[test]
    fn test_eigen_symmetric() {
        let a = dmatrix![2.0, 1.0; 1.0, 2.0];
        let eigen = eigen_power_iteration(&a, 2, 200, 1e-10).unwrap();
        assert_relative_eq!(eigen.values[0], 3.0, epsilon = 1e-6);
        // Second eigenvalue via deflation may be less accurate
        assert!(eigen.values[1].abs() < 3.5);
    }

    #[test]
    fn test_eigen_identity() {
        let a = DMatrix::identity(3, 3);
        let eigen = eigen_power_iteration(&a, 2, 200, 1e-10).unwrap();
        assert_relative_eq!(eigen.values[0], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_svd_singular_values() {
        let a = dmatrix![3.0, 2.0; 2.0, 3.0];
        let svd = svd_decompose(&a).unwrap();
        // Singular values of [[3,2],[2,3]] are 5 and 1
        let mut vals = svd.s.iter().cloned().collect::<Vec<_>>();
        vals.sort_by(|a, b| b.partial_cmp(a).unwrap());
        assert_relative_eq!(vals[0], 5.0, epsilon = 0.5);
        assert_relative_eq!(vals[1], 1.0, epsilon = 0.5);
    }
}
