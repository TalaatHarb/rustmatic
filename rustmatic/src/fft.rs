//! Discrete Fourier transform and helpers for building time and frequency vectors.

use crate::complex::CMatrix;
use crate::{Error, Matrix, Result, row};
use std::f64::consts::PI;

type C = (f64, f64);

fn mul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// `exp(sign * 2*pi*i * k / len)`, exact at multiples of a quarter turn.
fn unit(k: usize, len: usize, sign: f64) -> C {
    match (4 * k) % len == 0 {
        true => match (4 * k / len) % 4 {
            0 => (1.0, 0.0),
            1 => (0.0, sign),
            2 => (-1.0, 0.0),
            _ => (0.0, -sign),
        },
        false => {
            let a = sign * 2.0 * PI * k as f64 / len as f64;
            (a.cos(), a.sin())
        }
    }
}

/// In-place iterative radix-2 transform; `x.len()` must be a power of two.
fn radix2(x: &mut [C], inverse: bool) {
    let n = x.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            x.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let w = unit(k, len, sign);
                let (a, b) = (x[start + k], mul(x[start + k + len / 2], w));
                x[start + k] = (a.0 + b.0, a.1 + b.1);
                x[start + k + len / 2] = (a.0 - b.0, a.1 - b.1);
            }
        }
        len <<= 1;
    }
}

/// Unscaled transform of any length (radix-2 when possible, Bluestein's algorithm otherwise).
fn transform(x: &[C], inverse: bool) -> Vec<C> {
    let n = x.len();
    if n <= 1 {
        return x.to_vec();
    }
    if n.is_power_of_two() {
        let mut v = x.to_vec();
        radix2(&mut v, inverse);
        return v;
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    // chirp[k] = exp(sign * i*pi*k^2/n); k^2 is reduced mod 2n to keep the angle accurate.
    let chirp: Vec<C> = (0..n)
        .map(|k| {
            let a = sign * PI * ((k as u128 * k as u128) % (2 * n as u128)) as f64 / n as f64;
            (a.cos(), a.sin())
        })
        .collect();
    let m = (2 * n - 1).next_power_of_two();
    let mut a = vec![(0.0, 0.0); m];
    let mut b = vec![(0.0, 0.0); m];
    for k in 0..n {
        a[k] = mul(x[k], chirp[k]);
        let c = (chirp[k].0, -chirp[k].1);
        b[k] = c;
        if k > 0 {
            b[m - k] = c;
        }
    }
    radix2(&mut a, false);
    radix2(&mut b, false);
    for (p, q) in a.iter_mut().zip(&b) {
        *p = mul(*p, *q);
    }
    radix2(&mut a, true);
    (0..n).map(|k| mul((a[k].0 / m as f64, a[k].1 / m as f64), chirp[k])).collect()
}

/// Transforms a vector, or each column of a matrix. `n` zero-pads or truncates the transformed dimension.
fn apply(re: &Matrix, im: &Matrix, n: Option<usize>, inverse: bool) -> Result<(Matrix, Matrix)> {
    if re.dim() != im.dim() {
        return Err(Error::new("fft: real and imaginary parts must have the same size"));
    }
    let is_row = re.nrows() == 1;
    let (len, cols) = if is_row { (re.ncols(), 1) } else { (re.nrows(), re.ncols()) };
    let n = n.unwrap_or(len);
    if n == 0 || re.is_empty() {
        let empty = Matrix::zeros(if is_row { (1, 0) } else { (0, cols) });
        return Ok((empty.clone(), empty));
    }
    let shape = if is_row { (1, n) } else { (n, cols) };
    let (mut ore, mut oim) = (Matrix::zeros(shape), Matrix::zeros(shape));
    let scale = if inverse { 1.0 / n as f64 } else { 1.0 };
    for c in 0..cols {
        let get = |i: usize| match (i >= len, is_row) {
            (true, _) => (0.0, 0.0),
            (false, true) => (re[[0, i]], im[[0, i]]),
            (false, false) => (re[[i, c]], im[[i, c]]),
        };
        let input: Vec<C> = (0..n).map(get).collect();
        // The inverse of a conjugate-symmetric spectrum is real; drop the rounding noise like Octave does.
        let tol = input.iter().map(|v| v.0.hypot(v.1)).fold(0.0, f64::max) * 1e-12;
        let hermitian = inverse && (0..n).all(|k| {
            let (a, b) = (input[k], input[(n - k) % n]);
            (a.0 - b.0).abs() <= tol && (a.1 + b.1).abs() <= tol
        });
        for (i, v) in transform(&input, inverse).into_iter().enumerate() {
            let idx = if is_row { [0, i] } else { [i, c] };
            ore[idx] = v.0 * scale;
            oim[idx] = if hermitian { 0.0 } else { v.1 * scale };
        }
    }
    Ok((ore, oim))
}

/// `fft(x, n)` of a real or complex signal.
pub fn fft(x: &CMatrix, n: Option<usize>) -> Result<CMatrix> {
    let (re, im) = apply(&x.re, &x.im, n, false)?;
    Ok(CMatrix { re, im })
}

/// `ifft(x, n)`: the inverse transform.
pub fn ifft(x: &CMatrix, n: Option<usize>) -> Result<CMatrix> {
    let (re, im) = apply(&x.re, &x.im, n, true)?;
    Ok(CMatrix { re, im })
}

/// Frequency of each FFT bin for `n` samples at `fs` Hz, in FFT order (`0, df, ..., -df`).
pub fn fftfreq(n: usize, fs: f64) -> Matrix {
    let nf = n as f64;
    row((0..n).map(|k| if k < n.div_ceil(2) { k as f64 } else { k as f64 - nf } * fs / nf).collect())
}

/// Sample times `0, 1/fs, ..., (n-1)/fs`.
pub fn timevec(n: usize, fs: f64) -> Matrix {
    row((0..n).map(|k| k as f64 / fs).collect())
}

/// Frequencies of the one-sided spectrum of `n` samples: `n/2 + 1` points from 0 up to `fs/2`.
pub fn onesided_freq(n: usize, fs: f64) -> Matrix {
    if n == 0 {
        return Matrix::zeros((1, 0));
    }
    row((0..=n / 2).map(|k| k as f64 * fs / n as f64).collect())
}

/// Smallest `p` with `2^p >= |x|`.
pub fn nextpow2(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x.abs().log2().ceil() }
}

fn shifted(x: &Matrix, inverse: bool) -> Matrix {
    let len = if x.nrows() == 1 { x.ncols() } else { x.nrows() };
    // fftshift is a left rotation by ceil(n/2); ifftshift undoes it.
    let by = if inverse { len / 2 } else { len.div_ceil(2) };
    let src = |i: usize| (i + by) % len.max(1);
    if x.nrows() == 1 {
        Matrix::from_shape_fn(x.dim(), |(_, j)| x[[0, src(j)]])
    } else {
        Matrix::from_shape_fn(x.dim(), |(i, j)| x[[src(i), j]])
    }
}

/// Swaps the halves of a spectrum so that zero frequency is in the centre.
pub fn fftshift(x: &Matrix) -> Matrix {
    shifted(x, false)
}

/// Inverse of [`fftshift`].
pub fn ifftshift(x: &Matrix) -> Matrix {
    shifted(x, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &Matrix, b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-9, "{a:?} vs {b:?}");
        }
    }

    fn real(v: Vec<f64>) -> CMatrix {
        CMatrix::from_real(row(v))
    }

    #[test]
    fn impulse_and_constant() {
        let x = fft(&real(vec![1.0, 0.0, 0.0, 0.0]), None).unwrap();
        close(&x.re, &[1.0; 4]);
        close(&x.im, &[0.0; 4]);
        close(&fft(&real(vec![2.0; 4]), None).unwrap().re, &[8.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn non_power_of_two_matches_naive_dft() {
        let v = vec![1.0, 2.0, -1.0, 0.5, 3.0, -2.0];
        let spec = fft(&real(v.clone()), None).unwrap();
        for k in 0..6 {
            let (mut r, mut i) = (0.0, 0.0);
            for (t, x) in v.iter().enumerate() {
                let a = -2.0 * PI * (k * t) as f64 / 6.0;
                r += x * a.cos();
                i += x * a.sin();
            }
            assert!((spec.re[[0, k]] - r).abs() < 1e-9 && (spec.im[[0, k]] - i).abs() < 1e-9);
        }
    }

    #[test]
    fn roundtrip_and_padding() {
        let x = real(vec![1.0, 4.0, 2.0, 8.0, 5.0]);
        let back = ifft(&fft(&x, None).unwrap(), None).unwrap();
        close(&back.re, &[1.0, 4.0, 2.0, 8.0, 5.0]);
        assert!(back.is_real() || back.im.iter().all(|v| v.abs() < 1e-12));
        assert_eq!(fft(&x, Some(8)).unwrap().re.dim(), (1, 8));
        assert_eq!(fft(&x, Some(3)).unwrap().re.dim(), (1, 3));
    }

    #[test]
    fn columns_are_transformed_independently() {
        let m = Matrix::from_shape_vec((2, 2), vec![1.0, 3.0, 2.0, 5.0]).unwrap();
        let re = fft(&CMatrix::from_real(m), None).unwrap().re;
        close(&re, &[3.0, 8.0, -1.0, -2.0]);
    }

    #[test]
    fn frequency_helpers() {
        close(&fftfreq(4, 8.0), &[0.0, 2.0, -4.0, -2.0]);
        close(&fftfreq(5, 5.0), &[0.0, 1.0, 2.0, -2.0, -1.0]);
        close(&onesided_freq(8, 8.0), &[0.0, 1.0, 2.0, 3.0, 4.0]);
        close(&fftshift(&fftfreq(4, 8.0)), &[-4.0, -2.0, 0.0, 2.0]);
        close(&fftshift(&fftfreq(5, 5.0)), &[-2.0, -1.0, 0.0, 1.0, 2.0]);
        let v = row(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(ifftshift(&fftshift(&v)), v);
        close(&timevec(4, 2.0), &[0.0, 0.5, 1.0, 1.5]);
        assert_eq!(nextpow2(100.0), 7.0);
    }
}
