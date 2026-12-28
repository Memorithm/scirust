//! Row-major patch operations shared by the forward and backward passes.
use super::Tensor;

/// im2col avec pad explicite (usize), pour usage interne par conv2d_forward.
#[allow(clippy::too_many_arguments)]
pub fn im2col_raw(
    input: &Tensor,
    b: usize,
    c: usize,
    h: usize,
    w: usize,
    k: usize,
    s: usize,
    pad: usize,
) -> Tensor {
    let h_out = (h + 2 * pad - k) / s + 1;
    let w_out = (w + 2 * pad - k) / s + 1;
    let chw = c * h * w;
    let n_cols = b * h_out * w_out;
    let mut out = Tensor::zeros(c * k * k, n_cols);
    let fill = |row: usize, orow: &mut [f32]| {
        let c_idx = row / (k * k);
        let rem = row % (k * k);
        let kh = rem / k;
        let kw = rem % k;
        for bi in 0..b
        {
            for ho in 0..h_out
            {
                for wo in 0..w_out
                {
                    let col = bi * h_out * w_out + ho * w_out + wo;
                    let ih = (ho * s + kh) as isize - pad as isize;
                    let iw = (wo * s + kw) as isize - pad as isize;
                    if ih >= 0 && ih < h as isize && iw >= 0 && iw < w as isize
                    {
                        let src = bi * chw + c_idx * h * w + ih as usize * w + iw as usize;
                        orow[col] = input.data[src];
                    }
                }
            }
        }
    };
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        out.data
            .par_chunks_mut(n_cols)
            .enumerate()
            .for_each(|(row, orow)| fill(row, orow));
    }
    #[cfg(not(feature = "rayon"))]
    {
        for row in 0..(c * k * k)
        {
            let st = row * n_cols;
            fill(row, &mut out.data[st..st + n_cols]);
        }
    }
    out
}

/// col2im avec pad explicite (usize). Accumule les contributions chevauchantes.
#[allow(clippy::too_many_arguments)]
pub fn col2im_raw(
    cols: &Tensor,
    b: usize,
    c: usize,
    h: usize,
    w: usize,
    k: usize,
    s: usize,
    pad: usize,
) -> Tensor {
    let h_out = (h + 2 * pad - k) / s + 1;
    let w_out = (w + 2 * pad - k) / s + 1;
    let chw = c * h * w;
    let n_cols = b * h_out * w_out;
    let mut out = Tensor::zeros(b, chw);
    let accum = |bi: usize, oimg: &mut [f32]| {
        for c_idx in 0..c
        {
            for kh in 0..k
            {
                for kw in 0..k
                {
                    let row = (c_idx * k + kh) * k + kw;
                    for ho in 0..h_out
                    {
                        for wo in 0..w_out
                        {
                            let col = bi * h_out * w_out + ho * w_out + wo;
                            let ih = (ho * s + kh) as isize - pad as isize;
                            let iw = (wo * s + kw) as isize - pad as isize;
                            if ih >= 0 && ih < h as isize && iw >= 0 && iw < w as isize
                            {
                                let dst = c_idx * h * w + ih as usize * w + iw as usize;
                                oimg[dst] += cols.data[row * n_cols + col];
                            }
                        }
                    }
                }
            }
        }
    };
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        out.data
            .par_chunks_mut(chw)
            .enumerate()
            .for_each(|(bi, oimg)| accum(bi, oimg));
    }
    #[cfg(not(feature = "rayon"))]
    {
        for bi in 0..b
        {
            let st = bi * chw;
            accum(bi, &mut out.data[st..st + chw]);
        }
    }
    out
}
