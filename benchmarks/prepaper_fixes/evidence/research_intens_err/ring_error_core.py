"""Prototype of data-based errors for the clipped ring average of isoster.

Nothing here modifies isoster. The ring is read exactly as
``isoster.sampling.extract_isophote_data`` reads it (samples uniform in polar
angle, ``n = max(64, int(2*pi*sma))``, bilinear or prefiltered cubic B-spline,
nearest-pixel mask lookup, one 3-sigma clip pass about the mean), and every
sample is also written as an explicit linear combination of pixels,

    s_i = sum_p K_ip I_p ,

so that the clipped average ``sum_i w_i s_i`` (weights sum to one) is
``sum_p c_p I_p`` with ``c = K^T w``.

Interpolation kernels
---------------------
* bilinear: the four surrounding pixels, weights (1-u, u) per axis.
* cubic: scipy evaluates a cubic B-spline whose coefficients come from the
  recursive prefilter (``spline_filter``, mirror boundary). Seen from the
  pixels this is the *cardinal* cubic spline
  ``eta(t) = sum_j sqrt(3) z^|j| beta3(t - j)``, ``z = sqrt(3) - 2``, which
  decays by |z| = 0.268 per pixel; it is truncated at ``half_width`` pixels
  each side of the sample. The mirror boundary is reproduced by reflecting
  pixel indices about the edge pixel (validate_kernel.py).

Sample covariance
-----------------
Under a pixel-noise model with covariance S, the samples have covariance
``G = K S K^T`` (N x N, sparse, banded along the ring). Three models:
  white  S = sigma^2 * 1      (sigma unknown, estimated from the residuals)
  map    S = diag(V)          (V = the variance map)
  corr   S = sigma^2 * R      (R = stationary correlation of smoothed noise)
Then Var(average) = w^T G w and E[RSS] = tr((1 - H) G), with H the hat matrix
of isoster's 5-term harmonic fit. Hence sigma_hat^2 = RSS / tr((1 - H) G_unit).

Error methods (``ring_errors``)
-------------------------------
current        rms/sqrt(N) (rms about the 5-term fit), x sqrt(pi/2) for the median;
               with a map 1/sqrt(sum 1/v_i) (median: isoster's heteroscedastic form)
exact_white    sqrt(sigma_hat^2 w^T G1 w), sigma_hat^2 = RSS / tr((1-H) G1)     [a]
exact_approx   as exact_white with tr(H G1) ~ sum_i h_ii g_i, g_i = sum_j G1_ij  [a, cheap]
exact_noH      as exact_white with tr(H G1) dropped                              [a, ablation]
exact_naive    sqrt(rms^2 w^T G1 w)  (no smoothing correction)                   [a, ablation]
exact_map      sqrt(w^T K diag(V) K^T w)                                         [a]
exact_corr     as exact_white with G1 = K R K^T (needs the noise correlation R)  [a + correction]
hacL           Newey-West (Bartlett, L lags) variance of the mean of the residuals [b]
pixel_count    rms / sqrt(number of distinct nearest pixels)                     [c]
arc_length     rms / sqrt(arc length in pixels)                                  [c]
arc_kernel     rms / sqrt(kappa * arc length), kappa = mean 1-D sum eta^2         [c]
jackknife      block jackknife of the average, 16 contiguous blocks              [d]
jackknife_res  block jackknife of the mean residual, 16 contiguous blocks        [d]
For the median, the exact methods use the asymptotic variance of the median of
correlated Gaussian samples, sum_ij arcsin(rho_ij) / (2 pi N^2 fbar^2) with
fbar = mean_i 1/sqrt(2 pi v_i); ``*_pi2`` keys use Var(mean) * pi/2 instead.
The other methods multiply by sqrt(pi/2).
"""

import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates, spline_filter

SQRT3 = np.sqrt(3.0)
POLE = SQRT3 - 2.0


def bspline3(u):
    """Centred cubic B-spline beta3(u)."""
    a = np.abs(u)
    out = np.zeros_like(a)
    inner = a < 1.0
    outer = (a >= 1.0) & (a < 2.0)
    out[inner] = 2.0 / 3.0 - a[inner] ** 2 + 0.5 * a[inner] ** 3
    out[outer] = (2.0 - a[outer]) ** 3 / 6.0
    return out


def cardinal_cubic(t, terms=16):
    """Cardinal cubic spline eta(t): the pixel weight of a cubic read at offset t."""
    t = np.asarray(t, dtype=float)
    j = np.arange(-terms, terms + 1)
    return (SQRT3 * POLE ** np.abs(j) * bspline3(t[..., None] - j)).sum(-1)


def axis_weights(coord, order, half_width):
    """Pixel indices (unreflected) and weights along one axis, shape (n, taps)."""
    base = np.floor(coord).astype(np.intp)
    if order == 1:
        offsets = np.array([0, 1])
        idx = base[:, None] + offsets
        t = coord[:, None] - idx
        return idx, np.clip(1.0 - np.abs(t), 0.0, None)
    offsets = np.arange(-half_width + 1, half_width + 1)
    idx = base[:, None] + offsets
    return idx, cardinal_cubic(coord[:, None] - idx)


def convolve_axis(idx, wts, kernel_1d):
    """Convolve per-sample 1-D weights with a symmetric 1-D kernel (for R = r x r)."""
    m = kernel_1d.size // 2
    n, taps = wts.shape
    out = np.zeros((n, taps + 2 * m))
    for k in range(kernel_1d.size):
        out[:, k : k + taps] += wts * kernel_1d[k]
    new_idx = idx[:, :1] - m + np.arange(taps + 2 * m)
    return new_idx, out


def mirror_index(idx, length):
    """Whole-sample symmetric reflection about the edge pixels (scipy 'mirror')."""
    if length == 1:
        return np.zeros_like(idx)
    period = 2 * (length - 1)
    m = np.mod(idx, period)
    return np.where(m > length - 1, period - m, m)


def kernel_matrix(x, y, shape, order, half_width=4, kernel_1d=None, reflect=True):
    """Sparse K (n_samples x n_pixels): sample i = sum_p K[i, p] * image.flat[p].

    With ``kernel_1d`` the per-axis weights are first convolved with it, giving K R
    for a separable correlation R = r x r (indices then clipped to the image).
    """
    h, w = shape
    iy, wy = axis_weights(y, order, half_width)
    ix, wx = axis_weights(x, order, half_width)
    if kernel_1d is not None:
        iy, wy = convolve_axis(iy, wy, kernel_1d)
        ix, wx = convolve_axis(ix, wx, kernel_1d)
    if reflect:
        iy = mirror_index(iy, h)
        ix = mirror_index(ix, w)
    n, ty = iy.shape
    tx = ix.shape[1]
    vals = (wy[:, :, None] * wx[:, None, :]).reshape(-1)
    rows = np.repeat(np.arange(n), ty * tx)
    yy = np.repeat(iy, tx, axis=1).reshape(-1)
    xx = np.tile(ix, (1, ty)).reshape(-1)
    ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    K = sparse.csr_matrix((vals[ok], (rows[ok], yy[ok] * w + xx[ok])), shape=(n, h * w))
    K.sum_duplicates()
    return K


def ring_positions(sma, eps, pa, x0, y0):
    """Positions of isoster's polar-angle-uniform ring samples."""
    n = max(64, int(2 * np.pi * sma))
    phi = 2.0 * np.pi * np.arange(n) / n
    r = sma * (1.0 - eps) / np.sqrt(((1.0 - eps) * np.cos(phi)) ** 2 + np.sin(phi) ** 2)
    xr, yr = r * np.cos(phi), r * np.sin(phi)
    x = x0 + xr * np.cos(pa) - yr * np.sin(pa)
    y = y0 + xr * np.sin(pa) + yr * np.cos(pa)
    return phi, x, y


def prepare(image, order):
    """Sampling array: the image (bilinear) or its cubic spline coefficients."""
    return image if order == 1 else spline_filter(image, order=3)


def harmonic_design(phi, max_order=2):
    cols = [np.ones_like(phi)]
    for k in range(1, max_order + 1):
        cols += [np.sin(k * phi), np.cos(k * phi)]
    return np.column_stack(cols)


def sigma_clip_keep(values, sclip=3.0, nclip=1):
    """Boolean keep-mask of isoster's sigma_clip (mean +- sclip*std, ddof 0)."""
    keep = np.ones(values.size, bool)
    for _ in range(nclip):
        v = values[keep]
        if v.size < 3:
            break
        m, s = v.mean(), v.std()
        new = keep & (values >= m - sclip * s) & (values <= m + sclip * s)
        if new.sum() == keep.sum():
            break
        keep = new
    return keep


def kernel_kappa(order, half_width=4, n_grid=2001):
    """Mean over sub-pixel offset u of sum_q eta(u - q)^2 (1-D kernel norm)."""
    u = np.linspace(0, 1, n_grid, endpoint=False)
    _, wts = axis_weights(u, order, half_width)
    return float((wts**2).sum(1).mean())


KAPPA = {1: kernel_kappa(1), 3: kernel_kappa(3)}


def elliptical_radius(x, y, x0, y0, eps, pa):
    dx, dy = x - x0, y - y0
    xr = dx * np.cos(pa) + dy * np.sin(pa)
    yr = -dx * np.sin(pa) + dy * np.cos(pa)
    return np.sqrt(xr**2 + (yr / (1.0 - eps)) ** 2)


def geometry_jacobian(sma, x0, y0, eps, pa):
    """D (n x 4): change of the isophote's elliptical radius at each sample per unit change
    of (x0, y0, eps, pa) of the sampled ellipse, the samples keeping their polar angles."""
    base = np.array([x0, y0, eps, pa], float)
    steps = np.array([1e-3, 1e-3, 1e-4, 1e-4])
    cols = []
    for k in range(4):
        hi, lo = base.copy(), base.copy()
        hi[k] += steps[k]
        lo[k] -= steps[k]
        _, xh, yh = ring_positions(sma, hi[2], hi[3], hi[0], hi[1])
        _, xl, yl = ring_positions(sma, lo[2], lo[3], lo[0], lo[1])
        cols.append((elliptical_radius(xh, yh, x0, y0, eps, pa) - elliptical_radius(xl, yl, x0, y0, eps, pa)) / (2 * steps[k]))
    return np.column_stack(cols)


def geometry_coupled_weights(w, A, D, fit_weights=None):
    """u = w - P^T (P D)^-T D^T w: the ring average's sensitivity to the sample noise once the
    geometry has been refitted to zero the four first/second harmonics (linear theory).

    P (4 x N) maps samples to the harmonic coefficients of isoster's 5-term (W)LS fit.
    """
    W = np.ones(A.shape[0]) if fit_weights is None else fit_weights
    AtW = A.T * W
    P = np.linalg.solve(AtW @ A, AtW)[1:5]
    return w - P.T @ np.linalg.solve((P @ D).T, D.T @ w)


class Ring:
    """Geometry-dependent part of a ring: positions, validity, K and sample covariances.

    Built once per (geometry, mask, image shape, order) and reused across noise
    realisations at fixed geometry. ``corr_1d`` is the 1-D factor r of a separable
    pixel-noise correlation R = r x r (unit centre); ``variance_map`` adds G_map.
    """

    def __init__(self, shape, sma, eps, pa, x0, y0, order, mask=None, half_width=4, corr_1d=None, variance_map=None):
        h, w = shape
        self.shape = shape
        self.sma, self.eps = sma, eps
        self.order = order
        self.geometry = (x0, y0, eps, pa)
        phi, x, y = ring_positions(sma, eps, pa, x0, y0)
        self.n_total = phi.size
        valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
        if mask is not None:
            xi = np.clip((x + 0.5).astype(np.intp), 0, w - 1)
            yi = np.clip((y + 0.5).astype(np.intp), 0, h - 1)
            valid &= ~mask[yi, xi]
        self.ring_index = np.nonzero(valid)[0]
        self.D = geometry_jacobian(sma, x0, y0, eps, pa)[valid]
        self.phi = phi[valid]
        self.x, self.y = x[valid], y[valid]
        self.K = kernel_matrix(self.x, self.y, shape, order, half_width)
        self.G1 = (self.K @ self.K.T).tocsr()
        self.Gcorr = None
        if corr_1d is not None:
            KR = kernel_matrix(self.x, self.y, shape, order, half_width, kernel_1d=corr_1d)
            self.Gcorr = (KR @ self.K.T).tocsr()
        self.Gmap = None
        self.v_bilinear = None
        if variance_map is not None:
            self.Gmap = (self.K @ sparse.diags(variance_map.ravel()) @ self.K.T).tocsr()
            self.v_bilinear = map_coordinates(variance_map, np.vstack([self.y, self.x]), order=1)
        self.design = harmonic_design(self.phi)
        self.design4 = harmonic_design(self.phi, 4)
        step = np.hypot(np.roll(x, -1) - x, np.roll(y, -1) - y)
        self.arc = step[valid]

    def read(self, sampling_array):
        return map_coordinates(
            sampling_array, np.vstack([self.y, self.x]), order=self.order, mode="constant", cval=np.nan, prefilter=False
        )


def hac_variance(resid, ring_index, n_total, full_ring, max_lag):
    """Newey-West variance of the mean of `resid` (Bartlett weights, lags in ring samples)."""
    n = resid.size
    lookup = np.full(n_total, -1)
    lookup[ring_index] = np.arange(n)
    total = float(resid @ resid)
    for lag in range(1, max_lag + 1):
        partner = ring_index + lag
        if full_ring:
            partner = partner % n_total
        inside = partner < n_total
        j = np.full(n, -1)
        j[inside] = lookup[partner[inside]]
        ok = j >= 0
        total += 2.0 * (1.0 - lag / (max_lag + 1.0)) * float(resid[ok] @ resid[j[ok]])
    return max(total, 0.0) / n**2


def block_jackknife(values, n_blocks=16):
    n = values.size
    if n < 2 * n_blocks:
        n_blocks = max(2, n // 2)
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    total = values.sum()
    pseudo = np.array([(total - values[a:b].sum()) / (n - (b - a)) for a, b in zip(edges[:-1], edges[1:])])
    return (n_blocks - 1) / n_blocks * np.sum((pseudo - pseudo.mean()) ** 2)


def median_variance(G, n):
    """Asymptotic variance of the median of Gaussian samples with covariance G."""
    d = G.diagonal()
    Gc = G.tocoo()
    rho = np.clip(Gc.data / np.sqrt(d[Gc.row] * d[Gc.col]), -1.0, 1.0)
    fbar = np.mean(1.0 / np.sqrt(2.0 * np.pi * d))
    return float(np.arcsin(rho).sum() / (2.0 * np.pi * n**2 * fbar**2)), float(np.arcsin(rho).sum() / rho.sum())


def ring_errors(ring, samples, integrator="mean", weighted=False, sclip=3.0, nclip=1, hac_lags=(2, 4, 8), n_blocks=16):
    """Clipped average of one ring read and every candidate error for it (dict).

    `samples` are the values read at ring.x, ring.y (same order). `weighted`
    uses inverse bilinear-variance weights (needs ring.Gmap), as isoster's WLS.
    """
    finite = np.isfinite(samples)
    keep = finite.copy()
    keep[finite] = sigma_clip_keep(samples[finite], sclip, nclip)
    idx = np.nonzero(keep)[0]
    s = samples[idx]
    n = s.size
    A = ring.design[idx]
    G1 = ring.G1[idx][:, idx]
    full_ring = ring.ring_index.size == ring.n_total

    coef, *_ = np.linalg.lstsq(A, s, rcond=None)
    resid = s - A @ coef
    rms = resid.std()
    rss = float(resid @ resid)

    if weighted:
        inv_v = 1.0 / ring.v_bilinear[idx]
        w = inv_v / inv_v.sum()
    else:
        w = np.full(n, 1.0 / n)
    median = integrator == "median"
    value = float(np.median(s)) if median else float(w @ s)
    out = {"value": value, "n": n, "rms": rms}
    fit_w = 1.0 / ring.v_bilinear[idx] if ring.v_bilinear is not None else None
    try:
        u = geometry_coupled_weights(w, A, ring.D[idx], fit_w)
    except np.linalg.LinAlgError:
        u = np.full(n, np.nan)
    root_pi2 = np.sqrt(np.pi / 2.0)

    # ---- current isoster conventions: without a map (rms) and with one (sampled variances)
    out["current"] = rms / np.sqrt(n) * (root_pi2 if median else 1.0)
    if ring.v_bilinear is not None:
        v = ring.v_bilinear[idx]
        out["current_map"] = (
            np.sqrt(np.pi * n / (2.0 * np.sum(1.0 / np.sqrt(v)) ** 2)) if median else np.sqrt(1.0 / np.sum(1.0 / v))
        )

    # ---- method (a): exact linear propagation
    M = np.linalg.inv(A.T @ A)
    trace_G = G1.diagonal().sum()
    GA = np.asarray(G1 @ A)
    trace_HG = float(np.trace(M @ (A.T @ GA)))
    leverage = np.einsum("ij,jk,ik->i", A, M, A)
    g_row = np.asarray(G1.sum(axis=1)).ravel()
    trace_HG_approx = float(leverage @ g_row)
    sigma2 = rss / (trace_G - trace_HG)
    sigma2_approx = rss / (trace_G - trace_HG_approx)
    sigma2_noH = rss / trace_G
    wGw = float(w @ (G1 @ w))
    out["sigma_pixel_hat"] = np.sqrt(sigma2)
    out["mean_sample_var_factor"] = trace_G / n
    out["redundancy"] = wGw * n**2 / trace_G if not weighted else np.nan  # Var(mean) / (mean v_i / N)
    out["trace_H_factor"] = trace_HG / trace_G * n / 5.0  # 1 for independent samples

    # residuals about a 9-term (orders 1-4) fit: removes a3/a4-like structure too
    A4 = ring.design4[idx]
    if n > 12:
        coef4, *_ = np.linalg.lstsq(A4, s, rcond=None)
        resid4 = s - A4 @ coef4
        M4 = np.linalg.inv(A4.T @ A4)
        sigma2_h4 = float(resid4 @ resid4) / (trace_G - float(np.trace(M4 @ (A4.T @ np.asarray(G1 @ A4)))))
    else:
        sigma2_h4 = np.nan

    if median:
        var_med_unit, r_med = median_variance(G1, n)
        out["median_ratio_R"] = r_med
        out["exact_white"] = np.sqrt(sigma2 * var_med_unit)
        out["exact_approx"] = np.sqrt(sigma2_approx * var_med_unit)
        out["exact_noH"] = np.sqrt(sigma2_noH * var_med_unit)
        out["exact_naive"] = np.sqrt(rms**2 * var_med_unit)
        out["exact_white_pi2"] = np.sqrt(sigma2 * wGw * np.pi / 2)
        out["exact_h4"] = np.sqrt(sigma2_h4 * var_med_unit)
    else:
        out["exact_white"] = np.sqrt(sigma2 * wGw)
        out["exact_approx"] = np.sqrt(sigma2_approx * wGw)
        out["exact_noH"] = np.sqrt(sigma2_noH * wGw)
        out["exact_naive"] = np.sqrt(rms**2 * wGw)
        out["exact_h4"] = np.sqrt(sigma2_h4 * wGw)

    if ring.Gmap is not None:
        Gm = ring.Gmap[idx][:, idx]
        if median:
            out["exact_map"] = np.sqrt(median_variance(Gm, n)[0])
            out["exact_map_pi2"] = np.sqrt(float(w @ (Gm @ w)) * np.pi / 2)
        else:
            out["exact_map"] = np.sqrt(float(w @ (Gm @ w)))

    if ring.Gcorr is not None:
        Gr = ring.Gcorr[idx][:, idx]
        tr_r = Gr.diagonal().sum()
        tr_hr = float(np.trace(M @ (A.T @ np.asarray(Gr @ A))))
        sigma2_r = rss / (tr_r - tr_hr)
        if median:
            out["exact_corr"] = np.sqrt(sigma2_r * median_variance(Gr, n)[0])
        else:
            out["exact_corr"] = np.sqrt(sigma2_r * float(w @ (Gr @ w)))
        if ring.Gmap is not None:
            # map gives the per-pixel variance; R supplies the correlation (uniform map assumed)
            sig2_map = float(np.mean(ring.v_bilinear))  # uniform maps only in the tests
            out["exact_map_corr"] = np.sqrt(sig2_map * (median_variance(Gr, n)[0] if median else float(w @ (Gr @ w))))

    # ---- geometry-coupled versions: Var_total = u^T G u (mean); median adds the same geometry term
    def coupled(key, Gsub, sig2):
        geom_term = sig2 * (float(u @ (Gsub @ u)) - float(w @ (Gsub @ w)))
        out[key + "_geom"] = np.sqrt(out[key] ** 2 + geom_term) if np.isfinite(geom_term) else np.nan

    coupled("exact_white", G1, sigma2)
    coupled("current", G1, rms**2 / (trace_G / n))  # current error plus the exact geometry term
    if ring.Gmap is not None:
        coupled("exact_map", ring.Gmap[idx][:, idx], 1.0)
    if ring.Gcorr is not None:
        coupled("exact_corr", ring.Gcorr[idx][:, idx], sigma2_r)

    # ---- method (b): residual autocorrelation (HAC)
    factor = root_pi2 if median else 1.0
    for L in hac_lags:
        out[f"hac{L}"] = factor * np.sqrt(hac_variance(resid, ring.ring_index[idx], ring.n_total, full_ring, L))

    # ---- method (c): counting
    xi = (ring.x[idx] + 0.5).astype(int)
    yi = (ring.y[idx] + 0.5).astype(int)
    n_pix = np.unique(yi * ring.shape[1] + xi).size
    arc = ring.arc[idx].sum()
    out["pixel_count"] = factor * rms / np.sqrt(n_pix)
    out["arc_length"] = factor * rms / np.sqrt(arc)
    out["arc_kernel"] = factor * rms / np.sqrt(KAPPA[ring.order] * arc)

    # ---- method (d): block jackknife
    out["jackknife"] = factor * np.sqrt(block_jackknife(s, n_blocks))
    out["jackknife_res"] = factor * np.sqrt(block_jackknife(resid, n_blocks))
    return out


def gaussian_corr_1d(sigma_smooth, radius=None):
    """1-D factor r of the correlation of Gaussian-smoothed white noise (unit centre).

    Uses the same discrete kernel as scipy.ndimage.gaussian_filter (truncate=4).
    """
    from scipy.ndimage import _filters  # noqa: PLC2701

    g = _filters._gaussian_kernel1d(sigma_smooth, 0, int(4.0 * sigma_smooth + 0.5))[::-1]
    r = np.correlate(g, g, mode="full")
    r = r / r[r.size // 2]
    if radius is not None and radius < r.size // 2:
        c = r.size // 2
        r = r[c - radius : c + radius + 1]
    return r
