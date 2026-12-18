"""Rate allocation from relevance to a JPEG quality map (water-filling).

Input: relevance map, rate budget.
Output: quality map.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator

_RD_KEEP = (108.8384, 115.9924, 1.68382, 137.2956, 1.172097, 1., 100.)
_RD_DEG  = (  0.16874, 102.2758, 0.67174, 130.08,   0.391,    1., 100.)


def _R_of_Q(Q, a, b, n):
    """R(Q) = a / (b - Q)^n  (compratio)."""
    return a / np.maximum(b - Q, 1e-9) ** n


def _D_of_Q(Q, c, alpha):
    """D(Q) = c * Q^{-alpha}  (distortion)."""
    return c * np.maximum(Q, 1e-6) ** (-alpha)


def _Q_opt_bisect_vec(lam, w, scale, a, b, n, c, alpha, Q_lo, Q_hi, n_iter=50):
    """Vectorized KKT bisection: find Q* minimising w·D(Q) + λ·scale·R(Q)."""
    Q_lo_arr = np.full_like(w, float(Q_lo), dtype=np.float64)
    Q_hi_arr = np.full_like(w, float(Q_hi), dtype=np.float64)

    def g(Q):
        lhs = w * (c * alpha) * np.maximum(Q, 1e-6) ** (-alpha - 1.0)
        rhs = lam * scale * (a * n) * np.maximum(b - Q, 1e-9) ** (-(n + 1.0))
        return rhs - lhs

    g_lo = g(Q_lo_arr)
    g_hi = g(Q_hi_arr)

    lo = Q_lo_arr.copy()
    hi = Q_hi_arr.copy()
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        g_mid = g(mid)
        lo = np.where(g_mid < 0, mid, lo)
        hi = np.where(g_mid > 0, mid, hi)

    Q_star = 0.5 * (lo + hi)
    Q_star = np.where(g_lo > 0, Q_lo_arr, Q_star)
    Q_star = np.where(g_hi < 0, Q_hi_arr, Q_star)
    return np.clip(Q_star, Q_lo, Q_hi)


RD_V2 = {
    'keep': dict(r0=0.020513035666486948, a=3.3617866184591234, kappa=0.7755118111788317, s0=4.91585671235348,
                 c=0.0050146491689037846, gamma=2.0799820926329144, r_off=0.016073256104869496, d_inf=0.0),
    'deg':  dict(r0=0.002641512227240881, a=0.3062382583659741, kappa=0.7358751054737, s0=5.005349887518932,
                 c=0.0080795515334336, gamma=1.7329428458516707, r_off=-0.001997670449617343, d_inf=7.811718947986626),
}
RD_V2_Q_LO, RD_V2_Q_HI = 2, 100

RD_MODEL = 'v2'


def jpeg_scale(Q):
    """libjpeg quality scaling S(Q) (%)."""
    Q = np.asarray(Q, dtype=np.float64)
    return np.where(Q < 50, 5000.0 / np.maximum(Q, 1e-9), 200.0 - 2.0 * Q)


def rd_v2_R_of_Q(Q, mode):
    p = RD_V2[mode]
    return p['r0'] + p['a'] * (jpeg_scale(Q) + p['s0']) ** (-p['kappa'])


def rd_v2_D_of_R(R, mode):
    p = RD_V2[mode]
    return p['c'] * np.maximum(np.asarray(R, dtype=np.float64) - p['r_off'], 1e-12) ** (-p['gamma']) + p['d_inf']


def rd_v2_Q_of_R(R, mode):
    """Closed-form inverse of R(Q) (continuous Q)."""
    p = RD_V2[mode]
    R = np.asarray(R, dtype=np.float64)
    S = np.maximum((R - p['r0']) / p['a'], 1e-300) ** (-1.0 / p['kappa']) - p['s0']
    Q = np.where(S >= 100.0, 5000.0 / np.maximum(S, 1e-9), (200.0 - S) / 2.0)
    return np.clip(Q, RD_V2_Q_LO, RD_V2_Q_HI)


def rd_v2_R_bounds(mode):
    return float(rd_v2_R_of_Q(RD_V2_Q_LO, mode)), float(rd_v2_R_of_Q(RD_V2_Q_HI, mode))


def rd_v2_R_star(x, lam, mode):
    """Closed-form solution of min_R x*D(R) + lambda*R: R* = clip(r_off + (γ·c·x/λ)^{1/(γ+1)}, R_lo, R_hi)."""
    p = RD_V2[mode]
    lo, hi = rd_v2_R_bounds(mode)
    R = p['r_off'] + (p['gamma'] * p['c'] * np.asarray(x, dtype=np.float64) / lam) ** (1.0 / (p['gamma'] + 1.0))
    return np.clip(R, lo, hi)


def rd_R_of_Q(Q, mode, rd_model=None):
    """Expected rate R(Q) of a mode ('keep'/'deg')."""
    if (rd_model or RD_MODEL) == 'v1':
        a, b, n = (_RD_KEEP if mode == 'keep' else _RD_DEG)[:3]
        return _R_of_Q(np.asarray(Q, dtype=np.float64), a, b, n)
    return rd_v2_R_of_Q(Q, mode)


def _patch_block_index(H, W):
    from implementation.source_coding.AttentionJPEGV2 import attn_patch_block_rects_14x14
    Hp = ((H + 7) // 8) * 8
    Wp = ((W + 7) // 8) * 8
    Bw = Wp // 8
    _, _, rects = attn_patch_block_rects_14x14(Hp, Wp)
    patch_id = np.empty((Hp // 8) * Bw, dtype=np.int32)
    patch_flat_idx = []
    for p in range(196):
        by0, by1, bx0, bx1 = (int(v) for v in rects[p][:4])
        idx = (np.arange(by0, by1)[:, None] * Bw + np.arange(bx0, bx1)[None, :]).ravel()
        patch_id[idx] = p
        patch_flat_idx.append(idx)
    return patch_id, patch_flat_idx


def _waterfilling_v3_rd_v2(H, W, attention_map, R_total, *, block_attn, n_bisect=200):
    """V3 keep/degrade allocation, R-D model v2."""
    N = 196
    patch_id, patch_flat_idx = _patch_block_index(H, W)

    bw = np.asarray(block_attn, dtype=np.float64).ravel()
    bw = np.maximum(np.nan_to_num(bw, nan=0.0, posinf=0.0, neginf=0.0), 1e-12)
    bw = bw / float(bw.sum())
    N_blocks = bw.size
    assert patch_id.size == N_blocks, (patch_id.size, N_blocks)
    N_p = np.bincount(patch_id, minlength=N).astype(np.float64)
    W_p = np.bincount(patch_id, weights=bw, minlength=N)
    wbar = W_p / N_p

    R_total = float(np.clip(R_total, 0.0, 1.0))
    target = float(N_blocks) * R_total

    def solve(lam):
        Rk = rd_v2_R_star(bw, lam, 'keep')
        cost_k = np.bincount(patch_id, weights=bw * rd_v2_D_of_R(Rk, 'keep') + lam * Rk, minlength=N)
        Rd = rd_v2_R_star(wbar, lam, 'deg')
        cost_d = W_p * rd_v2_D_of_R(Rd, 'deg') + lam * N_p * Rd
        keep = cost_k <= cost_d
        rate = float(np.sum(np.where(keep, np.bincount(patch_id, weights=Rk, minlength=N), N_p * Rd)))
        return keep, Rk, Rd, rate

    log_lo, log_hi = np.log(1e-12), np.log(1e12)
    for _ in range(n_bisect):
        mid = 0.5 * (log_lo + log_hi)
        if solve(np.exp(mid))[3] > target:
            log_lo = mid
        else:
            log_hi = mid
        if log_hi - log_lo < 1e-10:
            break
    lam_star = float(np.exp(log_hi))
    keep_mask, Rk, Rd, _ = solve(lam_star)

    Q_blk = np.clip(np.round(rd_v2_Q_of_R(Rk, 'keep')), RD_V2_Q_LO, RD_V2_Q_HI).astype(np.uint8)
    Qd = np.clip(np.round(rd_v2_Q_of_R(Rd, 'deg')), RD_V2_Q_LO, RD_V2_Q_HI).astype(np.uint8)

    R_keep_sum = np.bincount(patch_id, weights=rd_v2_R_of_Q(Q_blk, 'keep'), minlength=N)
    R_deg_patch = rd_v2_R_of_Q(Qd, 'deg')
    q_deg_196 = Qd.copy()
    q_deg_196[keep_mask] = 0
    keep_block_q = {p: Q_blk[patch_flat_idx[p]] for p in range(N) if keep_mask[p]}
    return keep_mask, q_deg_196, R_keep_sum, R_deg_patch, keep_block_q, lam_star


def attention_map_to_quality_map_waterfilling_v3(H, W, attention_map, R_total, *, block_attn, rd_model=None, **kwargs):
    """V3/V4 keep/degrade allocation."""
    if (rd_model or RD_MODEL) == 'v1':
        return _waterfilling_v3_v1(H, W, attention_map, R_total, block_attn=block_attn, **kwargs)
    return _waterfilling_v3_rd_v2(H, W, attention_map, R_total, block_attn=block_attn, **kwargs)


def _waterfilling_v3_v1(
    H: int,
    W: int,
    attention_map,
    R_total: float,
    *,
    block_attn: np.ndarray,
    max_expand_steps: int = 60,
    max_bisect_steps: int = 60,
    tol_rel: float = 1e-6,
    mu_min: float = 1e-15,
):
    """[v1, not the default; for comparison] V3 unified water-filling: per-block keep cost + per-patch degrade
    cost."""
    N = 196
    from implementation.source_coding.AttentionJPEGV2 import attn_patch_block_rects_14x14
    Hp = ((H + 7) // 8) * 8
    Wp = ((W + 7) // 8) * 8
    Bw = Wp // 8
    _, _, rects = attn_patch_block_rects_14x14(Hp, Wp)

    w = np.asarray(attention_map, dtype=np.float64).ravel()
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    w = np.maximum(w, 1e-12)
    w /= float(np.sum(w))

    bw_flat = np.asarray(block_attn, dtype=np.float64).ravel()
    bw_flat = np.maximum(bw_flat, 1e-12)

    N_total_blocks = bw_flat.size
    patch_id = np.empty(N_total_blocks, dtype=np.int32)
    patch_flat_idx = []
    for p in range(N):
        by0, by1, bx0, bx1 = int(rects[p][0]), int(rects[p][1]), int(rects[p][2]), int(rects[p][3])
        rows = np.arange(by0, by1)
        cols = np.arange(bx0, bx1)
        idx  = (rows[:, None] * Bw + cols[None, :]).ravel()
        patch_id[idx] = p
        patch_flat_idx.append(idx)

    N_blocks  = N_total_blocks
    R_total   = float(np.clip(R_total, 0.0, 1.0))
    target    = float(N_blocks) * R_total

    avg_bc    = float(N_blocks) / N
    deg_scale = np.full(N, avg_bc, dtype=np.float64)

    a_k, b_k, n_k, c_k, al_k, Ql_k, Qh_k = _RD_KEEP

    a_d, b_d, n_d, c_d, al_d, Ql_d, Qh_d = _RD_DEG

    def _eval_deg(lam):
        Q = _Q_opt_bisect_vec(lam, w, deg_scale, a_d, b_d, n_d, c_d, al_d, Ql_d, Qh_d,
                              n_iter=20)
        R = _R_of_Q(Q, a_d, b_d, n_d)
        D = _D_of_Q(Q, c_d, al_d)
        return Q, R, w * D + lam * deg_scale * R

    def unified_sum(lam):
        Q_blk   = _Q_opt_bisect_vec(lam, bw_flat, 1.0, a_k, b_k, n_k, c_k, al_k, Ql_k, Qh_k,
                                    n_iter=20)
        R_blk   = _R_of_Q(Q_blk, a_k, b_k, n_k)
        D_blk   = _D_of_Q(Q_blk, c_k, al_k)
        cost_b  = bw_flat * D_blk + lam * R_blk

        cost_k  = np.bincount(patch_id, weights=cost_b, minlength=N)
        Rk_sum  = np.bincount(patch_id, weights=R_blk,  minlength=N)

        _, Rd, cost_d = _eval_deg(lam)

        keep = cost_k <= cost_d
        return float(np.sum(np.where(keep, Rk_sum, deg_scale * Rd)))

    def _bisect_lam(sum_fn, tgt):
        lam_high = float(mu_min)
        for _ in range(max_expand_steps):
            if sum_fn(lam_high) <= tgt:
                break
            lam_high *= 2.0
        if sum_fn(lam_high) > tgt:
            return lam_high
        lam_l, lam_r, lam_star = float(mu_min), lam_high, lam_high
        denom = max(tgt, 1e-12)
        for _ in range(max_bisect_steps):
            lam_m = 0.5 * (lam_l + lam_r)
            s_m   = sum_fn(lam_m)
            if abs(s_m - tgt) / denom <= tol_rel:
                return lam_m
            if s_m > tgt:
                lam_l = lam_m
            else:
                lam_r = lam_m
            lam_star = lam_m
        return lam_star

    lam_star = _bisect_lam(unified_sum, target)

    Q_blk   = _Q_opt_bisect_vec(lam_star, bw_flat, 1.0, a_k, b_k, n_k, c_k, al_k, Ql_k, Qh_k)
    R_blk   = _R_of_Q(Q_blk, a_k, b_k, n_k)
    D_blk   = _D_of_Q(Q_blk, c_k, al_k)
    cost_b  = bw_flat * D_blk + lam_star * R_blk
    cost_k  = np.bincount(patch_id, weights=cost_b, minlength=N)
    Rk_sum  = np.bincount(patch_id, weights=R_blk,  minlength=N)

    Qd, Rd, cost_d = _eval_deg(lam_star)

    keep_mask   = cost_k <= cost_d
    R_deg_patch = Rd

    q_deg_196 = np.clip(np.floor(Qd).astype(np.int32), 1, 100).astype(np.uint8)
    q_deg_196[keep_mask] = 0

    Q_blk_int = np.clip(np.floor(Q_blk).astype(np.int32), 1, 100).astype(np.uint8)
    keep_block_q: dict = {}
    for p in range(N):
        if keep_mask[p]:
            keep_block_q[p] = Q_blk_int[patch_flat_idx[p]]

    return keep_mask, q_deg_196, Rk_sum, R_deg_patch, keep_block_q, lam_star


def attention_map_to_quality_map(H, W, attention_map, top_k_percent=30, quality_min=10, quality_max=95):
    """Convert attention rollout to per-8x8-block JPEG quality map (binary top-K)."""
    assert H % 8 == 0 and W % 8 == 0

    x = np.arange(14) / 13
    y = np.arange(14) / 13
    attn = np.asarray(attention_map).reshape((14, 14))
    f = RegularGridInterpolator((y, x), attn, method="linear", bounds_error=False, fill_value=None)

    num_blocks_H, num_blocks_W = H // 8, W // 8
    y_new = np.linspace(0, 1, num_blocks_H)
    x_new = np.linspace(0, 1, num_blocks_W)
    Y, X = np.meshgrid(y_new, x_new, indexing="ij")
    pts = np.stack([Y.ravel(), X.ravel()], axis=-1)
    attn_interp = f(pts).reshape(num_blocks_H, num_blocks_W)

    k_threshold = np.percentile(attn_interp, 100 - top_k_percent)
    quality_map = np.where(attn_interp >= k_threshold, quality_max, quality_min).astype(np.int32)
    return quality_map.reshape(-1)


def attention_map_to_quality_map_waterfilling(
    H,
    W,
    attention_map,
    R_total,
    *,
    use_interp=True,
    eps_w=1e-12,
    mu_min=1e-12,
    max_expand_steps=80,
    max_bisect_steps=80,
    tol_rel=1e-6,
):
    """Convert attention rollout to per-8x8-block JPEG quality map via water-filling."""
    assert H % 8 == 0 and W % 8 == 0

    attn = np.asarray(attention_map, dtype=np.float64).reshape((14, 14))
    num_blocks_H, num_blocks_W = H // 8, W // 8

    if use_interp:
        x = np.arange(14, dtype=np.float64) / 13.0
        y = np.arange(14, dtype=np.float64) / 13.0
        f = RegularGridInterpolator((y, x), attn, method="linear", bounds_error=False, fill_value=None)
        y_new = np.linspace(0.0, 1.0, num_blocks_H, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num_blocks_W, dtype=np.float64)
        Y, X = np.meshgrid(y_new, x_new, indexing="ij")
        pts = np.stack([Y.ravel(), X.ravel()], axis=-1)
        attn_interp = f(pts).reshape(num_blocks_H, num_blocks_W)
    else:
        ph_idx = np.minimum(np.arange(num_blocks_H) * 14 // num_blocks_H, 13)
        pw_idx = np.minimum(np.arange(num_blocks_W) * 14 // num_blocks_W, 13)
        attn_interp = attn[np.ix_(ph_idx, pw_idx)]

    w = np.asarray(attn_interp, dtype=np.float64).reshape(-1)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    w = np.maximum(w, 0.0)
    w = np.maximum(w, float(eps_w))
    w_sum = float(np.sum(w))
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        w = np.ones_like(w, dtype=np.float64)
        w_sum = float(w.size)
    w /= w_sum

    N = w.size
    a, b = 0.0722, 0.0485
    R_avg = float(np.clip(float(R_total) if np.isfinite(float(R_total)) else a, a, 1.0))
    R_target_sum = float(N * R_avg)

    def sum_R(mu: float) -> float:
        mu = max(float(mu), float(mu_min))
        return float(N * a + np.sum(np.sqrt(b * (w / mu))))

    mu_low = float(mu_min)
    s_low = sum_R(mu_low)
    mu_high = float(mu_low)
    s_high = float(s_low)

    for _ in range(int(max_expand_steps)):
        if s_high <= R_target_sum:
            break
        mu_high *= 2.0
        s_high = sum_R(mu_high)

    if s_high > R_target_sum:
        mu_star = mu_high
    else:
        mu_l, mu_r = mu_low, mu_high
        denom = max(float(R_target_sum), 1e-12)
        mu_star = mu_r
        for _ in range(int(max_bisect_steps)):
            mu_m = 0.5 * (mu_l + mu_r)
            s_m = sum_R(mu_m)
            if abs(s_m - R_target_sum) / denom <= float(tol_rel):
                mu_star = mu_m
                break
            if s_m > R_target_sum:
                mu_l = mu_m
            else:
                mu_r = mu_m
            mu_star = mu_m

    mu_star = max(float(mu_star), float(mu_min))
    R_i = a + np.sqrt(b * (w / mu_star))
    R_i = np.minimum(R_i, 1.0)

    Q_float = (970.0 / 9.0) - (70.0 / (9.0 * np.maximum(R_i, 1e-12)))
    Q_int = np.floor(Q_float).astype(np.int32)
    Q_int = np.clip(Q_int, 1, 100).astype(np.int32)
    return Q_int.reshape(-1)
