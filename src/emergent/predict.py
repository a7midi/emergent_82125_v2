# src/emergent/predict.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple, Optional
import numpy as np

from .rg import CouplingVector


# --------- Lightweight container for plotted curves ----------
@dataclass
class Curve:
    k: np.ndarray
    mean: np.ndarray
    lo: np.ndarray
    hi: np.ndarray


def _get_hooks(hooks: Any):
    """Return a hooks object. If a module was passed, call make_hooks()."""
    if hooks is None:
        from importlib import import_module
        mod = import_module("emergent.physics_maps")
        if hasattr(mod, "make_hooks"):
            return mod.make_hooks()
        return mod
    return hooks


def _as_couplings(g0: Any) -> CouplingVector:
    """
    Accepts:
      • CouplingVector
      • iterable (g_star, lambda_mix) or (g_star, lambda_mix, theta_cp)
    Returns:
      CouplingVector
    """
    if isinstance(g0, CouplingVector):
        return g0
    try:
        seq = list(g0)  # raises TypeError for scalars
    except TypeError as e:
        raise TypeError("g0 must be CouplingVector or an iterable of (g*, λ[, θ]).") from e
    if len(seq) == 2:
        return CouplingVector(g_star=float(seq[0]), lambda_mix=float(seq[1]), theta_cp=0.0)
    if len(seq) == 3:
        return CouplingVector(g_star=float(seq[0]), lambda_mix=float(seq[1]), theta_cp=float(seq[2]))
    raise TypeError("g0 must be CouplingVector or an iterable of length 2 or 3.")


def _mu_grid_from_k(hooks: Any, k_grid: np.ndarray) -> np.ndarray:
    """Map k-grid → μ-grid using hooks.mu_of_k if present, else μ=GeV0·2^{-k}."""
    mu_of_k = getattr(hooks, "mu_of_k", None)
    get_GeV0 = getattr(hooks, "get_GeV0", None)
    if callable(mu_of_k):
        GeV0 = float(get_GeV0()) if callable(get_GeV0) else None
        if GeV0 is None:
            return np.asarray([mu_of_k(float(k)) for k in k_grid], dtype=float)
        return np.asarray([mu_of_k(float(k), GeV0) for k in k_grid], dtype=float)
    # Fallback clock
    GeV0 = float(get_GeV0()) if callable(get_GeV0) else 182.3752
    return np.asarray([GeV0 * (2.0 ** (-float(k))) for k in k_grid], dtype=float)


def predict_weak_mixing_curve(
    g0: Any,
    *,
    q: int,
    R: int,
    k_start: float,
    k_end: float,
    n_grid: int = 121,
    bootstrap: int = 256,
    seed: Optional[int] = None,
    hooks=None,
    param_prior: Optional[Dict[str, float]] = None,
    allow_below_mZ: bool = False,
) -> Tuple[Curve, Dict[str, float]]:
    """
    Paper-mode predictor:
      • If hooks expose anchored (α_EM, sin²θW) at mZ, run ultra-fast one‑loop SM flow with SU(5) normalization.
      • Propagate 1σ via Monte-Carlo bootstrap; bootstrap == 0 returns the central line.
      • Enforce μ ≥ mZ unless allow_below_mZ=True.
      • Also run α3(μ) and compute a light unification χ² along the grid **on inverse couplings**.

    Returns:
      Curve(k, mean, lo, hi) for sin²θW(μ(k)), and a summary dict.
    """
    hooks = _get_hooks(hooks)
    gv0 = _as_couplings(g0)  # retained for API parity with the older API

    # k-grid (inclusive)
    k_grid = np.linspace(float(k_start), float(k_end), int(max(2, n_grid)))
    mu_grid = _mu_grid_from_k(hooks, k_grid)

    # Guard domain
    mu_Z = float(getattr(hooks, "get_mu_Z", lambda: 91.1876)())
    if (mu_grid.min() < mu_Z - 1e-12) and (not allow_below_mZ):
        raise ValueError("Requested range includes μ < mZ. Set allow_below_mZ=True to proceed.")

    # Anchors (central)
    alpha_EM_mZ = float(getattr(hooks, "get_alpha_anchor")())
    sin2_mZ     = float(getattr(hooks, "get_sin2_anchor")())
    alpha3_mZ   = float(getattr(hooks, "get_alpha3_anchor", lambda: 0.1181)())

    # Uncertainties (1σ) and correlation
    sigmas = getattr(hooks, "get_anchor_sigmas",
                     lambda: {"sin2": 0.0, "alpha_EM": 0.0, "alpha3": 0.0})()
    rho    = float(getattr(hooks, "get_anchor_rho", lambda: 0.0)())
    s_s2 = float(sigmas.get("sin2", 0.0))
    s_a  = float(sigmas.get("alpha_EM", 0.0))
    s_a3 = float(sigmas.get("alpha3", 0.0))

    # Summary pre-filled with EW values (used by tests)
    summary: Dict[str, float] = {
        "sin2_thetaW_EW": float(sin2_mZ),
        "alpha_EM_EW": float(alpha_EM_mZ),
        "g_star_EW": float(gv0.g_star),
        "lambda_mix_EW": float(gv0.lambda_mix),
        "theta_cp_EW": float(gv0.theta_cp),
    }

    # Bootstrap sampling over (sin², α_EM) with optional correlation
    rng = np.random.default_rng(seed)
    n_draw = int(max(1, bootstrap))
    cov = np.array([[s_s2**2, rho*s_s2*s_a],
                    [rho*s_s2*s_a, s_a**2]], dtype=float)
    # Protect against singular covariance
    if np.linalg.det(cov) <= 0.0:
        cov = np.diag([max(1e-16, s_s2**2), max(1e-16, s_a**2)])

    draws = rng.multivariate_normal([sin2_mZ, alpha_EM_mZ], cov, size=n_draw)
    sin2_draws = draws[:, 0]
    aEM_draws  = draws[:, 1]
    a3_draws   = rng.normal(loc=alpha3_mZ, scale=max(1e-16, s_a3), size=n_draw)

    # Storage
    S2_samples   = np.zeros((n_draw, mu_grid.size), dtype=float)
    a1inv_samples = np.zeros_like(S2_samples)
    a2inv_samples = np.zeros_like(S2_samples)
    a3inv_samples = np.zeros_like(S2_samples)

    # Per-draw loop
    for i in range(n_draw):
        s2_0  = float(sin2_draws[i])
        aem_0 = float(aEM_draws[i])
        a3_0  = float(a3_draws[i])

        tmp_s2 = []
        tmp_a1inv = []
        tmp_a2inv = []
        tmp_a3inv = []

        for mu in mu_grid:
            a1, a2 = hooks._alpha1_alpha2_at_mu(float(mu), aem_0, s2_0)
            # SM hypercharge back from SU(5) α1
            alphaY = (3.0/5.0) * a1
            s2_mu  = alphaY / (alphaY + a2)
            tmp_s2.append(float(s2_mu))

            a1inv, a2inv, a3inv = hooks.alphas_inv_one_loop_su5(
                float(mu), aEM=aem_0, s2=s2_0, a3=a3_0
            )
            tmp_a1inv.append(a1inv); tmp_a2inv.append(a2inv); tmp_a3inv.append(a3inv)

        S2_samples[i, :]    = np.asarray(tmp_s2, dtype=float)
        a1inv_samples[i, :] = np.asarray(tmp_a1inv, dtype=float)
        a2inv_samples[i, :] = np.asarray(tmp_a2inv, dtype=float)
        a3inv_samples[i, :] = np.asarray(tmp_a3inv, dtype=float)

    # Aggregate bands
    mean = S2_samples.mean(axis=0)
    if bootstrap > 0:
        lo = np.quantile(S2_samples, 0.158655253931, axis=0)   # -1σ
        hi = np.quantile(S2_samples, 0.841344746069, axis=0)   # +1σ
    else:
        lo = mean.copy(); hi = mean.copy()

    # α_i^{-1} mean lines & unification χ² (inverse space)
    a1inv_mean = a1inv_samples.mean(axis=0)
    a2inv_mean = a2inv_samples.mean(axis=0)
    a3inv_mean = a3inv_samples.mean(axis=0)
    x = np.stack([a1inv_mean, a2inv_mean, a3inv_mean], axis=0)
    xu = x.mean(axis=0)                     # best-fit 1/α_U(μ)
    chi2 = ((x - xu) ** 2).sum(axis=0)      # simple L2 χ² proxy
    j_best = int(np.argmin(chi2))
    summary.update({
        "mu_unif_best_GeV": float(mu_grid[j_best]),
        "chi2_unif_min": float(chi2[j_best]),
    })

    # Package
    curve = Curve(k=k_grid, mean=mean, lo=lo, hi=hi)
    return curve, summary
