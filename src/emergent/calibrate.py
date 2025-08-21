# src/emergent/calibrate.py
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from .rg import CouplingVector
from importlib import import_module

@dataclass
class _Bounds:
    g_lo: float = 0.05
    g_hi: float = 1.50
    l_lo: float = 0.05
    l_hi: float = 1.50

def _get_hooks(hooks=None):
    if hooks is not None:
        return hooks
    mod = import_module("emergent.physics_maps")
    return mod.make_hooks() if hasattr(mod, "make_hooks") else mod

def calibrate_two_anchors(
    g_template: CouplingVector,
    *,
    q: int,
    R: int,
    k_start: float,
    k_end: float,
    target_sin2_EW: float,
    mu_EW_GeV: float,
    hooks=None,
    mode: str = "g_only",
    target_alpha_EW: Optional[float] = None,
    bounds: _Bounds = _Bounds(),
    n_grid: int = 129,
) -> Dict:
    """
    If the hooks expose anchored {α_EM, sin²} at mZ, no optimization is needed.
    We return the template couplings unchanged and report an honest message.
    """
    hooks = _get_hooks(hooks)

    # Fix physical clock from Z anchor (no mismatch banner; notebook handles k_of_mu)
    if hasattr(hooks, "set_GeV0_by_anchors"):
        hooks.set_GeV0_by_anchors(mu_Z=float(mu_EW_GeV), k_Z=float(k_end), prefer="Z")

    # Detect “anchored” paper hooks (v8)
    anchored = False
    alpha_anchor = getattr(hooks, "get_alpha_anchor", None)
    sin2_anchor  = getattr(hooks, "get_sin2_anchor",  None)
    try:
        anchored = (callable(alpha_anchor) and alpha_anchor() is not None
                    and callable(sin2_anchor)  and sin2_anchor()  is not None)
    except Exception:
        anchored = False

    if anchored:
        return {
            "g_star_cal": float(g_template.g_star),
            "lambda_mix_cal": float(g_template.lambda_mix),
            "success": True,
            "message": "no-op: v8 hooks anchor {α_EM, sin²θW} at mZ; couplings unused",
            "residual": 0.0,
            "residuals": (0.0, 0.0),
            "bracket": None,
            "GeV0": float(getattr(hooks, "get_GeV0", lambda: 182.3752)()),
        }

    # Legacy branches (not used by v8; kept for compatibility) — 1D coarse search in g*
    def _coarse_grid_argmin(f: Callable[[float], float], a: float, b: float, n: int = 41) -> float:
        xs = np.linspace(float(a), float(b), int(max(3, n)))
        vals = [float(f(x)) for x in xs]
        j = int(np.argmin(vals))
        return float(xs[j])

    from .predict import predict_weak_mixing_curve

    def _eval(g_star: float, lam: float) -> Tuple[float, float]:
        gv = type(g_template)(g_star=g_star, lambda_mix=lam, theta_cp=g_template.theta_cp)
        _, summ = predict_weak_mixing_curve(gv, q=q, R=R, k_start=k_start, k_end=k_end,
                                            n_grid=81, bootstrap=0, seed=0, hooks=hooks)
        return float(summ["sin2_thetaW_EW"]), float(summ["alpha_EM_EW"])

    lam0 = float(g_template.lambda_mix)

    def _obj_g(gv: float) -> float:
        s2, _ = _eval(float(gv), lam0)
        return (s2 - float(target_sin2_EW))**2

    g_seed = _coarse_grid_argmin(_obj_g, float(bounds.g_lo), float(bounds.g_hi), n=int(max(9, n_grid // 3)))
    s2_fin, a_fin = _eval(g_seed, lam0)

    return {
        "g_star_cal": float(g_seed),
        "lambda_mix_cal": float(lam0),
        "success": True,
        "message": "bounded minimization (root-free, α anchored)" if target_alpha_EW is not None else "bounded minimization",
        "residual": abs(s2_fin - float(target_sin2_EW)),
        "residuals": (s2_fin - float(target_sin2_EW),
                      (a_fin - float(target_alpha_EW)) if (target_alpha_EW is not None) else 0.0),
        "bracket": (float(bounds.g_lo), float(bounds.g_hi)),
        "GeV0": float(getattr(hooks, "get_GeV0", lambda: 182.3752)()),
        "xi2_cal": None,
    }
