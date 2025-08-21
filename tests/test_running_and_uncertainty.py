# tests/test_running_and_uncertainty.py
import numpy as np
from emergent.rg import CouplingVector
from emergent.physics_maps import make_hooks_from_module
from emergent.predict import predict_weak_mixing_curve

def _nearest(xs, x0):
    xs = np.asarray(xs, dtype=float)
    return int(np.argmin(np.abs(xs - float(x0))))

def test_sin2_at_1e16GeV_reasonable_window():
    hooks = make_hooks_from_module("emergent.paper_maps.v8")
    hooks.set_GeV0_by_anchors(mu_Z=hooks.get_mu_Z(), k_Z=1.0)

    GeV0 = hooks.get_GeV0()
    k_GUT = hooks.k_of_mu(1.0e16, GeV0)

    g_template = CouplingVector(0.4, 0.5, 0.2)
    curve, _ = predict_weak_mixing_curve(
        g_template, q=13, R=2,
        k_start=float(k_GUT), k_end=1.0, n_grid=201,
        bootstrap=0, hooks=hooks
    )
    mu_axis = np.array([hooks.mu_of_k(k, GeV0) for k in curve.k])
    j = _nearest(mu_axis, 1.0e16)
    s2 = float(curve.mean[j])
    # Window depends on scheme; with 1-loop SM & SU(5)-norm hypercharge we expect ~0.41–0.43
    assert 0.39 <= s2 <= 0.44, f"sin^2(theta_W)(1e16 GeV)={s2:.3f} out of expected range"

def test_band_width_positive_at_10TeV():
    hooks = make_hooks_from_module("emergent.paper_maps.v8")
    hooks.set_GeV0_by_anchors(mu_Z=hooks.get_mu_Z(), k_Z=1.0)
    GeV0 = hooks.get_GeV0()
    k_hi = hooks.k_of_mu(1.0e7, GeV0)  # 10 TeV

    g_template = CouplingVector(0.4, 0.5, 0.2)
    curve, _ = predict_weak_mixing_curve(
        g_template, q=13, R=2,
        k_start=float(k_hi), k_end=1.0, n_grid=241,
        bootstrap=256, seed=1, hooks=hooks
    )
    # locate 10 TeV
    mu_axis = np.array([hooks.mu_of_k(k, GeV0) for k in curve.k])
    j = int(np.argmin(np.abs(mu_axis - 1.0e7)))
    assert curve.hi[j] - curve.lo[j] > 0.0, "Bootstrap band should be non-zero at 10 TeV"

def test_guard_refuses_below_mZ():
    hooks = make_hooks_from_module("emergent.paper_maps.v8")
    hooks.set_GeV0_by_anchors(mu_Z=hooks.get_mu_Z(), k_Z=1.0)
    # Deliberately ask for μ slightly below mZ (smaller than Z)
    k_below = hooks.k_of_mu(hooks.get_mu_Z() * 0.9, hooks.get_GeV0())
    g_template = CouplingVector(0.4, 0.5, 0.2)
    import pytest
    with pytest.raises(ValueError):
        predict_weak_mixing_curve(
            g_template, q=13, R=2, k_start=float(k_below), k_end=1.0,
            n_grid=8, bootstrap=0, hooks=hooks, allow_below_mZ=False
        )
