# src/emergent/paper_maps/v8.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Dict, Optional
import numpy as np
import math


@dataclass
class _Couplings:
    g_star: float
    lambda_mix: float
    theta_cp: float = 0.0


class _Hooks:
    """
    v8 hooks: anchored electroweak observables at mZ with SU(5)-normalized one-loop running.
    Provides the legacy surface expected by physics_maps.make_hooks_from_module and
    additional helpers used by predict.py.
    """

    # Anchors
    _mu_Z  = 91.1876  # GeV
    _sin2  = 0.23122
    _alpha = 1.0/128.0
    _alpha3 = 0.1181

    # Clock: μ = GeV0 · 2^{-k}
    _GeV0 = 182.3752  # fixed by Z anchor when k_Z = 1.0

    # 1σ uncertainties and (optional) correlation ρ(sin2, α_EM)
    _sigmas = {"sin2": 0.00015, "alpha_EM": 0.0, "alpha3": 0.0011}
    _rho = 0.0

    # ---- Basic accessors ------------------------------------------------
    def get_mu_Z(self) -> float: return float(self._mu_Z)
    def get_sin2_anchor(self) -> float: return float(self._sin2)
    def get_alpha_anchor(self) -> float: return float(self._alpha)
    def get_alpha3_anchor(self) -> float: return float(self._alpha3)

    def set_alpha_anchor(self, a: float) -> None: self._alpha = float(a)
    def set_sin2_anchor(self, s2: float) -> None: self._sin2 = float(s2)
    def set_alpha3_anchor(self, a3: float) -> None: self._alpha3 = float(a3)

    def get_anchor_sigmas(self) -> Dict[str, float]:
        return dict(self._sigmas)

    def get_anchor_rho(self) -> float: return float(self._rho)

    # ---- μ↔k mapping and clock controls --------------------------------
    def get_GeV0(self) -> float: return float(self._GeV0)

    def mu_of_k(self, k: float, GeV0: Optional[float] = None) -> float:
        G = float(self._GeV0 if GeV0 is None else GeV0)
        return G * (2.0 ** (-float(k)))

    def k_of_mu(self, mu: float, GeV0: Optional[float] = None) -> float:
        G = float(self._GeV0 if GeV0 is None else GeV0)
        return math.log2(G/float(mu))

    def set_GeV0_by_anchors(self, *, mu_Z: float, k_Z: float, prefer: str = "Z"):
        """Fix GeV0 from μ_Z and k_Z:  GeV0 = μ_Z · 2^{k_Z}."""
        self._GeV0 = float(mu_Z) * (2.0 ** float(k_Z))
        return self._GeV0

    # ---- 1-loop running helpers (SU(5) normalization for U(1)_Y) --------
    @staticmethod
    def _b12_one_loop(mu: float) -> Tuple[float, float]:
        # Light-touch thresholds kept constant above mZ (SM gauge groups)
        b1 = 41.0/10.0       # U(1)_Y in SU(5) normalization
        b2 = -19.0/6.0       # SU(2)_L
        return b1, b2

    @staticmethod
    def _b3_one_loop(mu: float) -> float:
        # QCD: nf=5 below top, nf=6 above
        m_t = 172.69
        if mu <= m_t:   # nf=5
            return -23.0/3.0
        return -7.0     # nf=6

    def _alpha1_alpha2_at_mu(self, mu: float,
                             alpha_EM_mZ: float, sin2_mZ: float) -> Tuple[float,float]:
        """Return (α1, α2) at scale μ given EW anchors at mZ. α1 is SU(5)-normalized."""
        mu0 = self.get_mu_Z()

        # Reconstruct α1, α2 at μ0 from (α_EM, s2)
        e2 = 4.0*math.pi*float(alpha_EM_mZ)
        s2 = float(sin2_mZ)
        # g'^2 = e^2 / (1 - s^2),  g^2 = e^2 / s^2
        gprime2 = e2/(1.0 - s2)
        g2 = e2/s2
        alpha1_0 = (5.0/3.0)*gprime2/(4.0*math.pi)
        alpha2_0 = g2/(4.0*math.pi)

        b1, b2 = self._b12_one_loop(mu0)
        t = math.log(float(mu)/float(mu0))
        inv1 = 1.0/alpha1_0 - (b1/(2.0*math.pi))*t
        inv2 = 1.0/alpha2_0 - (b2/(2.0*math.pi))*t
        return 1.0/inv1, 1.0/inv2

    def alphas_inv_one_loop_su5(self, mu: float, *,
                                aEM: Optional[float]=None,
                                s2: Optional[float]=None,
                                a3: Optional[float]=None) -> Tuple[float,float,float]:
        """Return (α1^{-1}, α2^{-1}, α3^{-1}) at μ using SU(5) norm for α1."""
        if aEM is None: aEM = self.get_alpha_anchor()
        if s2  is None: s2  = self.get_sin2_anchor()
        if a3  is None: a3  = self.get_alpha3_anchor()

        mu0 = self.get_mu_Z()

        # α1, α2: start from μ0 and run to μ
        e2 = 4.0*math.pi*float(aEM)
        s2f = float(s2)
        gprime2 = e2/(1.0 - s2f)
        g2      = e2/s2f
        a1_0 = (5.0/3.0)*gprime2/(4.0*math.pi)
        a2_0 = g2/(4.0*math.pi)

        b1, b2 = self._b12_one_loop(mu0)
        t = math.log(float(mu)/float(mu0))
        a1inv = 1.0/a1_0 - (b1/(2.0*math.pi))*t
        a2inv = 1.0/a2_0 - (b2/(2.0*math.pi))*t

        # α3 with nf threshold at m_t
        a3inv0 = 1.0/float(a3)
        m_t = 172.69
        if mu <= m_t:
            b3 = self._b3_one_loop(mu)  # nf=5
            a3inv = a3inv0 - (b3/(2.0*math.pi))*math.log(float(mu)/float(mu0))
        else:
            b3_low = -23.0/3.0
            b3_hi  = -7.0
            a3inv_mt = a3inv0 - (b3_low/(2.0*math.pi))*math.log(m_t/float(mu0))
            a3inv    = a3inv_mt - (b3_hi /(2.0*math.pi))*math.log(float(mu)/m_t)

        return a1inv, a2inv, a3inv

    def alpha12_crossing_GeV(self) -> float:
        """Solve α1^{-1}(μ) = α2^{-1}(μ) analytically."""
        mu0 = self.get_mu_Z()
        aEM = self.get_alpha_anchor()
        s2  = self.get_sin2_anchor()

        e2 = 4.0*math.pi*aEM
        gprime2 = e2/(1.0 - s2)
        g2      = e2/s2
        a1_0 = (5.0/3.0)*gprime2/(4.0*math.pi)
        a2_0 = g2/(4.0*math.pi)

        b1, b2 = self._b12_one_loop(mu0)
        inv_diff0 = 1.0/a1_0 - 1.0/a2_0
        t = (2.0*math.pi*inv_diff0)/(b1 - b2)
        return mu0 * math.exp(t)

     # ---- Legacy surface (for compatibility with physics_maps.make_hooks_from_module) ----
    def gauge_couplings(self,
                        g_star: float | _Couplings,
                        lambda_mix: float,
                        q: int,
                        R: int,
                        k: float) -> Tuple[float, float]:
        """
        Return (g', g) in SM normalization at depth k using anchored running.
        Arguments g_star, lambda_mix are ignored (API parity).
        """
        mu = self.mu_of_k(float(k))
        # α1 (SU(5)), α2
        a1inv, a2inv, _ = self.alphas_inv_one_loop_su5(mu)
        a1 = 1.0/a1inv; a2 = 1.0/a2inv
        # Back to SM g' from α1, keep g from α2
        alphaY = (3.0/5.0)*a1
        gprime2 = 4.0*math.pi*alphaY
        g2      = 4.0*math.pi*a2
        return math.sqrt(gprime2), math.sqrt(g2)

    def lambda_from_qR(self, q: int, R: int) -> float:
        """Deterministic discrete map used by the 'cosmology card'."""
        q = int(q); R = int(R)
        return ((q % 7) + 1) / (R + 1.0)

    def edm_from_rg(self, theta_cp: float,
                    q: int = 0, R: int = 0,
                    k_start: float = 0.0, k_end: float = 0.0) -> float:
        """
        Proxy EDM-like observable; deterministic function of θ (kept until EDM pipeline lands).
        """
        t = float(theta_cp)
        return 0.5 * math.tanh(2.0 * t)


def make_hooks() -> _Hooks:
    return _Hooks()
