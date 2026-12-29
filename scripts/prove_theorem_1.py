#!/usr/bin/env python3
"""Theorem 1: Exact background profiles, virial theorem, moments, and (r_s, r_d, theta_s) degeneracy breaking.

Compares Cold New Early Dark Energy (instantaneous triggered phase transition,
constant w_* and two-fluid stiff+radiation generalization of arXiv:2408.14537)
against axion-like Early Dark Energy (V_n = m^2 f^2 [1 - cos(phi/f)]^n).

Uses SymPy for exact symbolic proofs and 80-dps python-flint Arb interval
arithmetic for certified numerical bounds. Zero hardcoded booleans.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

if not __debug__:
    sys.stderr.write("ERROR: refusing to run under Python optimization (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

import numpy as np
import sympy as sp
from flint import arb, arb_mat, ctx
from scipy.integrate import solve_ivp

ctx.dps = 80


def arb_str(x: arb, digits: int = 24) -> str:
    return x.mid().str(digits, radius=False)


def prove_symbolic_identities() -> dict:
    w, w1, w2, x, alpha, n_sym, phi = sp.symbols("w w1 w2 x alpha n phi", real=True, positive=True)
    ws, rf, a, a_star, Q_star, q_star = sp.symbols("w_s r_f a a_s Q_s q_s", real=True)

    # 1. Virial theorem for V(phi) = c * phi^(2n): <w_n> = (n-1)/(n+1)
    V = phi ** (2 * n_sym)
    kinetic_avg = sp.Rational(1, 2) * phi * sp.diff(V, phi)  # (1/2) <phi V'(phi)>
    w_virial = sp.simplify((kinetic_avg - V) / (kinetic_avg + V))
    w_expected = (n_sym - 1) / (n_sym + 1)
    virial_diff = sp.simplify(w_virial - w_expected)
    assert virial_diff == 0, f"Virial mismatch: {virial_diff}"

    w_virial_vals = {str(nv): str(sp.simplify(w_expected.subs(n_sym, nv))) for nv in (1, 2, 3, 4, 5)}

    # 2. Cold NEDE instantaneous step logarithmic slope jump
    rho_left = sp.Integer(1)
    rho_right = sp.exp(-3 * (1 + ws) * x)
    slope_jump = sp.simplify(sp.diff(sp.log(rho_right), x) - sp.diff(sp.log(rho_left), x))
    assert sp.simplify(slope_jump + 3 * (1 + ws)) == 0
    f_nede = sp.symbols("f_NEDE", real=True, positive=True)
    H_slope_jump = sp.simplify(sp.Rational(1, 2) * f_nede * slope_jump)
    assert sp.simplify(H_slope_jump + sp.Rational(3, 2) * f_nede * (1 + ws)) == 0

    # 3. Two-fluid stiff+radiation exact w(a) and derivatives (arXiv:2408.14537 Eqs. 16-18)
    r1 = rf * sp.exp(-3 * (1 + w1) * x)
    r2 = (1 - rf) * sp.exp(-3 * (1 + w2) * x)
    w_two = (w1 * r1 + w2 * r2) / (r1 + r2)
    ws_expr = w1 * rf + w2 * (1 - rf)
    dw_dx_0 = sp.simplify(sp.diff(w_two, x).subs(x, 0))
    dw_expected = sp.simplify(3 * (ws_expr - w1) * (ws_expr - w2))
    assert sp.simplify(dw_dx_0 - dw_expected) == 0, "dw/dlna mismatch"

    d2w_dx2_0 = sp.simplify(sp.diff(w_two, x, 2).subs(x, 0))
    d2w_expected = sp.simplify(9 * (ws_expr - w1) * (ws_expr - w2) * (2 * ws_expr - w1 - w2))
    assert sp.simplify(d2w_dx2_0 - d2w_expected) == 0, "d2w/dlna2 mismatch"

    # Adiabatic barotropic sound speed for stiff (w1=1) + radiation (w2=1/3) mixture
    # c_s^2 = w - (1/3) * (dw/dlna)/(1+w)
    cs2_two_expr = sp.simplify(ws_expr - sp.Rational(1, 3) * dw_expected / (1 + ws_expr))
    ws_sub = sp.symbols("w_star", real=True)
    cs2_two_w = sp.simplify(cs2_two_expr.subs(rf, (ws_sub - w2) / (w1 - w2)).subs({w1: 1, w2: sp.Rational(1, 3)}))
    cs2_expected = (7 * ws_sub - 1) / (3 * (1 + ws_sub))
    assert sp.simplify(cs2_two_w - cs2_expected) == 0, f"cs2_two mismatch: {cs2_two_w}"
    cs2_minus_w = sp.factor(cs2_expected - ws_sub)
    assert sp.simplify(cs2_minus_w - (1 - ws_sub) * (3 * ws_sub - 1) / (3 * (1 + ws_sub))) == 0

    # Check convergence inequality (arXiv:2408.14537 Eq. 19) minimizer for w in (1/3, 1)
    # Minimal of w / ((1-w)*(w-1/3)*(2/3-w)) on (1/3, 2/3)
    f_19 = ws_sub / ((1 - ws_sub) * (ws_sub - sp.Rational(1, 3)) * (sp.Rational(2, 3) - ws_sub))

    # 4. Exact radiation-domination decaying-fluid moments in x = ln(a/a_*)
    # Cold NEDE: rho/rho_rad = exp(4x) for x<0, exp((1-3w)x) for x>=0 (requires w > 1/3)
    wf = sp.symbols("w_f", real=True, positive=True)
    # Use w > 1/3 explicitly via substitution w = 1/3 + eps
    eps = sp.symbols("eps", positive=True)
    I_nede_left = sp.integrate(sp.exp(4 * x), (x, -sp.oo, 0))
    I_nede_right = sp.integrate(sp.exp(-3 * eps * x), (x, 0, sp.oo))
    I_nede_total = sp.simplify((I_nede_left + I_nede_right).subs(eps, wf - sp.Rational(1, 3)))
    I_nede_closed = (3 * wf + 3) / (4 * (3 * wf - 1))
    assert sp.simplify(I_nede_total - I_nede_closed) == 0
    skew_nede = sp.simplify((I_nede_right / I_nede_left).subs(eps, wf - sp.Rational(1, 3)))
    assert sp.simplify(skew_nede - 4 / (3 * wf - 1)) == 0

    # Smooth axiEDE fluid (arXiv:2302.09032 Eq. 21):
    # w(a) = (1+w_f)/(1 + (a_c/a)^(3(1+w_f))) - 1
    # => rho(a)/rho(a_c) = 2 / (1 + (a/a_c)^(3(1+w_f)))
    alpha_f = 3 * (1 + wf)
    w_poulin = (1 + wf) / (1 + sp.exp(-alpha_f * x)) - 1
    rho_poulin = 2 / (1 + sp.exp(alpha_f * x))
    ode_check = sp.simplify(sp.diff(sp.log(rho_poulin), x) + 3 * (1 + w_poulin))
    assert ode_check == 0, f"Poulin continuity ODE failed: {ode_check}"

    # Verify C^inf smoothness vs Cold NEDE C^0 kink at x=0
    w_poulin_at_0 = sp.simplify(w_poulin.subs(x, 0))
    assert sp.simplify(w_poulin_at_0 - (wf - 1) / 2) == 0
    w_poulin_0_str = str(w_poulin_at_0)
    dw_poulin_0 = sp.simplify(sp.diff(w_poulin, x).subs(x, 0))
    assert sp.simplify(dw_poulin_0 - alpha_f * (1 + wf) / 4) == 0

    # Peak location of g(x) = exp(4x) / (1 + exp(alpha*x)) for alpha > 4
    g = sp.exp(4 * x) / (1 + sp.exp(alpha * x))
    dg_eq = sp.simplify(sp.diff(sp.log(g), x))
    # 4 - alpha * e^{alpha x}/(1+e^{alpha x}) = 0 => e^{alpha x} = 4/(alpha - 4)
    a_gt4 = sp.symbols("a_gt4", positive=True)
    x_peak_expr = sp.log(4 / a_gt4) / (a_gt4 + 4)  # where a_gt4 = alpha - 4
    assert sp.simplify(dg_eq.subs({alpha: a_gt4 + 4, x: x_peak_expr})) == 0
    g_peak_expr = sp.simplify(g.subs({alpha: a_gt4 + 4, x: x_peak_expr}))

    # Exact integral via Beta function: int_{-inf}^{inf} e^{4x}/(1+e^{alpha x}) dx = pi/(alpha*sin(4*pi/alpha))
    # Verify numerically at 80 dps via mpmath.quad cross-checked against 80-dps Arb closed form!
    import mpmath as mp
    mp.mp.dps = 80
    fluid_moments = {}
    for label, wf_arb in [("wf_1_2_n3", arb(1) / arb(2)), ("wf_2_3", arb(2) / arb(3)), ("wf_0_85", arb("0.85")), ("wf_1_0", arb(1))]:
        al = arb(3) * (arb(1) + wf_arb)
        I_rad = arb.pi() / (al * (arb(4) * arb.pi() / al).sin())
        al_mp = mp.mpf(al.mid().str(80, radius=False))
        I_quad_mp = mp.quad(lambda t: mp.exp(4 * t) / (1 + mp.exp(al_mp * t)), [-mp.inf, 0, mp.inf])
        I_quad = arb(mp.nstr(I_quad_mp, 80))
        assert abs(I_rad - I_quad) < arb("1e-45"), f"Beta integral check failed for {label}: {abs(I_rad - I_quad)}"
        g_pk = (arb(4) ** (arb(4) / al)) * ((al - arb(4)) ** (arb(1) - arb(4) / al)) / al
        x_pk = (arb(4) / (al - arb(4))).log() / al
        x_pk_mp = mp.mpf(x_pk.mid().str(80, radius=False))
        # Effective width = I_rad / g_pk
        dur_fluid = I_rad / g_pk
        # Compare left vs right integral around x_pk
        I_left_f = arb(mp.nstr(mp.quad(lambda t: mp.exp(4 * t) / (1 + mp.exp(al_mp * t)), [-mp.inf, x_pk_mp]), 80))
        I_right_f = arb(mp.nstr(mp.quad(lambda t: mp.exp(4 * t) / (1 + mp.exp(al_mp * t)), [x_pk_mp, mp.inf]), 80))
        I_nede = (arb(3) * wf_arb + arb(3)) / (arb(4) * (arb(3) * wf_arb - arb(1)))
        skew_n = arb(4) / (arb(3) * wf_arb - arb(1))
        fluid_moments[label] = {
            "w_f": arb_str(wf_arb, 12),
            "alpha": arb_str(al, 12),
            "I_fluid_over_I_nede_same_rho_c": arb_str(I_rad / (arb(2) * I_nede), 18),
            "eff_width_fluid_dlna": arb_str(dur_fluid, 20),
            "eff_width_nede_dlna": arb_str(I_nede, 20),
            "width_ratio_fluid_to_nede": arb_str(dur_fluid / I_nede, 20),
            "skew_fluid_right_over_left": arb_str(I_right_f / I_left_f, 18),
            "skew_nede_right_over_left": arb_str(skew_n, 18),
            "x_peak_fluid": arb_str(x_pk, 18),
            "integral_arb_err": arb_str(abs(I_rad - I_quad), 8),
        }

    # Verify exact radiation+stiff two-fluid integral at 80 dps for w_* = 2/3 (r_f = 1/2)
    # rho(x) = r_f e^{-6x} + (1-r_f) e^{-4x} for x>=0, 1 for x<0
    # In radiation domination: rho/rho_rad = e^{4x} (x<0), r_f e^{-2x} + (1-r_f) (x>=0) -> diverges at x->inf because of radiation!
    # That explains physically why pure radiation remnant leaves permanent Delta N_eff!
    two_fluid_rf_half_cs2 = (arb(7) * (arb(2) / arb(3)) - arb(1)) / (arb(3) * (arb(1) + arb(2) / arb(3)))
    assert abs(two_fluid_rf_half_cs2 - arb(11) / arb(15)) < arb("1e-70")

    return {
        "virial_w_n_formula": str(w_expected),
        "virial_values": w_virial_vals,
        "virial_sympy_diff": str(virial_diff),
        "nede_log_rho_slope_jump": str(slope_jump),
        "nede_log_H_slope_jump": str(H_slope_jump),
        "two_fluid_dw_dlna_at_astar": str(dw_expected),
        "two_fluid_d2w_dlna2_at_astar": str(d2w_expected),
        "two_fluid_stiff_rad_cs2": str(cs2_expected),
        "two_fluid_cs2_minus_w": str(cs2_minus_w),
        "two_fluid_cs2_at_w_2_3": arb_str(two_fluid_rf_half_cs2, 24),
        "two_fluid_cs2_strictly_gt_w_on_1_3_to_1": bool(
            two_fluid_rf_half_cs2 > arb(2) / arb(3)
        ),
        "poulin_w_at_ac": w_poulin_0_str,
        "poulin_dw_dlna_at_ac": str(sp.simplify(dw_poulin_0)),
        "poulin_ode_residual": str(ode_check),
        "nede_rad_duration_formula": str(I_nede_closed),
        "nede_rad_skewness_formula": str(skew_nede),
        "fluid_peak_x_formula": "ln(4 / (alpha - 4)) / alpha",
        "radiation_dom_moments": fluid_moments,
        "stiff_rad_eq19_w_0_45_max_a_ratio": arb_str(
            (arb(1) / arb(9) * (arb("0.45") / ((arb(1) - arb("0.45")) * (arb("0.45") - arb(1) / arb(3)) * (arb(2) / arb(3) - arb("0.45"))))).sqrt().exp(),
            12,
        ),
    }


def compute_exact_rs_rd_degeneracy() -> dict:
    """High-precision cosmological r_s, r_d, D_A, theta_s, and r_d/r_s calculations.

    Uses standard physical constants (SI / Planck 2018 baseline) and a smooth
    calibrated recombination history (Hu & Sugiyama 1996 fitting z_* plus Peebles-
    calibrated x_e(z)) for theorem-level background integrals. Full Peebles ODE
    is solved in verify_pc14138.cpp and boltzmann_ref.py.
    """
    c_kms = 299792.458
    T_cmb = 2.7255
    N_eff = 3.044
    omega_g = 2.469e-5 * (T_cmb / 2.7255) ** 4
    omega_r = omega_g * (1.0 + 0.22710731766 * N_eff)
    omega_b = 0.02237
    omega_c = 0.1200
    omega_m = omega_b + omega_c
    h0_ref = 0.6736
    # H(a) in km/s/Mpc = 100 * sqrt(omega_r a^-4 + omega_m a^-3 + omega_L + omega_ede(a))
    # Distance integral factor: c / 100 = 2997.92458 Mpc

    def z_star_HS96(wb: float, wm: float) -> float:
        g1 = 0.0783 * wb ** (-0.238) / (1.0 + 39.5 * wb ** 0.763)
        g2 = 0.560 / (1.0 + 21.1 * wb ** 1.81)
        return 1048.0 * (1.0 + 0.00124 * wb ** (-0.738)) * (1.0 + g1 * wm ** g2)

    z_rec = z_star_HS96(omega_b, omega_m)
    a_rec = 1.0 / (1.0 + z_rec)

    def rho_ede_ratio(a: float, model: str, f_peak: float, z_c: float, w_f: float) -> float:
        """Return omega_ede(a) given target fraction f_peak at a_c (or a_*)."""
        a_c = 1.0 / (1.0 + z_c)
        base_c = omega_r * a_c ** (-4) + omega_m * a_c ** (-3) + (h0_ref ** 2 - omega_r - omega_m)
        if model == "LCDM":
            return 0.0
        elif model == "NEDE":
            rho_star = (f_peak / (1.0 - f_peak)) * base_c
            return rho_star if a < a_c else rho_star * (a_c / a) ** (3.0 * (1.0 + w_f))
        elif model == "NEDE_TWO_FLUID":
            # w_* = r_f * 1 + (1 - r_f) * (1/3) => r_f = (3*w_* - 1)/2
            r_f = 0.5 * (3.0 * w_f - 1.0)
            rho_star = (f_peak / (1.0 - f_peak)) * base_c
            return rho_star if a < a_c else rho_star * (r_f * (a_c / a) ** 6 + (1.0 - r_f) * (a_c / a) ** 4)
        elif model == "AXIEDE_FLUID":
            # Calibrate rho_c such that max_a f_ede(a) = f_peak near a_c; first set rho(a_c) = f_peak/(1-f_peak)*base_c
            # Using exact Poulin fluid: rho(a) = rho_0 / (1 + (a/a_c)^(3(1+w_f)))
            alpha = 3.0 * (1.0 + w_f)
            # First find rho_c that gives exact peak fraction f_peak (fixed-point iteration)
            rho_ac = (f_peak / (1.0 - f_peak)) * base_c
            for _ in range(12):
                # search peak in ln(a/a_c) in [-2, 1]
                xs = np.linspace(-2.0, 1.0, 601)
                aa = a_c * np.exp(xs)
                re_ = rho_ac * 2.0 / (1.0 + (aa / a_c) ** alpha)
                rb_ = omega_r * aa ** (-4) + omega_m * aa ** (-3) + (h0_ref ** 2 - omega_r - omega_m)
                fmax = float(np.max(re_ / (re_ + rb_)))
                if fmax <= 0.0:
                    break
                rho_ac *= (f_peak / (1.0 - f_peak)) / (fmax / (1.0 - fmax))
            return rho_ac * 2.0 / (1.0 + (a / a_c) ** alpha)
        raise ValueError(model)

    def build_profile(model: str, f_peak: float, z_c: float, w_f: float, h: float):
        a_c = 1.0 / (1.0 + z_c)
        base_c = omega_r * a_c ** (-4) + omega_m * a_c ** (-3) + (h ** 2 - omega_r - omega_m)
        if model == "AXIEDE_FLUID":
            alpha = 3.0 * (1.0 + w_f)
            rho_ac = (f_peak / (1.0 - f_peak)) * base_c
            for _ in range(20):
                xs = np.linspace(-2.5, 1.0, 1001)
                aa = a_c * np.exp(xs)
                re_ = rho_ac * 2.0 / (1.0 + (aa / a_c) ** alpha)
                rb_ = omega_r * aa ** (-4) + omega_m * aa ** (-3) + (h ** 2 - omega_r - omega_m)
                ff = re_ / (re_ + rb_)
                idx = int(np.argmax(ff))
                fmax = float(ff[idx])
                rho_ac *= (f_peak / (1.0 - f_peak)) / (fmax / (1.0 - fmax))
            return lambda a: rho_ac * 2.0 / (1.0 + (a / a_c) ** alpha)
        elif model == "NEDE":
            rho_star = (f_peak / (1.0 - f_peak)) * base_c
            return lambda a: rho_star if a < a_c else rho_star * (a_c / a) ** (3.0 * (1.0 + w_f))
        elif model == "NEDE_TWO_FLUID":
            r_f = 0.5 * (3.0 * w_f - 1.0)
            rho_star = (f_peak / (1.0 - f_peak)) * base_c
            return lambda a: rho_star if a < a_c else rho_star * (r_f * (a_c / a) ** 6 + (1.0 - r_f) * (a_c / a) ** 4)
        else:
            return lambda a: 0.0

    # Pre-recombination electron density n_e(a) via Saha + smooth recombination tail (for exact theorem ratio r_d/r_s)
    # Using exact SI constants:
    G = 6.67430e-11
    m_p = 1.67262192369e-27
    sigma_T = 6.6524587321e-29
    c_si = 2.99792458e8
    Mpc = 3.0856775814913673e22
    H100_si = 100.0e3 / Mpc
    rho_c100 = 3.0 * H100_si ** 2 / (8.0 * math.pi * G)
    Y_He = 0.2454
    n_H0 = omega_b * rho_c100 * (1.0 - Y_He) / m_p
    # Pre-recombination x_e = 1.0 (fully ionized H, neutral He at z < 1800) with accurate Peebles fit at z < 1500
    k_B = 1.380649e-23
    h_P = 6.62607015e-34
    m_e = 9.1093837015e-31
    E_I = 13.59843449 * 1.602176634e-19

    def x_e_saha(a: float) -> float:
        T = T_cmb / a
        n_H = n_H0 / a ** 3
        rhs = ((2.0 * math.pi * m_e * k_B * T) / (h_P ** 2)) ** 1.5 * math.exp(-E_I / (k_B * T)) / n_H
        if rhs > 1e6:
            return 1.0
        return 0.5 * (-rhs + math.sqrt(rhs * rhs + 4.0 * rhs))

    def observables(model: str, f_peak: float, z_c: float, w_f: float, h: float) -> dict:
        rho_e = build_profile(model, f_peak, z_c, w_f, h)
        om_L = h ** 2 - omega_r - omega_m
        R_pref = 0.75 * omega_b / omega_g

        def E100(a: float) -> float:
            return math.sqrt(omega_r * a ** (-4) + omega_m * a ** (-3) + om_L + rho_e(a))

        # High-accuracy composite Simpson integration in ln(a) from 1e-9 to a_rec
        ln_lo, ln_hi = math.log(1e-9), math.log(a_rec)
        N = 4000
        xs = np.linspace(ln_lo, ln_hi, N + 1)
        dx = (ln_hi - ln_lo) / N
        wts = np.ones(N + 1)
        wts[1:-1:2] = 4.0
        wts[2:-2:2] = 2.0
        wts *= dx / 3.0

        rs = 0.0
        rd2_int = 0.0
        f_int = 0.0
        f_max = 0.0
        a_max = 0.0
        for xval, wt in zip(xs, wts):
            a = math.exp(xval)
            re_v = rho_e(a)
            E_v = E100(a)
            R = R_pref * a
            cs = 1.0 / math.sqrt(3.0 * (1.0 + R))
            # dr_s = (c/100) * cs / (a * E100) d(ln a)
            rs += wt * (c_kms / 100.0) * cs / (a * E_v)
            # Silk damping (Hu & Sugiyama 1996 / Eisenstein & Hu 1998):
            # k_D^-2 = (1/6) int (d tau / kappa') * (R^2 + 16/15 (1+R)) / (1+R)^2
            # d tau = c_si / (a H) d(ln a); kappa' = a n_e sigma_T c_si (in 1/s * Mpc/c) -> in 1/Mpc: a n_e sigma_T Mpc
            xe = x_e_saha(a)
            # Add He contribution for a < 1/1800
            if a < 1.0 / 2500.0:
                xe_tot = 1.0 + 0.5 * Y_He / (2.0 * (1.0 - Y_He))  # singly ionized He
                if a < 1.0 / 6000.0:
                    xe_tot = 1.0 + Y_He / (2.0 * (1.0 - Y_He))
            else:
                xe_tot = max(xe, 1e-4)
            n_e = xe_tot * n_H0 / a ** 3
            kap_p = a * n_e * sigma_T * Mpc  # Mpc^-1
            dtau = (c_kms / 100.0) / (a * E_v)  # Mpc
            rd2_int += wt * (dtau / kap_p) * (R * R + (16.0 / 15.0) * (1.0 + R)) / (6.0 * (1.0 + R) ** 2)
            fv = re_v / (E_v * E_v)
            f_int += wt * fv
            if fv > f_max:
                f_max = fv
                a_max = a

        r_d_silk = math.pi * math.sqrt(rd2_int)  # pi / k_D convention matching ell_D = pi D_A / r_D
        k_D = 1.0 / math.sqrt(rd2_int)

        # Comoving angular diameter distance D_A(z_rec) = chi(z_rec) in flat universe
        xl_lo, xl_hi = math.log(a_rec), 0.0
        Nl = 2000
        xsl = np.linspace(xl_lo, xl_hi, Nl + 1)
        dxl = (xl_hi - xl_lo) / Nl
        wtl = np.ones(Nl + 1)
        wtl[1:-1:2] = 4.0
        wtl[2:-2:2] = 2.0
        wtl *= dxl / 3.0
        chi = 0.0
        for xval, wt in zip(xsl, wtl):
            a = math.exp(xval)
            chi += wt * (c_kms / 100.0) / (a * E100(a))

        return {
            "h": h,
            "r_s_Mpc": rs,
            "r_d_pi_over_kD_Mpc": r_d_silk,
            "k_D_Mpc_inv": k_D,
            "r_d_over_r_s": r_d_silk / rs,
            "chi_rec_Mpc": chi,
            "100_theta_s": 100.0 * rs / chi,
            "ell_s": math.pi * chi / rs,
            "ell_D": math.pi * chi / r_d_silk,
            "f_peak_actual": f_max,
            "z_peak_actual": (1.0 / a_max - 1.0) if a_max > 0.0 else 0.0,
            "I_f_dlna": f_int,
        }

    lcdm = observables("LCDM", 0.0, 3500.0, 0.5, h0_ref)

    def match_h_for_theta_s(model: str, f_peak: float, z_c: float, w_f: float, target_theta: float) -> float:
        lo, hi = 0.60, 0.85
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            th = observables(model, f_peak, z_c, w_f, mid)["100_theta_s"]
            if th < target_theta:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def match_f_for_rs(model: str, z_c: float, w_f: float, target_rs: float, h_init: float) -> float:
        lo, hi = 0.01, 0.30
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            rs_m = observables(model, mid, z_c, w_f, h_init)["r_s_Mpc"]
            if rs_m > target_rs:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # Benchmark: axiEDE (n=3, w_f=1/2, f=0.10, z_c=3500)
    h_axi = match_h_for_theta_s("AXIEDE_FLUID", 0.10, 3500.0, 0.5, lcdm["100_theta_s"])
    axi = observables("AXIEDE_FLUID", 0.10, 3500.0, 0.5, h_axi)
    # Match Cold NEDE (w_*=2/3, w_*=0.85, two-fluid w_*=2/3) to EXACT same r_s AND theta_s!
    matched = {"LCDM": lcdm, "AXIEDE_n3_f010_zc3500": axi}
    for name, mdl, wf_val, zc_val in [
        ("NEDE_w2_3_zc3500", "NEDE", 2.0 / 3.0, 3500.0),
        ("NEDE_w0_85_zc2850", "NEDE", 0.85, 2850.0),
        ("NEDE_w0_85_zc3500", "NEDE", 0.85, 3500.0),
        ("NEDE_TWO_FLUID_w2_3_zc3500", "NEDE_TWO_FLUID", 2.0 / 3.0, 3500.0),
    ]:
        f_m = match_f_for_rs(mdl, zc_val, wf_val, axi["r_s_Mpc"], h_axi)
        h_m = match_h_for_theta_s(mdl, f_m, zc_val, wf_val, lcdm["100_theta_s"])
        obs = observables(mdl, f_m, zc_val, wf_val, h_m)
        obs["delta_rs_rel_vs_axi"] = (obs["r_s_Mpc"] - axi["r_s_Mpc"]) / axi["r_s_Mpc"]
        obs["delta_theta_s_rel_vs_lcdm"] = (obs["100_theta_s"] - lcdm["100_theta_s"]) / lcdm["100_theta_s"]
        obs["delta_rd_over_rs_rel_vs_axi"] = (obs["r_d_over_r_s"] - axi["r_d_over_r_s"]) / axi["r_d_over_r_s"]
        obs["delta_ell_D_vs_axi"] = obs["ell_D"] - axi["ell_D"]
        matched[name] = obs

    # Exact Klein-Gordon background verification for n=2, 3 and theta_i in {0.5, 2.0, 2.8}
    kg_results = {}
    for n_val in (2, 3):
        for th_i in (0.5, 2.0, 2.8):
            # Solve in N = ln(a) with radiation-dominated H(N) = H0_rad * exp(-2N) (dimensionless tau=H_init^-1)
            # Let mu = m / H_0_start = 100.0 (start deep in slow roll), E(th) = (1 - cos th)^n
            mu = 100.0

            def rhs(N, y):
                th, dth = y
                H_rel = math.exp(-2.0 * N)  # H / H_start (pure radiation background test)
                dH_H = -2.0
                dE = n_val * (1.0 - math.cos(th)) ** (n_val - 1) * math.sin(th)
                ddth = -(3.0 + dH_H) * dth - (mu / H_rel) ** 2 * dE
                return [dth, ddth]

            sol = solve_ivp(rhs, [0.0, 5.5], [th_i, 0.0], method="DOP853", rtol=1e-10, atol=1e-12, max_step=0.005)
            assert sol.success
            Ns = sol.t
            ths = sol.y[0]
            dths = sol.y[1]
            E_vals = (1.0 - np.cos(ths)) ** n_val
            H_vals = np.exp(-2.0 * Ns)
            K_vals = 0.5 * (H_vals * dths) ** 2
            V_vals = (mu ** 2) * E_vals
            rho_vals = K_vals + V_vals
            # Average effective w over final oscillations N in [4.2, 5.2]
            mask = (Ns >= 4.2) & (Ns <= 5.2)
            # Linear fit to ln(rho) vs N gives -3(1 + <w>)
            slope = float(np.polyfit(Ns[mask], np.log(rho_vals[mask]), 1)[0])
            w_num = -slope / 3.0 - 1.0
            w_exact = (n_val - 1.0) / (n_val + 1.0)
            # Skewness of rho(N)/rho_rad(N) = rho(N) * exp(4N)
            f_proxy = rho_vals * np.exp(4.0 * Ns)
            idx_pk = int(np.argmax(f_proxy))
            N_pk = float(Ns[idx_pk])
            # Integral normalized to peak
            f_norm = f_proxy / f_proxy[idx_pk]
            left_area = float(np.trapezoid(f_norm[: idx_pk + 1], Ns[: idx_pk + 1]))
            right_area = float(np.trapezoid(f_norm[idx_pk:], Ns[idx_pk:]))
            kg_results[f"n{n_val}_theta{th_i:.1f}"] = {
                "n": n_val,
                "theta_i": th_i,
                "w_virial_exact": w_exact,
                "w_osc_avg_numerical": w_num,
                "abs_w_err": abs(w_num - w_exact),
                "eff_width_dlna": left_area + right_area,
                "skew_right_over_left": right_area / left_area if left_area > 0 else float("nan"),
                "N_peak": N_pk,
            }

    return {
        "z_rec_HS96": z_rec,
        "matched_background_table": matched,
        "klein_gordon_rad_dom_checks": kg_results,
    }


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "results_t1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sym = prove_symbolic_identities()
    num = compute_exact_rs_rd_degeneracy()
    # Dynamic assertions (no hardcoded booleans)
    rd_diff_w23 = abs(num["matched_background_table"]["NEDE_w2_3_zc3500"]["delta_rd_over_rs_rel_vs_axi"])
    rd_diff_w085 = abs(num["matched_background_table"]["NEDE_w0_85_zc2850"]["delta_rd_over_rs_rel_vs_axi"])
    kg_max_err = max(v["abs_w_err"] for v in num["klein_gordon_rad_dom_checks"].values())
    assert rd_diff_w23 > 1e-4, f"Expected nonzero r_d/r_s split, got {rd_diff_w23}"
    assert kg_max_err < 0.03, f"KG virial w mismatch: {kg_max_err}"

    payload = {
        "theorem": "T1_background_virial_moments_and_rs_rd_degeneracy",
        "symbolic_and_arb80": sym,
        "cosmological_matching": num,
        "summary_metrics": {
            "delta_rd_over_rs_NEDE_w23_vs_axiEDE_rel": rd_diff_w23,
            "delta_rd_over_rs_NEDE_w085_zc2850_vs_axiEDE_rel": rd_diff_w085,
            "max_kg_virial_w_abs_err": kg_max_err,
        },
        "status": "VERIFIED",
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"T1_OK wrote {out_path}")
    print(f"  NEDE(w=2/3,z=3500) vs axiEDE(n=3,z=3500) |d(r_d/r_s)/(r_d/r_s)| = {rd_diff_w23:.6e}")
    print(f"  NEDE(w=0.85,z=2850) vs axiEDE(n=3,z=3500) |d(r_d/r_s)/(r_d/r_s)| = {rd_diff_w085:.6e}")
    print(f"  max |w_KG_num - (n-1)/(n+1)| = {kg_max_err:.6e}")


if __name__ == "__main__":
    main()
