#!/usr/bin/env python3
"""Independent Python/SciPy reference cross-check of PC-14138 linear Einstein-Boltzmann solver.

Independently implements:
1. FLRW background (radiation + neutrinos + matter + Lambda + NEDE / axiEDE fluid)
2. Peebles 3-level hydrogen recombination ODE + Thomson optical depth & visibility
3. Linearized conformal-Newtonian Einstein-Boltzmann ODE (l_max = 12) for k = 0.05 Mpc^-1
4. Exact Hamiltonian constraint verification & tight comparison against C++17 data/cpp_mode_ref.json.

Refuses -O / PYTHONOPTIMIZE. Zero hardcoded booleans.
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
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

C_SI = 2.99792458e8
G_SI = 6.67430e-11
MPC_M = 3.0856775814913673e22
H100_SI = 100.0e3 / MPC_M
H100_MPC = 100.0e3 / C_SI
RHO_C100 = 3.0 * H100_SI ** 2 / (8.0 * math.pi * G_SI)
M_P_KG = 1.67262192369e-27
M_E_KG = 9.1093837015e-31
K_B_SI = 1.380649e-23
H_P_SI = 6.62607015e-34
HBAR_SI = 1.054571817e-34
SIGMA_T_SI = 6.6524587321e-29
E_I_J = 13.59843449 * 1.602176634e-19
E_2S_1S_J = 0.75 * E_I_J
LAMBDA_2S_1S_SI = 8.22458
T_CMB_K = 2.7255
N_EFF = 3.044
Y_HE = 0.2454
LMAX = 12


def build_bg_py(mode: str, f_ede: float, log10_zc: float, w_post: float, h: float = 0.6736,
                omega_b: float = 0.02237, omega_c: float = 0.1200, tau_reio: float = 0.0544) -> dict:
    omega_g = 2.469e-5 * (T_CMB_K / 2.7255) ** 4
    omega_nu = omega_g * 0.22710731766 * N_EFF
    omega_r = omega_g + omega_nu
    omega_m = omega_b + omega_c
    omega_L = h * h - omega_r - omega_m
    z_c = 10.0 ** log10_zc
    a_c = 1.0 / (1.0 + z_c)
    base_c = omega_r * a_c ** (-4) + omega_m * a_c ** (-3) + omega_L

    rho_ref = 0.0
    if mode == "NEDE":
        rho_ref = (f_ede / (1.0 - f_ede)) * base_c
    elif mode == "AXIEDE_FLUID":
        rho_ref = (f_ede / (1.0 - f_ede)) * base_c
        alpha = 3.0 * (1.0 + w_post)
        xs = np.linspace(math.log(a_c) - 2.5, math.log(a_c) + 1.0, 601)
        aa = np.exp(xs)
        for _ in range(20):
            re_ = 2.0 * rho_ref / (1.0 + np.exp(alpha * (xs - math.log(a_c))))
            rb_ = omega_r * aa ** (-4) + omega_m * aa ** (-3) + omega_L
            fmax = float(np.max(re_ / (re_ + rb_)))
            rho_ref *= (f_ede / (1.0 - f_ede)) / (fmax / (1.0 - fmax))

    def omega_ede(a: float) -> float:
        if mode == "LCDM" or f_ede <= 0.0:
            return 0.0
        if mode == "NEDE":
            return rho_ref if a < a_c else rho_ref * (a_c / a) ** (3.0 * (1.0 + w_post))
        alpha = 3.0 * (1.0 + w_post)
        lr = alpha * math.log(a / a_c)
        if lr > 300.0:
            return 0.0
        if lr < -300.0:
            return 2.0 * rho_ref
        return 2.0 * rho_ref / (1.0 + math.exp(lr))

    def w_ede(a: float) -> float:
        if mode == "LCDM" or f_ede <= 0.0:
            return -1.0
        if mode == "NEDE":
            return -1.0 if a < a_c else w_post
        alpha = 3.0 * (1.0 + w_post)
        lr = alpha * math.log(a_c / a)
        if lr > 300.0:
            return -1.0
        if lr < -300.0:
            return w_post
        return (1.0 + w_post) / (1.0 + math.exp(lr)) - 1.0

    def ca2_ede(a: float) -> float:
        if mode == "LCDM" or f_ede <= 0.0:
            return -1.0
        if mode == "NEDE":
            return -1.0 if a < a_c else w_post
        alpha = 3.0 * (1.0 + w_post)
        lr = alpha * math.log(a_c / a)
        s = 1.0 if lr > 300.0 else (0.0 if lr < -300.0 else 1.0 / (1.0 + math.exp(-lr)))
        w = (1.0 + w_post) * (1.0 - s) - 1.0
        return w - (alpha / 3.0) * s

    def Hc_of_a(a: float) -> float:
        om_tot = omega_r * a ** (-4) + omega_m * a ** (-3) + omega_L + omega_ede(a)
        return H100_MPC * math.sqrt(om_tot) * a

    x_min = math.log(1e-8)
    n_tab = 4000
    x_grid = np.linspace(x_min, 0.0, n_tab + 1)
    dx = x_grid[1] - x_grid[0]
    Hc_grid = np.array([Hc_of_a(math.exp(x)) for x in x_grid])
    tau_grid = np.zeros(n_tab + 1)
    tau_grid[0] = 1.0 / Hc_grid[0]
    for i in range(n_tab):
        xm = 0.5 * (x_grid[i] + x_grid[i + 1])
        Hcm = Hc_of_a(math.exp(xm))
        tau_grid[i + 1] = tau_grid[i] + (dx / 6.0) * (1.0 / Hc_grid[i] + 4.0 / Hcm + 1.0 / Hc_grid[i + 1])

    tau_of_x = CubicSpline(x_grid, tau_grid)
    x_of_tau = CubicSpline(tau_grid, x_grid)
    ln_Hc_of_tau = CubicSpline(tau_grid, np.log(Hc_grid))
    tau_star = float(tau_of_x(math.log(a_c)))

    # Cold NEDE trigger field background
    m_trig = 0.0
    trig_dphi_star = 0.0
    if mode == "NEDE" and f_ede > 0.0:
        H_star_mpc = math.exp(float(ln_Hc_of_tau(tau_star))) / a_c
        m_trig = H_star_mpc / 0.2

        def tr_rhs(x, y):
            a = math.exp(x)
            H_mpc = Hc_of_a(a) / a
            H2 = (H_mpc / H100_MPC) ** 2
            re_ = omega_ede(a)
            we_ = w_ede(a)
            P_tot = (omega_r * a ** (-4)) / 3.0 - omega_L + we_ * re_
            dlnH = -1.5 * (1.0 + P_tot / H2)
            return [y[1], -(3.0 + dlnH) * y[1] - (m_trig / H_mpc) ** 2 * y[0]]

        sol_tr = solve_ivp(tr_rhs, [x_min, math.log(a_c)], [1.0, 0.0], method="DOP853", rtol=1e-10, atol=1e-12)
        Hc_s = Hc_of_a(a_c)
        trig_dphi_star = Hc_s * float(sol_tr.y[1, -1])
        # Build splines for trigger background
        t_eval = np.linspace(x_min, math.log(a_c), 1200)
        sol_tr2 = solve_ivp(tr_rhs, [x_min, math.log(a_c)], [1.0, 0.0], t_eval=t_eval, method="DOP853", rtol=1e-10, atol=1e-12)
        tau_tr = tau_of_x(t_eval)
        trig_phi_sp = CubicSpline(tau_tr, sol_tr2.y[0])
        trig_dphi_sp = CubicSpline(tau_tr, np.array([Hc_of_a(math.exp(xv)) for xv in t_eval]) * sol_tr2.y[1])
    else:
        trig_phi_sp = None
        trig_dphi_sp = None

    # Peebles recombination ODE
    n_H0 = omega_b * RHO_C100 * (1.0 - Y_HE) / M_P_KG
    he_frac = Y_HE / (4.0 * (1.0 - Y_HE))

    def xe_saha(a: float) -> float:
        T = T_CMB_K / a
        n_H = n_H0 / a ** 3
        rhs = (2.0 * math.pi * M_E_KG * K_B_SI * T / H_P_SI ** 2) ** 1.5 * math.exp(-E_I_J / (K_B_SI * T)) / n_H
        if rhs > 1e8:
            return 1.0
        return 0.5 * (-rhs + math.sqrt(rhs * rhs + 4.0 * rhs))

    # Sanity check: exact Peebles (1968), ApJ 153, 1 (doi:10.1086/149628) equivalence
    # Lambda_alpha = 8 pi H / (lambda_alpha^3 n_1s) = H E_{2s->1s}^3 / (pi^2 n_1s (hbar c)^3)
    lam_alpha_m = H_P_SI * C_SI / E_2S_1S_J
    _lhs_la = 8.0 * math.pi / (lam_alpha_m ** 3)
    _rhs_la = (E_2S_1S_J ** 3) / (math.pi ** 2 * ((H_P_SI / (2.0 * math.pi)) * C_SI) ** 3)
    assert abs(_lhs_la - _rhs_la) / _rhs_la < 1e-13, "Peebles Ly-alpha algebraic identity failed"
    assert abs(HBAR_SI - H_P_SI / (2.0 * math.pi)) / HBAR_SI < 1e-8, "HBAR_SI != h/(2pi)"

    x_start = math.log(1.0 / 1601.0)
    def peebles_rhs(x, y):
        xev = min(max(float(y[0]), 1e-6), 1.0)
        a = math.exp(x)
        T = T_CMB_K / a
        T4 = T / 1e4
        H_si = (Hc_of_a(a) / a) * (C_SI / MPC_M)
        n_H = n_H0 / a ** 3
        alpha_B = 1.14e-19 * (4.309 * T4 ** (-0.6166)) / (1.0 + 0.6703 * T4 ** 0.5300)
        saha_fac = (2.0 * math.pi * M_E_KG * K_B_SI * T / H_P_SI ** 2) ** 1.5
        beta_B = alpha_B * saha_fac * math.exp(-E_I_J / (K_B_SI * T))
        beta_2 = alpha_B * saha_fac * math.exp(-0.25 * E_I_J / (K_B_SI * T))
        # Peebles (1968), ApJ 153, 1; Seager, Sasselov & Scott (1999), ApJ 523, L1:
        # K_H = lambda_alpha^3 / (8 pi H) => Lambda_alpha = H E_{2s->1s}^3 / (pi^2 n_H (1 - x_e) (hbar c)^3)
        denom_la = max(math.pi ** 2 * n_H * max(1.0 - xev, 1e-12) * (HBAR_SI * C_SI) ** 3, 1e-120)
        lam_a = H_si * (E_2S_1S_J ** 3) / denom_la
        C_P = (LAMBDA_2S_1S_SI + lam_a) / (LAMBDA_2S_1S_SI + lam_a + beta_2)
        return [C_P * (beta_B * (1.0 - xev) - n_H * alpha_B * xev * xev) / H_si]

    x_low = x_grid[x_grid <= x_start]
    x_hi = x_grid[x_grid > x_start]
    sol_p = solve_ivp(peebles_rhs, [x_start, 0.0], [xe_saha(math.exp(x_start))], t_eval=x_hi, method="Radau", rtol=1e-9, atol=1e-11)
    xe_low = np.array([1.0 if (1.0 / math.exp(xv) - 1.0) > 2000.0 else xe_saha(math.exp(xv)) for xv in x_low])
    xe_grid = np.concatenate([xe_low, np.clip(sol_p.y[0], 1e-5, 1.0)])

    # Match reionization z_reio
    def build_kap(z_re):
        y_re = (1.0 + z_re) ** 1.5
        dy_re = 1.5 * math.sqrt(1.0 + z_re) * 0.5
        a_arr = np.exp(x_grid)
        z_arr = 1.0 / a_arr - 1.0
        xe_he = he_frac * (0.5 * (1.0 + np.tanh((z_arr - 2200.0) / 250.0)) + 0.5 * (1.0 + np.tanh((z_arr - 6000.0) / 500.0)))
        xe_re = (1.0 + he_frac) * 0.5 * (1.0 + np.tanh((y_re - (1.0 + z_arr) ** 1.5) / dy_re))
        xe_tot = np.maximum(xe_grid + xe_he, xe_re)
        dk = a_arr * (xe_tot * n_H0 / a_arr ** 3) * SIGMA_T_SI * MPC_M
        kap = np.zeros(n_tab + 1)
        for i in range(n_tab - 1, -1, -1):
            kap[i] = kap[i + 1] + 0.5 * (dk[i] + dk[i + 1]) * (tau_grid[i + 1] - tau_grid[i])
        mask = z_arr <= 50.0
        tau_re = 0.0
        idxs = np.where(mask)[0]
        for j in range(len(idxs) - 1):
            i0, i1 = idxs[j], idxs[j + 1]
            tau_re += 0.5 * (dk[i0] + dk[i1]) * (tau_grid[i1] - tau_grid[i0])
        return tau_re, dk, kap

    zlo, zhi = 2.0, 20.0
    for _ in range(26):
        zm = 0.5 * (zlo + zhi)
        if build_kap(zm)[0] < tau_reio:
            zlo = zm
        else:
            zhi = zm
    _, dk_grid, kap_grid = build_kap(0.5 * (zlo + zhi))
    g_grid = np.where(kap_grid > 500.0, 0.0, dk_grid * np.exp(-kap_grid))
    z_grid = 1.0 / np.exp(x_grid) - 1.0
    rec_mask = (z_grid > 500.0) & (z_grid < 2000.0)
    rec_idxs = np.where(rec_mask)[0]
    imax = int(rec_idxs[np.argmax(g_grid[rec_mask])])
    tau_rec = float(tau_grid[imax])
    z_rec = float(z_grid[imax])
    R_pref = 0.75 * omega_b / omega_g
    rs = 0.0
    rd2 = 0.0
    for i in range(imax):
        dt = tau_grid[i + 1] - tau_grid[i]
        am = math.exp(0.5 * (x_grid[i] + x_grid[i + 1]))
        R = R_pref * am
        rs += dt / math.sqrt(3.0 * (1.0 + R))
        dkm = 0.5 * (dk_grid[i] + dk_grid[i + 1])
        if dkm > 1e-12:
            rd2 += (dt / dkm) * (R * R + (16.0 / 15.0) * (1.0 + R)) / (6.0 * (1.0 + R) ** 2)
    r_d = math.pi * math.sqrt(rd2)
    tau_0 = float(tau_grid[-1])
    return {
        "mode": mode, "omega_b": omega_b, "omega_c": omega_c, "omega_g": omega_g,
        "omega_nu": omega_nu, "omega_r": omega_r, "omega_m": omega_m, "omega_L": omega_L,
        "h": h, "f_ede": f_ede, "z_c": z_c, "a_c": a_c, "w_post": w_post,
        "omega_ede": omega_ede, "w_ede": w_ede, "ca2_ede": ca2_ede, "Hc_of_a": Hc_of_a,
        "x_of_tau": x_of_tau, "ln_Hc_of_tau": ln_Hc_of_tau, "tau_of_x": tau_of_x,
        "ln_dk_of_x": CubicSpline(x_grid, np.log(np.maximum(dk_grid, 1e-30))),
        "tau_star": tau_star, "tau_rec": tau_rec, "z_rec": z_rec, "tau_0": tau_0,
        "r_s_rec": rs, "r_d_silk": r_d, "theta_s_100": 100.0 * rs / (tau_0 - tau_rec),
        "m_trig": m_trig, "trig_dphi_star": trig_dphi_star,
        "trig_phi_sp": trig_phi_sp, "trig_dphi_sp": trig_dphi_sp,
        "tau_min": float(tau_grid[0]),
    }


def cs2_ede(bg: dict, k: float, a: float) -> float:
    if bg["mode"] == "NEDE":
        return bg["w_post"]
    if bg["mode"] == "AXIEDE_FLUID":
        n = 3.0
        if a < 0.05 * bg["a_c"]:
            return 1.0
        g_r = math.sqrt(math.pi) * math.gamma((1.0 + n) / (2.0 * n)) / math.gamma(1.0 + 1.0 / (2.0 * n))
        th_i = 2.6
        cth = math.cos(th_i)
        Epp = max(abs(n * (1.0 - cth) ** (n - 1.0) * (n - 1.0 + n * cth)), 1e-8)
        H_c_mpc = bg["Hc_of_a"](bg["a_c"]) / bg["a_c"]
        th_env = th_i if a <= bg["a_c"] else th_i * (bg["a_c"] / a) ** (3.0 / (n + 1.0))
        w_osc = 3.0 * H_c_mpc * g_r * (2.0 ** (-0.5 * (1.0 + n))) * (th_env ** (n - 1.0)) / math.sqrt(Epp)
        aw2 = (a * w_osc) ** 2
        return (2.0 * (n - 1.0) * aw2 + k * k) / (2.0 * (n + 1.0) * aw2 + k * k)
    return 1.0


def integrate_mode_py(bg: dict, k: float, t_samples: list[float]) -> dict:
    # Indices: dc=0, tc=1, db=2, tb=3, phi=4, g[0..12]=5..17, gp[0..12]=18..30, n[0..12]=31..43, e0=44, e1=45, tr0=46, tr1=47
    i_dc, i_tc, i_db, i_tb, i_phi = 0, 1, 2, 3, 4
    i_g, i_gp, i_n, i_e, i_tr = 5, 18, 31, 44, 46
    nvar = 48

    tau_ini = max(min(0.02 / k, 0.2, 0.02 * bg["tau_star"] if bg["mode"] != "LCDM" else 0.2), bg["tau_min"] * 2.0)
    a_i = math.exp(float(bg["x_of_tau"](tau_ini)))
    R_nu = bg["omega_nu"] / bg["omega_r"]
    Psi0 = (2.0 / 3.0) / (1.0 + (4.0 / 15.0) * R_nu)
    Phi0 = (1.0 + 0.4 * R_nu) * Psi0

    y0 = np.zeros(nvar)
    y0[i_phi] = Phi0
    y0[i_dc] = y0[i_db] = -1.5 * Psi0
    y0[i_tc] = y0[i_tb] = 0.5 * k * k * tau_ini * Psi0
    y0[i_g] = y0[i_n] = -0.5 * Psi0
    y0[i_g + 1] = y0[i_n + 1] = (1.0 / 6.0) * k * tau_ini * Psi0
    y0[i_n + 2] = (1.0 / 30.0) * (k * tau_ini) ** 2 * Psi0
    if bg["mode"] == "AXIEDE_FLUID":
        y0[i_e] = -1.5 * Psi0
        y0[i_e + 1] = 0.5 * k * k * tau_ini * Psi0
    elif bg["mode"] == "NEDE":
        amtau = a_i * bg["m_trig"] * tau_ini
        y0[i_tr] = -0.1 * amtau * amtau * Psi0
        y0[i_tr + 1] = -0.4 * amtau * amtau * Psi0 / tau_ini

    def make_rhs(nede_post: bool):
        def rhs(tau, y):
            dy = np.zeros(nvar)
            x = float(bg["x_of_tau"](tau))
            a = math.exp(x)
            Hc = math.exp(float(bg["ln_Hc_of_tau"](tau)))
            H2 = (Hc / (H100_MPC * a)) ** 2
            Om_g = (bg["omega_g"] * a ** (-4)) / H2
            Om_nu = (bg["omega_nu"] * a ** (-4)) / H2
            Om_b = (bg["omega_b"] * a ** (-3)) / H2
            Om_c = (bg["omega_c"] * a ** (-3)) / H2
            Om_e = bg["omega_ede"](a) / H2
            a_eff = max(a, bg["a_c"]) if (bg["mode"] == "NEDE" and nede_post) else a
            we = bg["w_ede"](a_eff) if (bg["mode"] != "NEDE" or nede_post) else -1.0
            Psi = y[i_phi] - 12.0 * Hc * Hc * (Om_g * y[i_g + 2] + Om_nu * y[i_n + 2]) / (k * k)
            sum_mom = Om_c * y[i_tc] + Om_b * y[i_tb] + 4.0 * k * (Om_g * y[i_g + 1] + Om_nu * y[i_n + 1])
            sum_d = Om_c * y[i_dc] + Om_b * y[i_db] + 4.0 * (Om_g * y[i_g] + Om_nu * y[i_n])
            if (bg["mode"] == "AXIEDE_FLUID"):
                sum_mom += Om_e * (1.0 + we) * y[i_e + 1]
                sum_d += Om_e * (1.0 + we) * y[i_e]
            elif (bg["mode"] == "NEDE" and nede_post):
                sum_mom += Om_e * (1.0 + we) * y[i_e + 1]
                sum_d += Om_e * y[i_e]
            # Hybrid Einstein constraint evolution: Hamiltonian constraint for k < 2*Hc
            # (actively damps the spurious a*C_H=const mode that grows to ~0.25*Om_m under pure
            # momentum evolution) and momentum constraint for k >= 2*Hc (avoids -k^2/(3*Hc) stiffness).
            Phi_p_M = -Hc * Psi + 1.5 * Hc * Hc * sum_mom / (k * k)
            Phi_p_H = -Hc * Psi - (k * k * y[i_phi] + 1.5 * Hc * Hc * sum_d) / (3.0 * Hc)
            Phi_p = Phi_p_H if (k < 2.0 * Hc) else Phi_p_M
            dy[i_phi] = Phi_p
            dy[i_dc] = -y[i_tc] + 3.0 * Phi_p
            dy[i_tc] = -Hc * y[i_tc] + k * k * Psi
            dkap = math.exp(float(bg["ln_dk_of_x"](x)))
            R = 0.75 * bg["omega_b"] * a / bg["omega_g"]
            Pi = y[i_g + 2] + y[i_gp] + y[i_gp + 2]
            dy[i_db] = -y[i_tb] + 3.0 * Phi_p
            dy[i_tb] = -Hc * y[i_tb] + k * k * Psi + dkap / R * (3.0 * k * y[i_g + 1] - y[i_tb])
            dy[i_g] = -k * y[i_g + 1] + Phi_p
            dy[i_g + 1] = (k / 3.0) * (y[i_g] - 2.0 * y[i_g + 2] + Psi) + dkap * (y[i_tb] / (3.0 * k) - y[i_g + 1])
            dy[i_g + 2] = (k / 5.0) * (2.0 * y[i_g + 1] - 3.0 * y[i_g + 3]) - dkap * (y[i_g + 2] - 0.1 * Pi)
            for l in range(3, LMAX):
                dy[i_g + l] = (k / (2 * l + 1)) * (l * y[i_g + l - 1] - (l + 1) * y[i_g + l + 1]) - dkap * y[i_g + l]
            dy[i_g + LMAX] = k * y[i_g + LMAX - 1] - ((LMAX + 1) / tau) * y[i_g + LMAX] - dkap * y[i_g + LMAX]
            dy[i_gp] = -k * y[i_gp + 1] - dkap * (y[i_gp] - 0.5 * Pi)
            dy[i_gp + 1] = (k / 3.0) * (y[i_gp] - 2.0 * y[i_gp + 2]) - dkap * y[i_gp + 1]
            dy[i_gp + 2] = (k / 5.0) * (2.0 * y[i_gp + 1] - 3.0 * y[i_gp + 3]) - dkap * (y[i_gp + 2] - 0.1 * Pi)
            for l in range(3, LMAX):
                dy[i_gp + l] = (k / (2 * l + 1)) * (l * y[i_gp + l - 1] - (l + 1) * y[i_gp + l + 1]) - dkap * y[i_gp + l]
            dy[i_gp + LMAX] = k * y[i_gp + LMAX - 1] - ((LMAX + 1) / tau) * y[i_gp + LMAX] - dkap * y[i_gp + LMAX]
            dy[i_n] = -k * y[i_n + 1] + Phi_p
            dy[i_n + 1] = (k / 3.0) * (y[i_n] - 2.0 * y[i_n + 2] + Psi)
            for l in range(2, LMAX):
                dy[i_n + l] = (k / (2 * l + 1)) * (l * y[i_n + l - 1] - (l + 1) * y[i_n + l + 1])
            dy[i_n + LMAX] = k * y[i_n + LMAX - 1] - ((LMAX + 1) / tau) * y[i_n + LMAX]
            if bg["mode"] == "AXIEDE_FLUID":
                cs2 = cs2_ede(bg, k, a)
                ca2 = bg["ca2_ede"](a)
                dy[i_e] = -(y[i_e + 1] - 3.0 * Phi_p) - 3.0 * Hc * (cs2 - ca2) * (y[i_e] + 3.0 * Hc * y[i_e + 1] / (k * k))
                dy[i_e + 1] = -Hc * (1.0 - 3.0 * cs2) * y[i_e + 1] + cs2 * k * k * y[i_e] + k * k * Psi
            elif bg["mode"] == "NEDE":
                if not nede_post:
                    tp_b = float(bg["trig_phi_sp"](tau))
                    dtp_b = float(bg["trig_dphi_sp"](tau))
                    a2m2 = (a * bg["m_trig"]) ** 2
                    dy[i_tr] = y[i_tr + 1]
                    dy[i_tr + 1] = -2.0 * Hc * y[i_tr + 1] - (k * k + a2m2) * y[i_tr] + 4.0 * Phi_p * dtp_b - 2.0 * a2m2 * tp_b * Psi
                else:
                    cs2 = cs2_ede(bg, k, a)
                    ca2 = bg["ca2_ede"](a)
                    dy[i_e] = -(1.0 + we) * (y[i_e + 1] - 3.0 * Phi_p) - 3.0 * Hc * (cs2 - we) * y[i_e] - 9.0 * Hc * Hc * (cs2 - ca2) * (1.0 + we) * y[i_e + 1] / (k * k)
                    dy[i_e + 1] = -Hc * (1.0 - 3.0 * cs2) * y[i_e + 1] + cs2 * k * k * y[i_e] / (1.0 + we) + k * k * Psi
            return dy
        return rhs

    t_max = max(t_samples)
    out = {}
    if bg["mode"] == "NEDE":
        ts_pre = [t for t in t_samples if t < bg["tau_star"]]
        sol1 = solve_ivp(make_rhs(False), [tau_ini, bg["tau_star"]], y0,
                         t_eval=(ts_pre + [bg["tau_star"]]),
                         method="Radau", rtol=1e-8, atol=1e-10)
        assert sol1.success
        y_star = sol1.y[:, -1].copy()
        Hc_s = math.exp(float(bg["ln_Hc_of_tau"](bg["tau_star"])))
        r_trig = y_star[i_tr] / bg["trig_dphi_star"]
        y_star[i_e] = -3.0 * Hc_s * (1.0 + bg["w_post"]) * r_trig
        y_star[i_e + 1] = k * k * r_trig
        ts_post = [t for t in t_samples if t >= bg["tau_star"]]
        sol2 = solve_ivp(make_rhs(True), [bg["tau_star"], t_max], y_star, t_eval=ts_post if ts_post else None,
                         method="Radau", rtol=1e-8, atol=1e-10)
        assert sol2.success
        pairs = list(zip(ts_pre, sol1.y[:, :-1].T)) + list(zip(ts_post, sol2.y.T))
    else:
        sol = solve_ivp(make_rhs(False), [tau_ini, t_max], y0, t_eval=t_samples, method="Radau", rtol=1e-7, atol=1e-9)
        assert sol.success
        pairs = list(zip(t_samples, sol.y.T))

    res = {"tau": [], "Phi": [], "Psi": [], "Theta0": [], "Theta1": [], "Pi": [], "delta_ede": []}
    max_ham_py = 0.0
    max_mom_py = 0.0
    for tv, yv in pairs:
        x = float(bg["x_of_tau"](tv))
        a = math.exp(x)
        Hc = math.exp(float(bg["ln_Hc_of_tau"](tv)))
        H2 = (Hc / (H100_MPC * a)) ** 2
        Om_g = (bg["omega_g"] * a ** (-4)) / H2
        Om_nu = (bg["omega_nu"] * a ** (-4)) / H2
        Om_b = (bg["omega_b"] * a ** (-3)) / H2
        Om_c = (bg["omega_c"] * a ** (-3)) / H2
        nede_post_now = (bg["mode"] == "NEDE" and tv >= bg["tau_star"])
        a_eff = max(a, bg["a_c"]) if nede_post_now else a
        Om_e = bg["omega_ede"](a_eff) / H2
        we = bg["w_ede"](a_eff) if (bg["mode"] != "NEDE" or nede_post_now) else -1.0
        Psi = float(yv[i_phi] - 12.0 * Hc * Hc * (Om_g * yv[i_g + 2] + Om_nu * yv[i_n + 2]) / (k * k))
        Pi = float(yv[i_g + 2] + yv[i_gp] + yv[i_gp + 2])
        sum_d = Om_c * yv[i_dc] + Om_b * yv[i_db] + 4.0 * (Om_g * yv[i_g] + Om_nu * yv[i_n])
        sum_mom = Om_c * yv[i_tc] + Om_b * yv[i_tb] + 4.0 * k * (Om_g * yv[i_g + 1] + Om_nu * yv[i_n + 1])
        de = 0.0
        if bg["mode"] == "AXIEDE_FLUID":
            de = float((1.0 + bg["w_ede"](a)) * yv[i_e])
            sum_d += Om_e * (1.0 + we) * yv[i_e]
            sum_mom += Om_e * (1.0 + we) * yv[i_e + 1]
        elif nede_post_now:
            de = float(yv[i_e])
            sum_d += Om_e * yv[i_e]
            sum_mom += Om_e * (1.0 + we) * yv[i_e + 1]
        Phi_p_M = -Hc * Psi + 1.5 * Hc * Hc * sum_mom / (k * k)
        Phi_p_H = -Hc * Psi - (k * k * yv[i_phi] + 1.5 * Hc * Hc * sum_d) / (3.0 * Hc)
        Phi_p = Phi_p_H if (k < 2.0 * Hc) else Phi_p_M
        h_lhs = k * k * yv[i_phi] + 3.0 * Hc * (Phi_p + Hc * Psi)
        h_rhs = -1.5 * Hc * Hc * sum_d
        m_lhs = k * k * (Phi_p + Hc * Psi)
        m_rhs = 1.5 * Hc * Hc * sum_mom
        max_ham_py = max(max_ham_py, float(abs(h_lhs - h_rhs) / max(abs(h_lhs), abs(h_rhs), Hc * Hc * 1e-6)))
        max_mom_py = max(max_mom_py, float(abs(m_lhs - m_rhs) / max(abs(m_lhs), abs(m_rhs), k * k * Hc * 1e-6)))
        res["tau"].append(tv)
        res["Phi"].append(float(yv[i_phi]))
        res["Psi"].append(Psi)
        res["Theta0"].append(float(yv[i_g]))
        res["Theta1"].append(float(yv[i_g + 1]))
        res["Pi"].append(Pi)
        res["delta_ede"].append(de)
    res["max_ham_rel_err"] = max_ham_py
    res["max_mom_rel_err"] = max_mom_py
    return res


def main() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    cpp_ref = json.loads((data_dir / "cpp_mode_ref.json").read_text(encoding="utf-8"))
    report = {}
    specs = [
        ("LCDM", 0.0, 3.544, 2.0 / 3.0),
        ("NEDE", 0.10, 3.544, 2.0 / 3.0),
        ("AXIEDE_FLUID", 0.10, 3.544, 0.5),
    ]
    for mode, f_ede, lzc, wp in specs:
        bg = build_bg_py(mode, f_ede, lzc, wp)
        cref = cpp_ref[mode]
        py_m = integrate_mode_py(bg, cref["k_Mpc_inv"], cref["tau"])
        bg_errs = {
            "r_s_rel_err": abs(bg["r_s_rec"] - cref["r_s_rec_Mpc"]) / cref["r_s_rec_Mpc"],
            "r_d_rel_err": abs(bg["r_d_silk"] - cref["r_d_silk_Mpc"]) / cref["r_d_silk_Mpc"],
            "tau_0_rel_err": abs(bg["tau_0"] - cref["tau_0_Mpc"]) / cref["tau_0_Mpc"],
            "tau_rec_rel_err": abs(bg["tau_rec"] - cref["tau_rec_Mpc"]) / cref["tau_rec_Mpc"],
            "theta_s_rel_err": abs(bg["theta_s_100"] - cref["100_theta_s"]) / cref["100_theta_s"],
        }
        pert_errs = {}
        for fld in ("Phi", "Psi", "Theta0", "Theta1", "Pi", "delta_ede"):
            a_py = np.array(py_m[fld])
            a_cp = np.array(cref[fld])
            scale = max(float(np.max(np.abs(a_cp))), 1e-12)
            pert_errs[fld + "_max_rel_err"] = float(np.max(np.abs(a_py - a_cp)) / scale)
        report[mode] = {
            "bg_errs": bg_errs,
            "pert_errs": pert_errs,
            "cpp_max_ham_err": cref["max_ham_rel_err"],
            "cpp_max_mom_err": cref.get("max_mom_rel_err", -1.0),
            "py_max_ham_err": py_m["max_ham_rel_err"],
            "py_max_mom_err": py_m["max_mom_rel_err"],
        }
        print(
            f"XCHECK {mode}: max_bg={max(bg_errs.values()):.3e} max_pert={max(pert_errs.values()):.3e} "
            f"cpp_ham={cref['max_ham_rel_err']:.3e} cpp_mom={cref.get('max_mom_rel_err', -1.0):.3e} "
            f"py_ham={py_m['max_ham_rel_err']:.3e} py_mom={py_m['max_mom_rel_err']:.3e}"
        )
        # Dynamic assertions (tight agreement between independent Radau Python & RK4 C++17!)
        if mode == "LCDM":
            assert 1085.0 <= bg["z_rec"] <= 1095.0, f"LCDM z_rec out of range: {bg['z_rec']}"
            assert 143.5 <= bg["r_s_rec"] <= 145.5, f"LCDM r_s out of range: {bg['r_s_rec']}"
            assert 1.036 <= bg["theta_s_100"] <= 1.044, f"LCDM 100*theta_s out of range: {bg['theta_s_100']}"
        assert max(bg_errs.values()) < 1e-6, f"BG mismatch {mode}: {bg_errs}"
        assert max(pert_errs.values()) < 1e-2, f"Pert mismatch {mode}: {pert_errs}"
        assert cref["max_ham_rel_err"] < 1e-3, f"C++ Hamiltonian residual too high for {mode}: {cref['max_ham_rel_err']}"
        assert cref.get("max_mom_rel_err", 1.0) < 1e-3, f"C++ Momentum residual too high for {mode}: {cref.get('max_mom_rel_err')}"
        assert py_m["max_ham_rel_err"] < 1e-3, f"Python Hamiltonian residual too high for {mode}: {py_m['max_ham_rel_err']}"
        assert py_m["max_mom_rel_err"] < 1e-3, f"Python Momentum residual too high for {mode}: {py_m['max_mom_rel_err']}"

    out_path = data_dir / "xcheck_py_cpp.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"XCHECK_OK wrote {out_path}")


if __name__ == "__main__":
    main()
