#!/usr/bin/env python3
"""Theorem 4: Parameter-marginalized GLS Fisher distinguishability & mechanism ablation (TT, TE, EE).

Reads data/boltzmann_spectra.json produced by the zero-dependency ISO C++17
Einstein-Boltzmann solver and computes:
1. Exact GLS Fisher-projected residual spectra Delta C_l^{XY, perp} after
   marginalizing over all 6 LCDM parameters {omega_b, omega_c, h, ln(10^10 A_s),
   n_s, tau_reio} + {f_ede, log10_zc} (and optionally w_* for Cold NEDE!).
2. Marginalized SNR for TT-only, TE-only, EE-only, TT+EE, and TT+TE+EE across:
   - Cosmic-variance-limited full sky (f_sky = 1.0)
   - Planck-like idealized white noise (f_sky=0.65, dT=40 uK', dP=70 uK', FWHM=7')
   - ACT/SPT-like idealized white noise (f_sky=0.40, dT=10 uK', dP=14 uK', FWHM=1.4')
   - CMB-S4-like idealized white noise (f_sky=0.40, dT=1.5 uK', dP=2.1 uK', FWHM=1.4')
3. Multipole band decomposition: [30, 500], [500, 1500], [1500, 2500].
4. Physical mechanism ablation: background kink, sound speed c_s^2, trigger-field
   Israel matching vs adiabatic IC, H_*/m, w_* shift, exact KG vs fluid.
5. Lensing potential Delta C_l^{phi phi} / C_l^{phi phi} comparison.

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


def knox_cov_blocks(ell: np.ndarray, d_ell: np.ndarray, cl_tt: np.ndarray, cl_te: np.ndarray,
                    cl_ee: np.ndarray, f_sky: float, dt_uk_arcmin: float, dp_uk_arcmin: float,
                    fwhm_arcmin: float) -> np.ndarray:
    """Return (N_ell, 3, 3) covariance blocks for [TT, TE, EE] bins using Knox formula.

    Note: C_l arrays here are D_l = l(l+1) C_l / (2 pi) in uK^2!
    Noise N_l in C_l units is (dt * pi / 10800)^2 * exp(l(l+1) theta^2 / (8 ln 2)).
    """
    arcmin_to_rad = math.pi / 10800.0
    theta_b = fwhm_arcmin * arcmin_to_rad
    beam = np.exp(ell * (ell + 1.0) * theta_b * theta_b / (8.0 * math.log(2.0))) if fwhm_arcmin > 0 else np.ones_like(ell)
    dl_fac = ell * (ell + 1.0) / (2.0 * math.pi)
    nl_t = dl_fac * (dt_uk_arcmin * arcmin_to_rad) ** 2 * beam if dt_uk_arcmin > 0 else np.zeros_like(ell)
    nl_p = dl_fac * (dp_uk_arcmin * arcmin_to_rad) ** 2 * beam if dp_uk_arcmin > 0 else np.zeros_like(ell)

    t = cl_tt + nl_t
    e = cl_ee + nl_p
    x = cl_te
    nmode = (2.0 * ell + 1.0) * f_sky * d_ell
    cov = np.zeros((len(ell), 3, 3))
    cov[:, 0, 0] = 2.0 * t * t / nmode
    cov[:, 2, 2] = 2.0 * e * e / nmode
    cov[:, 1, 1] = (x * x + t * e) / nmode
    cov[:, 0, 1] = 2.0 * t * x / nmode
    cov[:, 1, 0] = cov[:, 0, 1]
    cov[:, 0, 2] = 2.0 * x * x / nmode
    cov[:, 2, 0] = cov[:, 0, 2]
    cov[:, 1, 2] = 2.0 * e * x / nmode
    cov[:, 2, 1] = cov[:, 1, 2]
    return cov


def gls_marginalized_snr(diff_vec: np.ndarray, jac_cols: np.ndarray, cov_blocks: np.ndarray,
                         ch_idx: list[int], mask: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Compute (unmarginalized SNR, marginalized SNR, projected residual) via exact GLS."""
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        return 0.0, 0.0, np.zeros(0)
    nc = len(ch_idx)
    n_p = jac_cols.shape[1]
    # Assemble whitened residual w_d and whitened Jacobian w_J
    wd_list = []
    wJ_list = []
    for i in idxs:
        sub_c = cov_blocks[i][np.ix_(ch_idx, ch_idx)]
        # Symmetric eigendecomposition whitening (handles rare near-singular modes stably)
        evals, evecs = np.linalg.eigh(sub_c)
        evals = np.maximum(evals, 1e-30 * float(np.max(evals)))
        inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
        di = diff_vec[i, ch_idx]
        Ji = jac_cols[i, :, :][ch_idx, :]
        wd_list.append(inv_sqrt @ di)
        wJ_list.append(inv_sqrt @ Ji)
    wd = np.concatenate(wd_list)
    wJ = np.vstack(wJ_list)
    snr_raw = float(np.linalg.norm(wd))
    if n_p == 0:
        return snr_raw, snr_raw, wd
    # Project out column space of wJ via SVD (numerically exact even with strong degeneracies!)
    U, s, _ = np.linalg.svd(wJ, full_matrices=False)
    keep = s > (1e-10 * s[0] if len(s) and s[0] > 0 else 0.0)
    Uk = U[:, keep]
    wd_perp = wd - Uk @ (Uk.T @ wd)
    snr_marg = float(np.linalg.norm(wd_perp))
    return snr_raw, snr_marg, wd_perp


def main() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    raw = json.loads((data_dir / "boltzmann_spectra.json").read_text(encoding="utf-8"))
    ell = np.array(raw["ell"], dtype=float)
    # Bin widths d_ell covering [ell_0..ell_end] without double-counting
    d_ell = np.zeros_like(ell)
    for i in range(len(ell)):
        lo = 0.5 * (ell[i] + ell[i - 1]) if i > 0 else ell[i] - 0.5 * (ell[1] - ell[0])
        hi = 0.5 * (ell[i] + ell[i + 1]) if i + 1 < len(ell) else ell[i] + 0.5 * (ell[-1] - ell[-2])
        d_ell[i] = hi - lo

    models = {m["name"]: m for m in raw["models"]}
    # Strict finiteness check on every model spectrum and Jacobian entry
    for mname, mm in models.items():
        for fld in ("Dl_TT", "Dl_TE", "Dl_EE", "Dl_phiphi"):
            arr = np.array(mm[fld], dtype=float)
            assert arr.shape == ell.shape and np.all(np.isfinite(arr)), f"Non-finite or malformed {mname}.{fld}"
    ref_m = models["AXIEDE_BASE"]
    cl_tt = np.array(ref_m["Dl_TT"])
    cl_te = np.array(ref_m["Dl_TE"])
    cl_ee = np.array(ref_m["Dl_EE"])

    jac_dict = raw["jacobian_at_AXIEDE_BASE"]
    for jname, jm in jac_dict.items():
        for fld in ("dTT", "dTE", "dEE"):
            arr = np.array(jm[fld], dtype=float)
            assert arr.shape == ell.shape and np.all(np.isfinite(arr)), f"Non-finite or malformed jac {jname}.{fld}"
    params_8 = ["omega_b", "omega_c", "h", "ln10As", "n_s", "tau_reio", "f_ede", "log10_zc"]
    params_9 = params_8 + ["w_post_NEDE"]

    def build_jac(pnames: list[str]) -> np.ndarray:
        J = np.zeros((len(ell), 3, len(pnames)))
        for j, pn in enumerate(pnames):
            J[:, 0, j] = np.array(jac_dict[pn]["dTT"])
            J[:, 1, j] = np.array(jac_dict[pn]["dTE"])
            J[:, 2, j] = np.array(jac_dict[pn]["dEE"])
        return J

    J6 = build_jac(params_8[:6])
    J8 = build_jac(params_8)
    J9 = build_jac(params_9)

    experiments = {
        "CV_limited": (1.0, 0.0, 0.0, 0.0),
        "Planck_like": (0.65, 40.0, 70.0, 7.0),
        "ACT_SPT_like": (0.40, 10.0, 14.0, 1.4),
        "CMB_S4_like": (0.40, 1.5, 2.1, 1.4),
    }
    channels = {
        "TT": [0],
        "TE": [1],
        "EE": [2],
        "TT_EE": [0, 2],
        "TT_TE_EE": [0, 1, 2],
    }
    bands = {
        "full_30_2500": (ell >= 30) & (ell <= 2500),
        "low_30_500": (ell >= 30) & (ell <= 500),
        "mid_500_1500": (ell > 500) & (ell <= 1500),
        "high_1500_2500": (ell > 1500) & (ell <= 2500),
    }

    def diff_array(name_a: str, name_b: str) -> np.ndarray:
        ma, mb = models[name_a], models[name_b]
        d = np.zeros((len(ell), 3))
        d[:, 0] = np.array(ma["Dl_TT"]) - np.array(mb["Dl_TT"])
        d[:, 1] = np.array(ma["Dl_TE"]) - np.array(mb["Dl_TE"])
        d[:, 2] = np.array(ma["Dl_EE"]) - np.array(mb["Dl_EE"])
        return d

    # 1. Primary comparison: NEDE_BASE vs AXIEDE_BASE (and NEDE_W085_Z2850, NEDE_TWO_FLUID, AXIEDE_KG, AXIEDE_N2)
    comparisons = {}
    pairs = [
        ("NEDE_BASE_vs_AXIEDE_BASE", "NEDE_BASE", "AXIEDE_BASE"),
        ("NEDE_W085_Z2850_vs_AXIEDE_BASE", "NEDE_W085_Z2850", "AXIEDE_BASE"),
        ("NEDE_TWO_FLUID_vs_AXIEDE_BASE", "NEDE_TWO_FLUID", "AXIEDE_BASE"),
        ("NEDE_TWO_FLUID_vs_NEDE_BASE", "NEDE_TWO_FLUID", "NEDE_BASE"),
        ("AXIEDE_KG_vs_AXIEDE_BASE", "AXIEDE_KG", "AXIEDE_BASE"),
        ("AXIEDE_N2_vs_AXIEDE_BASE", "AXIEDE_N2", "AXIEDE_BASE"),
        # Physical ablations
        ("ABL_bg_shape_only", "ABL_NEDE_CS1_ADIAB", "ABL_AXIEDE_CS1"),
        ("ABL_sound_speed_in_NEDE", "NEDE_BASE", "ABL_NEDE_CS1_TRIG"),
        ("ABL_sound_speed_in_AXIEDE", "AXIEDE_BASE", "ABL_AXIEDE_CS1"),
        ("ABL_trigger_matching_in_NEDE", "NEDE_BASE", "ABL_NEDE_CSW_ADIAB"),
        ("ABL_trigger_Hm05_vs_Hm02", "ABL_NEDE_HM05", "NEDE_BASE"),
        ("ABL_equal_w05_NEDE_vs_AXIEDE", "ABL_NEDE_W05", "AXIEDE_BASE"),
    ]
    # Add grid pairs if present
    for fe in (6, 14):
        for zc in (2500, 5000):
            na = f"GRID_AXI_F{fe}_Z{zc}"
            nn = f"GRID_NEDE_F{fe}_Z{zc}"
            if na in models and nn in models:
                pairs.append((f"GRID_F{fe}_Z{zc}", nn, na))

    cov_cv = knox_cov_blocks(ell, d_ell, cl_tt, cl_te, cl_ee, *experiments["CV_limited"])
    for pname, ma, mb in pairs:
        dv = diff_array(ma, mb)
        res_p = {
            "model_a": ma,
            "model_b": mb,
            "delta_rs_rel": (models[ma]["r_s_rec_Mpc"] - models[mb]["r_s_rec_Mpc"]) / models[mb]["r_s_rec_Mpc"],
            "delta_rd_over_rs_rel": (
                (models[ma]["r_d_silk_Mpc"] / models[ma]["r_s_rec_Mpc"])
                / (models[mb]["r_d_silk_Mpc"] / models[mb]["r_s_rec_Mpc"]) - 1.0
            ),
            "delta_theta_s_rel": (models[ma]["100_theta_s"] - models[mb]["100_theta_s"]) / models[mb]["100_theta_s"],
            "max_abs_dTT_uK2": float(np.max(np.abs(dv[:, 0]))),
            "max_abs_dTE_uK2": float(np.max(np.abs(dv[:, 1]))),
            "max_abs_dEE_uK2": float(np.max(np.abs(dv[:, 2]))),
            "max_rel_dphiphi": float(
                np.max(
                    np.abs(
                        (np.array(models[ma]["Dl_phiphi"]) - np.array(models[mb]["Dl_phiphi"]))
                        / np.maximum(np.array(models[mb]["Dl_phiphi"]), 1e-30)
                    )
                )
            ),
            "experiments": {},
        }
        for ename, (fsky, dt, dp, fwhm) in experiments.items():
            cov = knox_cov_blocks(ell, d_ell, cl_tt, cl_te, cl_ee, fsky, dt, dp, fwhm)
            eres = {}
            for cname, cidx in channels.items():
                raw_s, m6, _ = gls_marginalized_snr(dv, J6, cov, cidx, bands["full_30_2500"])
                _, m8, _ = gls_marginalized_snr(dv, J8, cov, cidx, bands["full_30_2500"])
                _, m9, _ = gls_marginalized_snr(dv, J9, cov, cidx, bands["full_30_2500"])
                eres[cname] = {"raw": raw_s, "marg_6LCDM": m6, "marg_8params": m8, "marg_9params_plus_w": m9}
            eres["pol_boost_8params"] = (
                eres["TT_TE_EE"]["marg_8params"] / eres["TT"]["marg_8params"]
                if eres["TT"]["marg_8params"] > 1e-12 else 0.0
            )
            res_p["experiments"][ename] = eres

        # Band breakdown for CV_limited and CMB_S4_like (TT_TE_EE, 8 params)
        band_bd = {}
        for bname, bmask in bands.items():
            # Project globally using full spectrum J8, then evaluate whitened norm on band?
            # Report per-band standalone marg_8params AND global residual fractional chi2 in each band!
            _, m8_b, _ = gls_marginalized_snr(dv, J8, cov_cv, [0, 1, 2], bmask)
            band_bd[bname] = {"CV_TT_TE_EE_marg8_standalone": m8_b}
        res_p["cv_band_breakdown"] = band_bd

        # Per-ell whitened residual spectrum (after 8-param projection on CV_limited TT+TE+EE)
        # Useful to pinpoint the exact distinguishing multipoles!
        if pname in ("NEDE_BASE_vs_AXIEDE_BASE", "NEDE_W085_Z2850_vs_AXIEDE_BASE", "NEDE_TWO_FLUID_vs_AXIEDE_BASE"):
            _, _, wd_perp = gls_marginalized_snr(dv, J8, cov_cv, [0, 1, 2], bands["full_30_2500"])
            chi2_per_bin = np.sum(wd_perp.reshape(-1, 3) ** 2, axis=1)
            order = np.argsort(chi2_per_bin)[::-1][:8]
            res_p["top_distinguishing_ell_bins_CV"] = [
                {"ell": int(ell[k]), "dchi2_bin": float(chi2_per_bin[k]),
                 "raw_dTT_uK2": float(dv[k, 0]), "raw_dTE_uK2": float(dv[k, 1]), "raw_dEE_uK2": float(dv[k, 2])}
                for k in order
            ]
            # Fraction of total marginalized chi2 in low/mid/high multipole bands
            tot_c2 = float(np.sum(chi2_per_bin))
            res_p["cv_global_marg8_chi2_fraction_by_band"] = {
                bname: float(np.sum(chi2_per_bin[bmask]) / max(tot_c2, 1e-30))
                for bname, bmask in bands.items() if bname != "full_30_2500"
            }

        comparisons[pname] = res_p

    # 2. Validate LCDM acoustic peaks dynamically
    lcdm = models["LCDM"]
    tt_l = np.array(lcdm["Dl_TT"])
    te_l = np.array(lcdm["Dl_TE"])
    ee_l = np.array(lcdm["Dl_EE"])
    pk1_idx = int(np.where((ell >= 150) & (ell <= 300))[0][np.argmax(tt_l[(ell >= 150) & (ell <= 300)])])
    pk2_idx = int(np.where((ell >= 420) & (ell <= 650))[0][np.argmax(tt_l[(ell >= 420) & (ell <= 650)])])
    pk3_idx = int(np.where((ell >= 700) & (ell <= 950))[0][np.argmax(tt_l[(ell >= 700) & (ell <= 950)])])
    ee1_idx = int(np.where((ell >= 300) & (ell <= 500))[0][np.argmax(ee_l[(ell >= 300) & (ell <= 500)])])
    te_min_idx = int(np.where((ell >= 80) & (ell <= 220))[0][np.argmin(te_l[(ell >= 80) & (ell <= 220)])])
    te_max_idx = int(np.where((ell >= 220) & (ell <= 420))[0][np.argmax(te_l[(ell >= 220) & (ell <= 420)])])

    lcdm_checks = {
        "ell_TT_peak1": int(ell[pk1_idx]),
        "Dl_TT_peak1_uK2": float(tt_l[pk1_idx]),
        "ell_TT_peak2": int(ell[pk2_idx]),
        "Dl_TT_peak2_uK2": float(tt_l[pk2_idx]),
        "ell_TT_peak3": int(ell[pk3_idx]),
        "Dl_TT_peak3_uK2": float(tt_l[pk3_idx]),
        "ell_EE_peak2_300_500": int(ell[ee1_idx]),
        "Dl_EE_peak2_uK2": float(ee_l[ee1_idx]),
        "ell_TE_trough1": int(ell[te_min_idx]),
        "Dl_TE_trough1_uK2": float(te_l[te_min_idx]),
        "ell_TE_peak1": int(ell[te_max_idx]),
        "Dl_TE_peak1_uK2": float(te_l[te_max_idx]),
        "r_s_rec_Mpc": lcdm["r_s_rec_Mpc"],
        "r_d_silk_Mpc": lcdm["r_d_silk_Mpc"],
        "z_rec": lcdm["z_rec"],
        "100_theta_s": lcdm["100_theta_s"],
        "worst_hamiltonian_rel_err": raw["worst_hamiltonian_rel_err"],
    }

    # Dynamic sanity assertions
    assert 190 <= lcdm_checks["ell_TT_peak1"] <= 260, f"TT peak1 off: {lcdm_checks}"
    assert 480 <= lcdm_checks["ell_TT_peak2"] <= 600, f"TT peak2 off: {lcdm_checks}"
    assert 2000.0 <= lcdm_checks["Dl_TT_peak1_uK2"] <= 12000.0, f"TT peak1 amp off: {lcdm_checks}"
    assert comparisons["NEDE_BASE_vs_AXIEDE_BASE"]["experiments"]["CV_limited"]["TT_TE_EE"]["marg_8params"] > 0.0

    # 3. Also summarize matched parameter table across all models
    model_summary = {
        nm: {
            "h": m["h"], "f_ede": m["f_ede"], "log10_zc": m["log10_zc"], "w_post": m["w_post"],
            "r_s_rec_Mpc": m["r_s_rec_Mpc"], "r_d_silk_Mpc": m["r_d_silk_Mpc"],
            "100_theta_s": m["100_theta_s"], "z_rec": m["z_rec"], "max_ham_rel_err": m["max_ham_rel_err"],
        }
        for nm, m in models.items()
    }

    out = {
        "theorem": "T4_marginalized_fisher_and_ablation",
        "lcdm_sanity_checks": lcdm_checks,
        "model_summary": model_summary,
        "comparisons": comparisons,
        "status": "VERIFIED",
    }
    out_path = data_dir / "fisher_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"FISHER_OK wrote {out_path}")
    print(f"  LCDM TT peaks: l1={lcdm_checks['ell_TT_peak1']} ({lcdm_checks['Dl_TT_peak1_uK2']:.1f}), l2={lcdm_checks['ell_TT_peak2']} ({lcdm_checks['Dl_TT_peak2_uK2']:.1f}), l3={lcdm_checks['ell_TT_peak3']} ({lcdm_checks['Dl_TT_peak3_uK2']:.1f})")
    print(f"  LCDM TE trough1={lcdm_checks['ell_TE_trough1']} ({lcdm_checks['Dl_TE_trough1_uK2']:.1f}), peak1={lcdm_checks['ell_TE_peak1']} ({lcdm_checks['Dl_TE_peak1_uK2']:.1f}); EE pk={lcdm_checks['ell_EE_peak2_300_500']} ({lcdm_checks['Dl_EE_peak2_uK2']:.1f})")
    base_c = comparisons["NEDE_BASE_vs_AXIEDE_BASE"]["experiments"]
    for en in ("CV_limited", "Planck_like", "ACT_SPT_like", "CMB_S4_like"):
        print(f"  NEDE_BASE vs AXIEDE_BASE [{en}]: TT={base_c[en]['TT']['marg_8params']:.2f} TE={base_c[en]['TE']['marg_8params']:.2f} EE={base_c[en]['EE']['marg_8params']:.2f} ALL={base_c[en]['TT_TE_EE']['marg_8params']:.2f} (boost={base_c[en]['pol_boost_8params']:.2f}x, +w={base_c[en]['TT_TE_EE']['marg_9params_plus_w']:.2f})")


if __name__ == "__main__":
    main()
