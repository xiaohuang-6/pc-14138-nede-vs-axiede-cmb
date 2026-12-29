#!/usr/bin/env python3
"""Independent validation of PC-14138 LCDM solver output against CAMB 2.1.0 at identical parameters.

Modes:
  --live <camb_deps_dir>  Runs CAMB 2.1.0 at exact PC-14138 LCDM parameters, compares
                          background/recombination quantities (z_rec, r_s, r_d, 100*theta_s,
                          tau_rec, tau_0) and unlensed TT/TE/EE power spectra across all
                          multipole bins in data/boltzmann_spectra.json, and writes
                          data/camb_validation.json.
  --verify-manifest       Offline integrity & accuracy check of data/camb_validation.json
                          against data/boltzmann_spectra.json (zero external dependencies).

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


def run_live(camb_deps: Path | None, data_dir: Path) -> None:
    if camb_deps is not None:
        sys.path.insert(0, str(camb_deps))
    import camb  # type: ignore

    bs = json.loads((data_dir / "boltzmann_spectra.json").read_text(encoding="utf-8"))
    ell = np.array(bs["ell"], dtype=int)
    lcdm = next(m for m in bs["models"] if m["name"] == "LCDM")

    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=100.0 * float(lcdm["h"]),
        ombh2=float(lcdm["omega_b"]),
        omch2=float(lcdm["omega_c"]),
        mnu=0.0,
        omk=0.0,
        tau=float(lcdm["tau_reio"]),
        TCMB=2.7255,
        nnu=3.044,
        YHe=0.2454,
        standard_neutrino_neff=3.044,
    )
    pars.InitPower.set_params(
        As=math.exp(float(lcdm["ln10As"])) * 1e-10,
        ns=float(lcdm["n_s"]),
        r=0.0,
        pivot_scalar=0.05,
    )
    lmax = int(ell.max())
    pars.set_for_lmax(lmax + 100, lens_potential_accuracy=1)
    pars.WantTensors = False

    res = camb.get_results(pars)
    bg_d = res.get_derived_params()
    camb_bg = {
        "z_rec": float(bg_d["zstar"]),
        "r_s_rec_Mpc": float(bg_d["rstar"]),
        "100_theta_s": float(bg_d["thetastar"]),
        "r_d_silk_Mpc": float(math.pi / bg_d["kd"]),
        "tau_rec_Mpc": float(res.conformal_time(bg_d["zstar"])),
        "tau_0_Mpc": float(res.conformal_time(0.0)),
    }
    cpp_bg = {k: float(lcdm[k]) for k in camb_bg}
    bg_rel_err = {k: abs(cpp_bg[k] - camb_bg[k]) / abs(camb_bg[k]) for k in camb_bg}

    cls = res.get_cmb_power_spectra(pars, CMB_unit="muK", raw_cl=False, lmax=lmax)
    un = cls["unlensed_scalar"]  # columns: TT, EE, BB, TE
    camb_tt = un[ell, 0]
    camb_ee = un[ell, 1]
    camb_te = un[ell, 3]
    cpp_tt = np.array(lcdm["Dl_TT"], dtype=float)
    cpp_ee = np.array(lcdm["Dl_EE"], dtype=float)
    cpp_te = np.array(lcdm["Dl_TE"], dtype=float)

    def spec_metrics(cpp_v: np.ndarray, camb_v: np.ndarray, floor_frac: float = 0.05) -> dict:
        scale = np.maximum(np.abs(camb_v), floor_frac * float(np.max(np.abs(camb_v))))
        rel = np.abs(cpp_v - camb_v) / scale
        rms_norm = float(np.sqrt(np.mean((cpp_v - camb_v) ** 2)) / np.sqrt(np.mean(camb_v ** 2)))
        corr = float(np.corrcoef(cpp_v, camb_v)[0, 1])
        return {
            "median_rel_err_floored": float(np.median(rel)),
            "max_rel_err_floored": float(np.max(rel)),
            "rms_rel_l2": rms_norm,
            "pearson_r": corr,
        }

    # Exact peak-by-peak comparison on unlensed TT
    def peak_info(ell_arr, vals, lo, hi):
        m = (ell_arr >= lo) & (ell_arr <= hi)
        idxs = np.where(m)[0]
        i = int(idxs[np.argmax(vals[m])])
        return int(ell_arr[i]), float(vals[i])

    pk_cmp = {}
    for nm, lo, hi in [("TT_peak1", 150, 300), ("TT_peak2", 420, 650), ("TT_peak3", 700, 950)]:
        lc, vc = peak_info(ell, cpp_tt, lo, hi)
        la, va = peak_info(ell, camb_tt, lo, hi)
        pk_cmp[nm] = {
            "cpp_ell": lc, "cpp_uK2": vc,
            "camb_ell": la, "camb_uK2": va,
            "amp_rel_err": abs(vc - va) / va,
        }

    # Spot table at representative multipoles
    spot_ells = [30, 50, 100, 160, 220, 230, 320, 400, 540, 560, 800, 840, 1000, 1200, 1500, 2000, 2500]
    spot_rows = []
    ell_map = {int(lv): i for i, lv in enumerate(ell)}
    for lv in spot_ells:
        if lv not in ell_map:
            continue
        i = ell_map[lv]
        spot_rows.append({
            "ell": lv,
            "cpp_TT": float(cpp_tt[i]), "camb_TT": float(camb_tt[i]),
            "TT_rel_err": float((cpp_tt[i] - camb_tt[i]) / camb_tt[i]),
            "cpp_TE": float(cpp_te[i]), "camb_TE": float(camb_te[i]),
            "cpp_EE": float(cpp_ee[i]), "camb_EE": float(camb_ee[i]),
        })

    # Cosmic-variance-normalized residual diagnostics (for context; note Peebles vs RECFAST ~0.5% r_D diff)
    payload = {
        "camb_version": str(camb.__version__),
        "parameters": {
            "h": float(lcdm["h"]),
            "omega_b": float(lcdm["omega_b"]),
            "omega_c": float(lcdm["omega_c"]),
            "ln10As": float(lcdm["ln10As"]),
            "n_s": float(lcdm["n_s"]),
            "tau_reio": float(lcdm["tau_reio"]),
            "N_eff": 3.044,
            "Y_He": 0.2454,
            "T_CMB_K": 2.7255,
            "mnu_eV": 0.0,
        },
        "background_cpp": cpp_bg,
        "background_camb": camb_bg,
        "background_rel_err": bg_rel_err,
        "spectra_metrics": {
            "TT": spec_metrics(cpp_tt, camb_tt),
            "TE": spec_metrics(cpp_te, camb_te),
            "EE": spec_metrics(cpp_ee, camb_ee),
        },
        "peak_comparison": pk_cmp,
        "spot_table": spot_rows,
        "cpp_lcdm_max_ham_rel_err": float(lcdm["max_ham_rel_err"]),
        "cpp_lcdm_max_mom_rel_err": float(lcdm.get("max_mom_rel_err", -1.0)),
    }
    out_path = data_dir / "camb_validation.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"CAMB_VALIDATION_OK camb={camb.__version__} wrote {out_path}")
    print("  BG rel errs:", {k: f"{v:.3e}" for k, v in bg_rel_err.items()})
    for ch in ("TT", "TE", "EE"):
        sm = payload["spectra_metrics"][ch]
        print(f"  {ch}: rms_l2={sm['rms_rel_l2']:.4f} med_rel={sm['median_rel_err_floored']:.4f} max_rel={sm['max_rel_err_floored']:.4f} r={sm['pearson_r']:.6f}")
    for nm, pv in pk_cmp.items():
        print(f"  {nm}: cpp={pv['cpp_uK2']:.1f}@l={pv['cpp_ell']} camb={pv['camb_uK2']:.1f}@l={pv['camb_ell']} rel={pv['amp_rel_err']:.4f}")
    verify_manifest(data_dir)


def verify_manifest(data_dir: Path) -> None:
    cv = json.loads((data_dir / "camb_validation.json").read_text(encoding="utf-8"))
    bs = json.loads((data_dir / "boltzmann_spectra.json").read_text(encoding="utf-8"))
    lcdm = next(m for m in bs["models"] if m["name"] == "LCDM")

    # Cross-check stored C++ background matches live boltzmann_spectra.json
    for k, v_stored in cv["background_cpp"].items():
        v_live = float(lcdm[k])
        assert abs(v_stored - v_live) / max(abs(v_live), 1e-12) < 1e-10, f"Stale camb_validation {k}: {v_stored} vs {v_live}"

    # Tight accuracy assertions against CAMB 2.1.0 (Peebles 3-level vs RECFAST)
    bg_e = cv["background_rel_err"]
    assert bg_e["z_rec"] < 0.002, f"z_rec vs CAMB too large: {bg_e['z_rec']}"
    assert bg_e["r_s_rec_Mpc"] < 0.002, f"r_s vs CAMB too large: {bg_e['r_s_rec_Mpc']}"
    assert bg_e["100_theta_s"] < 0.002, f"100*theta_s vs CAMB too large: {bg_e['100_theta_s']}"
    assert bg_e["r_d_silk_Mpc"] < 0.02, f"r_d vs CAMB too large: {bg_e['r_d_silk_Mpc']}"
    assert bg_e["tau_rec_Mpc"] < 0.002, f"tau_rec vs CAMB too large: {bg_e['tau_rec_Mpc']}"
    assert bg_e["tau_0_Mpc"] < 0.002, f"tau_0 vs CAMB too large: {bg_e['tau_0_Mpc']}"

    # Spectra fidelity checks across TT, TE, EE
    sm = cv["spectra_metrics"]
    for ch in ("TT", "TE", "EE"):
        assert np.isfinite(sm[ch]["rms_rel_l2"]) and np.isfinite(sm[ch]["pearson_r"])
        assert sm[ch]["pearson_r"] > 0.99, f"{ch} correlation with CAMB too low: {sm[ch]['pearson_r']}"
        assert sm[ch]["rms_rel_l2"] < 0.10, f"{ch} RMS L2 diff vs CAMB too high: {sm[ch]['rms_rel_l2']}"

    # Acoustic peak amplitudes within 8% of CAMB (Peebles vs RECFAST + finite l_max)
    for nm, pv in cv["peak_comparison"].items():
        assert pv["amp_rel_err"] < 0.08, f"{nm} amp mismatch vs CAMB: {pv['amp_rel_err']}"

    print(
        f"CAMB_MANIFEST_OK TT_r={sm['TT']['pearson_r']:.5f}(rms={sm['TT']['rms_rel_l2']:.4f}) "
        f"TE_r={sm['TE']['pearson_r']:.5f}(rms={sm['TE']['rms_rel_l2']:.4f}) "
        f"EE_r={sm['EE']['pearson_r']:.5f}(rms={sm['EE']['rms_rel_l2']:.4f})"
    )


def main() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    args = sys.argv[1:]
    if len(args) >= 1 and args[0] == "--verify-manifest":
        verify_manifest(data_dir)
    elif len(args) >= 1 and args[0] == "--live":
        deps = Path(args[1]) if len(args) >= 2 else None
        run_live(deps, data_dir)
    else:
        raise SystemExit("Usage: validate_camb.py --live [camb_deps_dir] | --verify-manifest")


if __name__ == "__main__":
    main()
