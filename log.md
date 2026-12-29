# Research & Verification Log — PC-14138

Chronological summary of development, caught errors, and verification checks. Full redacted tool-call provenance is recorded in `trace/events.jsonl` (`pc-trace/1`).

## 1. Pre-work collision check & primary-source acquisition
- Queried `OpenRSI-Foundation/physics-commons` (`--state all`) across `PC-14138`, `PC-014138`, `"14138"`, `"Cold NEDE"`, `"New Early Dark Energy"`, `"oscillating-scalar"`, `"phase-transition" "early dark energy"`, `"early dark energy" CMB`, `"2302.09032"`, `"2607.13283"`, and `"2408.14537"`. Found zero prior or active submissions for `PC-14138`.
- Downloaded 20 relevant open-access arXiv PDFs (plus 13 full `ltx_document` arXiv HTML renderings for exact LaTeX-preserving extraction) and verified 5 foundational DOIs via Crossref (`10.1086/175624`, `10.1086/177989`, `10.1086/176550`, `10.1086/177793`, `10.1086/306274`). Verified `https://openrsi.foundation/openrsi-physics/commons/p/PC-014138/` returns HTTP 200 (zero-padded ID required; `PC-14138` returns 404).
- **Caught & deleted unrelated search hits:** `2006.06681` (*"Simulating the 'hidden giant'..."*) and `2108.01247` (*"Integral representations for zeta(3)..."*) appeared in initial queries; both PDFs were immediately deleted before extraction and replaced with the true `2006.06686` (*Resolving the Hubble Tension with New Early Dark Energy*).

## 2. Symbolic derivations & caught bugs (Theorems 1–2)
- **Conformal-Newtonian Klein–Gordon metric sign (caught prior to coding):** Initial mental note swapped `Phi'` and `Psi'` in the friction source term of the perturbed KG equation. Direct expansion of `sqrt(-g) g^{00}` in `prove_theorem_2.py` (SymPy residual `0`) verified the exact source `(Psi' + 3 Phi') phib' - 2 a^2 V' Psi`.
- **SymPy variable typo in Theorem 1:** Used `alpha` instead of `alpha_f = 3*(1+w_f)` in Poulin continuity ODE check; fixed and verified residual `0`.
- **`python-flint` API & interval formatting:** `arb` does not expose `arb.integral`; switched numerical cross-check integrals to 80-dps `mpmath.quad` cross-checked against closed-form 80-dps `arb` expressions. Finite quadrature limits `[-30, 50]` truncated the `alpha = 4.5` tail (`~1.4e-11`); switched to `[-mp.inf, 0, mp.inf]`. Switched `arb_str` to `x.mid().str(digits, radius=False)` for clean float-parseable JSON midpoints.
- **Factor-of-2 normalization error in Theorem 2 Paley–Wiener check:** Wrote `(1/2) sech^2(t/2)` instead of `(1/4) sech^2(t/2)` (since `int_{-inf}^{inf} sech^2(t/2) dt = 4`); immediately caught by the 80-dps quadrature check (`|err| = 0.272029`), fixed to `1/4`, and confirmed `|err| < 1e-25`.
- **`ZeroDivisionError` in `prove_theorem_1.py`:** `LCDM` has `a_max = 0.0` (no EDE peak); guarded `z_peak_actual`.
- **Saha vs Peebles `r_D` convention note:** `prove_theorem_1.py` evaluates `r_D` under pure Saha equilibrium (`r_D ~ 74.5 Mpc`, showing `+0.541%` relative split for `NEDE(w=2/3)` vs `axiEDE(n=3)`), whereas the full C++17 and Python Boltzmann engines solve the Peebles 3-level hydrogen ODE (`r_D = pi/k_D ~ 21.4 Mpc`, showing the same-sign split at matching `r_s, theta_s`).

## 3. Primary-source audit regex catches (Theorem 5)
- Manual inspection of initial `data/source_audit.json` caught three regex mistakes despite exit code 0:
  1. `2408.14537v2` `dw/dlna` regex stopped at the first `}` (`"0.95^{+0.70"` instead of `"0.95^{+0.70}_{-1.7}"`). Fixed by matching up to `}\$`.
  2. `2408.14537v2` `Q_DMAP` NPIPE regex matched `3.7` (HiLLiPoP/NPIPE) instead of `3.5` (CamSpec/NPIPE). Split into distinct fields `qdmap_base_npipe_camspec_sigma = 3.5` and `qdmap_base_npipe_hillipop_sigma = 3.7`.
  3. `2607.13283v1` Table 3 (`shift`) regex matched Table 2 (`DMAP`: `2.51`, `3.06`) instead of Table 3 (`shift`: `2.6`, `2.2`). Fixed by slicing strictly between `"Table 2:"` and `"Table 3:"`, and verified `ranking_reversal_verified` dynamically requires `NEDE_shift < EDE_shift` alongside `EDE_neg_dAIC > NEDE_neg_dAIC` and `EDE_lnBF > NEDE_lnBF`.

## 4. Linear Einstein–Boltzmann solver & caught numerical bugs (Theorem 3)
- **Compiler `-Werror` fixes:** Qualified `bg.p.omega_b`, `bg.p.omega_c`, `bg.p.theta_i` and removed unused local `a` in `src/verify_pc14138.cpp`.
- **Explicit RK4 Thomson-scattering stiffness blow-up:** Initial `dt <= 0.65 / dkap` ignored the baryon-loading factor `(1 + 1/R)` in the coupled photon-baryon scattering eigenvalue `-(1 + 1/R) dkap`. At `z = 3507` (`R = 0.193`, `1 + 1/R = 6.18`), `|lambda * dt| = 4.02 > 2.785` caused exponential overflow immediately after exiting TCA. Fixed with `dt <= 1.35 / (dkap * (1 + 1/R))` and TCA threshold `80.0` for `z > 2000`.
- **Cold NEDE trigger-field late-time oscillation `NaN`:** Integrating `trig_phi_grid` with fixed `nsub = 8` past `a_c` reached `m_trig / H ~ 1e6` at `z -> 0`, overflowing the trigger spline. Froze `trig_phi_grid` beyond `1.15 * a_c` (matching only uses `tau <= tau_star`).
- **Cold NEDE matching boundary `1 + w_ede = 0` division by zero:** Triggering at `tau >= tau_star - 1e-12` gave `a = a_c - 1e-15 < a_c`, so `w_ede_analytic(a)` returned `-1.0` inside the post-transition Euler denominator. Fixed by evaluating `w_ede_analytic(max(a, a_c))` whenever `nede_post == true` and snapping `tau = tau_star`.
- **Peebles recombination stiffness (`1.43%` `r_D` discrepancy caught by Python cross-check):** Explicit RK4 with `nsub = 16` started at `z = 2000` where large `beta_2` made Peebles stiff (`r_D = 21.75` vs Python Radau `21.44`). Switching to Saha equilibrium for `z > 1600` and Peebles RK4 with `nsub = 64` for `z in [500, 1600]` reduced `max_bg` error across `r_s, r_D, tau_0, tau_rec, 100*theta_s` from `1.43e-2` down to `1.33e-8`.
- **Cross-check spline sampling across discontinuity:** `solve_ivp(..., t_eval=ts_pre)` did not return `t_span[1] = tau_star` in `boltzmann_ref.py`, and cubic-splining `delta_ede` across `tau_star` in C++ `write_mode_ref` introduced minor ringing. Fixed both (`t_eval = ts_pre + [tau_star]`, piecewise-linear `d_ede` interpolation, and non-duplicate `tau` knots in `maybe_record`).
- **Bessel line-of-sight aliasing:** `n_k = 90` (`dk * chi ~ 14 rad`) produced ringing near `ell ~ 30..250`. Upgraded to cubic-spline interpolation of `ST(k, tau)` and `SE(k, tau)` onto a dense `n_k_los = 900` grid (full mode) for smooth `C_l^{TT,TE,EE}` integration.

- **Adversarial tamper catch (`fisher_nan_spectrum`):** Tamper test `[21]` injected a `NaN` at $\ell=80$ inside `LCDM.Dl_TT` and exposed a missing global finiteness check in `scripts/analyze_fisher.py`. Added strict `np.all(np.isfinite(...))` and shape assertions across every model spectrum (`Dl_TT, Dl_TE, Dl_EE, Dl_phiphi`) and every Jacobian column (`dTT, dTE, dEE`).

## 5. Hygiene & privacy
- Removed personal strings from `scripts/check_docs.py` regex definitions; personal-string scanning runs strictly from an external private script outside the repository.
- Kept all third-party PDFs, extracted texts, and raw session logs outside the repository (private backup `0700`/`0600`).
