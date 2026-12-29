# Analytical and Linear Einstein–Boltzmann Analysis of Cold NEDE vs. Axion-Like EDE in the CMB (PC-14138)

## Scope and Problem Statement

Problem **PC-14138** (`PC-014138`, https://openrsi.foundation/openrsi-physics/commons/p/PC-014138/) asks: if observations identify a transient pre-recombination energy density, can the cosmic microwave background (CMB) distinguish **Cold New Early Dark Energy** (Cold NEDE; a trigger field initiates a first-order phase transition whose released energy redshifts away) from **axion-like early dark energy** (axiEDE; a displaced scalar rolls and oscillates about a minimum), using the temperature (`TT`), E-mode polarization (`EE`), and cross-correlation (`TE`) power spectra after varying the energy fraction, decay epoch, and ordinary cosmological parameters?

This document presents a **partial result**: five rigorous analytical, symbolic (`SymPy 1.14.0`), arbitrary-precision (80-dps `python-flint 0.9.0` Arb / `mpmath 1.4.1`), zero-dependency ISO C++17 linear Einstein–Boltzmann, GLS Fisher-projection, and primary-source verification theorems. Full posterior exclusion across real data requires modified-`CLASS`/`CAMB` MCMC chains over Planck, ACT DR6, SPT-3G, DESI BAO, and SNIa likelihoods with gravitational lensing, nonlinear clustering, and foreground marginalization.

---

## Theorem 1 — Background Profiles, Virial Theorem, Moments, and $(r_s, r_D, \theta_s)$ Degeneracy Breaking

*Implemented and verified in `scripts/prove_theorem_1.py` (`data/results_t1.json`).*

1. **Cycle-averaged equation of state (virial theorem).** For an oscillating scalar field in $V(\phi) \propto |\phi|^{2n}$, the cycle-averaged kinetic and potential energies satisfy $\langle \dot\phi^2 \rangle = \langle \phi V'(\phi) \rangle = 2n \langle V \rangle$, so
   $$\langle w_n \rangle = \frac{\langle K - V \rangle}{\langle K + V \rangle} = \frac{n - 1}{n + 1}.$$
   SymPy verifies residual $0$. Specifically, $n=1 \to 0$, $n=2 \to 1/3$, $n=3 \to 1/2$, $n=4 \to 3/5$, and $n=5 \to 2/3$. Direct `DOP853` integration of the homogeneous Klein–Gordon equation in radiation domination for $n \in \{2,3\}$ and $\theta_i \in \{0.5, 2.0, 2.8\}$ confirms $|\langle w_{\mathrm{KG}} \rangle - \langle w_n \rangle| \le 1.05 \times 10^{-4}$ across all six test cases.

2. **Cold NEDE $C^0$ slope discontinuity vs. smooth axiEDE roll-off.** In Cold NEDE (`arXiv:2006.06686`, `arXiv:2408.14537`), $w_{\mathrm{NEDE}} = -1$ for $a < a_*$ and jumps instantaneously to $w_* \in [1/3, 1]$ for $a \ge a_*$, giving $\rho_{\mathrm{NEDE}}(a) = \rho_* \min\{1, (a_*/a)^{3(1+w_*)}\}$ and exact logarithmic slope discontinuities (SymPy residual $0$):
   $$\left[\frac{d \ln \rho_{\mathrm{NEDE}}}{d \ln a}\right]_-^+ = -3(1 + w_*), \qquad \left[\frac{d \ln H}{d \ln a}\right]_-^+ = -\frac{3}{2} f_{\mathrm{NEDE}} (1 + w_*).$$
   By contrast, the smooth axiEDE fluid parameterization (`arXiv:2302.09032` Eq. (21)),
   $$w_{\mathrm{EDE}}(a) = \frac{1 + w_f}{1 + (a_c / a)^{3(1+w_f)}} - 1, \qquad \rho_{\mathrm{EDE}}(a) = \frac{2 \rho_{\mathrm{EDE}}(a_c)}{1 + (a / a_c)^{3(1+w_f)}},$$
   satisfies the continuity ODE identically (SymPy residual $0$) and is $C^\infty$ across $a_c$, with $w_{\mathrm{EDE}}(a_c) = (w_f - 1)/2$ and $dw_{\mathrm{EDE}}/d\ln a|_{a_c} = \frac{3}{4}(1 + w_f)^2$.

3. **Two-fluid stiff+radiation generalization (`arXiv:2408.14537` Eqs. (16)–(18)).** For a tightly coupled mixture of stiff fluid ($w_1 = 1$) and radiation ($w_2 = 1/3$) with initial stiff fraction $r_f$, $w_* = w_1 r_f + w_2 (1 - r_f)$, SymPy confirms exact derivatives at $a_*$:
   $$\left.\frac{dw}{d\ln a}\right|_{a_*} = 3(w_* - w_1)(w_* - w_2), \qquad \left.\frac{d^2 w}{d(\ln a)^2}\right|_{a_*} = 9(w_* - w_1)(w_* - w_2)(2w_* - w_1 - w_2).$$
   Its adiabatic barotropic sound speed $c_s^2 = w - \frac{1}{3}\frac{dw/d\ln a}{1+w}$ simplifies identically to
   $$c_s^2 = \frac{7 w_* - 1}{3(1 + w_*)}, \qquad c_s^2 - w_* = \frac{(1 - w_*)(3 w_* - 1)}{3(1 + w_*)} > 0 \quad \forall w_* \in \left(\tfrac{1}{3}, 1\right).$$
   At $w_* = 2/3$ ($r_f = 1/2$), $c_s^2 = 11/15 \approx 0.7333 > 2/3$, shifting the two-fluid mixture's pressure support strictly closer to the canonical scalar value $c_s^2 = 1$.

4. **Closed-form radiation-domination duration and skewness.** In $x = \ln(a/a_*)$, for $w > 1/3$ ($\alpha = 3(1+w) > 4$), the radiation-normalized integrals evaluate exactly in closed form (verified at 80 dps against `mpmath.quad` to $< 10^{-45}$):
   $$I_{\mathrm{NEDE}}^{\mathrm{rad}} = \frac{1}{4} + \frac{1}{3w - 1} = \frac{3w + 3}{4(3w - 1)}, \qquad \frac{I_{\mathrm{NEDE,R}}}{I_{\mathrm{NEDE,L}}} = \frac{4}{3w - 1},$$
   $$I_{\mathrm{fluid}}^{\mathrm{rad}} = \int_{-\infty}^\infty \frac{e^{4x}}{1 + e^{\alpha x}}\,dx = \frac{\pi}{\alpha \sin(4\pi/\alpha)}, \qquad x_{\mathrm{peak}} = \frac{1}{\alpha} \ln\!\left(\frac{4}{\alpha - 4}\right).$$
   For fixed post-decay $w$, the smooth fluid is strictly broader in peak-normalized width $\Delta_{\mathrm{eff}} = I/f_{\mathrm{peak}}$ and less right-skewed than Cold NEDE:
   - $w = 1/2$: $\Delta_{\mathrm{eff}}^{\mathrm{fluid}} / \Delta_{\mathrm{eff}}^{\mathrm{NEDE}} = 1.2859$ (skewness $3.321$ vs. $8.000$),
   - $w = 2/3$: $\Delta_{\mathrm{eff}}^{\mathrm{fluid}} / \Delta_{\mathrm{eff}}^{\mathrm{NEDE}} = 1.4105$ (skewness $2.153$ vs. $4.000$),
   - $w = 0.85$: $\Delta_{\mathrm{eff}}^{\mathrm{fluid}} / \Delta_{\mathrm{eff}}^{\mathrm{NEDE}} = 1.4867$ (skewness $1.671$ vs. $2.581$),
   - $w = 1.0$: $\Delta_{\mathrm{eff}}^{\mathrm{fluid}} / \Delta_{\mathrm{eff}}^{\mathrm{NEDE}} = 1.5235$ (skewness $1.450$ vs. $2.000$).

5. **Sound-horizon vs. Silk-damping degeneracy breaking.** Because $r_s = \int_0^{a_{\mathrm{rec}}} c_s (a^2 H)^{-1} da$ weights $H^{-1}(a)$ broadly while the Silk damping scale $r_D^2 = (\pi^2 / 6)\int_0^{a_{\mathrm{rec}}} (a^2 H \dot\kappa)^{-1} \frac{R^2 + \frac{16}{15}(1+R)}{(1+R)^2} da$ weights more heavily toward recombination, matching both $r_s$ and $\theta_s$ leaves a nonzero residual in $r_D/r_s$:
   - Under pure Saha equilibrium (`prove_theorem_1.py`, $r_D \approx 74.5\,\mathrm{Mpc}$): `NEDE(w=2/3, z=3500)` vs. `axiEDE(n=3, z=3500)` gives $\Delta(r_D/r_s)/(r_D/r_s) = +0.541\%$; `NEDE(w=0.85, z=2850)` gives $+0.592\%$; `NEDE_TWO_FLUID(w=2/3, z=3500)` gives $+0.181\%$.
   - Under the full Peebles 3-level hydrogen ODE (`src/verify_pc14138.cpp` and `scripts/boltzmann_ref.py`, using the exact Peebles 1968 Lyman-$\alpha$ escape rate $\Lambda_\alpha = 8\pi H / (\lambda_\alpha^3 n_{1s}) = H E_{2s\to 1s}^3 / [\pi^2 n_H (1-x_e)(\hbar c)^3]$, physical $r_D = \pi/k_D \approx 21.4\text{–}22.2\,\mathrm{Mpc}$): `NEDE_BASE` vs. `AXIEDE_BASE` yields $+0.633\%$ (`21.8972` vs. `21.7595 Mpc` at matched $r_s = 140.3572\,\mathrm{Mpc}$ and $100\theta_s = 1.039545$); `NEDE_W085_Z2850` yields $+0.618\%$; `NEDE_TWO_FLUID` yields $+0.254\%$; and equal-$w$ `ABL_NEDE_W05` yields $+0.271\%$.

---

## Theorem 2 — Perturbation Matching, Gauge Invariance, Effective Sound Speed, and Paley–Wiener Decay

*Implemented and verified in `scripts/prove_theorem_2.py` (`data/results_t2.json`).*

1. **Conformal-Newtonian linearized Klein–Gordon equation.** Expanding $\sqrt{-g} g^{00} = -a^2 [1 - (\Psi + 3\Phi)] + O(\epsilon^2)$ for $ds^2 = a^2[-(1+2\Psi)d\tau^2 + (1-2\Phi)\delta_{ij}dx^i dx^j]$ yields (SymPy residual $0$):
   $$\delta\phi'' + 2\mathcal{H}\delta\phi' + (k^2 + a^2 V'')\delta\phi = (\Psi' + 3\Phi')\bar\phi' - 2a^2 V'\Psi.$$

2. **Gauge invariance and consistency of Cold NEDE Israel junction matching.** Across the constant-trigger hypersurface $\Sigma: \delta q_* = 0$ (`arXiv:2006.06686` Eqs. (79)–(90), `arXiv:2408.14537` Eqs. (7a)–(7b)):
   - Comoving curvature perturbation conservation holds identically: $[\zeta_i]_\pm = -[\eta]_\pm + \frac{1}{3(1+w_i)}[\delta_i]_\pm = 0$ (SymPy residual $0$).
   - Because $[h']_\pm = -6[\eta']_\pm$, the synchronous-to-Newtonian gauge shift $\alpha = (h' + 6\eta')/(2k^2)$ is continuous ($[\alpha]_\pm = 0$).
   - Consequently, the matching rules are form-invariant in conformal-Newtonian gauge:
     $$\delta_{\mathrm{NEDE}}^* = -3\mathcal{H}_*(1 + w_*)\frac{\delta\phi_*^{(N)}}{\bar\phi'_*}, \qquad \theta_{\mathrm{NEDE}}^* = k^2 \frac{\delta\phi_*^{(N)}}{\bar\phi'_*},$$
     with $[\Phi]_\pm = [\Psi]_\pm = [\delta_i]_\pm = [\theta_i]_\pm = 0$ for all $i \ne \mathrm{NEDE}$.
   - Both the Hamiltonian and momentum constraint jumps yield the exact same metric-slope discontinuity (consistency residual $0$), and isotropic matching ($\sigma_{\mathrm{NEDE}}^* = 0$) gives a sharp Weyl-potential slope jump:
     $$[\Phi']_\pm = [\Psi']_\pm = \frac{3}{2}\mathcal{H}_*^2 f_{\mathrm{NEDE}}(1 + w_*)\frac{\delta\phi_*^{(N)}}{\bar\phi'_*}, \qquad [(\Phi + \Psi)']_\pm = 3\mathcal{H}_*^2 f_{\mathrm{NEDE}}(1 + w_*)\frac{\delta\phi_*^{(N)}}{\bar\phi'_*}.$$
   - For superhorizon adiabatic initial conditions in radiation domination, SymPy reproduces `arXiv:2302.09032` Eq. (28) identically in synchronous gauge ($U = \frac{3c_s^2 - 4}{4(3c_s^2 + 6w_f + 16)}(k\tau)^2$ for $h_s = (k\tau)^2/2$) and gives $U = -\frac{3}{2}\Psi_0$, $\theta = \frac{1}{2}k^2\tau\Psi_0$ in conformal-Newtonian gauge.

3. **Scale-dependent `axiEDE` sound speed vs. Cold NEDE.** From `arXiv:2302.09032` Eqs. (25)–(27),
   $$c_s^2(k,a) = \frac{2a^2(n-1)\varpi^2 + k^2}{2a^2(n+1)\varpi^2 + k^2},$$
   interpolating monotonically between $\lim_{k\to 0} c_s^2 = (n-1)/(n+1)$ and $\lim_{k\to\infty} c_s^2 = 1$, with midpoint crossover $k_{\mathrm{cross}}(a) = \sqrt{2(n+1)}\,a\varpi(a)$. At $z_c = 3500$, $f_{\mathrm{EDE}} = 0.10$, $\chi_{\mathrm{rec}} = 13900\,\mathrm{Mpc}$:
   - For $n=3, \theta_i = 2.6$: $\varpi/H|_{a_c} = 5.399$, $k_{\mathrm{cross}} = 0.1707\,\mathrm{Mpc}^{-1}$, placing the crossover multipole at **$\ell_{\mathrm{cross}} = 2373$** — directly inside the CMB damping tail probed by ACT DR6, SPT-3G, and CMB-S4 ($c_s^2(0.01) = 0.5017$ vs. $c_s^2(0.10) = 0.6277$).
   - By contrast, baseline Cold NEDE enforces a $k$-independent $c_s^2 = w_* \in \{2/3, 0.85\}$, and two-fluid stiff+radiation Cold NEDE imposes the $k$-independent, strictly larger $c_s^2(a) = (7w-1)/[3(1+w)]$.

4. **Paley–Wiener temporal smoothness separation.** Comparing unit-area temporal kernels representing an abrupt transition ($K_{\mathrm{step}}(t) = T^{-1} e^{-t/T} \Theta(t)$, $|F| = (1 + \omega^2 T^2)^{-1/2} \sim O(\omega^{-1})$), a $C^0$ kink ($|F| = (1 + \omega^2 T^2)^{-1} \sim O(\omega^{-2})$), and a smooth $C^\infty$ roll-off ($K_{\mathrm{smooth}}(t) = (4\sigma)^{-1}\operatorname{sech}^2(t/(2\sigma))$, $|F| = \pi\omega\sigma/\sinh(\pi\omega\sigma) \sim 2\pi\omega\sigma e^{-\pi\omega\sigma}$), verified to $<10^{-25}$ at 80 dps against `mpmath.quad`:
   - At $\omega\sigma = 5$: step/smooth $= 4.142 \times 10^4$ ($C^0$/smooth $= 8.124 \times 10^3$).
   - At $\omega\sigma = 10$: step/smooth $= 6.973 \times 10^{10}$ ($C^0$/smooth $= 6.938 \times 10^9$).
   - At $\omega\sigma = 20$: step/smooth $= 7.705 \times 10^{23}$ ($C^0$/smooth $= 3.847 \times 10^{22}$).

---

## Theorem 3 — Self-Contained Linear Einstein–Boltzmann Solver, CAMB 2.1.0 Validation, and Convergence

*Implemented in `src/verify_pc14138.cpp` (zero external dependencies, ISO C++17 `-O2 -Wall -Wextra -Werror`), cross-checked by `scripts/boltzmann_ref.py` (`data/xcheck_py_cpp.json`), validated against `CAMB 2.1.0` by `scripts/validate_camb.py` (`data/camb_validation.json`), and convergence-tested in `data/convergence_study.json`.*

The solver integrates the coupled conformal-Newtonian Einstein–Boltzmann system (`astro-ph/9506072` Eqs. (23), (29), (63)–(64)) for photons ($\Theta_0..\Theta_{12}$), photon polarization ($\Theta_{P,0}..\Theta_{P,12}$), massless neutrinos ($N_{\mathrm{eff}} = 3.044$, $\mathcal{N}_0..\mathcal{N}_{12}$), CDM, baryons, $\Lambda$, and the early component (Cold NEDE with trigger ODE + Israel matching, two-fluid stiff+radiation Cold NEDE, axiEDE fluid with $c_s^2(k,a)$, or exact linearized Klein–Gordon scalar field). Recombination is computed self-consistently via the Peebles 3-level hydrogen ODE (`10.1086/149628`, `10.1086/312250`; exact $\Lambda_\alpha = H E_{2s\to 1s}^3 / [\pi^2 n_H(1-x_e)(\hbar c)^3]$, Saha equilibrium for $z > 1600$, Peebles for $z \le 1600$, helium ionization steps, and $\tanh$ reionization tuned to $\tau_{\mathrm{reio}}$). Metric evolution uses a **hybrid Einstein-constraint formulation**: the Hamiltonian constraint (`H_EQ`) for superhorizon/horizon-entry modes ($k < 2\mathcal{H}$), which actively damps the spurious $a C_H = \mathrm{const}$ mode that otherwise grows to $\frac{1}{4}\Omega_m \approx 0.224$ under pure momentum evolution, and the momentum constraint (`M_EQ`) deep subhorizon ($k \ge 2\mathcal{H}$) to avoid the stiff $-k^2/(3\mathcal{H})$ explicit-RK4 eigenvalue. Line-of-sight integration (`10.1086/177793`) resolves the post-recombination early-ISW epoch and interpolates ODE sources ($n_k = 110$) onto an **alias-free piecewise-uniform** $n_{k,\mathrm{los}} = 4061$ grid ($\Delta k\,\chi_{\mathrm{rec}} \le 0.83\,\mathrm{rad}$, so $2\Delta k\,\chi_{\mathrm{rec}} \le 1.66 < \pi$ satisfies Nyquist for $j_\ell^2(k\chi)$) with Miller backward-recurrence spherical Bessel functions across 138 bins in $\ell \in [30, 2500]$, plus Limber lensing potential $C_\ell^{\phi\phi}$.

**Verification highlights:**
- **Determinism:** Two independent full runs are byte-identical (`DOUBLE_RUN_BYTE_IDENTICAL_OK`) across `boltzmann_spectra.json` and `cpp_mode_ref.json`.
- **Dual-engine cross-check (C++17 RK4 vs. independent Python/SciPy `Radau` at $k = 0.05\,\mathrm{Mpc}^{-1}$):**
  - `LCDM`: max background/recombination relative error $= 3.960 \times 10^{-8}$; max perturbation relative error $= 1.342 \times 10^{-3}$; `cpp_ham` $= 1.043 \times 10^{-5}$, `cpp_mom` $= 9.434 \times 10^{-5}$; `py_ham` $= 4.272 \times 10^{-7}$, `py_mom` $= 1.167 \times 10^{-15}$.
  - `NEDE`: max background relative error $= 3.962 \times 10^{-8}$; max perturbation relative error $= 1.475 \times 10^{-3}$; `cpp_ham` $= 1.080 \times 10^{-5}$, `cpp_mom` $= 9.434 \times 10^{-5}$; `py_ham` $= 4.080 \times 10^{-7}$, `py_mom` $= 8.821 \times 10^{-15}$.
  - `AXIEDE_FLUID`: max background relative error $= 3.970 \times 10^{-8}$; max perturbation relative error $= 1.395 \times 10^{-3}$; `cpp_ham` $= 1.093 \times 10^{-5}$, `cpp_mom` $= 9.434 \times 10^{-5}$; `py_ham` $= 4.091 \times 10^{-7}$, `py_mom` $= 8.655 \times 10^{-16}$.
- **Independent validation against `CAMB 2.1.0` at identical $\Lambda$CDM parameters** ($\omega_b = 0.02237, \omega_c = 0.1200, h = 0.6736, \ln(10^{10}A_s) = 3.044, n_s = 0.9649, \tau_{\mathrm{reio}} = 0.0544, N_{\mathrm{eff}} = 3.044, Y_{\mathrm{He}} = 0.2454, T_{\mathrm{CMB}} = 2.7255\,\mathrm{K}, \sum m_\nu = 0$):
  - Background: $z_{\mathrm{rec}} = 1090.44$ vs. $1089.89$ ($0.050\%$), $r_s = 144.4372$ vs. $144.4508\,\mathrm{Mpc}$ ($0.009\%$), $100\theta_s = 1.039545$ vs. $1.039658$ ($0.011\%$), $r_D = \pi/k_D = 22.1798$ vs. $22.3021\,\mathrm{Mpc}$ ($0.548\%$, Peebles 3-level vs. `RECFAST`), $\tau_{\mathrm{rec}} = 280.5017$ vs. $280.4958\,\mathrm{Mpc}$ ($0.002\%$), $\tau_0 = 14174.77$ vs. $14174.56\,\mathrm{Mpc}$ ($0.002\%$).
  - Unlensed primary spectra (138 bins, $\ell \in [30, 2500]$): `TT` RMS $L^2 = 0.54\%$ (median floored rel. $= 0.61\%$, max $= 1.16\%$, Pearson $r = 0.999996$); `TE` RMS $= 0.61\%$ (median $= 0.72\%$, $r = 0.999981$); `EE` RMS $= 0.59\%$ (median $= 0.51\%$, max $= 2.06\%$, $r = 0.999960$).
  - Acoustic peaks (exact multipole match): `TT` $\ell_1 = 220$ ($5764.9$ vs. $5737.1\,\mu\mathrm{K}^2$, $0.49\%$), $\ell_2 = 540$ ($2613.4$ vs. $2605.1\,\mu\mathrm{K}^2$, $0.32\%$), $\ell_3 = 820$ ($2600.4$ vs. $2582.8\,\mu\mathrm{K}^2$, $0.68\%$); `TE` first trough $\ell = 150$ ($-46.3\,\mu\mathrm{K}^2$), first peak $\ell = 310$ ($+121.0\,\mu\mathrm{K}^2$); `EE` peak $\ell = 400$ ($21.5\,\mu\mathrm{K}^2$).
- **Einstein-constraint residuals (all 21 physical models):** $\max|\Delta_H| = 2.48 \times 10^{-5}$ (`LCDM`), $1.59 \times 10^{-5}$ (`NEDE_BASE`), $2.41 \times 10^{-5}$ (`AXIEDE_BASE`), $1.60 \times 10^{-3}$ (worst physical, `AXIEDE_KG`); $\max|\Delta_M| = 1.21 \times 10^{-4}$ (all fluid models), $1.95 \times 10^{-3}$ (worst physical, `AXIEDE_KG`). By contrast, the deliberate constraint-violating naive adiabatic diagnostics (`ABL_NEDE_CSW_ADIAB`, `ABL_NEDE_CS1_ADIAB`) jump to $\max|\Delta_H| = 0.264$ and $0.273$ ($\max|\Delta_M| = 0.064$ and $0.068$) — $>1.6 \times 10^4\times$ larger than Israel-matched `NEDE_BASE`.
- **Numerical convergence (`data/convergence_study.json`, `NEDE_BASE` vs. `AXIEDE_BASE`):** Baseline (`n_k=110, n_k_los=4061, 138 bins, lmax=12`) yields CV `ALL8 = 15.975`, `ALL9w = 12.629`, `ALL11 = 4.953`, S4 `ALL8 = 10.000`, Planck `ALL8 = 2.491`. Variations stay within $\le 1.86\%$ across all refined tests: `n_k=80` (`16.007 / 12.644 / 4.962`), `n_k=160` (`15.902 / 12.551 / 4.945`), `n_k_los=6091` (`15.976 / 12.631 / 4.953`, $0.006\%$!), halved $\ell$-step with 262 bins (`15.845 / 12.560 / 4.950`), `lmax=20` (`15.989 / 12.637 / 4.951`), `fd_scale=0.5` (`16.081 / 12.575 / 4.947`), and `fd_scale=2.0` (`15.694 / 12.810 / 5.045`). Finite-difference Jacobian $L^2$ shifts at `0.5x` step are $0.05\%$ (`h`), $0.13\%$ (`omega_b`), $0.04\%$ (`omega_c`), $0.29\%$ (`w_*`), $0.79\%$ (`theta_i`), and $1.22\%$ (`H_*/m`), with clean $O(\Delta^2)$ step scaling at `2.0x`.
- **Remaining limitations explicitly noted:** (i) The `AXIEDE_KG` shooting run stopped with a $1.00\%$ residual $r_s$ offset (`141.77` vs. `140.36 Mpc`), so `AXIEDE_KG_vs_AXIEDE_BASE` is not treated as a matched-background discrimination claim; (ii) gravitational lensing convolution is not applied to `TT`/`TE`/`EE` (though $\Delta C_\ell^{\phi\phi}/C_\ell^{\phi\phi}$ is computed); (iii) idealized Knox white-noise forecasts exclude foregrounds, masks, and nonlinear matter-power uncertainties.

---

## Theorem 4 — Conditional and Locally Marginalized Fisher Distinguishability and Mechanism Ablation

*Implemented and verified in `scripts/analyze_fisher.py` (`data/fisher_results.json`).*

For each matched pair $(A, B)$ with exact $r_s$ matching ($\le 10^{-9}$ relative) and $\theta_s$ matching (via $H_0$), we project $\Delta \mathbf{C}_\ell = (\Delta D_\ell^{TT}, \Delta D_\ell^{TE}, \Delta D_\ell^{EE})$ orthogonal to the central-difference Jacobian via SVD-whitened GLS projection using Knox covariances across $\ell \in [30, 2500]$. We explicitly report **both** (a) **conditional** significances at fixed $(w_*, \theta_i = 2.6, H_*/m = 0.2)$ (`ALL8`, 6 $\Lambda$CDM + $\{f_{\mathrm{EDE}}, \log_{10} z_c\}$, and `+w_*` for 9 parameters) and (b) **locally marginalized** significances additionally projecting out the linear tangent directions of `w_post_NEDE`, `theta_i_AXI`, and `H_over_m_NEDE` (`ALL11`, 11 parameters). Note that `ALL11` performs *local* linear Fisher marginalization around $(\theta_i = 2.6, H_*/m = 0.2)$ — away from the `n=3` inflection point $\theta_i = 2.3005$ where $E''(\theta_i)=0$ — and does not replace global nonlinear MCMC over the full allowed prior volume.

| Comparison | `d(r_D/r_s)` | CV `TT/TE/EE` (`8p` cond.) | CV `ALL8` (boost) | CV `+w_*` / `+th_i` / `+H_*/m` | CV `ALL11` (boost11) | CMB-S4 `8p / +w / 11p` | ACT/SPT `8p / +w / 11p` | Planck `8p / +w / 11p` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NEDE_BASE` ($w_*=2/3$) vs. `AXIEDE_BASE` ($n=3$) | $+0.633\%$ | $4.57 / 7.54 / 6.79\sigma$ | $15.98\sigma$ ($3.49\times$) | $12.63 / 14.18 / 6.45\sigma$ | $4.95\sigma$ ($8.37\times$) | $10.00 / 7.90 / 3.10\sigma$ | $8.19 / 6.55 / 2.70\sigma$ | $2.49 / 2.02 / 1.33\sigma$ |
| `NEDE_W085_Z2850` vs. `AXIEDE_BASE` | $+0.618\%$ | $5.44 / 9.13 / 9.33\sigma$ | $18.84\sigma$ ($3.46\times$) | $12.76 / 16.75 / 9.01\sigma$ | $4.82\sigma$ ($4.73\times$) | $11.81 / 7.97 / 2.97\sigma$ | $9.83 / 6.61 / 2.25\sigma$ | $3.62 / 2.46 / 1.31\sigma$ |
| `NEDE_TWO_FLUID` (`2408.14537`) vs. `AXIEDE_BASE` | $+0.254\%$ | $3.67 / 5.49 / 5.15\sigma$ | $12.06\sigma$ ($3.28\times$) | $10.47 / 10.89 / 3.69\sigma$ | $2.73\sigma$ ($3.45\times$) | $7.55 / 6.57 / 1.72\sigma$ | $6.25 / 5.57 / 1.56\sigma$ | $1.68 / 1.66 / 0.84\sigma$ |
| `NEDE_TWO_FLUID` vs. `NEDE_BASE` (`settled[0]` analog) | $-0.376\%$ | $1.31 / 2.65 / 2.03\sigma$ | $5.09\sigma$ ($3.88\times$) | $3.38 / 4.60 / 4.01\sigma$ | $3.03\sigma$ ($7.36\times$) | $3.19 / 2.10 / 1.89\sigma$ | $2.70 / 1.71 / 1.60\sigma$ | $1.49 / 0.90 / 0.88\sigma$ |
| `ABL_equal_w05_NEDE` vs. `AXIEDE_BASE` | $+0.271\%$ | $2.40 / 4.66 / 3.96\sigma$ | $11.22\sigma$ ($4.68\times$) | $10.77 / 10.90 / 5.85\sigma$ | $4.27\sigma$ ($5.15\times$) | $7.03 / 6.75 / 2.68\sigma$ | $5.84 / 5.70 / 2.41\sigma$ | $1.85 / 1.83 / 1.28\sigma$ |
| `ABL_sound_speed_in_NEDE` ($c_s^2=2/3$ vs. $1$) | $0.000\%$ | $3.07 / 4.89 / 5.20\sigma$ | $10.71\sigma$ ($3.49\times$) | $5.12 / 9.33 / 9.67\sigma$ | $5.07\sigma$ ($5.20\times$) | $6.72 / 3.19 / 3.16\sigma$ | $5.91 / 2.60 / 2.59\sigma$ | $3.08 / 1.41 / 1.29\sigma$ |
| `ABL_sound_speed_in_AXIEDE` ($c_s^2(k,a)$ vs. $1$) | $0.000\%$ | $5.44 / 8.59 / 7.87\sigma$ | $17.22\sigma$ ($3.16\times$) | $7.58 / 13.88 / 13.56\sigma$ | $6.66\sigma$ ($4.26\times$) | $10.80 / 4.69 / 4.13\sigma$ | $9.32 / 3.63 / 3.28\sigma$ | $4.74 / 1.96 / 1.86\sigma$ |
| `ABL_trigger_Hm05_vs_Hm02` | $0.000\%$ | $2.50 / 3.22 / 3.60\sigma$ | $7.42\sigma$ ($2.96\times$) | $6.48 / 5.89 / 0.18\sigma$ | $0.15\sigma$ ($8.27\times$) | $4.65 / 4.07 / 0.10\sigma$ | $3.89 / 3.49 / 0.09\sigma$ | $1.31 / 1.28 / 0.04\sigma$ |
| `AXIEDE_N2` ($n=2$) vs. `AXIEDE_BASE` ($n=3$) | $-0.492\%$ | $2.04 / 3.87 / 2.48\sigma$ | $6.34\sigma$ ($3.11\times$) | $4.04 / 5.52 / 5.58\sigma$ | $3.96\sigma$ ($4.62\times$) | $3.97 / 2.52 / 2.47\sigma$ | $3.46 / 2.13 / 2.08\sigma$ | $2.30 / 1.26 / 1.02\sigma$ |
| `NEDE_BASE` vs. `AXIEDE_TH20` ($\theta_i=2.0$) | $+0.633\%$ | $4.03 / 6.93 / 6.06\sigma$ | $15.08\sigma$ ($3.74\times$) | $12.38 / 14.05 / 6.90\sigma$ | $4.97\sigma$ ($7.62\times$) | $9.44 / 7.75 / 3.11\sigma$ | $7.73 / 6.43 / 2.72\sigma$ | $2.24 / 1.91 / 1.29\sigma$ |
| `NEDE_BASE` vs. `AXIEDE_TH29` ($\theta_i=2.9$) | $+0.633\%$ | $4.49 / 7.44 / 6.67\sigma$ | $15.83\sigma$ ($3.53\times$) | $12.57 / 14.18 / 6.53\sigma$ | $4.95\sigma$ ($8.34\times$) | $9.91 / 7.86 / 3.10\sigma$ | $8.11 / 6.52 / 2.70\sigma$ | $2.45 / 1.99 / 1.33\sigma$ |

*(Grid robustness for `NEDE` vs. `AXIEDE`, conditional `8p` / locally marginalized `11p`: `f=0.06, z_c=2500` gives $7.43 / 2.72\sigma$ CV, $4.65 / 1.69\sigma$ S4, $1.43 / 0.86\sigma$ Planck; `f=0.06, z_c=5000` gives $11.26 / 7.64\sigma$ CV, $7.06 / 4.81\sigma$ S4, $1.85 / 1.77\sigma$ Planck; `f=0.14, z_c=2500` gives $17.91 / 6.43\sigma$ CV, $11.22 / 3.99\sigma$ S4, $3.58 / 1.96\sigma$ Planck; `f=0.14, z_c=5000` gives $29.20 / 20.42\sigma$ CV, $18.29 / 12.83\sigma$ S4, $5.08 / 4.82\sigma$ Planck.)*

**Key physical conclusions on distinguishing signatures:**
1. **Planck-like noise alone cannot distinguish Cold NEDE from axiEDE:** After fixing Peebles recombination, the Einstein-constraint instability, and Bessel LOS aliasing, Planck-like `TT+TE+EE` drops to **$2.49\sigma$ conditional (`8p`), $2.02\sigma$ (`+w_*`), and $1.33\sigma$ (`11p`, with `TT`-only $= 0.28\sigma$)** — quantitatively consistent with `arXiv:2607.13283`'s weak Planck-only model separation ($\Delta\chi^2 = 3.38$).
2. **Polarization provides a $3.2\text{–}8.4\times$ boost and is essential:** Adding `TE` and `EE` boosts `NEDE_BASE` vs. `AXIEDE_BASE` by **$3.49\times$** (CV `8p`: `TT` $4.57\sigma \to$ `ALL` $15.98\sigma$) and **$8.37\times$** (CV `11p`: `TT` $0.59\sigma \to$ `ALL` $4.95\sigma$; CMB-S4-like `TT+TE+EE` $= 3.10\sigma$, $8.28\times$ boost), because polarization probes the velocity dipole $\Theta_1$ and quadrupole $\Pi$ without early-ISW cancellation.
3. **Trigger ratio $H_*/m$ is the dominant nuisance degeneracy:** In `NEDE_BASE` vs. `AXIEDE_BASE` (CV), marginalizing over $w_*$ reduces `ALL8` from $15.98\sigma \to 12.63\sigma$, $\theta_i$ reduces it to $14.18\sigma$, whereas **$H_*/m$ alone reduces it to $6.45\sigma$** (and all three jointly to $4.95\sigma$; `ABL_trigger_Hm05_vs_Hm02` collapses from $7.42\sigma \to 0.15\sigma$, and `AXIEDE_TH20/TH29_vs_AXIEDE_BASE` collapse from $1.91/0.32\sigma \to 0.31/0.01\sigma$).
4. **Multipole localization:** For `NEDE_BASE` vs. `AXIEDE_BASE` (CV), conditional `8p` $\Delta\chi^2$ splits $35.3\%$ in $\ell \in [30, 500]$, $38.1\%$ in $(500, 1500]$, and $26.6\%$ in $(1500, 2500]$ (peaking at $\ell = 560, 580, 2500$); under `11p` marginalization, $21.8\%$ lies in $[30, 500]$, **$59.2\%$ in $(500, 1500]$**, and $19.0\%$ in $(1500, 2500]$ — complementary to the high-$\ell$ lensing-mediated `TT`/`EE` upturn and Cold NEDE `TE` upturn ($\ell \gtrsim 1500$) in `arXiv:2503.20002v2`.
5. **Not merely a $w_*$ mismatch & reconciliation with `settled[0]`:** Equal-$w$ ($w_* = w_f = 1/2$) `NEDE` vs. `AXIEDE` retains $11.22\sigma$ CV `8p` ($4.27\sigma$ `11p`), $7.03\sigma / 2.68\sigma$ S4, and $1.85\sigma / 1.28\sigma$ Planck. Within Cold NEDE, `NEDE_TWO_FLUID` vs. `NEDE_BASE` drops to $1.49\sigma$ (`8p`), $0.90\sigma$ (`+w_*`), and $0.88\sigma$ (`11p`) for Planck-like noise, matching `arXiv:2408.14537v2`'s mild sensitivity ($\Delta\chi^2 = -4$ Plik, $0$ NPIPE).
6. **Trigger-field matching is mandatory (diagnostic ablation):** Replacing Cold NEDE's Israel junction conditions with naive adiabatic initial conditions (`ABL_NEDE_CSW_ADIAB`, `ABL_NEDE_CS1_ADIAB`) raises $\max|\Delta_H|$ from $1.59 \times 10^{-5}$ to $0.264\text{–}0.273$ ($\max|\Delta_M|$ from $1.21 \times 10^{-4}$ to $0.064\text{–}0.068$); those two diagnostics are excluded from physical distinguishability claims.

---

## Theorem 5 — Dynamic Primary-Source Literature Audit

*Implemented and verified in `scripts/audit_sources.py` (`data/source_audit.json`).*

Dynamically audits 20 open-access primary-source arXiv PDFs (SHA-256 recorded; zero PDFs or `.tex` sources redistributed) plus 7 Crossref-verified foundational DOIs (`10.1086/149628`, `10.1086/312250`, `10.1086/175624`, `10.1086/177989`, `10.1086/176550`, `10.1086/177793`, `10.1086/306274`):

- **`arXiv:2302.09032v3` (card source 1):** Confirms Eq. (21) smooth fluid profile, Eq. (25) scale-dependent $c_s^2(k,a)$, and Cold NEDE $c_s^2 = w_{\mathrm{NEDE}}$ setup.
- **`arXiv:2408.14537v2` (`settled[0]`):** Confirms Plik/Planck 2018 $dw/d\ln a = -0.38^{+0.31}_{-0.52}$ ($\Delta\chi^2 = -4$ vs. base), CamSpec/NPIPE $dw/d\ln a = 0.95^{+0.70}_{-1.7}$, $r_f = 0.68^{+0.20}_{-0.13}$, base $Q_{\mathrm{DMAP}} = 2.8\sigma$ (Plik), $3.5\sigma$ (CamSpec/NPIPE), $3.7\sigma$ (HiLLiPoP/NPIPE), and $H(z_*)/m \simeq 0.2$.
- **`arXiv:2607.13283v1` (card source 2 + `settled[1]`, Sec. IV.2, group E, Tables 2, 3, 5, 6, 11):** Confirms exact ranking reversal: `EDE` wins frequentist/Bayes metrics ($\chi^2_{\min} = 5940.94$, $\Delta\chi^2 = -29.40$, $-\Delta\mathrm{AIC} = 23.40$, $\ln\mathrm{BF} = 10.51$, $\Delta_{\mathrm{DMAP}} = 2.51\sigma$), whereas `NEDE` wins the Bayesian shift tension ($\Delta_{\mathrm{shift}} = 2.2\sigma$ vs. $2.6\sigma$, with $\chi^2_{\min} = 5944.32$, $\Delta\chi^2 = -26.02$, $-\Delta\mathrm{AIC} = 20.02$, $\ln\mathrm{BF} = 3.03$, $\Delta_{\mathrm{DMAP}} = 3.06\sigma$, and $3w = 2.55 \pm 0.26$).
- **`arXiv:2503.20002v2`:** Confirms the distinct `TE` upturn around $\ell \gtrsim 1500$ in original Cold NEDE vs. axiEDE, damping degeneracy $\delta\theta_d/\theta_d = 0.2\,\delta n_s/n_s$, and `NEDE` $S_8 = 0.847 \pm 0.013$ vs. `tNEDE` $S_8 = 0.818^{+0.022}_{-0.019}$.
- **Additional audited literature:** `1811.04083v2`, `1905.12618v3`, `1908.06995v1`, `1910.10739v5`, `2006.06686v3`, `2112.00770v2`, `2302.07934v1`, `2305.08895v1`, `2503.14452`, `2506.20707`, `2507.23355v2`, `2508.03795v2`, `2511.16606v1`, `astro-ph/9407093`, `astro-ph/9506072`, `astro-ph/9510117`. Unrelated search hits `2006.06681` and `2108.01247` were caught and deleted prior to extraction.
