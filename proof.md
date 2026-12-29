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
   - Under the full Peebles 3-level hydrogen ODE (`src/verify_pc14138.cpp` and `scripts/boltzmann_ref.py`, physical $r_D = \pi/k_D \approx 21.1\text{–}21.4\,\mathrm{Mpc}$): `NEDE_BASE` vs. `AXIEDE_BASE` yields $+0.5702\%$ (`21.1861` vs. `21.0659 Mpc` at matched $r_s = 137.3955\,\mathrm{Mpc}$ and $100\theta_s = 1.017197$); `NEDE_W085_Z2850` yields $+0.5415\%$; `NEDE_TWO_FLUID` yields $+0.2407\%$; and equal-$w$ `ABL_NEDE_W05` yields $+0.2486\%$.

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

## Theorem 3 — Self-Contained Linear Einstein–Boltzmann Solver and Dual-Engine Cross-Check

*Implemented in `src/verify_pc14138.cpp` (zero external dependencies, ISO C++17 `-O2 -Wall -Wextra -Werror`) and cross-checked by `scripts/boltzmann_ref.py` (`data/xcheck_py_cpp.json`).*

The solver integrates the coupled conformal-Newtonian Einstein–Boltzmann system (`astro-ph/9506072` Eqs. (23), (29), (63)–(64)) for photons ($\Theta_0..\Theta_{12}$), photon polarization ($\Theta_{P,0}..\Theta_{P,12}$), massless neutrinos ($N_{\mathrm{eff}} = 3.044$, $\mathcal{N}_0..\mathcal{N}_{12}$), CDM, baryons, $\Lambda$, and the early component (Cold NEDE with trigger ODE + Israel matching, two-fluid stiff+radiation Cold NEDE, axiEDE fluid with $c_s^2(k,a)$, or exact linearized Klein–Gordon scalar field). Recombination is computed self-consistently via the Peebles 3-level hydrogen ODE (Saha equilibrium for $z > 1600$, Peebles for $z \le 1600$, helium ionization steps, and $\tanh$ reionization tuned to $\tau_{\mathrm{reio}}$). Line-of-sight integration (`10.1086/177793`) interpolates source functions on a dense $n_{k,\mathrm{los}} = 900$ grid (from $n_k = 110$ ODE modes) with Miller backward-recurrence spherical Bessel functions $j_\ell(x)$ across 138 bins in $\ell \in [30, 2500]$, plus Limber lensing potential $C_\ell^{\phi\phi}$.

**Verification highlights:**
- **Determinism:** Two independent full runs are byte-identical (`DOUBLE_RUN_BYTE_IDENTICAL_OK`) across `boltzmann_spectra.json` and `cpp_mode_ref.json`.
- **Dual-engine cross-check (C++17 RK4 vs. independent Python/SciPy `Radau` at $k = 0.05\,\mathrm{Mpc}^{-1}$):**
  - `LCDM`: max background/recombination relative error $= 1.330 \times 10^{-8}$; max perturbation relative error across $(\Phi, \Psi, \Theta_0, \Theta_1, \Pi, \delta_{\mathrm{EDE}})$ $= 1.289 \times 10^{-3}$.
  - `NEDE`: max background relative error $= 1.329 \times 10^{-8}$; max perturbation relative error $= 1.494 \times 10^{-3}$.
  - `AXIEDE_FLUID`: max background relative error $= 1.328 \times 10^{-8}$; max perturbation relative error $= 1.376 \times 10^{-3}$.
- **$\Lambda$CDM acoustic features (un-lensed primary, fixed $\omega_b=0.02237, \omega_c=0.1200, h=0.6736$):** $r_s = 141.4000\,\mathrm{Mpc}$, $r_D = \pi/k_D = 21.4438\,\mathrm{Mpc}$, $z_{\mathrm{rec}} = 1126.2$, $100\theta_s = 1.017197$, `TT` peaks at $\ell_1 = 230$ ($6559\,\mu\mathrm{K}^2$), $\ell_2 = 560$ ($2753\,\mu\mathrm{K}^2$), $\ell_3 = 840$ ($2601\,\mu\mathrm{K}^2$); `TE` first trough $\ell = 160$ ($-61.2\,\mu\mathrm{K}^2$) and first peak $\ell = 320$ ($+135.7\,\mu\mathrm{K}^2$).
- **Limitations explicitly noted:** (i) Fixed $\ell_{\max}=12$ multipole truncation yields worst-case high-$k$ Hamiltonian residual $\approx 0.22$ across all constraint-preserving models (and rises to $0.284$ when Cold NEDE Israel matching is deliberately replaced by constraint-violating naive adiabatic initial conditions); (ii) the primary `AXIEDE_KG` shooting run stopped with a $1.0\%$ residual $r_s$ offset (`138.77` vs. `137.40 Mpc`), so `AXIEDE_KG_vs_AXIEDE_BASE` is not treated as a matched-background discrimination claim; (iii) gravitational lensing convolution is not applied to `TT`/`TE`/`EE` (though $\Delta C_\ell^{\phi\phi}/C_\ell^{\phi\phi}$ is computed); (iv) idealized Knox white-noise forecasts exclude foregrounds, masks, and nonlinear matter-power uncertainties.

---

## Theorem 4 — Parameter-Marginalized Fisher Distinguishability and Mechanism Ablation

*Implemented and verified in `scripts/analyze_fisher.py` (`data/fisher_results.json`).*

For each matched pair $(A, B)$ with exact $r_s$ matching ($\le 10^{-9}$ relative) and $\theta_s$ matching (via $H_0$), we project the residual vector $\Delta \mathbf{C}_\ell = (\Delta D_\ell^{TT}, \Delta D_\ell^{TE}, \Delta D_\ell^{EE})$ orthogonal to the central-difference Jacobian spanning all 6 $\Lambda$CDM parameters plus $\{f_{\mathrm{EDE}}, \log_{10} z_c\}$ (8 parameters), and additionally $w_*$ (9 parameters), via SVD-whitened GLS projection using Knox covariances across $\ell \in [30, 2500]$:

| Comparison | `d(r_D/r_s)` | CV-lim `TT` | CV-lim `TE` | CV-lim `EE` | CV-lim `TT+TE+EE` (boost, `+w_*`) | CMB-S4-like `ALL` (`+w_*`) | ACT/SPT-like `ALL` (`+w_*`) | Planck-like `ALL` (`+w_*`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NEDE_BASE` ($w_*=2/3$) vs. `AXIEDE_BASE` ($n=3$) | $+0.570\%$ | $9.94\sigma$ | $9.56\sigma$ | $12.84\sigma$ | $20.07\sigma$ ($2.02\times$, $15.74\sigma$) | $12.66\sigma$ ($9.93\sigma$) | $11.99\sigma$ ($9.26\sigma$) | $8.76\sigma$ ($5.81\sigma$) |
| `NEDE_W085_Z2850` vs. `AXIEDE_BASE` | $+0.542\%$ | $10.53\sigma$ | $11.48\sigma$ | $14.97\sigma$ | $23.85\sigma$ ($2.27\times$, $15.62\sigma$) | $15.05\sigma$ ($9.84\sigma$) | $14.23\sigma$ ($9.04\sigma$) | $9.99\sigma$ ($5.23\sigma$) |
| `NEDE_TWO_FLUID` (`2408.14537`) vs. `AXIEDE_BASE` | $+0.241\%$ | $7.61\sigma$ | $6.61\sigma$ | $10.67\sigma$ | $14.61\sigma$ ($1.92\times$, $12.99\sigma$) | $9.23\sigma$ ($8.20\sigma$) | $8.78\sigma$ ($7.80\sigma$) | $6.68\sigma$ ($5.53\sigma$) |
| `NEDE_TWO_FLUID` vs. `NEDE_BASE` (`settled[0]` analog) | $-0.328\%$ | $3.43\sigma$ | $4.20\sigma$ | $3.24\sigma$ | $8.08\sigma$ ($2.35\times$, $5.67\sigma$) | $5.09\sigma$ ($3.56\sigma$) | $4.74\sigma$ ($3.12\sigma$) | $3.23\sigma$ ($1.60\sigma$) |
| `ABL_equal_w05_NEDE` vs. `AXIEDE_BASE` | $+0.249\%$ | $6.69\sigma$ | $6.00\sigma$ | $10.54\sigma$ | $13.73\sigma$ ($2.05\times$, $13.39\sigma$) | $8.66\sigma$ ($8.45\sigma$) | $8.18\sigma$ ($7.97\sigma$) | $5.69\sigma$ ($5.20\sigma$) |
| `ABL_sound_speed_in_NEDE` ($c_s^2=2/3$ vs. $1$) | $0.000\%$ | $4.23\sigma$ | $6.31\sigma$ | $9.86\sigma$ | $14.47\sigma$ ($3.43\times$, $6.75\sigma$) | $9.13\sigma$ ($4.23\sigma$) | $8.51\sigma$ ($3.68\sigma$) | $5.32\sigma$ ($2.26\sigma$) |
| `ABL_sound_speed_in_AXIEDE` ($c_s^2(k,a)$ vs. $1$) | $0.000\%$ | $7.65\sigma$ | $11.40\sigma$ | $15.06\sigma$ | $23.57\sigma$ ($3.08\times$, $9.34\sigma$) | $14.86\sigma$ ($5.83\sigma$) | $13.91\sigma$ ($4.96\sigma$) | $9.38\sigma$ ($3.19\sigma$) |
| `ABL_trigger_Hm05_vs_Hm02` | $0.000\%$ | $4.39\sigma$ | $4.24\sigma$ | $7.27\sigma$ | $9.39\sigma$ ($2.14\times$, $8.16\sigma$) | $5.93\sigma$ ($5.15\sigma$) | $5.60\sigma$ ($4.86\sigma$) | $4.21\sigma$ ($3.43\sigma$) |
| `AXIEDE_N2` ($n=2$) vs. `AXIEDE_BASE` ($n=3$) | $-0.437\%$ | $5.11\sigma$ | $6.39\sigma$ | $4.56\sigma$ | $11.00\sigma$ ($2.15\times$, $8.25\sigma$) | $6.92\sigma$ ($5.18\sigma$) | $6.46\sigma$ ($4.59\sigma$) | $4.63\sigma$ ($2.88\sigma$) |

*(Grid robustness for `NEDE` vs. `AXIEDE`: `f=0.06, z_c=2500` gives $10.08\sigma$ CV / $6.35\sigma$ S4 / $3.92\sigma$ Planck; `f=0.06, z_c=5000` gives $13.43\sigma$ / $8.47\sigma$ / $5.49\sigma$; `f=0.14, z_c=2500` gives $25.11\sigma$ / $15.82\sigma$ / $10.32\sigma$; `f=0.14, z_c=5000` gives $35.17\sigma$ / $22.19\sigma$ / $14.37\sigma$.)*

**Key physical conclusions on distinguishing signatures:**
1. **Polarization doubles to triples discrimination power:** Including `TE` and `EE` yields a $1.9\text{–}2.3\times$ boost over `TT`-only for full model comparisons and a **$3.08\text{–}3.43\times$ boost** for isolating sound-speed differences $c_s^2$, because `EE` and `TE` directly probe the acoustic velocity dipole $\Theta_1$ and polarization quadrupole $\Pi \propto \frac{k}{\dot\kappa}\Theta_1$ without early-ISW monopole cancellation.
2. **Primary unlensed signal concentrates around $\ell \sim 30\text{–}1500$:** For `NEDE_BASE` vs. `AXIEDE_BASE` (CV-limited), $44.5\%$ of the marginalized $\Delta\chi^2$ lies in $\ell \in [30, 500]$, $51.2\%$ in $\ell \in (500, 1500]$ (peaking at $\ell = 560\text{–}640$), and $4.3\%$ in $\ell \in (1500, 2500]$ — complementary to the high-$\ell$ lensing-mediated `TT`/`EE` upturn ($\ell \gtrsim 3000$) and Cold NEDE `TE` upturn ($\ell \gtrsim 1500$) identified in `arXiv:2503.20002v2`.
3. **Not merely a $w_*$ mismatch:** Even at equal post-transition equation of state ($w_* = w_f = 1/2$), Cold NEDE and axiEDE remain separated by $13.73\sigma$ (CV) / $8.66\sigma$ (CMB-S4-like) / $5.69\sigma$ (Planck-like), driven by the $C^0$ vs. $C^\infty$ temporal transition profile, the $k$-dependent vs. constant $c_s^2$, and the trigger-field Israel junction matching.
4. **Reconciliation with `settled[0]` (`arXiv:2408.14537v2`):** Within Cold NEDE, constant $w_*$ vs. the two-fluid stiff+radiation $w(a)$ drops to only $1.60\sigma$ for Planck-like noise after marginalizing $w_*$ ($3.23\sigma$ at fixed $w_*$), explaining why Planck 2018 vs. NPIPE shows at most a mild preference ($\Delta\chi^2 = -4$ in Plik, $0$ in NPIPE).
5. **Trigger-field matching is mandatory (diagnostic ablation):** Replacing Cold NEDE's Israel junction conditions with naive adiabatic fluid initial conditions (`ABL_NEDE_CSW_ADIAB`, `ABL_NEDE_CS1_ADIAB`) raises the Hamiltonian constraint residual from $0.224$ to $0.284$ (consistent with `arXiv:2006.06686`). Those two ablations are flagged as constraint-violating diagnostics and excluded from the physical distinguishability claims above.

---

## Theorem 5 — Dynamic Primary-Source Literature Audit

*Implemented and verified in `scripts/audit_sources.py` (`data/source_audit.json`).*

Dynamically audits 20 open-access primary-source arXiv PDFs (SHA-256 recorded; zero PDFs or `.tex` sources redistributed) plus 5 Crossref-verified foundational DOIs (`10.1086/175624`, `10.1086/177989`, `10.1086/176550`, `10.1086/177793`, `10.1086/306274`):

- **`arXiv:2302.09032v3` (card source 1):** Confirms Eq. (21) smooth fluid profile, Eq. (25) scale-dependent $c_s^2(k,a)$, and Cold NEDE $c_s^2 = w_{\mathrm{NEDE}}$ setup.
- **`arXiv:2408.14537v2` (`settled[0]`):** Confirms Plik/Planck 2018 $dw/d\ln a = -0.38^{+0.31}_{-0.52}$ ($\Delta\chi^2 = -4$ vs. base), CamSpec/NPIPE $dw/d\ln a = 0.95^{+0.70}_{-1.7}$, $r_f = 0.68^{+0.20}_{-0.13}$, base $Q_{\mathrm{DMAP}} = 2.8\sigma$ (Plik), $3.5\sigma$ (CamSpec/NPIPE), $3.7\sigma$ (HiLLiPoP/NPIPE), and $H(z_*)/m \simeq 0.2$.
- **`arXiv:2607.13283v1` (card source 2 + `settled[1]`, Sec. IV.2, group E, Tables 2, 3, 5, 6, 11):** Confirms exact ranking reversal: `EDE` wins frequentist/Bayes metrics ($\chi^2_{\min} = 5940.94$, $\Delta\chi^2 = -29.40$, $-\Delta\mathrm{AIC} = 23.40$, $\ln\mathrm{BF} = 10.51$, $\Delta_{\mathrm{DMAP}} = 2.51\sigma$), whereas `NEDE` wins the Bayesian shift tension ($\Delta_{\mathrm{shift}} = 2.2\sigma$ vs. $2.6\sigma$, with $\chi^2_{\min} = 5944.32$, $\Delta\chi^2 = -26.02$, $-\Delta\mathrm{AIC} = 20.02$, $\ln\mathrm{BF} = 3.03$, $\Delta_{\mathrm{DMAP}} = 3.06\sigma$, and $3w = 2.55 \pm 0.26$).
- **`arXiv:2503.20002v2`:** Confirms the distinct `TE` upturn around $\ell \gtrsim 1500$ in original Cold NEDE vs. axiEDE, damping degeneracy $\delta\theta_d/\theta_d = 0.2\,\delta n_s/n_s$, and `NEDE` $S_8 = 0.847 \pm 0.013$ vs. `tNEDE` $S_8 = 0.818^{+0.022}_{-0.019}$.
- **Additional audited literature:** `1811.04083v2`, `1905.12618v3`, `1908.06995v1`, `1910.10739v5`, `2006.06686v3`, `2112.00770v2`, `2302.07934v1`, `2305.08895v1`, `2503.14452`, `2506.20707`, `2507.23355v2`, `2508.03795v2`, `2511.16606v1`, `astro-ph/9407093`, `astro-ph/9506072`, `astro-ph/9510117`. Unrelated search hits `2006.06681` and `2108.01247` were caught and deleted prior to extraction.
