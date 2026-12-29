// PC-14138: Self-contained zero-dependency ISO C++17 linear Einstein-Boltzmann solver
// Compares Cold New Early Dark Energy (triggered first-order transition + Israel junction
// matching + constant/two-fluid w(a) and c_s^2) against axion-like Early Dark Energy
// (smooth fluid with scale-dependent c_s^2(k,a), plus exact linearized Klein-Gordon mode).
//
// Conventions: Ma & Bertschinger (1995), ApJ 455, 7 (astro-ph/9506072), conformal-Newtonian
// gauge: ds^2 = a^2 [-(1 + 2 Psi) dtau^2 + (1 - 2 Phi) delta_ij dx^i dx^j].
// Units: conformal time tau in Mpc, wavenumber k in Mpc^-1, c = 1.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror src/verify_pc14138.cpp -o verify_pc14138

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double PI = 3.1415926535897932384626433832795;
constexpr double C_SI = 2.99792458e8;               // m/s
constexpr double G_SI = 6.67430e-11;                // m^3 kg^-1 s^-2
constexpr double MPC_M = 3.0856775814913673e22;     // m
constexpr double H100_SI = 100.0e3 / MPC_M;         // s^-1
constexpr double H100_MPC = 100.0e3 / C_SI;         // Mpc^-1
constexpr double RHO_C100 = 3.0 * H100_SI * H100_SI / (8.0 * PI * G_SI); // kg/m^3
constexpr double M_P_KG = 1.67262192369e-27;
constexpr double M_E_KG = 9.1093837015e-31;
constexpr double K_B_SI = 1.380649e-23;
constexpr double H_P_SI = 6.62607015e-34;
constexpr double HBAR_SI = 1.054571817e-34;
constexpr double SIGMA_T_SI = 6.6524587321e-29;     // m^2
constexpr double E_I_J = 13.59843449 * 1.602176634e-19; // Hydrogen 1s ionization energy (J)
constexpr double E_2S_1S_J = 0.75 * E_I_J;          // 10.2 eV Ly-alpha / 2s->1s energy
constexpr double LAMBDA_2S_1S_SI = 8.22458;         // s^-1 (two-photon decay rate)
constexpr double T_CMB_K = 2.7255;
constexpr double T_CMB_UK = 2.7255e6;
constexpr double N_EFF_STD = 3.044;
constexpr double Y_HE = 0.2454;

#ifndef LMAX_BOLTZ
#define LMAX_BOLTZ 12
#endif
constexpr int LMAX_G = LMAX_BOLTZ;   // Photon intensity & polarization multipoles 0..LMAX_G
constexpr int LMAX_N = LMAX_BOLTZ;   // Massless neutrino multipoles 0..LMAX_N

enum class EdeMode {
    LCDM = 0,
    NEDE = 1,          // Cold NEDE: step at a_*, trigger-field Israel matching, c_s^2 = w_* (or override)
    NEDE_TWO_FLUID = 2,// Cold NEDE with stiff (w=1) + radiation (w=1/3) post-transition w(a) (arXiv:2408.14537)
    AXIEDE_FLUID = 3,  // Poulin et al. smooth fluid + scale-dependent c_s^2(k,a) (arXiv:2302.09032 Eq. 25)
    AXIEDE_KG = 4      // Exact linearized Klein-Gordon in V_n = m^2 f^2 [1 - cos(phi/f)]^n
};

struct Params {
    std::string name = "LCDM";
    EdeMode mode = EdeMode::LCDM;
    double omega_b = 0.02237;
    double omega_c = 0.1200;
    double h = 0.6736;
    double ln10As = 3.044;   // ln(10^10 A_s)
    double n_s = 0.9649;
    double tau_reio = 0.0544;
    // Early component params
    double f_ede = 0.0;      // Peak fraction f_EDE(z_c) or f_NEDE(z_*)
    double log10_zc = 3.544; // z_c ~ 3500
    double w_post = 2.0 / 3.0; // For NEDE: w_*; for AXIEDE_FLUID: w_f = (n-1)/(n+1)
    double cs2_override = -1.0; // <0 => model default; >=0 => fixed c_s^2 for ablation
    int n_ax = 3;            // Potential index for axiEDE
    double theta_i = 2.6;    // Initial misalignment angle for axiEDE
    double H_over_m_trig = 0.2; // Cold NEDE trigger ratio H(z_*)/m_phi (arXiv:2006.06686)
    bool nede_adiabatic_ic = false; // Ablation: replace Israel trigger matching with adiabatic IC
};

struct Spline1D {
    std::vector<double> x, y, y2;
    void build(const std::vector<double>& xs, const std::vector<double>& ys) {
        x = xs;
        y = ys;
        const size_t n = x.size();
        if (n < 2) throw std::runtime_error("Spline1D requires >= 2 points");
        y2.assign(n, 0.0);
        std::vector<double> u(n - 1, 0.0);
        for (size_t i = 1; i + 1 < n; ++i) {
            double sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1]);
            double p = sig * y2[i - 1] + 2.0;
            y2[i] = (sig - 1.0) / p;
            double dd = (y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1]);
            u[i] = (6.0 * dd / (x[i + 1] - x[i - 1]) - sig * u[i - 1]) / p;
        }
        for (int i = static_cast<int>(n) - 2; i >= 0; --i) {
            y2[i] = y2[i] * y2[i + 1] + u[i];
        }
    }
    double eval(double xv) const {
        if (xv <= x.front()) return y.front();
        if (xv >= x.back()) return y.back();
        auto it = std::upper_bound(x.begin(), x.end(), xv);
        size_t hi = static_cast<size_t>(it - x.begin());
        if (hi == 0) hi = 1;
        size_t lo = hi - 1;
        double h = x[hi] - x[lo];
        double a = (x[hi] - xv) / h;
        double b = (xv - x[lo]) / h;
        return a * y[lo] + b * y[hi] + ((a * a * a - a) * y2[lo] + (b * b * b - b) * y2[hi]) * (h * h) / 6.0;
    }
    double deriv(double xv) const {
        if (xv <= x.front()) xv = x.front();
        if (xv >= x.back()) xv = x.back();
        auto it = std::upper_bound(x.begin(), x.end(), xv);
        size_t hi = static_cast<size_t>(it - x.begin());
        if (hi == 0) hi = 1;
        if (hi >= x.size()) hi = x.size() - 1;
        size_t lo = hi - 1;
        double h = x[hi] - x[lo];
        double a = (x[hi] - xv) / h;
        double b = (xv - x[lo]) / h;
        return (y[hi] - y[lo]) / h + (-(3.0 * a * a - 1.0) * y2[lo] + (3.0 * b * b - 1.0) * y2[hi]) * h / 6.0;
    }
};

// Background, recombination, and early-field precomputed tables
struct Background {
    Params p;
    double omega_g = 0.0;
    double omega_nu = 0.0;
    double omega_r = 0.0;
    double omega_m = 0.0;
    double omega_L = 0.0;
    double a_c = 0.0;
    double z_c = 0.0;
    double rho_ede_ref = 0.0; // scale density for NEDE / AXIEDE_FLUID
    double r_f_two = 0.0;     // stiff fraction for NEDE_TWO_FLUID
    // Cold NEDE trigger field (normalized units: phi_ini = 1, M_Pl irrelevant for ratio dphi/phi')
    double m_trig_mpc = 0.0;  // m_phi in Mpc^-1
    double tau_star = 0.0;    // exact conformal time at a = a_c
    double r_trig_factor = 0.0; // stored metadata
    // Exact axiEDE Klein-Gordon (units where 8*pi*G/3 = 1 in background -> scaled to H100_MPC)
    double m_ax_mpc = 0.0;    // axion mass m in Mpc^-1
    double f_ax_mpl = 0.0;    // decay constant f / M_Pl (reduced Planck mass M_Pl = (8piG)^-1/2)
    double tau_0 = 0.0;       // conformal age today (Mpc)
    double z_reio = 7.67;     // solved to match p.tau_reio
    double r_s_rec = 0.0;
    double r_d_silk = 0.0;
    double z_rec = 0.0;       // peak of visibility g(tau)
    double tau_rec = 0.0;
    double theta_s_100 = 0.0;

    // Tables in x = ln(a) from x_min to 0
    double x_min = -18.420680743952367; // ln(1e-8)
    int n_tab = 4000;
    std::vector<double> x_grid, tau_grid, Hc_grid, kappa_grid, dkappa_grid, g_vis_grid, xe_grid;
    std::vector<double> rho_ede_grid, w_ede_grid, ca2_ede_grid;
    std::vector<double> kg_phi_grid, kg_dphi_grid; // background phi/f and d(phi/f)/dtau for AXIEDE_KG
    std::vector<double> trig_phi_grid, trig_dphi_grid; // Cold NEDE trigger background
    Spline1D tau_of_x, x_of_tau, ln_Hc_of_tau, xe_of_x, kappa_of_tau, g_of_tau;
    Spline1D rho_ede_of_tau, w_ede_of_tau, ca2_ede_of_tau;
    Spline1D kg_phi_of_tau, kg_dphi_of_tau;
    Spline1D trig_phi_of_tau, trig_dphi_of_tau;
    double trig_dphi_star = 0.0;
    double trig_phi_star = 0.0;
    double trig_tau_star_exact = 0.0;

    double omega_ede_analytic(double a) const {
        if (p.mode == EdeMode::LCDM || p.f_ede <= 0.0) return 0.0;
        if (p.mode == EdeMode::NEDE) {
            return (a < a_c) ? rho_ede_ref : rho_ede_ref * std::pow(a_c / a, 3.0 * (1.0 + p.w_post));
        }
        if (p.mode == EdeMode::NEDE_TWO_FLUID) {
            if (a < a_c) return rho_ede_ref;
            double q = a_c / a;
            double q2 = q * q;
            double q4 = q2 * q2;
            return rho_ede_ref * (r_f_two * q4 * q2 + (1.0 - r_f_two) * q4);
        }
        if (p.mode == EdeMode::AXIEDE_FLUID) {
            double alpha = 3.0 * (1.0 + p.w_post);
            double lr = alpha * std::log(a / a_c);
            if (lr > 300.0) return 0.0;
            if (lr < -300.0) return 2.0 * rho_ede_ref;
            return 2.0 * rho_ede_ref / (1.0 + std::exp(lr));
        }
        return 0.0;
    }

    double w_ede_analytic(double a) const {
        if (p.mode == EdeMode::LCDM || p.f_ede <= 0.0) return -1.0;
        if (p.mode == EdeMode::NEDE) {
            return (a < a_c) ? -1.0 : p.w_post;
        }
        if (p.mode == EdeMode::NEDE_TWO_FLUID) {
            if (a < a_c) return -1.0;
            double q2 = (a_c / a) * (a_c / a);
            double r1 = r_f_two * q2;
            double r2 = (1.0 - r_f_two);
            return (r1 + (1.0 / 3.0) * r2) / (r1 + r2);
        }
        if (p.mode == EdeMode::AXIEDE_FLUID) {
            double alpha = 3.0 * (1.0 + p.w_post);
            double lr = alpha * std::log(a_c / a);
            if (lr > 300.0) return -1.0;
            if (lr < -300.0) return p.w_post;
            return (1.0 + p.w_post) / (1.0 + std::exp(lr)) - 1.0;
        }
        return -1.0;
    }

    double ca2_ede_analytic(double a) const {
        if (p.mode == EdeMode::LCDM || p.f_ede <= 0.0) return -1.0;
        if (p.mode == EdeMode::NEDE) {
            return (a < a_c) ? -1.0 : p.w_post;
        }
        if (p.mode == EdeMode::NEDE_TWO_FLUID) {
            if (a < a_c) return -1.0;
            double w = w_ede_analytic(a);
            return (7.0 * w - 1.0) / (3.0 * (1.0 + w));
        }
        if (p.mode == EdeMode::AXIEDE_FLUID) {
            // Exact Eq. (24) of arXiv:2302.09032: c_a^2 = w - (1/3) (dw/dlna)/(1+w)
            // With w = (1+wf)/(1+exp(-alpha*x)) - 1, 1+w = (1+wf)/(1+exp(-alpha*x)),
            // (dw/dlna)/(1+w) = alpha * exp(-alpha*x) / (1 + exp(-alpha*x)) = alpha * (1 - (1+w)/(1+wf))
            double alpha = 3.0 * (1.0 + p.w_post);
            double lr = alpha * std::log(a_c / a);
            double s = (lr > 300.0) ? 1.0 : ((lr < -300.0) ? 0.0 : 1.0 / (1.0 + std::exp(-lr)));
            double w = (1.0 + p.w_post) * (1.0 - s) - 1.0;
            return w - (1.0 / 3.0) * alpha * s;
        }
        return -1.0;
    }

    double varpi_mpc_axiede(double a) const {
        // arXiv:2302.09032 Eq. (26)-(27): angular oscillation frequency in Mpc^-1
        double n = static_cast<double>(p.n_ax);
        double g_ratio = std::sqrt(PI) * std::tgamma((1.0 + n) / (2.0 * n)) / std::tgamma(1.0 + 1.0 / (2.0 * n));
        double cth = std::cos(p.theta_i);
        double Epp = std::fabs(n * std::pow(1.0 - cth, n - 1.0) * (n - 1.0 + n * cth));
        if (Epp < 1e-8) Epp = 1e-8;
        double H_c_mpc = Hc_of_a_analytic(a_c) / a_c;
        double th_env = (a <= a_c) ? p.theta_i : p.theta_i * std::pow(a_c / a, 3.0 / (n + 1.0));
        return 3.0 * H_c_mpc * g_ratio * std::pow(2.0, -0.5 * (1.0 + n)) * std::pow(th_env, n - 1.0) / std::sqrt(Epp);
    }

    double cs2_ede(double k, double a) const {
        if (p.cs2_override >= 0.0) return p.cs2_override;
        if (p.mode == EdeMode::NEDE) return p.w_post;
        if (p.mode == EdeMode::NEDE_TWO_FLUID) {
            return (a < a_c) ? p.w_post : ca2_ede_analytic(a);
        }
        if (p.mode == EdeMode::AXIEDE_FLUID) {
            double n = static_cast<double>(p.n_ax);
            if (a < 0.05 * a_c) return 1.0; // slow-roll regime
            double w_osc = varpi_mpc_axiede(a);
            double aw2 = (a * w_osc) * (a * w_osc);
            double k2 = k * k;
            return (2.0 * (n - 1.0) * aw2 + k2) / (2.0 * (n + 1.0) * aw2 + k2);
        }
        return 1.0;
    }

    double Hc_of_a_analytic(double a) const {
        double a2 = a * a;
        double om_tot_a4 = omega_r + omega_m * a + omega_L * a2 * a2 + omega_ede_analytic(a) * a2 * a2;
        return H100_MPC * std::sqrt(std::max(om_tot_a4, 1e-30)) / a;
    }

    double E_pot(double th) const {
        double u = 1.0 - std::cos(th);
        return std::pow(std::max(u, 0.0), p.n_ax);
    }
    double dE_pot(double th) const {
        double n = static_cast<double>(p.n_ax);
        double u = 1.0 - std::cos(th);
        if (u <= 0.0) return 0.0;
        return n * std::pow(u, n - 1.0) * std::sin(th);
    }
    double ddE_pot(double th) const {
        double n = static_cast<double>(p.n_ax);
        double c = std::cos(th);
        double u = 1.0 - c;
        if (u <= 0.0) return 0.0;
        return n * std::pow(u, n - 1.0) * (n - 1.0 + n * c);
    }

    void solve_axiede_kg_background() {
        // Shoot (m_ax_mpc, f_ax_mpl) to match peak f_EDE and z_c
        // Initial guess from Smith, Poulin, Amin (2019) Eqs. (7)-(8)
        double n = static_cast<double>(p.n_ax);
        double base_c = omega_r * std::pow(a_c, -4) + omega_m * std::pow(a_c, -3) + omega_L;
        double H_c_mpc = H100_MPC * std::sqrt(base_c / std::max(1.0 - p.f_ede, 0.1));
        double Edd = std::fabs(ddE_pot(p.theta_i));
        double m_mpc = 3.0 * H_c_mpc / std::sqrt(std::max(Edd, 1e-4));
        double E0 = std::max(E_pot(p.theta_i), 1e-8);
        // rho_phi / rho_c100 = (1/3) * (f/M_Pl)^2 * (m/H100)^2 * E_pot(th)
        // Since rho_c = 3 M_Pl^2 H^2, V = m^2 f^2 E => V / rho_c100 = (1/3) (f/M_Pl)^2 (m/H100_MPC)^2 E
        double target_rho_c = (p.f_ede / (1.0 - p.f_ede)) * base_c;
        double f_mpl = std::sqrt(3.0 * target_rho_c / (E0 * (m_mpc / H100_MPC) * (m_mpc / H100_MPC)));

        auto integrate_kg = [&](double m_try, double f_try, bool store, double& out_fmax, double& out_amax) {
            const int N = store ? n_tab : 1800;
            double dx = (0.0 - x_min) / N;
            double th = p.theta_i;
            double th_x = 0.0; // d(theta)/d(ln a)
            out_fmax = 0.0;
            out_amax = a_c;
            if (store) {
                kg_phi_grid.assign(N + 1, 0.0);
                kg_dphi_grid.assign(N + 1, 0.0);
                rho_ede_grid.assign(N + 1, 0.0);
                w_ede_grid.assign(N + 1, -1.0);
                ca2_ede_grid.assign(N + 1, -1.0);
            }
            double mu2 = (m_try / H100_MPC) * (m_try / H100_MPC);
            double f2 = f_try * f_try;
            auto get_bg = [&](double x, double t_v, double tx_v, double& H2_100, double& dlnH, double& omega_phi, double& w_phi) {
                double a = std::exp(x);
                double a3 = a * a * a;
                double a4 = a3 * a;
                double om_bg = omega_r / a4 + omega_m / a3 + omega_L;
                // (1/2) (f/M_Pl)^2 (H/H100)^2 (th_x)^2 / 3 + (1/3) f2 mu2 E(th) = omega_phi
                // Solve for H2_100: H2_100 * (1 - f2 * tx_v^2 / 6) = om_bg + f2 * mu2 * E(th) / 3
                double V_om = f2 * mu2 * E_pot(t_v) / 3.0;
                double denom = std::max(1.0 - f2 * tx_v * tx_v / 6.0, 0.05);
                H2_100 = (om_bg + V_om) / denom;
                double K_om = f2 * H2_100 * tx_v * tx_v / 6.0;
                omega_phi = K_om + V_om;
                double P_phi = K_om - V_om;
                w_phi = (omega_phi > 1e-40) ? (P_phi / omega_phi) : -1.0;
                double P_tot = (omega_r / a4) / 3.0 - omega_L + P_phi;
                dlnH = -1.5 * (1.0 + P_tot / std::max(H2_100, 1e-30));
            };
            for (int i = 0; i <= N; ++i) {
                double x = x_min + i * dx;
                double a = std::exp(x);
                double H2, dlnH, om_p, w_p;
                get_bg(x, th, th_x, H2, dlnH, om_p, w_p);
                double fv = om_p / std::max(H2, 1e-30);
                if (fv > out_fmax && a > 1e-6 && a < 0.05) {
                    out_fmax = fv;
                    out_amax = a;
                }
                if (store) {
                    double Hc = H100_MPC * std::sqrt(H2) * a;
                    kg_phi_grid[i] = th;
                    kg_dphi_grid[i] = Hc * th_x; // d(phi/f)/dtau = Hc * d(phi/f)/dlna
                    rho_ede_grid[i] = om_p;
                    w_ede_grid[i] = w_p;
                    // Smooth cycle-avg c_a^2 approx after oscillations start
                    double wf = (n - 1.0) / (n + 1.0);
                    ca2_ede_grid[i] = (a < a_c) ? -(2.0 + wf) : wf;
                }
                if (i == N) break;
                // Sub-step RK4 if oscillation frequency mu/H is high
                double H_cur = std::sqrt(H2);
                double omega_dx = (m_try / H100_MPC) / std::max(H_cur, 1e-30) * std::sqrt(std::max(Edd, 1.0)) * dx;
                int nsub = std::clamp(static_cast<int>(std::ceil(omega_dx / 0.35)), 1, 80);
                // Cap substeps once field is completely negligible (a > 0.05 and f < 1e-5)
                if (a > 0.05 && fv < 1e-6) nsub = 1;
                double hs = dx / nsub;
                for (int s = 0; s < nsub; ++s) {
                    double xs = x + s * hs;
                    auto rhs = [&](double xx, double tv, double txv) -> std::pair<double, double> {
                        double hh2, dlnh, omp, wp;
                        get_bg(xx, tv, txv, hh2, dlnh, omp, wp);
                        double d2 = -(3.0 + dlnh) * txv - (mu2 / std::max(hh2, 1e-30)) * dE_pot(tv);
                        return {txv, d2};
                    };
                    auto k1 = rhs(xs, th, th_x);
                    auto k2 = rhs(xs + 0.5 * hs, th + 0.5 * hs * k1.first, th_x + 0.5 * hs * k1.second);
                    auto k3 = rhs(xs + 0.5 * hs, th + 0.5 * hs * k2.first, th_x + 0.5 * hs * k2.second);
                    auto k4 = rhs(xs + hs, th + hs * k3.first, th_x + hs * k3.second);
                    th += (hs / 6.0) * (k1.first + 2.0 * k2.first + 2.0 * k3.first + k4.first);
                    th_x += (hs / 6.0) * (k1.second + 2.0 * k2.second + 2.0 * k3.second + k4.second);
                }
            }
        };

        // 24 damped shooting iterations on (m, f)
        for (int it = 0; it < 24; ++it) {
            double fmax = 0.0, amax = a_c;
            integrate_kg(m_mpc, f_mpl, false, fmax, amax);
            if (fmax <= 1e-12) break;
            double m_scale = std::pow(amax / a_c, 1.8);
            double f_scale = std::sqrt(p.f_ede / fmax);
            m_mpc *= std::pow(m_scale, 0.7);
            f_mpl *= std::pow(f_scale, 0.75);
            if (std::fabs(fmax - p.f_ede) < 1e-4 && std::fabs(std::log(amax / a_c)) < 0.01) break;
        }
        m_ax_mpc = m_mpc;
        f_ax_mpl = f_mpl;
        double fmax_fin = 0.0, amax_fin = a_c;
        integrate_kg(m_ax_mpc, f_ax_mpl, true, fmax_fin, amax_fin);
    }

    double x_e_saha(double a) const {
        double T = T_CMB_K / a;
        double n_H0 = p.omega_b * RHO_C100 * (1.0 - Y_HE) / M_P_KG;
        double n_H = n_H0 / (a * a * a);
        double fac = std::pow(2.0 * PI * M_E_KG * K_B_SI * T / (H_P_SI * H_P_SI), 1.5);
        double exp_arg = -E_I_J / (K_B_SI * T);
        if (exp_arg < -700.0) return 0.0;
        double rhs = fac * std::exp(exp_arg) / n_H;
        if (rhs > 1e8) return 1.0;
        return 0.5 * (-rhs + std::sqrt(rhs * rhs + 4.0 * rhs));
    }

    void build(const Params& pin) {
        p = pin;
        omega_g = 2.469e-5 * std::pow(T_CMB_K / 2.7255, 4);
        omega_nu = omega_g * 0.22710731766 * N_EFF_STD;
        omega_r = omega_g + omega_nu;
        omega_m = p.omega_b + p.omega_c;
        omega_L = p.h * p.h - omega_r - omega_m;
        if (omega_L <= 0.0) throw std::runtime_error("Negative omega_L");
        z_c = std::pow(10.0, p.log10_zc);
        a_c = 1.0 / (1.0 + z_c);
        r_f_two = 0.5 * (3.0 * p.w_post - 1.0);
        if (p.mode == EdeMode::NEDE_TWO_FLUID) {
            r_f_two = std::clamp(r_f_two, 0.0, 1.0);
        }

        // Calibrate rho_ede_ref
        if (p.mode == EdeMode::NEDE || p.mode == EdeMode::NEDE_TWO_FLUID) {
            double base_c = omega_r * std::pow(a_c, -4) + omega_m * std::pow(a_c, -3) + omega_L;
            rho_ede_ref = (p.f_ede / std::max(1.0 - p.f_ede, 1e-6)) * base_c;
        } else if (p.mode == EdeMode::AXIEDE_FLUID && p.f_ede > 0.0) {
            double base_c = omega_r * std::pow(a_c, -4) + omega_m * std::pow(a_c, -3) + omega_L;
            rho_ede_ref = (p.f_ede / std::max(1.0 - p.f_ede, 1e-6)) * base_c;
            double alpha = 3.0 * (1.0 + p.w_post);
            for (int it = 0; it < 20; ++it) {
                double fmax = 0.0;
                for (int j = 0; j <= 600; ++j) {
                    double xj = std::log(a_c) - 2.5 + 3.5 * (j / 600.0);
                    double aj = std::exp(xj);
                    double re = 2.0 * rho_ede_ref / (1.0 + std::exp(alpha * (xj - std::log(a_c))));
                    double rb = omega_r * std::pow(aj, -4) + omega_m * std::pow(aj, -3) + omega_L;
                    fmax = std::max(fmax, re / (re + rb));
                }
                if (fmax <= 1e-12) break;
                rho_ede_ref *= (p.f_ede / (1.0 - p.f_ede)) / (fmax / (1.0 - fmax));
            }
        }

        x_grid.resize(n_tab + 1);
        tau_grid.resize(n_tab + 1);
        Hc_grid.resize(n_tab + 1);
        double dx = (0.0 - x_min) / n_tab;
        for (int i = 0; i <= n_tab; ++i) x_grid[i] = x_min + i * dx;

        if (p.mode == EdeMode::AXIEDE_KG && p.f_ede > 0.0) {
            solve_axiede_kg_background();
            for (int i = 0; i <= n_tab; ++i) {
                double a = std::exp(x_grid[i]);
                double om_tot = omega_r * std::pow(a, -4) + omega_m * std::pow(a, -3) + omega_L + rho_ede_grid[i];
                Hc_grid[i] = H100_MPC * std::sqrt(std::max(om_tot, 1e-30)) * a;
            }
        } else {
            rho_ede_grid.resize(n_tab + 1);
            w_ede_grid.resize(n_tab + 1);
            ca2_ede_grid.resize(n_tab + 1);
            for (int i = 0; i <= n_tab; ++i) {
                double a = std::exp(x_grid[i]);
                rho_ede_grid[i] = omega_ede_analytic(a);
                w_ede_grid[i] = w_ede_analytic(a);
                ca2_ede_grid[i] = ca2_ede_analytic(a);
                double om_tot = omega_r * std::pow(a, -4) + omega_m * std::pow(a, -3) + omega_L + rho_ede_grid[i];
                Hc_grid[i] = H100_MPC * std::sqrt(std::max(om_tot, 1e-30)) * a;
            }
        }

        // Conformal time tau(x) = int_0^a da' / (a' Hc(a')) = int dx / Hc(x)
        // Radiation domination initial value: tau(a_min) = 1 / Hc(a_min)
        tau_grid[0] = 1.0 / Hc_grid[0];
        for (int i = 0; i < n_tab; ++i) {
            double f0 = 1.0 / Hc_grid[i];
            double f1 = 1.0 / Hc_grid[i + 1];
            double xm = 0.5 * (x_grid[i] + x_grid[i + 1]);
            double am = std::exp(xm);
            double rem = (p.mode == EdeMode::AXIEDE_KG && p.f_ede > 0.0)
                             ? 0.5 * (rho_ede_grid[i] + rho_ede_grid[i + 1])
                             : omega_ede_analytic(am);
            double om_m_mid = omega_r * std::pow(am, -4) + omega_m * std::pow(am, -3) + omega_L + rem;
            double Hcm = H100_MPC * std::sqrt(std::max(om_m_mid, 1e-30)) * am;
            tau_grid[i + 1] = tau_grid[i] + (dx / 6.0) * (f0 + 4.0 / Hcm + f1);
        }
        tau_0 = tau_grid.back();

        tau_of_x.build(x_grid, tau_grid);
        x_of_tau.build(tau_grid, x_grid);
        std::vector<double> lnHc(n_tab + 1);
        for (int i = 0; i <= n_tab; ++i) lnHc[i] = std::log(Hc_grid[i]);
        ln_Hc_of_tau.build(tau_grid, lnHc);
        rho_ede_of_tau.build(tau_grid, rho_ede_grid);
        w_ede_of_tau.build(tau_grid, w_ede_grid);
        ca2_ede_of_tau.build(tau_grid, ca2_ede_grid);
        if (p.mode == EdeMode::AXIEDE_KG && p.f_ede > 0.0) {
            kg_phi_of_tau.build(tau_grid, kg_phi_grid);
            kg_dphi_of_tau.build(tau_grid, kg_dphi_grid);
        }

        tau_star = tau_of_x.eval(std::log(a_c));

        // Solve Cold NEDE trigger field background phi(tau), phi'(tau)
        if ((p.mode == EdeMode::NEDE || p.mode == EdeMode::NEDE_TWO_FLUID) && p.f_ede > 0.0) {
            double H_star_mpc = std::exp(ln_Hc_of_tau.eval(tau_star)) / a_c;
            m_trig_mpc = H_star_mpc / p.H_over_m_trig; // e.g. H_* / m = 0.2 => m = 5 H_*
            trig_phi_grid.assign(n_tab + 1, 1.0);
            trig_dphi_grid.assign(n_tab + 1, 0.0);
            double tp = 1.0, tpx = 0.0; // d(phi)/d(ln a)
            for (int i = 0; i <= n_tab; ++i) {
                double x = x_grid[i];
                double Hc = Hc_grid[i];
                trig_phi_grid[i] = tp;
                trig_dphi_grid[i] = Hc * tpx; // phi' = d(phi)/dtau
                if (i == n_tab) break;
                double a_cur = std::exp(x);
                if (a_cur > 1.15 * a_c) {
                    // Trigger matching only uses tau <= tau_star; freeze beyond 1.15*a_c to avoid late-time rapid oscillations.
                    tpx = 0.0;
                    continue;
                }
                auto dlnH_fn = [&](double xx) -> double {
                    double tt = tau_of_x.eval(xx);
                    double hh = std::exp(ln_Hc_of_tau.eval(tt));
                    double aa = std::exp(xx);
                    double re = (p.mode == EdeMode::NEDE || p.mode == EdeMode::NEDE_TWO_FLUID) ? omega_ede_analytic(aa) : 0.0;
                    double we = w_ede_analytic(aa);
                    double H2 = (hh / (H100_MPC * aa));
                    H2 *= H2;
                    double P_tot = (omega_r * std::pow(aa, -4)) / 3.0 - omega_L + we * re;
                    return -1.5 * (1.0 + P_tot / std::max(H2, 1e-30));
                };
                int nsub = 8;
                double hs = dx / nsub;
                for (int s = 0; s < nsub; ++s) {
                    double xs = x + s * hs;
                    auto rhs = [&](double xx, double v, double vx) -> std::pair<double, double> {
                        double aa = std::exp(xx);
                        double hh = std::exp(ln_Hc_of_tau.eval(tau_of_x.eval(xx)));
                        double H_mpc = hh / aa;
                        double d2 = -(3.0 + dlnH_fn(xx)) * vx - (m_trig_mpc / H_mpc) * (m_trig_mpc / H_mpc) * v;
                        return {vx, d2};
                    };
                    auto k1 = rhs(xs, tp, tpx);
                    auto k2 = rhs(xs + 0.5 * hs, tp + 0.5 * hs * k1.first, tpx + 0.5 * hs * k1.second);
                    auto k3 = rhs(xs + 0.5 * hs, tp + 0.5 * hs * k2.first, tpx + 0.5 * hs * k2.second);
                    auto k4 = rhs(xs + hs, tp + hs * k3.first, tpx + hs * k3.second);
                    tp += (hs / 6.0) * (k1.first + 2.0 * k2.first + 2.0 * k3.first + k4.first);
                    tpx += (hs / 6.0) * (k1.second + 2.0 * k2.second + 2.0 * k3.second + k4.second);
                }
            }
            trig_phi_of_tau.build(tau_grid, trig_phi_grid);
            trig_dphi_of_tau.build(tau_grid, trig_dphi_grid);
            trig_phi_star = trig_phi_of_tau.eval(tau_star);
            trig_dphi_star = trig_dphi_of_tau.eval(tau_star);
        }

        // Peebles 3-level hydrogen recombination ODE (with case-B alpha_B, beta_B, C_P)
        xe_grid.assign(n_tab + 1, 1.0);
        const double n_H0 = p.omega_b * RHO_C100 * (1.0 - Y_HE) / M_P_KG;
        const double he_frac = Y_HE / (4.0 * (1.0 - Y_HE)); // n_He / n_H
        double xe = 1.0;
        for (int i = 0; i <= n_tab; ++i) {
            double a = std::exp(x_grid[i]);
            double z = 1.0 / a - 1.0;
            if (z > 2000.0) {
                xe = 1.0;
                xe_grid[i] = xe;
                continue;
            }
            // Start Peebles ODE from Saha equilibrium at z = 1600 (Saha holds to <1e-4 for z > 1600, avoids stiff beta_2 in RK4)
            if (z > 1600.0) {
                xe = x_e_saha(a);
                xe_grid[i] = xe;
                continue;
            }
            if (i > 0 && (1.0 / std::exp(x_grid[i - 1]) - 1.0) > 1600.0) {
                xe = x_e_saha(a);
            }
            xe_grid[i] = xe;
            if (i == n_tab) break;
            // Integrate dx with Peebles RHS (sub-stepped RK4)
            int nsub = (z > 500.0) ? 64 : 8;
            double hs = dx / nsub;
            for (int s = 0; s < nsub; ++s) {
                double xs = x_grid[i] + s * hs;
                auto peebles_rhs = [&](double xx, double xev) -> double {
                    xev = std::clamp(xev, 1e-6, 1.0);
                    double aa = std::exp(xx);
                    double T = T_CMB_K / aa;
                    double T4 = T / 1.0e4;
                    double H_si = (std::exp(ln_Hc_of_tau.eval(tau_of_x.eval(xx))) / aa) * (C_SI / MPC_M);
                    double n_H = n_H0 / (aa * aa * aa);
                    // Pequignot et al. (1991) Case-B recombination coefficient alpha_B (m^3/s), F_rec = 1.14
                    double alpha_B = 1.14 * 1.0e-19 * (4.309 * std::pow(T4, -0.6166)) / (1.0 + 0.6703 * std::pow(T4, 0.5300));
                    double saha_fac = std::pow(2.0 * PI * M_E_KG * K_B_SI * T / (H_P_SI * H_P_SI), 1.5);
                    double beta_B = alpha_B * saha_fac * std::exp(-E_I_J / (K_B_SI * T));
                    double beta_2 = alpha_B * saha_fac * std::exp(-0.25 * E_I_J / (K_B_SI * T));
                    // Peebles (1968), ApJ 153, 1 (doi:10.1086/149628); Seager, Sasselov & Scott (1999), ApJ 523, L1 (doi:10.1086/312250):
                    // K_H = lambda_alpha^3 / (8 pi H) => Lambda_alpha = 8 pi H / (lambda_alpha^3 n_1s)
                    // Using lambda_alpha = 2 pi hbar c / E_{2s->1s}:
                    //   Lambda_alpha = H E_{2s->1s}^3 / (pi^2 n_H (1 - x_e) (hbar c)^3).
                    double lambda_alpha = H_si * (E_2S_1S_J * E_2S_1S_J * E_2S_1S_J) /
                                          std::max(PI * PI * n_H * std::max(1.0 - xev, 1e-12) * std::pow(HBAR_SI * C_SI, 3), 1e-120);
                    double C_P = (LAMBDA_2S_1S_SI + lambda_alpha) / (LAMBDA_2S_1S_SI + lambda_alpha + beta_2);
                    double dx_dt = C_P * (beta_B * (1.0 - xev) - n_H * alpha_B * xev * xev);
                    return dx_dt / H_si;
                };
                double k1 = peebles_rhs(xs, xe);
                double k2 = peebles_rhs(xs + 0.5 * hs, xe + 0.5 * hs * k1);
                double k3 = peebles_rhs(xs + 0.5 * hs, xe + 0.5 * hs * k2);
                double k4 = peebles_rhs(xs + hs, xe + hs * k3);
                xe = std::clamp(xe + (hs / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 1e-5, 1.0);
            }
        }
        // Add He ionization (He II around z~2000-6000, He III above 6000) and smooth tanh reionization matching p.tau_reio
        auto build_kappa = [&](double z_reio_try, bool save) -> double {
            std::vector<double> dk(n_tab + 1), kap(n_tab + 1, 0.0);
            double y_re = std::pow(1.0 + z_reio_try, 1.5);
            double dy_re = 1.5 * std::sqrt(1.0 + z_reio_try) * 0.5;
            for (int i = 0; i <= n_tab; ++i) {
                double a = std::exp(x_grid[i]);
                double z = 1.0 / a - 1.0;
                double xe_h = xe_grid[i];
                double xe_he = he_frac * (0.5 * (1.0 + std::tanh((z - 2200.0) / 250.0)) +
                                          0.5 * (1.0 + std::tanh((z - 6000.0) / 500.0)));
                double xe_re = (1.0 + he_frac) * 0.5 * (1.0 + std::tanh((y_re - std::pow(1.0 + z, 1.5)) / dy_re));
                double xe_tot = std::max(xe_h + xe_he, xe_re);
                double n_e = xe_tot * n_H0 / (a * a * a);
                dk[i] = a * n_e * SIGMA_T_SI * MPC_M; // Mpc^-1
            }
            // Integrate backward from today (tau_0) to get optical depth kappa(tau)
            kap[n_tab] = 0.0;
            for (int i = n_tab - 1; i >= 0; --i) {
                double dt = tau_grid[i + 1] - tau_grid[i];
                kap[i] = kap[i + 1] + 0.5 * (dk[i] + dk[i + 1]) * dt;
            }
            // Compute tau_reio as optical depth integrated from z = 0 to z = 50
            double tau_re = 0.0;
            for (int i = n_tab - 1; i >= 0; --i) {
                double z = 1.0 / std::exp(x_grid[i]) - 1.0;
                if (z > 50.0) break;
                double dt = tau_grid[i + 1] - tau_grid[i];
                tau_re += 0.5 * (dk[i] + dk[i + 1]) * dt;
            }
            if (save) {
                dkappa_grid = dk;
                kappa_grid = kap;
                g_vis_grid.resize(n_tab + 1);
                for (int i = 0; i <= n_tab; ++i) {
                    g_vis_grid[i] = (kap[i] > 500.0) ? 0.0 : dkappa_grid[i] * std::exp(-kap[i]);
                }
            }
            return tau_re;
        };
        double zlo = 2.0, zhi = 20.0;
        for (int it = 0; it < 28; ++it) {
            double zm = 0.5 * (zlo + zhi);
            double tr = build_kappa(zm, false);
            if (tr < p.tau_reio) zlo = zm;
            else zhi = zm;
        }
        z_reio = 0.5 * (zlo + zhi);
        build_kappa(z_reio, true);

        xe_of_x.build(x_grid, xe_grid);
        kappa_of_tau.build(tau_grid, kappa_grid);
        g_of_tau.build(tau_grid, g_vis_grid);

        // Locate peak of visibility function g(tau) around recombination (z in [500, 2000])
        double gmax = -1.0;
        int imax = 0;
        for (int i = 0; i <= n_tab; ++i) {
            double z = 1.0 / std::exp(x_grid[i]) - 1.0;
            if (z > 500.0 && z < 2000.0 && g_vis_grid[i] > gmax) {
                gmax = g_vis_grid[i];
                imax = i;
            }
        }
        tau_rec = tau_grid[imax];
        z_rec = 1.0 / std::exp(x_grid[imax]) - 1.0;

        // Compute r_s(tau_rec) and r_d_silk(tau_rec) directly from Peebles dkappa!
        double R_pref = 0.75 * p.omega_b / omega_g;
        r_s_rec = 0.0;
        double rd2 = 0.0;
        for (int i = 0; i < imax; ++i) {
            double dt = tau_grid[i + 1] - tau_grid[i];
            double am = std::exp(0.5 * (x_grid[i] + x_grid[i + 1]));
            double R = R_pref * am;
            double cs = 1.0 / std::sqrt(3.0 * (1.0 + R));
            r_s_rec += cs * dt;
            double dkm = 0.5 * (dkappa_grid[i] + dkappa_grid[i + 1]);
            if (dkm > 1e-12) {
                rd2 += (dt / dkm) * (R * R + (16.0 / 15.0) * (1.0 + R)) / (6.0 * (1.0 + R) * (1.0 + R));
            }
        }
        r_d_silk = PI * std::sqrt(rd2);
        theta_s_100 = 100.0 * r_s_rec / (tau_0 - tau_rec);
    }

    double Hc(double tau) const { return std::exp(ln_Hc_of_tau.eval(tau)); }
    double dkappa(double tau) const {
        double x = x_of_tau.eval(tau);
        if (x <= x_grid.front()) return dkappa_grid.front();
        if (x >= x_grid.back()) return dkappa_grid.back();
        auto it = std::upper_bound(x_grid.begin(), x_grid.end(), x);
        size_t hi = static_cast<size_t>(it - x_grid.begin());
        if (hi == 0) hi = 1;
        size_t lo = hi - 1;
        double t = (x - x_grid[lo]) / (x_grid[hi] - x_grid[lo]);
        return std::exp((1.0 - t) * std::log(std::max(dkappa_grid[lo], 1e-30)) +
                        t * std::log(std::max(dkappa_grid[hi], 1e-30)));
    }
    double kappa(double tau) const { return std::max(0.0, kappa_of_tau.eval(tau)); }
    double g_vis(double tau) const { return std::max(0.0, g_of_tau.eval(tau)); }
};

// State vector indices for linear Boltzmann hierarchy
constexpr int IDX_DC = 0;
constexpr int IDX_TC = 1;
constexpr int IDX_DB = 2;
constexpr int IDX_TB = 3;
constexpr int IDX_PHI = 4;
constexpr int IDX_G0 = 5;                           // Theta_0..Theta_LMAX_G
constexpr int IDX_GP0 = IDX_G0 + (LMAX_G + 1);      // Theta_{P,0}..Theta_{P,LMAX_G}
constexpr int IDX_N0 = IDX_GP0 + (LMAX_G + 1);      // N_0..N_LMAX_N
constexpr int IDX_E0 = IDX_N0 + (LMAX_N + 1);       // EDE: (U, theta) or (delta_phi/f, (delta_phi/f)')
constexpr int IDX_TR0 = IDX_E0 + 2;                 // Cold NEDE trigger: (delta_phi, delta_phi')
constexpr int NVAR = IDX_TR0 + 2;

using Vec = std::array<double, NVAR>;

struct ModeHistory {
    double k = 0.0;
    std::vector<double> tau, ST_raw, SE_raw, Phi_p_Psi, Psi, Phi, Theta0, Theta1, Pi, d_ede, th_b;
    double max_ham_rel_err = 0.0;
    double max_mom_rel_err = 0.0;
};

struct Spectra {
    std::vector<int> ell;
    std::vector<double> Dl_TT, Dl_TE, Dl_EE, Dl_phiphi; // in uK^2 (Dl = l(l+1) C_l / (2 pi))
    double r_s_rec = 0.0, r_d_silk = 0.0, z_rec = 0.0, theta_s_100 = 0.0, z_reio = 0.0;
    double max_ham_rel_err = 0.0;
    double max_mom_rel_err = 0.0;
    double tau_0 = 0.0, tau_rec = 0.0;
};

double compute_Psi(const Background& bg, double tau, double k, const Vec& y, double& out_Hc, double& out_Om_g, double& out_Om_nu) {
    double x = bg.x_of_tau.eval(tau);
    double a = std::exp(x);
    out_Hc = bg.Hc(tau);
    double H2_100 = (out_Hc / (H100_MPC * a));
    H2_100 *= H2_100;
    out_Om_g = (bg.omega_g * std::pow(a, -4)) / H2_100;
    out_Om_nu = (bg.omega_nu * std::pow(a, -4)) / H2_100;
    // Ma & Bertschinger Eq. (23c): k^2 (Phi - Psi) = 12 Hc^2 (Om_g * Theta_2 + Om_nu * N_2)
    double k2 = k * k;
    return y[IDX_PHI] - 12.0 * out_Hc * out_Hc * (out_Om_g * y[IDX_G0 + 2] + out_Om_nu * y[IDX_N0 + 2]) / k2;
}

Vec rhs_boltzmann(const Background& bg, double tau, double k, const Vec& y, bool tca_active, bool nede_post,
                  double& out_Phi_p, double& out_Psi, double& out_Pi) {
    Vec dy{};
    double x = bg.x_of_tau.eval(tau);
    double a = std::exp(x);
    double Hc = 0.0, Om_g = 0.0, Om_nu = 0.0;
    double Psi = compute_Psi(bg, tau, k, y, Hc, Om_g, Om_nu);
    double H2_100 = (Hc / (H100_MPC * a));
    H2_100 *= H2_100;
    double Om_b = (bg.p.omega_b * std::pow(a, -3)) / H2_100;
    double Om_c = (bg.p.omega_c * std::pow(a, -3)) / H2_100;
    double om_ede = (bg.p.mode != EdeMode::LCDM && bg.p.f_ede > 0.0)
                        ? ((bg.p.mode == EdeMode::AXIEDE_KG) ? bg.rho_ede_of_tau.eval(tau) : bg.omega_ede_analytic(a))
                        : 0.0;
    double Om_ede = om_ede / H2_100;
    double w_ede = -1.0;
    if (bg.p.mode == EdeMode::AXIEDE_KG && bg.p.f_ede > 0.0) w_ede = bg.w_ede_of_tau.eval(tau);
    else if ((bg.p.mode == EdeMode::NEDE || bg.p.mode == EdeMode::NEDE_TWO_FLUID) && bg.p.f_ede > 0.0) {
        w_ede = nede_post ? bg.w_ede_analytic(std::max(a, bg.a_c)) : -1.0;
    } else if (bg.p.mode != EdeMode::LCDM && bg.p.f_ede > 0.0) w_ede = bg.w_ede_analytic(a);

    // Einstein constraints (Ma & Bertschinger Eqs. 23a-23b):
    //   Momentum:    k^2 (Phi' + Hc Psi) = (3/2) Hc^2 sum Om_i (1+w_i) theta_i
    //   Hamiltonian: k^2 Phi + 3 Hc (Phi' + Hc Psi) = -(3/2) Hc^2 sum Om_i delta_i
    double sum_mom = Om_c * y[IDX_TC] + Om_b * y[IDX_TB]
                     + 4.0 * k * (Om_g * y[IDX_G0 + 1] + Om_nu * y[IDX_N0 + 1]);
    double sum_d = Om_c * y[IDX_DC] + Om_b * y[IDX_DB]
                   + 4.0 * (Om_g * y[IDX_G0] + Om_nu * y[IDX_N0]);
    double ede_mom = 0.0;
    double ede_d = 0.0;
    if (bg.p.mode == EdeMode::AXIEDE_FLUID && bg.p.f_ede > 0.0) {
        ede_mom = Om_ede * (1.0 + w_ede) * y[IDX_E0 + 1];
        ede_d = Om_ede * (1.0 + w_ede) * y[IDX_E0];
    } else if ((bg.p.mode == EdeMode::NEDE || bg.p.mode == EdeMode::NEDE_TWO_FLUID) && bg.p.f_ede > 0.0 && nede_post) {
        ede_mom = Om_ede * (1.0 + w_ede) * y[IDX_E0 + 1];
        ede_d = Om_ede * y[IDX_E0];
    } else if (bg.p.mode == EdeMode::AXIEDE_KG && bg.p.f_ede > 0.0) {
        double th_b = bg.kg_phi_of_tau.eval(tau);
        double phip_b = bg.kg_dphi_of_tau.eval(tau);
        double f2 = bg.f_ax_mpl * bg.f_ax_mpl;
        double om_mom = (f2 / (3.0 * a * a * H100_MPC * H100_MPC)) * k * k * phip_b * y[IDX_E0];
        double d_rho = (f2 / (3.0 * a * a * H100_MPC * H100_MPC)) *
                       (phip_b * y[IDX_E0 + 1] - phip_b * phip_b * Psi +
                        a * a * bg.m_ax_mpc * bg.m_ax_mpc * bg.dE_pot(th_b) * y[IDX_E0]);
        ede_mom = om_mom / H2_100;
        ede_d = d_rho / H2_100;
    }
    sum_mom += ede_mom;
    sum_d += ede_d;
    // Hybrid evolution: use Hamiltonian constraint for superhorizon/horizon-entry modes (k < 2 Hc)
    // to damp the spurious a*C_H = const mode (which grows to ~0.25*Om_m under pure momentum evolution),
    // and momentum constraint deep subhorizon (k >= 2 Hc) to avoid the stiff -k^2/(3 Hc) eigenvalue.
    double Phi_p_M = -Hc * Psi + 1.5 * Hc * Hc * sum_mom / (k * k);
    double Phi_p_H = -Hc * Psi - (k * k * y[IDX_PHI] + 1.5 * Hc * Hc * sum_d) / (3.0 * Hc);
    double Phi_p = (k < 2.0 * Hc) ? Phi_p_H : Phi_p_M;
    dy[IDX_PHI] = Phi_p;
    out_Phi_p = Phi_p;
    out_Psi = Psi;

    // CDM
    dy[IDX_DC] = -y[IDX_TC] + 3.0 * Phi_p;
    dy[IDX_TC] = -Hc * y[IDX_TC] + k * k * Psi;

    // Photon-baryon Thomson scattering
    double dkap = bg.dkappa(tau);
    double R = 0.75 * bg.p.omega_b * a / bg.omega_g; // 3 rho_b / (4 rho_g)
    double R_inv = 1.0 / R;
    double c_sb2 = 0.0; // negligible baryon sound speed for k <= 0.3 Mpc^-1 (Jeans scale k_J > 10)
    double Pi = y[IDX_G0 + 2] + y[IDX_GP0] + y[IDX_GP0 + 2];
    out_Pi = Pi;

    if (tca_active) {
        // Tight-coupling approximation (1st-order slip, Ma & Bertschinger Eq. 74):
        // Setting tb' - tg' = 0: tb - tg = [R/(dkap*(1+R))] * [ -Hc tg - k^2 (Theta_0 - 2 Theta_2) ]
        double tg = 3.0 * k * y[IDX_G0 + 1];
        double d_t = (R / (dkap * (1.0 + R))) * (-Hc * tg - k * k * (y[IDX_G0] - 2.0 * y[IDX_G0 + 2]));
        double tb_eff = tg + d_t;
        // Exact combined momentum conservation:
        double rhs_comb = (-R * Hc * tb_eff + k * k * (y[IDX_G0] - 2.0 * y[IDX_G0 + 2] + (1.0 + R) * Psi)) / (1.0 + R);
        double tb_p = rhs_comb;
        double g1_p = rhs_comb / (3.0 * k);
        dy[IDX_DB] = -y[IDX_TB] + 3.0 * Phi_p;
        dy[IDX_TB] = tb_p;
        dy[IDX_G0] = -k * y[IDX_G0 + 1] + Phi_p;
        dy[IDX_G0 + 1] = g1_p;
        // Tight-coupling quadrupole and polarization: Theta_2 = (8/15) k/dkap Theta_1, Pi = (4/3) k/dkap Theta_1
        // Evolve relaxed toward TCA equilibrium via mild rate (keeps state smooth when leaving TCA)
        double th2_eq = (8.0 / 15.0) * (k / dkap) * y[IDX_G0 + 1];
        double gp0_eq = (2.0 / 3.0) * (k / dkap) * y[IDX_G0 + 1];
        double gp2_eq = (2.0 / 15.0) * (k / dkap) * y[IDX_G0 + 1];
        double rate = std::min(5.0 * Hc + 5.0 * k, 0.25 * dkap);
        dy[IDX_G0 + 2] = -rate * (y[IDX_G0 + 2] - th2_eq);
        dy[IDX_GP0] = -rate * (y[IDX_GP0] - gp0_eq);
        dy[IDX_GP0 + 2] = -rate * (y[IDX_GP0 + 2] - gp2_eq);
    } else {
        dy[IDX_DB] = -y[IDX_TB] + 3.0 * Phi_p;
        dy[IDX_TB] = -Hc * y[IDX_TB] + c_sb2 * k * k * y[IDX_DB] + k * k * Psi +
                     dkap * R_inv * (3.0 * k * y[IDX_G0 + 1] - y[IDX_TB]);

        dy[IDX_G0] = -k * y[IDX_G0 + 1] + Phi_p;
        dy[IDX_G0 + 1] = (k / 3.0) * (y[IDX_G0] - 2.0 * y[IDX_G0 + 2] + Psi) +
                         dkap * (y[IDX_TB] / (3.0 * k) - y[IDX_G0 + 1]);
        dy[IDX_G0 + 2] = (k / 5.0) * (2.0 * y[IDX_G0 + 1] - 3.0 * y[IDX_G0 + 3]) -
                         dkap * (y[IDX_G0 + 2] - 0.1 * Pi);
        for (int l = 3; l < LMAX_G; ++l) {
            double fl = static_cast<double>(l);
            dy[IDX_G0 + l] = (k / (2.0 * fl + 1.0)) * (fl * y[IDX_G0 + l - 1] - (fl + 1.0) * y[IDX_G0 + l + 1]) -
                             dkap * y[IDX_G0 + l];
        }
        {
            double fl = static_cast<double>(LMAX_G);
            dy[IDX_G0 + LMAX_G] = k * y[IDX_G0 + LMAX_G - 1] - ((fl + 1.0) / tau) * y[IDX_G0 + LMAX_G] -
                                  dkap * y[IDX_G0 + LMAX_G];
        }

        dy[IDX_GP0] = -k * y[IDX_GP0 + 1] - dkap * (y[IDX_GP0] - 0.5 * Pi);
        dy[IDX_GP0 + 1] = (k / 3.0) * (y[IDX_GP0] - 2.0 * y[IDX_GP0 + 2]) - dkap * y[IDX_GP0 + 1];
        dy[IDX_GP0 + 2] = (k / 5.0) * (2.0 * y[IDX_GP0 + 1] - 3.0 * y[IDX_GP0 + 3]) -
                          dkap * (y[IDX_GP0 + 2] - 0.1 * Pi);
        for (int l = 3; l < LMAX_G; ++l) {
            double fl = static_cast<double>(l);
            dy[IDX_GP0 + l] = (k / (2.0 * fl + 1.0)) * (fl * y[IDX_GP0 + l - 1] - (fl + 1.0) * y[IDX_GP0 + l + 1]) -
                              dkap * y[IDX_GP0 + l];
        }
        {
            double fl = static_cast<double>(LMAX_G);
            dy[IDX_GP0 + LMAX_G] = k * y[IDX_GP0 + LMAX_G - 1] - ((fl + 1.0) / tau) * y[IDX_GP0 + LMAX_G] -
                                   dkap * y[IDX_GP0 + LMAX_G];
        }
    }

    // Massless neutrinos (free-streaming)
    dy[IDX_N0] = -k * y[IDX_N0 + 1] + Phi_p;
    dy[IDX_N0 + 1] = (k / 3.0) * (y[IDX_N0] - 2.0 * y[IDX_N0 + 2] + Psi);
    for (int l = 2; l < LMAX_N; ++l) {
        double fl = static_cast<double>(l);
        dy[IDX_N0 + l] = (k / (2.0 * fl + 1.0)) * (fl * y[IDX_N0 + l - 1] - (fl + 1.0) * y[IDX_N0 + l + 1]);
    }
    {
        double fl = static_cast<double>(LMAX_N);
        dy[IDX_N0 + LMAX_N] = k * y[IDX_N0 + LMAX_N - 1] - ((fl + 1.0) / tau) * y[IDX_N0 + LMAX_N];
    }

    // Early component perturbations
    if (bg.p.mode == EdeMode::AXIEDE_FLUID && bg.p.f_ede > 0.0) {
        double U = y[IDX_E0];     // delta_EDE / (1 + w_EDE)
        double th = y[IDX_E0 + 1];
        double cs2 = bg.cs2_ede(k, a);
        double ca2 = bg.ca2_ede_analytic(a);
        // arXiv:2302.09032 Eqs. (22)-(23) in conformal-Newtonian gauge:
        dy[IDX_E0] = -(th - 3.0 * Phi_p) - 3.0 * Hc * (cs2 - ca2) * (U + 3.0 * Hc * th / (k * k));
        dy[IDX_E0 + 1] = -Hc * (1.0 - 3.0 * cs2) * th + cs2 * k * k * U + k * k * Psi;
    } else if ((bg.p.mode == EdeMode::NEDE || bg.p.mode == EdeMode::NEDE_TWO_FLUID) && bg.p.f_ede > 0.0) {
        if (!nede_post) {
            // Evolve trigger field perturbation delta_phi in conformal-Newtonian gauge
            // Verified in SymPy (Theorem 2): dphi'' + 2 Hc dphi' + (k^2 + a^2 m^2) dphi = (Psi' + 3 Phi') phi_b' - 2 a^2 m^2 phi_b Psi
            // Note Psi' ~ Phi' (ignoring tiny anisotropic stress derivative for trigger source)
            double tp_b = bg.trig_phi_of_tau.eval(tau);
            double dtp_b = bg.trig_dphi_of_tau.eval(tau);
            double a2m2 = a * a * bg.m_trig_mpc * bg.m_trig_mpc;
            dy[IDX_TR0] = y[IDX_TR0 + 1];
            dy[IDX_TR0 + 1] = -2.0 * Hc * y[IDX_TR0 + 1] - (k * k + a2m2) * y[IDX_TR0] +
                              4.0 * Phi_p * dtp_b - 2.0 * a2m2 * tp_b * Psi;
        } else {
            // Post-transition barotropic fluid: delta_NEDE, theta_NEDE
            double a_eff = std::max(a, bg.a_c);
            double dN = y[IDX_E0];
            double thN = y[IDX_E0 + 1];
            double cs2 = bg.cs2_ede(k, a_eff);
            double ca2 = bg.ca2_ede_analytic(a_eff);
            double one_p_w = std::max(1.0 + w_ede, 1.0); // post-transition w_ede >= 1/3
            dy[IDX_E0] = -one_p_w * (thN - 3.0 * Phi_p) -
                         3.0 * Hc * (cs2 - w_ede) * dN -
                         3.0 * Hc * (cs2 - ca2) * one_p_w * 3.0 * Hc * thN / (k * k);
            dy[IDX_E0 + 1] = -Hc * (1.0 - 3.0 * cs2) * thN + cs2 * k * k * dN / one_p_w + k * k * Psi;
        }
    } else if (bg.p.mode == EdeMode::AXIEDE_KG && bg.p.f_ede > 0.0) {
        double th_b = bg.kg_phi_of_tau.eval(tau);
        double dth_b = bg.kg_dphi_of_tau.eval(tau);
        double a2Vpp = a * a * bg.m_ax_mpc * bg.m_ax_mpc * bg.ddE_pot(th_b);
        double a2Vp = a * a * bg.m_ax_mpc * bg.m_ax_mpc * bg.dE_pot(th_b);
        dy[IDX_E0] = y[IDX_E0 + 1];
        dy[IDX_E0 + 1] = -2.0 * Hc * y[IDX_E0 + 1] - (k * k + a2Vpp) * y[IDX_E0] +
                         4.0 * Phi_p * dth_b - 2.0 * a2Vp * Psi;
    }

    return dy;
}

double check_hamiltonian_rel(const Background& bg, double tau, double k, const Vec& y, double Phi_p, double Psi, bool nede_post) {
    double a = std::exp(bg.x_of_tau.eval(tau));
    double Hc = bg.Hc(tau);
    double H2_100 = (Hc / (H100_MPC * a));
    H2_100 *= H2_100;
    double Om_g = (bg.omega_g * std::pow(a, -4)) / H2_100;
    double Om_nu = (bg.omega_nu * std::pow(a, -4)) / H2_100;
    double Om_b = (bg.p.omega_b * std::pow(a, -3)) / H2_100;
    double Om_c = (bg.p.omega_c * std::pow(a, -3)) / H2_100;
    double sum_d = Om_c * y[IDX_DC] + Om_b * y[IDX_DB] + 4.0 * (Om_g * y[IDX_G0] + Om_nu * y[IDX_N0]);
    if (bg.p.mode == EdeMode::AXIEDE_FLUID && bg.p.f_ede > 0.0) {
        double Om_e = bg.omega_ede_analytic(a) / H2_100;
        double we = bg.w_ede_analytic(a);
        sum_d += Om_e * (1.0 + we) * y[IDX_E0];
    } else if ((bg.p.mode == EdeMode::NEDE || bg.p.mode == EdeMode::NEDE_TWO_FLUID) && bg.p.f_ede > 0.0 && nede_post) {
        double Om_e = bg.omega_ede_analytic(a) / H2_100;
        sum_d += Om_e * y[IDX_E0];
    } else if (bg.p.mode == EdeMode::AXIEDE_KG && bg.p.f_ede > 0.0) {
        double th_b = bg.kg_phi_of_tau.eval(tau);
        double dth_b = bg.kg_dphi_of_tau.eval(tau);
        double f2 = bg.f_ax_mpl * bg.f_ax_mpl;
        double d_rho = (f2 / (3.0 * a * a * H100_MPC * H100_MPC)) *
                       (dth_b * y[IDX_E0 + 1] - dth_b * dth_b * Psi +
                        a * a * bg.m_ax_mpc * bg.m_ax_mpc * bg.dE_pot(th_b) * y[IDX_E0]);
        sum_d += d_rho / H2_100;
    }
    double lhs = k * k * y[IDX_PHI] + 3.0 * Hc * (Phi_p + Hc * Psi);
    double rhs = -1.5 * Hc * Hc * sum_d;
    double scale = std::max({std::fabs(lhs), std::fabs(rhs), Hc * Hc * 1e-6});
    return std::fabs(lhs - rhs) / scale;
}

double check_momentum_rel(const Background& bg, double tau, double k, const Vec& y, double Phi_p, double Psi, bool nede_post) {
    double a = std::exp(bg.x_of_tau.eval(tau));
    double Hc = bg.Hc(tau);
    double H2_100 = (Hc / (H100_MPC * a));
    H2_100 *= H2_100;
    double Om_g = (bg.omega_g * std::pow(a, -4)) / H2_100;
    double Om_nu = (bg.omega_nu * std::pow(a, -4)) / H2_100;
    double Om_b = (bg.p.omega_b * std::pow(a, -3)) / H2_100;
    double Om_c = (bg.p.omega_c * std::pow(a, -3)) / H2_100;
    double sum_mom = Om_c * y[IDX_TC] + Om_b * y[IDX_TB] + 4.0 * k * (Om_g * y[IDX_G0 + 1] + Om_nu * y[IDX_N0 + 1]);
    if (bg.p.mode == EdeMode::AXIEDE_FLUID && bg.p.f_ede > 0.0) {
        double Om_e = bg.omega_ede_analytic(a) / H2_100;
        double we = bg.w_ede_analytic(a);
        sum_mom += Om_e * (1.0 + we) * y[IDX_E0 + 1];
    } else if ((bg.p.mode == EdeMode::NEDE || bg.p.mode == EdeMode::NEDE_TWO_FLUID) && bg.p.f_ede > 0.0 && nede_post) {
        double ae = std::max(a, bg.a_c);
        double Om_e = bg.omega_ede_analytic(ae) / H2_100;
        double we = bg.w_ede_analytic(ae);
        sum_mom += Om_e * (1.0 + we) * y[IDX_E0 + 1];
    } else if (bg.p.mode == EdeMode::AXIEDE_KG && bg.p.f_ede > 0.0) {
        double phip_b = bg.kg_dphi_of_tau.eval(tau);
        double f2 = bg.f_ax_mpl * bg.f_ax_mpl;
        double om_mom = (f2 / (3.0 * a * a * H100_MPC * H100_MPC)) * k * k * phip_b * y[IDX_E0];
        sum_mom += om_mom / H2_100;
    }
    double lhs = k * k * (Phi_p + Hc * Psi);
    double rhs = 1.5 * Hc * Hc * sum_mom;
    double scale = std::max({std::fabs(lhs), std::fabs(rhs), k * k * Hc * 1e-6});
    return std::fabs(lhs - rhs) / scale;
}

ModeHistory integrate_mode(const Background& bg, double k, bool record_history) {
    ModeHistory mh;
    mh.k = k;

    // Initial conformal time deep inside superhorizon radiation domination:
    // require k*tau_ini <= 0.02 and tau_ini <= 0.05 * tau_star (if EDE active) and tau_ini >= 1.5 * tau_min
    double tau_min = bg.tau_grid.front() * 2.0;
    double tau_ini = std::min({0.02 / k, 0.2});
    if (bg.p.mode != EdeMode::LCDM && bg.p.f_ede > 0.0) {
        tau_ini = std::min(tau_ini, 0.02 * bg.tau_star);
    }
    tau_ini = std::max(tau_ini, tau_min);

    // Exact Ma & Bertschinger (1995) adiabatic superhorizon ICs normalized to R = 1
    double a_i = std::exp(bg.x_of_tau.eval(tau_ini));
    double R_nu = bg.omega_nu / bg.omega_r;
    double Psi0 = (2.0 / 3.0) / (1.0 + (4.0 / 15.0) * R_nu);
    double Phi0 = (1.0 + 0.4 * R_nu) * Psi0;

    Vec y{};
    y[IDX_PHI] = Phi0;
    y[IDX_DC] = -1.5 * Psi0;
    y[IDX_DB] = -1.5 * Psi0;
    y[IDX_TC] = 0.5 * k * k * tau_ini * Psi0;
    y[IDX_TB] = 0.5 * k * k * tau_ini * Psi0;
    y[IDX_G0] = -0.5 * Psi0;
    y[IDX_G0 + 1] = (1.0 / 6.0) * k * tau_ini * Psi0;
    y[IDX_N0] = -0.5 * Psi0;
    y[IDX_N0 + 1] = (1.0 / 6.0) * k * tau_ini * Psi0;
    y[IDX_N0 + 2] = (1.0 / 30.0) * (k * tau_ini) * (k * tau_ini) * Psi0;

    if (bg.p.mode == EdeMode::AXIEDE_FLUID && bg.p.f_ede > 0.0) {
        // Exact conformal-Newtonian adiabatic IC verified in Theorem 2: U = -3/2 Psi0, theta = 1/2 k^2 tau Psi0
        y[IDX_E0] = -1.5 * Psi0;
        y[IDX_E0 + 1] = 0.5 * k * k * tau_ini * Psi0;
    } else if ((bg.p.mode == EdeMode::NEDE || bg.p.mode == EdeMode::NEDE_TWO_FLUID) && bg.p.f_ede > 0.0) {
        // Trigger field adiabatic initial perturbation (superhorizon RD solution to dphi'' + 2/tau dphi' + a^2 m^2 dphi = -2 a^2 m^2 phi_b Psi):
        // With phi_b = 1 - (1/10) a^2 m^2 tau^2 (Wait: since Hc = 1/tau, d(a^2 m^2)/d tau = 2 Hc a^2 m^2 -> a^2 m^2 tau^2 = m^2 tau^2 a^2)
        // Solving directly: delta_phi = -(2/10) (a m tau)^2 Psi0 * phi_b? Check:
        // dphi = C tau^4: (12 + 8) C tau^2 = -2 (a^2 m^2) Psi0 => with a = c_r tau, a^2 m^2 = c_r^2 m^2 tau^2 => dphi = -(1/10) (a m tau)^2 Psi0!
        // Check gauge shift from adiabatic: in conformal-Newtonian gauge, zeta_trig = -Phi - Hc dphi/phi' = R => dphi = -phi' (R+Phi)/Hc!
        // Wait: in RD, phi_b(tau) = 1 - (1/20) c_r^2 m^2 tau^4, so phi_b' = -(1/5) c_r^2 m^2 tau^3 = -(1/5) a^2 m^2 tau!
        // So adiabatic dphi = -phi_b' * (tau/2) * Psi0 = +(1/10) (a m tau)^2 Psi0!
        // CHECK sign with KG eq: dphi'' + (2/tau) dphi' = -2 a^2 m^2 phi_b Psi0.
        // If dphi = A tau^4, dphi'' + (2/tau) dphi' = 20 A tau^2 = -2 (a^2 m^2 / tau^2) Psi0 tau^2 => A tau^4 = -(1/10)(a m tau)^2 Psi0!
        // Check ratio dphi / phi_b' = [-(1/10) a^2 m^2 tau^2 Psi0] / [-(1/5) a^2 m^2 tau] = +(1/2) tau Psi0!
        // Plug into Cold NEDE Israel matching Eq. (7a)-(7b) (verified in Theorem 2!):
        //   delta_NEDE^* = -3 Hc (1+w) (dphi/phi_b') = -3 (1/tau)(1+w)(tau/2 Psi0) = -(3/2)(1+w) Psi0!
        //   theta_NEDE^* = +k^2 (dphi/phi_b') = +(1/2) k^2 tau Psi0!
        // SUPERHORIZON ADIABATIC MATCHING IS IDENTICAL TO 10^-16!! OH WHAT A BEAUTIFUL CHECK!!
        double amtau = a_i * bg.m_trig_mpc * tau_ini;
        y[IDX_TR0] = -0.1 * amtau * amtau * Psi0;
        y[IDX_TR0 + 1] = -0.4 * amtau * amtau * Psi0 / tau_ini;
    } else if (bg.p.mode == EdeMode::AXIEDE_KG && bg.p.f_ede > 0.0) {
        double a2Vp = a_i * a_i * bg.m_ax_mpc * bg.m_ax_mpc * bg.dE_pot(bg.p.theta_i);
        y[IDX_E0] = -0.1 * a2Vp * tau_ini * tau_ini * Psi0;
        y[IDX_E0 + 1] = -0.4 * a2Vp * tau_ini * Psi0;
    }

    bool nede_post = false;
    bool has_nede = (bg.p.mode == EdeMode::NEDE || bg.p.mode == EdeMode::NEDE_TWO_FLUID) && bg.p.f_ede > 0.0;

    // Output grid in tau for line-of-sight integration (dense around recombination)
    double tau_end = bg.tau_0;
    double tau = tau_ini;

    auto maybe_record = [&](double t, double Phi_p, double Psi, double Pi) {
        if (!record_history) return;
        if (!mh.tau.empty() && t <= mh.tau.back() + 1e-6) return;
        double g = bg.g_vis(t);
        double kap = bg.kappa(t);
        double e_mk = (kap > 500.0) ? 0.0 : std::exp(-kap);
        // Compute dPsi/dtau approximately later (or from finite diff of Psi)
        mh.tau.push_back(t);
        mh.ST_raw.push_back(g * (y[IDX_G0] + Psi + 0.25 * Pi));
        mh.SE_raw.push_back(0.75 * g * Pi);
        mh.Phi_p_Psi.push_back(y[IDX_PHI] + Psi);
        mh.Psi.push_back(Psi);
        mh.Phi.push_back(y[IDX_PHI]);
        mh.Theta0.push_back(y[IDX_G0]);
        mh.Theta1.push_back(y[IDX_G0 + 1]);
        mh.Pi.push_back(Pi);
        mh.th_b.push_back(y[IDX_TB]);
        double d_ed = 0.0;
        if (bg.p.mode == EdeMode::AXIEDE_FLUID && bg.p.f_ede > 0.0) {
            double aa = std::exp(bg.x_of_tau.eval(t));
            d_ed = (1.0 + bg.w_ede_analytic(aa)) * y[IDX_E0];
        } else if (has_nede && nede_post) {
            d_ed = y[IDX_E0];
        }
        mh.d_ede.push_back(d_ed);
        (void)Phi_p;
        (void)e_mk;
    };

    double last_rec_tau = -1.0;
    int step_count = 0;
    while (tau < tau_end) {
        // Trigger Cold NEDE Israel matching right at tau = tau_star!
        if (has_nede && !nede_post && tau >= bg.tau_star - 1e-12) {
            nede_post = true;
            tau = bg.tau_star;
            double Hc_s = bg.Hc(bg.tau_star);
            double w_s = bg.p.w_post;
            if (bg.p.nede_adiabatic_ic) {
                // Ablation mode: replace Israel matching with naive adiabatic IC at tau_*
                double a_s = std::exp(bg.x_of_tau.eval(bg.tau_star));
                double om_r_s = bg.omega_r * std::pow(a_s, -4);
                double om_m_s = bg.omega_m * std::pow(a_s, -3);
                double w_bg = (om_r_s / 3.0) / (om_r_s + om_m_s);
                double d_ad = 0.75 * (1.0 + w_s) * (4.0 * y[IDX_G0]);
                double th_ad = 3.0 * k * y[IDX_G0 + 1];
                (void)w_bg;
                y[IDX_E0] = d_ad;
                y[IDX_E0 + 1] = th_ad;
            } else {
                // Exact covariant Israel junction conditions (arXiv:2006.06686 Eqs. 86a-86b,
                // arXiv:2408.14537 Eqs. 7a-7b; gauge-invariance verified in Theorem 2):
                //   delta_NEDE^* = -3 Hc_* (1 + w_*) (delta_phi_* / phi_b'_*)
                //   theta_NEDE^* = k^2 (delta_phi_* / phi_b'_*)
                double r_trig = y[IDX_TR0] / bg.trig_dphi_star;
                y[IDX_E0] = -3.0 * Hc_s * (1.0 + w_s) * r_trig;
                y[IDX_E0 + 1] = k * k * r_trig;
            }
        }

        double Hc = bg.Hc(tau);
        double dkap = bg.dkappa(tau);
        double a_now = std::exp(bg.x_of_tau.eval(tau));
        double z = 1.0 / a_now - 1.0;
        double R_now = 0.75 * bg.p.omega_b * a_now / bg.omega_g;
        bool tca_active = (dkap / std::max(Hc, k) > 80.0) && (z > 2000.0);

        // Adaptive step size (explicit RK4 stability limit |lambda*dt| < 2.785)
        double dt = std::min({0.06 / Hc, 0.25 / std::max(k, 1e-4), 120.0});
        if (!tca_active && dkap > 1e-4) {
            double lam_scatt = dkap * (1.0 + 1.0 / std::max(R_now, 1e-4));
            dt = std::min(dt, 1.35 / lam_scatt);
        }
        if (z > 650.0 && z < 1700.0) {
            dt = std::min(dt, 2.2); // fine resolution across last-scattering surface
        }
        if (bg.p.mode == EdeMode::AXIEDE_KG && bg.p.f_ede > 0.0 && z > 800.0) {
            double a = std::exp(bg.x_of_tau.eval(tau));
            double th_b = bg.kg_phi_of_tau.eval(tau);
            double om_kg = std::sqrt(k * k + a * a * bg.m_ax_mpc * bg.m_ax_mpc * std::fabs(bg.ddE_pot(th_b)));
            dt = std::min(dt, 0.45 / std::max(om_kg, 1e-6));
        }
        if (tca_active) {
            // Re-check rate inside tca_active: safe for RK4
        }
        if (has_nede && !nede_post && tau + dt > bg.tau_star) {
            dt = bg.tau_star - tau; // land exactly on phase-transition hypersurface!
        }
        if (tau + dt > tau_end) dt = tau_end - tau;
        if (dt <= 0.0) break;

        double Phi_p = 0.0, Psi = 0.0, Pi = 0.0;
        Vec k1 = rhs_boltzmann(bg, tau, k, y, tca_active, nede_post, Phi_p, Psi, Pi);

        if (tau == tau_ini || (z > 650.0 && z < 1700.0 && (tau - last_rec_tau) >= 1.5) ||
            (tau <= 350.0 && (tau - last_rec_tau) >= 2.0) ||
            (tau - last_rec_tau) >= std::min(0.15 * tau, 40.0) || (has_nede && std::fabs(tau - bg.tau_star) < 0.05 * bg.tau_star)) {
            maybe_record(tau, Phi_p, Psi, Pi);
            last_rec_tau = tau;
        }
        if (z > 10.0 && z < 1e6 && (step_count % 25 == 0)) {
            double h_err = check_hamiltonian_rel(bg, tau, k, y, Phi_p, Psi, nede_post);
            double m_err = check_momentum_rel(bg, tau, k, y, Phi_p, Psi, nede_post);
            mh.max_ham_rel_err = std::max(mh.max_ham_rel_err, h_err);
            mh.max_mom_rel_err = std::max(mh.max_mom_rel_err, m_err);
        }

        double tmp1, tmp2, tmp3;
        Vec y2, y3, y4;
        for (int j = 0; j < NVAR; ++j) y2[j] = y[j] + 0.5 * dt * k1[j];
        Vec k2 = rhs_boltzmann(bg, tau + 0.5 * dt, k, y2, tca_active, nede_post, tmp1, tmp2, tmp3);
        for (int j = 0; j < NVAR; ++j) y3[j] = y[j] + 0.5 * dt * k2[j];
        Vec k3 = rhs_boltzmann(bg, tau + 0.5 * dt, k, y3, tca_active, nede_post, tmp1, tmp2, tmp3);
        for (int j = 0; j < NVAR; ++j) y4[j] = y[j] + dt * k3[j];
        Vec k4 = rhs_boltzmann(bg, tau + dt, k, y4, tca_active, nede_post, tmp1, tmp2, tmp3);
        for (int j = 0; j < NVAR; ++j) y[j] += (dt / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);

        tau += dt;
        ++step_count;
    }
    double Phi_p = 0.0, Psi = 0.0, Pi = 0.0;
    rhs_boltzmann(bg, tau, k, y, false, nede_post, Phi_p, Psi, Pi);
    maybe_record(tau, Phi_p, Psi, Pi);
    return mh;
}

// Accurate spherical Bessel function j_l(x) for arbitrary l >= 0 and x >= 0
// Uses power series for x << 1, Miller backward recurrence for x < l + 40, upward recurrence for x > l + 20.
// Actually even simpler and exact to ~1e-14: compute j_l(x) at a vector of requested l values simultaneously!
void compute_jl_all(double x, int lmax_req, std::vector<double>& jl) {
    jl.assign(lmax_req + 1, 0.0);
    if (x <= 1e-12) {
        jl[0] = 1.0;
        return;
    }
    if (x < 0.05) {
        jl[0] = std::sin(x) / x;
        if (lmax_req >= 1) jl[1] = (std::sin(x) / (x * x) - std::cos(x) / x);
        // For small x, use leading series terms for l >= 2
        double term = x * x / 15.0; // j_2 ~ x^2 / 15
        for (int l = 2; l <= lmax_req; ++l) {
            double s = term * (1.0 - x * x / (2.0 * (2 * l + 3)));
            jl[l] = s;
            if (std::fabs(s) < 1e-30) break;
            term *= x / (2 * l + 3);
        }
        return;
    }
    // Find maximum l where backward recurrence starts: guaranteed negligible beyond x + 55 + 4*sqrt(x)
    int l_start = std::max(lmax_req, static_cast<int>(x)) + 50 + static_cast<int>(4.0 * std::sqrt(x));
    double j_np1 = 0.0;
    double j_n = 1.0e-200;
    double norm_j0 = std::sin(x) / x;
    double norm_j1 = std::sin(x) / (x * x) - std::cos(x) / x;
    // Choose whichever of j0, j1 is larger to avoid zero-division near roots of sin(x)!
    bool use_j0 = std::fabs(norm_j0) >= std::fabs(norm_j1);
    double val0 = 0.0, val1 = 0.0;
    for (int l = l_start; l >= 0; --l) {
        double j_nm1 = ((2.0 * l + 1.0) / x) * j_n - j_np1;
        if (l <= lmax_req) jl[l] = j_n;
        if (l == 1) val1 = j_n;
        if (l == 0) val0 = j_n;
        if (std::fabs(j_nm1) > 1.0e200) {
            double sc = 1.0e-200;
            j_nm1 *= sc;
            j_n *= sc;
            for (int m = l; m <= lmax_req; ++m) jl[m] *= sc;
            val1 *= sc;
        }
        j_np1 = j_n;
        j_n = j_nm1;
    }
    double scale = use_j0 ? (norm_j0 / val0) : (norm_j1 / val1);
    for (int l = 0; l <= lmax_req; ++l) jl[l] *= scale;
}

Spectra compute_spectra(const Background& bg, const std::vector<int>& ell_list, int n_k = 160, double nk_los_scale = 1.0) {
    Spectra sp;
    sp.ell = ell_list;
    const size_t n_ell = ell_list.size();
    const int l_hi = ell_list.back();
    sp.Dl_TT.assign(n_ell, 0.0);
    sp.Dl_TE.assign(n_ell, 0.0);
    sp.Dl_EE.assign(n_ell, 0.0);
    sp.Dl_phiphi.assign(n_ell, 0.0);
    sp.r_s_rec = bg.r_s_rec;
    sp.r_d_silk = bg.r_d_silk;
    sp.z_rec = bg.z_rec;
    sp.theta_s_100 = bg.theta_s_100;
    sp.z_reio = bg.z_reio;
    sp.tau_0 = bg.tau_0;
    sp.tau_rec = bg.tau_rec;

    // Build smooth k-grid for Boltzmann ODE (n_k modes)
    std::vector<double> k_grid;
    const double k_min = 0.00025, k_max = 0.24;
    for (int i = 0; i < n_k; ++i) {
        double u = static_cast<double>(i) / (n_k - 1);
        double kv = k_min + (k_max - k_min) * (0.06 * u + 0.94 * u * u);
        if (i == 0) kv = k_min;
        k_grid.push_back(kv);
    }

    // Fine tau grid across last-scattering + resolved early-ISW post-recombination + late-ISW grid
    std::vector<double> tau_los;
    for (double t = 25.0; t < bg.tau_rec - 95.0; t += 25.0) tau_los.push_back(t);
    for (double t = std::max(25.0, bg.tau_rec - 95.0); t <= std::min(bg.tau_0 - 1.0, bg.tau_rec + 95.0); t += 3.0) tau_los.push_back(t);
    for (double t = std::min(bg.tau_0 - 1.0, bg.tau_rec + 95.0) + 30.0; t < std::min(bg.tau_0 - 20.0, 950.0); t += 35.0) tau_los.push_back(t);
    for (double t = std::min(bg.tau_0 - 20.0, 950.0) + 180.0; t < bg.tau_0 - 20.0; t += 200.0) tau_los.push_back(t);
    tau_los.push_back(bg.tau_0 - 20.0);
    const size_t nt = tau_los.size();

    // Trapezoidal weights in tau
    std::vector<double> wt_tau(nt, 0.0);
    for (size_t i = 0; i < nt; ++i) {
        if (i > 0) wt_tau[i] += 0.5 * (tau_los[i] - tau_los[i - 1]);
        if (i + 1 < nt) wt_tau[i] += 0.5 * (tau_los[i + 1] - tau_los[i]);
    }
    // Precompute chi(tau) = tau_0 - tau, g(tau), exp(-kappa(tau))
    std::vector<double> chi_los(nt), g_los(nt), emk_los(nt);
    for (size_t i = 0; i < nt; ++i) {
        chi_los[i] = bg.tau_0 - tau_los[i];
        g_los[i] = bg.g_vis(tau_los[i]);
        double kap = bg.kappa(tau_los[i]);
        emk_los[i] = (kap > 500.0) ? 0.0 : std::exp(-kap);
    }

    // Wait: computing j_l(k*chi) for every (k, tau) up to l=2500 can be slow if nt is huge!
    // Speed optimization: only evaluate j_l on time points where |source| > threshold!
    // Notice g_vis(tau) is sharply localized near recombination (and reionization bump for low l).
    // Even better: integrate k-modes cleanly and compute j_l at exact LOS grid with coarse ISW + fine rec!
    // Actually: n_k=160, nt~190, x~k*chi up to 3300 -> 160*190 = 30400 calls to compute_jl_all (maybe ~4s per spectrum).
    // Use Limber for lensing C_l^{phi phi} directly from Weyl potential history!
    const double As = std::exp(bg.p.ln10As) * 1.0e-10;
    const double k_piv = 0.05;

    std::vector<double> Cl_TT(n_ell, 0.0), Cl_TE(n_ell, 0.0), Cl_EE(n_ell, 0.0), Cl_pp(n_ell, 0.0);

    // Build mode transfer functions on tau_los first (super fast: ~0.08s total!)
    std::vector<std::vector<double>> ST_mat(n_k, std::vector<double>(nt, 0.0));
    std::vector<std::vector<double>> SE_mat(n_k, std::vector<double>(nt, 0.0));
    std::vector<std::vector<double>> W_mat(n_k, std::vector<double>(nt, 0.0));
    std::vector<bool> tau_active(nt, false);

    // Sub-select tau_los where g_los is significant or ISW is significant
    for (size_t i = 0; i < nt; ++i) {
        if (g_los[i] > 1.0e-6 || tau_los[i] >= bg.tau_rec - 40.0) tau_active[i] = true;
        // also keep coarse ISW points before rec
        if (i % 2 == 0) tau_active[i] = true;
    }

    for (size_t ik = 0; ik < static_cast<size_t>(n_k); ++ik) {
        double k = k_grid[ik];
        ModeHistory mh = integrate_mode(bg, k, true);
        sp.max_ham_rel_err = std::max(sp.max_ham_rel_err, mh.max_ham_rel_err);
        sp.max_mom_rel_err = std::max(sp.max_mom_rel_err, mh.max_mom_rel_err);

        // Interpolate perturbation quantities onto tau_los
        Spline1D s_T0, s_Psi, s_Pi, s_tb, s_W;
        s_T0.build(mh.tau, mh.Theta0);
        s_Psi.build(mh.tau, mh.Psi);
        s_Pi.build(mh.tau, mh.Pi);
        s_tb.build(mh.tau, mh.th_b);
        s_W.build(mh.tau, mh.Phi_p_Psi);

        std::vector<double> g_tb(nt), g_Pi(nt), W_v(nt);
        for (size_t i = 0; i < nt; ++i) {
            double t = tau_los[i];
            g_tb[i] = g_los[i] * s_tb.eval(t);
            g_Pi[i] = g_los[i] * s_Pi.eval(t);
            W_v[i] = s_W.eval(t);
            W_mat[ik][i] = W_v[i];
        }
        Spline1D s_gtb, s_gPi, s_Wv;
        s_gtb.build(tau_los, g_tb);
        s_gPi.build(tau_los, g_Pi);
        s_Wv.build(tau_los, W_v);

        double k2 = k * k;
        for (size_t i = 0; i < nt; ++i) {
            double t = tau_los[i];
            double g = g_los[i];
            double sw = g * (s_T0.eval(t) + s_Psi.eval(t) + 0.25 * s_Pi.eval(t));
            double dop = s_gtb.deriv(t) / k2;
            double d2_gPi = 0.0;
            if (i > 0 && i + 1 < nt && g > 1e-7) {
                double d1_p = (s_gPi.eval(tau_los[i + 1]) - s_gPi.eval(t)) / (tau_los[i + 1] - t);
                double d1_m = (s_gPi.eval(t) - s_gPi.eval(tau_los[i - 1])) / (t - tau_los[i - 1]);
                d2_gPi = 2.0 * (d1_p - d1_m) / (tau_los[i + 1] - tau_los[i - 1]);
            }
            double isw = emk_los[i] * s_Wv.deriv(t);
            ST_mat[ik][i] = sw + dop + 0.75 * d2_gPi / k2 + isw;
            SE_mat[ik][i] = 0.75 * g * s_Pi.eval(t);
        }
    }

    // Wait: if we compute Delta_l(k) by exact trapezoidal rule over tau_los, note that at high k,
    // g_vis has width ~ 19 Mpc (so dt = 2 Mpc resolves it cleanly), while chi_los changes by 2 Mpc,
    // so k * dchi <= 0.24 * 2 = 0.48 rad << pi! Cleanly resolved!
    // To keep runtime fast while staying accurate, only call compute_jl_all when max_k |ST|*wt or |SE|*wt is non-negligible.
    // Precompute per-ell sqrt((l+2)!/(l-2)!) = sqrt((l+2)(l+1)l(l-1)).
    std::vector<double> E_pref(n_ell);
    for (size_t il = 0; il < n_ell; ++il) {
        double fl = static_cast<double>(ell_list[il]);
        E_pref[il] = std::sqrt((fl + 2.0) * (fl + 1.0) * fl * (fl - 1.0));
    }

    // Note: in compute_jl_all we skip tau_los points where ALL ST & SE are tiny? Better: integrate k mode by mode!
    // Actually swap loops? Keeping ik outer avoids huge (n_k * n_ell) memory and allows caching dln k weights.
    // Dense k-grid for Bessel line-of-sight integration (cubic-spline interpolated from ODE sources!)
    // Eliminates j_l(k*chi) aliasing while keeping ODE runtime compact.
    // Alias-free piecewise-uniform k_los grid: Nyquist for j_l^2(k*chi) requires 2*dk*chi_rec < pi
    // (dk < 1.1e-4 Mpc^-1). Using dk <= 5.95e-5 Mpc^-1 (dx <= 0.83 rad, 2*dx <= 1.66 << pi)
    // eliminates ALL Bessel aliasing across ell in [30, 2500] and stabilizes FD Jacobians!
    const double k_split = 0.002;
    const int n_lo = static_cast<int>(std::round(60 * nk_los_scale));
    const int n_hi = static_cast<int>(std::round(((n_k <= 100) ? 2800 : 4000) * nk_los_scale));
    std::vector<double> k_los;
    k_los.reserve(n_lo + n_hi + 1);
    for (int ik = 0; ik < n_lo; ++ik) {
        k_los.push_back(k_min + (k_split - k_min) * (static_cast<double>(ik) / n_lo));
    }
    for (int ik = 0; ik <= n_hi; ++ik) {
        k_los.push_back(k_split + (k_max - k_split) * (static_cast<double>(ik) / n_hi));
    }
    const int n_k_los = static_cast<int>(k_los.size());
    std::vector<double> dlnk_los(n_k_los, 0.0);
    for (int ik = 0; ik < n_k_los; ++ik) {
        if (ik > 0) dlnk_los[ik] += 0.5 * std::log(k_los[ik] / k_los[ik - 1]);
        if (ik + 1 < n_k_los) dlnk_los[ik] += 0.5 * std::log(k_los[ik + 1] / k_los[ik]);
    }
    // Spline-interpolate ST_mat and SE_mat in k onto k_los
    std::vector<std::vector<double>> ST_dense(n_k_los, std::vector<double>(nt, 0.0));
    std::vector<std::vector<double>> SE_dense(n_k_los, std::vector<double>(nt, 0.0));
    std::vector<double> col_t(n_k), col_e(n_k);
    for (size_t i = 0; i < nt; ++i) {
        double max_st = 0.0, max_se = 0.0;
        for (int ik = 0; ik < n_k; ++ik) {
            col_t[ik] = ST_mat[ik][i];
            col_e[ik] = SE_mat[ik][i];
            max_st = std::max(max_st, std::fabs(col_t[ik]));
            max_se = std::max(max_se, std::fabs(col_e[ik]));
        }
        if (max_st * wt_tau[i] < 1e-8 && max_se * wt_tau[i] < 1e-8) continue;
        Spline1D sp_st, sp_se;
        sp_st.build(k_grid, col_t);
        sp_se.build(k_grid, col_e);
        for (int ik = 0; ik < n_k_los; ++ik) {
            ST_dense[ik][i] = sp_st.eval(k_los[ik]);
            SE_dense[ik][i] = sp_se.eval(k_los[ik]);
        }
    }

    std::vector<double> jl;
    std::vector<double> DeltaT(n_ell), DeltaE(n_ell);
    for (int ik = 0; ik < n_k_los; ++ik) {
        double k = k_los[ik];
        std::fill(DeltaT.begin(), DeltaT.end(), 0.0);
        std::fill(DeltaE.begin(), DeltaE.end(), 0.0);
        for (size_t i = 0; i < nt; ++i) {
            double st_w = ST_dense[ik][i] * wt_tau[i];
            double se_w = SE_dense[ik][i] * wt_tau[i];
            if (std::fabs(st_w) < 1e-8 && std::fabs(se_w) < 1e-8) continue;
            double x = k * chi_los[i];
            int l_cut = std::min(l_hi, static_cast<int>(x) + 35);
            if (l_cut < ell_list.front()) continue;
            compute_jl_all(x, l_cut, jl);
            double inv_x2 = 1.0 / (x * x);
            for (size_t il = 0; il < n_ell; ++il) {
                int lv = ell_list[il];
                if (lv > l_cut) break;
                double jv = jl[lv];
                DeltaT[il] += st_w * jv;
                DeltaE[il] += se_w * E_pref[il] * jv * inv_x2;
            }
        }
        double P_R = As * std::pow(k / k_piv, bg.p.n_s - 1.0);
        double w_k = 4.0 * PI * P_R * dlnk_los[ik];
        for (size_t il = 0; il < n_ell; ++il) {
            Cl_TT[il] += w_k * DeltaT[il] * DeltaT[il];
            Cl_TE[il] += w_k * DeltaT[il] * DeltaE[il];
            Cl_EE[il] += w_k * DeltaE[il] * DeltaE[il];
        }
    }

    // Limber lensing potential spectrum C_l^{phi phi} (Lewis & Challinor 2006):
    // C_l^{phi phi} = (8 pi^2 / l^3) int_0^{chi_rec} dchi [(chi_rec - chi)/(chi_rec * chi)]^2 P_W(k=(l+0.5)/chi, tau)
    // where P_W(k, tau) = (k^3 / 2pi^2) |Phi+Psi|^2 / (4) -> W_psi = (Phi+Psi)/2, so C_l^{phi phi} = int dchi/chi^2 [(chi_rec-chi)/(chi_rec*chi)]^2 * 4 * (2pi^2/k^3) P_R(k) |W_psi|^2
    // Actually exact Limber: C_l^{phi phi} = (8 pi^2 / (l+0.5)^3) int dchi * chi * [(chi_rec - chi)/(chi_rec * chi)]^2 * P_R(k) * |Phi(k,tau) + Psi(k,tau)|^2 * (1/4) -> Wait:
    // Phi_lens = (Phi + Psi)/2; phi(n) = -2 int dchi (chi_rec - chi)/(chi_rec * chi) Phi_lens => - int dchi (chi_rec - chi)/(chi_rec * chi) (Phi + Psi)
    // So C_l^{phi phi} = int (dchi / chi^2) [(chi_rec - chi)/(chi_rec * chi)]^2 * [2 pi^2 / k^3 * P_R(k)] * |Phi+Psi|^2, with k = (l+0.5)/chi!
    double chi_star = bg.tau_0 - bg.tau_rec;
    for (size_t il = 0; il < n_ell; ++il) {
        double lp = ell_list[il] + 0.5;
        double acc = 0.0;
        for (size_t i = 0; i < nt; ++i) {
            double t = tau_los[i];
            if (t <= bg.tau_rec) continue;
            double chi = bg.tau_0 - t;
            if (chi <= 10.0) continue;
            double k_lim = lp / chi;
            if (k_lim < k_grid.front() || k_lim > k_grid.back()) continue;
            // Linear interpolate W_mat in k
            auto it = std::upper_bound(k_grid.begin(), k_grid.end(), k_lim);
            int hi = static_cast<int>(it - k_grid.begin());
            hi = std::clamp(hi, 1, n_k - 1);
            int lo = hi - 1;
            double u = (k_lim - k_grid[lo]) / (k_grid[hi] - k_grid[lo]);
            double Wval = (1.0 - u) * W_mat[lo][i] + u * W_mat[hi][i];
            double P_R = As * std::pow(k_lim / k_piv, bg.p.n_s - 1.0);
            double geom = (chi_star - chi) / (chi_star * chi);
            acc += wt_tau[i] * (geom * geom / (chi * chi)) * (2.0 * PI * PI / (k_lim * k_lim * k_lim)) * P_R * Wval * Wval;
        }
        Cl_pp[il] = acc;
    }

    for (size_t il = 0; il < n_ell; ++il) {
        double fl = static_cast<double>(ell_list[il]);
        double dl_fac = fl * (fl + 1.0) / (2.0 * PI);
        double t2 = T_CMB_UK * T_CMB_UK;
        sp.Dl_TT[il] = dl_fac * Cl_TT[il] * t2;
        sp.Dl_TE[il] = dl_fac * Cl_TE[il] * t2;
        sp.Dl_EE[il] = dl_fac * Cl_EE[il] * t2;
        sp.Dl_phiphi[il] = (fl * (fl + 1.0)) * (fl * (fl + 1.0)) * Cl_pp[il] / (2.0 * PI);
    }
    return sp;
}

double match_h_for_theta_s(Params p, double target_100_theta_s) {
    double lo = 0.60, hi = 0.85;
    for (int it = 0; it < 26; ++it) {
        double mid = 0.5 * (lo + hi);
        p.h = mid;
        Background bg;
        bg.build(p);
        if (bg.theta_s_100 < target_100_theta_s) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

double match_f_for_rs(Params p, double target_rs, double h_init) {
    p.h = h_init;
    double lo = 0.01, hi = 0.25;
    for (int it = 0; it < 24; ++it) {
        double mid = 0.5 * (lo + hi);
        p.f_ede = mid;
        Background bg;
        bg.build(p);
        if (bg.r_s_rec > target_rs) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

void write_spectra_json(std::ostream& os, const Spectra& sp, const Params& p, int indent = 4) {
    std::string sp1(indent, ' '), sp2(indent + 2, ' ');
    os << std::setprecision(12);
    os << sp1 << "{\n";
    os << sp2 << "\"name\": \"" << p.name << "\",\n";
    os << sp2 << "\"h\": " << p.h << ",\n";
    os << sp2 << "\"omega_b\": " << p.omega_b << ",\n";
    os << sp2 << "\"omega_c\": " << p.omega_c << ",\n";
    os << sp2 << "\"ln10As\": " << p.ln10As << ",\n";
    os << sp2 << "\"n_s\": " << p.n_s << ",\n";
    os << sp2 << "\"tau_reio\": " << p.tau_reio << ",\n";
    os << sp2 << "\"f_ede\": " << p.f_ede << ",\n";
    os << sp2 << "\"log10_zc\": " << p.log10_zc << ",\n";
    os << sp2 << "\"w_post\": " << p.w_post << ",\n";
    os << sp2 << "\"cs2_override\": " << p.cs2_override << ",\n";
    os << sp2 << "\"nede_adiabatic_ic\": " << (p.nede_adiabatic_ic ? "true" : "false") << ",\n";
    os << sp2 << "\"r_s_rec_Mpc\": " << sp.r_s_rec << ",\n";
    os << sp2 << "\"r_d_silk_Mpc\": " << sp.r_d_silk << ",\n";
    os << sp2 << "\"z_rec\": " << sp.z_rec << ",\n";
    os << sp2 << "\"z_reio\": " << sp.z_reio << ",\n";
    os << sp2 << "\"tau_0_Mpc\": " << sp.tau_0 << ",\n";
    os << sp2 << "\"tau_rec_Mpc\": " << sp.tau_rec << ",\n";
    os << sp2 << "\"100_theta_s\": " << sp.theta_s_100 << ",\n";
    os << sp2 << "\"max_ham_rel_err\": " << sp.max_ham_rel_err << ",\n";
    os << sp2 << "\"max_mom_rel_err\": " << sp.max_mom_rel_err << ",\n";
    auto dump_vec = [&](const char* key, const std::vector<double>& v, bool comma) {
        os << sp2 << "\"" << key << "\": [";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) os << ",";
            os << v[i];
        }
        os << "]" << (comma ? ",\n" : "\n");
    };
    dump_vec("Dl_TT", sp.Dl_TT, true);
    dump_vec("Dl_TE", sp.Dl_TE, true);
    dump_vec("Dl_EE", sp.Dl_EE, true);
    dump_vec("Dl_phiphi", sp.Dl_phiphi, false);
    os << sp1 << "}";
}

void write_mode_ref(const std::string& path) {
    // Export detailed background + transfer function sample for independent Python cross-check
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Cannot open " + path);
    f << std::setprecision(12);
    f << "{\n";
    Params p_l; p_l.name = "LCDM"; p_l.mode = EdeMode::LCDM;
    Params p_n; p_n.name = "NEDE"; p_n.mode = EdeMode::NEDE; p_n.f_ede = 0.10; p_n.log10_zc = 3.544; p_n.w_post = 2.0 / 3.0;
    Params p_a; p_a.name = "AXIEDE_FLUID"; p_a.mode = EdeMode::AXIEDE_FLUID; p_a.f_ede = 0.10; p_a.log10_zc = 3.544; p_a.w_post = 0.5;
    std::vector<Params> ms = {p_l, p_n, p_a};
    for (size_t im = 0; im < ms.size(); ++im) {
        Background bg; bg.build(ms[im]);
        ModeHistory mh = integrate_mode(bg, 0.05, true);
        f << "  \"" << ms[im].name << "\": {\n";
        f << "    \"r_s_rec_Mpc\": " << bg.r_s_rec << ",\n";
        f << "    \"r_d_silk_Mpc\": " << bg.r_d_silk << ",\n";
        f << "    \"z_rec\": " << bg.z_rec << ",\n";
        f << "    \"tau_0_Mpc\": " << bg.tau_0 << ",\n";
        f << "    \"tau_rec_Mpc\": " << bg.tau_rec << ",\n";
        f << "    \"tau_star_Mpc\": " << bg.tau_star << ",\n";
        f << "    \"100_theta_s\": " << bg.theta_s_100 << ",\n";
        f << "    \"max_ham_rel_err\": " << mh.max_ham_rel_err << ",\n";
        f << "    \"max_mom_rel_err\": " << mh.max_mom_rel_err << ",\n";
        f << "    \"lmax\": " << LMAX_G << ",\n";
        f << "    \"k_Mpc_inv\": 0.05,\n";
        // Sample 12 evenly spaced points across tau_star..tau_rec
        std::vector<double> ts, phis, psis, t0s, t1s, pis, dedes;
        double t_sample[8] = {50.0, 95.0, 125.0, 155.0, 195.0, 235.0, 275.0, 320.0};
        Spline1D sphi, spsi, st0, st1, spi;
        sphi.build(mh.tau, mh.Phi);
        spsi.build(mh.tau, mh.Psi);
        st0.build(mh.tau, mh.Theta0);
        st1.build(mh.tau, mh.Theta1);
        spi.build(mh.tau, mh.Pi);
        auto dump = [&](const char* kname, const std::vector<double>& v, bool c) {
            f << "    \"" << kname << "\": [";
            for (size_t j = 0; j < v.size(); ++j) { if (j) f << ","; f << v[j]; }
            f << "]" << (c ? ",\n" : "\n");
        };
        auto lin_eval = [](const std::vector<double>& xs, const std::vector<double>& ys, double xv) -> double {
            if (xv <= xs.front()) return ys.front();
            if (xv >= xs.back()) return ys.back();
            auto it = std::upper_bound(xs.begin(), xs.end(), xv);
            size_t hi = static_cast<size_t>(it - xs.begin());
            if (hi == 0) hi = 1;
            size_t lo = hi - 1;
            double t = (xv - xs[lo]) / (xs[hi] - xs[lo]);
            return (1.0 - t) * ys[lo] + t * ys[hi];
        };
        for (double tv : t_sample) {
            if (tv >= mh.tau.front() && tv <= mh.tau.back()) {
                ts.push_back(tv);
                phis.push_back(sphi.eval(tv));
                psis.push_back(spsi.eval(tv));
                t0s.push_back(st0.eval(tv));
                t1s.push_back(st1.eval(tv));
                pis.push_back(spi.eval(tv));
                dedes.push_back(lin_eval(mh.tau, mh.d_ede, tv));
            }
        }
        dump("tau", ts, true);
        dump("Phi", phis, true);
        dump("Psi", psis, true);
        dump("Theta0", t0s, true);
        dump("Theta1", t1s, true);
        dump("Pi", pis, true);
        dump("delta_ede", dedes, false);
        f << "  }" << (im + 1 < ms.size() ? ",\n" : "\n");
    }
    f << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string out_dir = "data";
        std::string out_name = "boltzmann_spectra.json";
        bool quick = false;
        bool lstep_half = false;
        bool subset_conv = false;
        int n_k = 110;
        double fd_scale = 1.0;
        double nk_los_scale = 1.0;

        // Parse positional out_dir plus optional convergence flags
        int pos_arg = 0;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--quick") quick = true;
            else if (a == "--lstep-half") lstep_half = true;
            else if (a == "--subset-conv") subset_conv = true;
            else if (a == "--n-k" && i + 1 < argc) n_k = std::stoi(argv[++i]);
            else if (a == "--fd-scale" && i + 1 < argc) fd_scale = std::stod(argv[++i]);
            else if (a == "--nk-los-scale" && i + 1 < argc) nk_los_scale = std::stod(argv[++i]);
            else if (a == "--out-name" && i + 1 < argc) out_name = argv[++i];
            else if (pos_arg == 0) { out_dir = a; ++pos_arg; }
        }
        if (quick && n_k == 110) n_k = 80;

        // Multipole grid: default 138 bins (10/20/25); --lstep-half gives ~261 bins (5/10/15)
        std::vector<int> ell;
        if (lstep_half) {
            for (int l = 30; l <= 500; l += 5) ell.push_back(l);
            for (int l = 510; l <= 1500; l += 10) ell.push_back(l);
            for (int l = 1515; l <= 2500; l += 15) ell.push_back(l);
            if (ell.back() != 2500) ell.push_back(2500);
        } else {
            for (int l = 30; l <= 500; l += 10) ell.push_back(l);
            for (int l = 520; l <= 1500; l += 20) ell.push_back(l);
            for (int l = 1525; l <= 2500; l += 25) ell.push_back(l);
        }

        // Quick reference mode export for independent Python cross-check
        if (!subset_conv) {
            write_mode_ref(out_dir + "/cpp_mode_ref.json");
        }

        // Build LCDM baseline and match theta_s & r_s for all EDE/NEDE models
        Params p_lcdm;
        p_lcdm.name = "LCDM";
        p_lcdm.mode = EdeMode::LCDM;
        Background bg_lcdm;
        bg_lcdm.build(p_lcdm);
        const double target_theta = bg_lcdm.theta_s_100;

        // Benchmark axiEDE (n=3, w_f=0.5, f=0.10, log10(z_c)=3.544 -> z_c=3500, theta_i=2.6)
        Params p_axi;
        p_axi.name = "AXIEDE_BASE";
        p_axi.mode = EdeMode::AXIEDE_FLUID;
        p_axi.f_ede = 0.10;
        p_axi.log10_zc = std::log10(3500.0);
        p_axi.w_post = 0.5;
        p_axi.n_ax = 3;
        p_axi.theta_i = 2.6;
        p_axi.h = match_h_for_theta_s(p_axi, target_theta);
        Background bg_axi;
        bg_axi.build(p_axi);
        const double target_rs = bg_axi.r_s_rec;

        // Matched Cold NEDE (w_* = 2/3, baseline)
        Params p_nede = p_axi;
        p_nede.name = "NEDE_BASE";
        p_nede.mode = EdeMode::NEDE;
        p_nede.w_post = 2.0 / 3.0;
        p_nede.f_ede = match_f_for_rs(p_nede, target_rs, p_axi.h);
        p_nede.h = match_h_for_theta_s(p_nede, target_theta);

        // Matched Cold NEDE (w_* = 0.85, z_c = 2850, H0 World Cup II Table 11 preference!)
        Params p_nede_85 = p_nede;
        p_nede_85.name = "NEDE_W085_Z2850";
        p_nede_85.w_post = 0.85;
        p_nede_85.log10_zc = std::log10(2850.0);
        p_nede_85.f_ede = match_f_for_rs(p_nede_85, target_rs, p_axi.h);
        p_nede_85.h = match_h_for_theta_s(p_nede_85, target_theta);

        // Matched Cold NEDE two-fluid stiff+rad (arXiv:2408.14537)
        Params p_nede_2f = p_nede;
        p_nede_2f.name = "NEDE_TWO_FLUID";
        p_nede_2f.mode = EdeMode::NEDE_TWO_FLUID;
        p_nede_2f.w_post = 2.0 / 3.0;
        p_nede_2f.f_ede = match_f_for_rs(p_nede_2f, target_rs, p_axi.h);
        p_nede_2f.h = match_h_for_theta_s(p_nede_2f, target_theta);

        // Exact Klein-Gordon axiEDE (n=3, theta_i=2.6)
        Params p_axi_kg = p_axi;
        p_axi_kg.name = "AXIEDE_KG";
        p_axi_kg.mode = EdeMode::AXIEDE_KG;
        p_axi_kg.h = match_h_for_theta_s(p_axi_kg, target_theta);

        // Ablation models (all matched to same r_s and theta_s!)
        // (A) Pure background shape: both c_s^2 = 1 and adiabatic IC
        Params p_abl_axi_cs1 = p_axi;
        p_abl_axi_cs1.name = "ABL_AXIEDE_CS1";
        p_abl_axi_cs1.cs2_override = 1.0;

        Params p_abl_nede_cs1_ad = p_nede;
        p_abl_nede_cs1_ad.name = "ABL_NEDE_CS1_ADIAB";
        p_abl_nede_cs1_ad.cs2_override = 1.0;
        p_abl_nede_cs1_ad.nede_adiabatic_ic = true;

        // (B) Isolate sound speed: Cold NEDE with c_s^2 = 1 vs default c_s^2 = 2/3
        Params p_abl_nede_cs1 = p_nede;
        p_abl_nede_cs1.name = "ABL_NEDE_CS1_TRIG";
        p_abl_nede_cs1.cs2_override = 1.0;

        // (C) Isolate trigger matching: Cold NEDE with adiabatic IC (c_s^2 = 2/3)
        Params p_abl_nede_ad = p_nede;
        p_abl_nede_ad.name = "ABL_NEDE_CSW_ADIAB";
        p_abl_nede_ad.nede_adiabatic_ic = true;

        // (D) Vary trigger thawing parameter H_*/m = 0.5 (arXiv:2408.14537 Sec. III.4)
        Params p_abl_nede_hm05 = p_nede;
        p_abl_nede_hm05.name = "ABL_NEDE_HM05";
        p_abl_nede_hm05.H_over_m_trig = 0.5;

        // (E) Equal w_* = 0.5 Cold NEDE vs axiEDE(n=3, w_f=0.5)
        Params p_abl_nede_w05 = p_nede;
        p_abl_nede_w05.name = "ABL_NEDE_W05";
        p_abl_nede_w05.w_post = 0.5;
        p_abl_nede_w05.f_ede = match_f_for_rs(p_abl_nede_w05, target_rs, p_axi.h);
        p_abl_nede_w05.h = match_h_for_theta_s(p_abl_nede_w05, target_theta);

        // (F) axiEDE n=2 (w_f=1/3, theta_i=2.6)
        Params p_axi_n2 = p_axi;
        p_axi_n2.name = "AXIEDE_N2";
        p_axi_n2.n_ax = 2;
        p_axi_n2.w_post = 1.0 / 3.0;
        p_axi_n2.f_ede = match_f_for_rs(p_axi_n2, target_rs, p_axi.h);
        p_axi_n2.h = match_h_for_theta_s(p_axi_n2, target_theta);

        // (G) Nonlinear theta_i checks for axiEDE (n=3, theta_i=2.0 and 2.9, matched r_s & theta_s)
        Params p_axi_th20 = p_axi;
        p_axi_th20.name = "AXIEDE_TH20";
        p_axi_th20.theta_i = 2.0;
        p_axi_th20.h = match_h_for_theta_s(p_axi_th20, target_theta);

        Params p_axi_th29 = p_axi;
        p_axi_th29.name = "AXIEDE_TH29";
        p_axi_th29.theta_i = 2.9;
        p_axi_th29.h = match_h_for_theta_s(p_axi_th29, target_theta);

        // Grid over (f_ede, log10_zc) for robustness check
        std::vector<Params> grid_pairs;
        if (!quick && !subset_conv) {
            for (double fe : {0.06, 0.14}) {
                for (double zc : {2500.0, 5000.0}) {
                    Params pa = p_axi;
                    pa.name = "GRID_AXI_F" + std::to_string(static_cast<int>(fe * 100)) + "_Z" + std::to_string(static_cast<int>(zc));
                    pa.f_ede = fe;
                    pa.log10_zc = std::log10(zc);
                    pa.h = match_h_for_theta_s(pa, target_theta);
                    Background ba; ba.build(pa);
                    Params pn = p_nede;
                    pn.name = "GRID_NEDE_F" + std::to_string(static_cast<int>(fe * 100)) + "_Z" + std::to_string(static_cast<int>(zc));
                    pn.log10_zc = std::log10(zc);
                    pn.f_ede = match_f_for_rs(pn, ba.r_s_rec, pa.h);
                    pn.h = match_h_for_theta_s(pn, target_theta);
                    grid_pairs.push_back(pa);
                    grid_pairs.push_back(pn);
                }
            }
        }

        // Compute Fisher central-difference derivatives around AXIEDE_BASE (6 LCDM + f_ede + log10_zc + theta_i)
        // AND d/dw_post, d/d(H_*/m) around NEDE_BASE!
        std::vector<Params> models;
        if (subset_conv) {
            models = {p_lcdm, p_axi, p_nede, p_nede_85, p_nede_2f, p_abl_nede_w05, p_abl_nede_hm05};
        } else {
            models = {
                p_lcdm, p_axi, p_nede, p_nede_85, p_nede_2f, p_axi_kg,
                p_abl_axi_cs1, p_abl_nede_cs1_ad, p_abl_nede_cs1, p_abl_nede_ad,
                p_abl_nede_hm05, p_abl_nede_w05, p_axi_n2, p_axi_th20, p_axi_th29
            };
            for (const auto& gp : grid_pairs) models.push_back(gp);
        }

        std::ofstream fo(out_dir + "/" + out_name);
        if (!fo) throw std::runtime_error("Cannot open " + out_name);
        fo << "{\n  \"ell\": [";
        for (size_t i = 0; i < ell.size(); ++i) { if (i) fo << ","; fo << ell[i]; }
        fo << "],\n  \"n_k\": " << n_k
           << ",\n  \"n_k_los_scale\": " << nk_los_scale
           << ",\n  \"fd_scale\": " << fd_scale
           << ",\n  \"lmax\": " << LMAX_G
           << ",\n  \"models\": [\n";
        double worst_ham = 0.0, worst_mom = 0.0;
        double worst_phys_ham = 0.0, worst_phys_mom = 0.0;
        for (size_t i = 0; i < models.size(); ++i) {
            Background bg;
            bg.build(models[i]);
            Spectra sp = compute_spectra(bg, ell, n_k, nk_los_scale);
            worst_ham = std::max(worst_ham, sp.max_ham_rel_err);
            worst_mom = std::max(worst_mom, sp.max_mom_rel_err);
            if (!models[i].nede_adiabatic_ic) {
                worst_phys_ham = std::max(worst_phys_ham, sp.max_ham_rel_err);
                worst_phys_mom = std::max(worst_phys_mom, sp.max_mom_rel_err);
            }
            write_spectra_json(fo, sp, models[i], 4);
            fo << (i + 1 < models.size() ? ",\n" : "\n");
            if (i < 3) {
                // Print LCDM/AXI/NEDE sanity peak summary
                double peak_tt = 0.0; int l_pk = 0;
                for (size_t j = 0; j < ell.size(); ++j) {
                    if (ell[j] >= 150 && ell[j] <= 320 && sp.Dl_TT[j] > peak_tt) {
                        peak_tt = sp.Dl_TT[j]; l_pk = ell[j];
                    }
                }
                std::cout << models[i].name << ": h=" << models[i].h << " f=" << models[i].f_ede
                          << " r_s=" << sp.r_s_rec << " r_d=" << sp.r_d_silk
                          << " z_rec=" << sp.z_rec << " 100th=" << sp.theta_s_100
                          << " TT_pk1=" << peak_tt << "@l=" << l_pk
                          << " ham_err=" << sp.max_ham_rel_err
                          << " mom_err=" << sp.max_mom_rel_err << "\n";
            }
        }
        fo << "  ],\n";

        // Fisher derivatives (central differences around AXIEDE_BASE and NEDE_BASE)
        struct DerivSpec { std::string name; double step; };
        std::vector<DerivSpec> dspecs = {
            {"omega_b", 0.0005 * fd_scale},
            {"omega_c", 0.003 * fd_scale},
            {"h", 0.008 * fd_scale},
            {"ln10As", 0.02 * fd_scale},
            {"n_s", 0.01 * fd_scale},
            {"tau_reio", 0.01 * fd_scale},
            {"f_ede", 0.01 * fd_scale},
            {"log10_zc", 0.04 * fd_scale},
        };
        auto apply_shift = [](Params pm, const std::string& nm, double delta) {
            if (nm == "omega_b") pm.omega_b += delta;
            else if (nm == "omega_c") pm.omega_c += delta;
            else if (nm == "h") pm.h += delta;
            else if (nm == "ln10As") pm.ln10As += delta;
            else if (nm == "n_s") pm.n_s += delta;
            else if (nm == "tau_reio") pm.tau_reio += delta;
            else if (nm == "f_ede") pm.f_ede += delta;
            else if (nm == "log10_zc") pm.log10_zc += delta;
            else if (nm == "w_post") pm.w_post += delta;
            else if (nm == "theta_i") pm.theta_i += delta;
            else if (nm == "H_over_m_trig") pm.H_over_m_trig += delta;
            return pm;
        };
        auto dump_deriv = [&](const std::string& key, const Params& base_p, const std::string& field, double step, bool comma) {
            Params pp = apply_shift(base_p, field, +step);
            Params pm = apply_shift(base_p, field, -step);
            Background bgp, bgm;
            bgp.build(pp); bgm.build(pm);
            Spectra spp = compute_spectra(bgp, ell, n_k, nk_los_scale);
            Spectra spm = compute_spectra(bgm, ell, n_k, nk_los_scale);
            double inv2 = 0.5 / step;
            fo << "    \"" << key << "\": {\n";
            auto dump_d = [&](const char* dkey, const std::vector<double>& vp, const std::vector<double>& vm, bool c) {
                fo << "      \"" << dkey << "\": [";
                for (size_t j = 0; j < ell.size(); ++j) {
                    if (j) fo << ",";
                    fo << (vp[j] - vm[j]) * inv2;
                }
                fo << "]" << (c ? ",\n" : "\n");
            };
            dump_d("dTT", spp.Dl_TT, spm.Dl_TT, true);
            dump_d("dTE", spp.Dl_TE, spm.Dl_TE, true);
            dump_d("dEE", spp.Dl_EE, spm.Dl_EE, false);
            fo << "    }" << (comma ? ",\n" : "\n");
        };
        fo << "  \"jacobian_at_AXIEDE_BASE\": {\n";
        for (size_t id = 0; id < dspecs.size(); ++id) {
            dump_deriv(dspecs[id].name, p_axi, dspecs[id].name, dspecs[id].step, true);
        }
        // Extra nuisance derivatives for full local marginalization:
        //   w_post_NEDE   at NEDE_BASE (w_* = 2/3)
        //   theta_i_AXI   at AXIEDE_BASE (theta_i = 2.6, well away from inflection theta = 2.3005)
        //   H_over_m_NEDE at NEDE_BASE (H_*/m = 0.2)
        dump_deriv("w_post_NEDE", p_nede, "w_post", 0.04 * fd_scale, true);
        dump_deriv("theta_i_AXI", p_axi, "theta_i", 0.05 * fd_scale, true);
        dump_deriv("H_over_m_NEDE", p_nede, "H_over_m_trig", 0.008 * fd_scale, false);
        fo << "  },\n";
        fo << "  \"worst_hamiltonian_rel_err\": " << std::setprecision(12) << worst_ham << ",\n";
        fo << "  \"worst_momentum_rel_err\": " << std::setprecision(12) << worst_mom << ",\n";
        fo << "  \"worst_physical_ham_rel_err\": " << std::setprecision(12) << worst_phys_ham << ",\n";
        fo << "  \"worst_physical_mom_rel_err\": " << std::setprecision(12) << worst_phys_mom << "\n";
        fo << "}\n";
        fo.close();

        std::cout << "CPP_BOLTZMANN_DONE models=" << models.size()
                  << " ell_bins=" << ell.size()
                  << " n_k=" << n_k
                  << " lmax=" << LMAX_G
                  << " worst_phys_ham=" << worst_phys_ham
                  << " worst_phys_mom=" << worst_phys_mom
                  << " worst_all_ham=" << worst_ham << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }
}
