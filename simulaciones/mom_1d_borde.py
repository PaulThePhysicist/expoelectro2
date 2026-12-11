"""
mom_1d_borde.py — Método de Momentos (MoM-Galerkin 1D) para tira conductora 2D.
Genera métricas exactas y exporta puntos para fig09_mom_1d_borde.tex (PGFPlots).
"""
import numpy as np

# Parámetros físicos del proyecto (f0 = 3.0 THz, EF = 0.40 eV, tau = 0.50 ps)
f0 = 3.0e12
omega = 2.0 * np.pi * f0
eps0 = 8.854187817e-12
e_charge = 1.602176634e-19
hbar = 1.054571817e-34

E_F = 0.40 * e_charge
tau = 0.50e-12
sigma0 = (e_charge**2 * E_F * tau) / (np.pi * hbar**2)
sigma_2d = sigma0 / (1.0 - 1j * omega * tau)
Z_s_gr = 1.0 / sigma_2d


def F_kern(u):
    u = np.asarray(u, dtype=float)
    out = np.zeros_like(u)
    m = u != 0.0
    um = np.abs(u[m])
    out[m] = 0.5 * (u[m]**2) * (np.log(um) - 1.5)
    return out


def solve_mom_strip(w, N, Z_s, E0=1.0e3):
    dx = w / (N + 1)
    x_nodes = np.linspace(0.0, w, N + 2)
    x_int = x_nodes[1:-1]

    M = np.zeros((N, N), dtype=complex)
    np.fill_diagonal(M, (2.0 / 3.0) * dx)
    for k in range(N - 1):
        M[k, k + 1] = dx / 6.0
        M[k + 1, k] = dx / 6.0

    idx = np.arange(N)
    d_vals = np.arange(-(N - 1), N)

    def block_int(shift):
        s = shift * dx
        return F_kern(dx - (s + dx)) - F_kern(dx - s) - F_kern(-(s + dx)) + F_kern(-s)

    toeplitz_vals = np.zeros(len(d_vals), dtype=float)
    for k, d in enumerate(d_vals):
        toeplitz_vals[k] = (
            2.0 * block_int(-d) - block_int(-d + 1) - block_int(-d - 1)
        ) / (dx**2)

    Z_cap = np.zeros((N, N), dtype=complex)
    for m in range(N):
        Z_cap[m, :] = toeplitz_vals[(m - idx) + (N - 1)]

    A = Z_s * M + (1j / (2.0 * np.pi * omega * eps0)) * Z_cap
    b = np.full(N, E0 * dx, dtype=complex)
    I_coef = np.linalg.solve(A, b)

    K_full = np.zeros(N + 2, dtype=complex)
    K_full[1:-1] = I_coef
    rho_s = np.diff(K_full) / (dx * 1j * omega)
    x_centers = 0.5 * (x_nodes[:-1] + x_nodes[1:])
    E_tot = Z_s * K_full[1:-1]
    Ez_pec_surf = rho_s / (2.0 * eps0)
    return x_int, I_coef, x_centers, rho_s, E_tot, Ez_pec_surf, dx


w = 4.0e-6  # 4.0 um (coincide con L del dominio FVM 2D)
N = 600

x_i, K_pec, x_c, rho_pec, _, Ez_pec, dx = solve_mom_strip(w, N, 0.0)
_, K_gr, _, rho_gr, E_gr, _, _ = solve_mom_strip(w, N, Z_s_gr)

# Ventana de ajuste cerca del borde izquierdo [15 nm, 250 nm]
mask_c = (x_c >= 15e-9) & (x_c <= 250e-9)
mask_i = (x_i >= 15e-9) & (x_i <= 250e-9)

slope_Ez_pec = np.polyfit(np.log10(x_c[mask_c]), np.log10(np.abs(Ez_pec[mask_c])), 1)[0]
slope_E_gr = np.polyfit(np.log10(x_i[mask_i]), np.log10(np.abs(E_gr[mask_i])), 1)[0]

# Potencia acumulada en borde P_borde(eps) = int_0^eps 0.5*Re(sigma_2D)*|E_gr|^2 dx
p_dens = 0.5 * sigma_2d.real * (np.abs(E_gr) ** 2)
P_cum = np.cumsum(p_dens) * dx
slope_P = np.polyfit(np.log10(x_i[mask_i]), np.log10(P_cum[mask_i]), 1)[0]

print(f"N = {N}, dx = {dx*1e9:.2f} nm")
print(f"PEC (Meixner)   |Ez(0+)| pendiente = {slope_Ez_pec:.4f} (teorica -0.5000)")
print(f"Grafeno (Senior) |Ex|    pendiente = {slope_E_gr:.4f} (teorica +0.5000)")
print(f"Grafeno (Senior) P_borde pendiente = {slope_P:.4f} (teorica +2.0000)")

# Convergencia al refinar N
print("\nConvergencia MoM:")
for Nc in [100, 200, 400, 600, 800]:
    xi_c, _, xc_c, _, _, Ezc, _ = solve_mom_strip(w, Nc, 0.0)
    _, _, _, _, Egr_c, _, _ = solve_mom_strip(w, Nc, Z_s_gr)
    mc = (xc_c >= 20e-9) & (xc_c <= 250e-9)
    mi = (xi_c >= 20e-9) & (xi_c <= 250e-9)
    s_pec = np.polyfit(np.log10(xc_c[mc]), np.log10(np.abs(Ezc[mc])), 1)[0]
    s_gr = np.polyfit(np.log10(xi_c[mi]), np.log10(np.abs(Egr_c[mi])), 1)[0]
    print(f"  N={Nc:3d} (dx={w/(Nc+1)*1e9:5.2f} nm): PEC={s_pec:+.4f}, Senior={s_gr:+.4f}")

# Imprimir puntos muestreados para PGFPlots
print("\n--- PUNTOS LOG-LOG PANEL (a) (x_nm, |Ez_pec|/E0, |Ex_gr|/E0) ---")
x_sample = np.geomspace(15e-9, 500e-9, 24)
Ez_samp = np.interp(x_sample, x_c, np.abs(Ez_pec)) / 1.0e3
Ex_samp = np.interp(x_sample, x_i, np.abs(E_gr)) / 1.0e3
for xn, ezv, exv in zip(x_sample * 1e9, Ez_samp, Ex_samp):
    print(f"({xn:.2f}, {ezv:.4f})  % Ex_gr/E0 = {exv:.5f}")

print("\n--- PUNTOS PANEL (b) PERFIL CORRIENTE |K_x(x)| / max(|K_pec|) en [0, w] ---")
xs_full = np.linspace(0, w, 41)
Kpec_full = np.interp(xs_full, x_i, np.abs(K_pec), left=0.0, right=0.0)
Kgr_full = np.interp(xs_full, x_i, np.abs(K_gr), left=0.0, right=0.0)
kmax = np.max(np.abs(K_pec))
for xu, kp, kg in zip(xs_full / w, Kpec_full / kmax, Kgr_full / kmax):
    print(f"({xu:.3f}, {kp:.4f})  % K_gr = {kg:.4f}")
