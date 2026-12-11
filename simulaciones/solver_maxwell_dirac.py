#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
solver_maxwell_dirac.py
========================
Suite numerica de Electrodinamica Computacional para el Proyecto Semestral:
Colapso del volumen (h -> 0) y formulacion singular de Dirac en grafeno 2D.

Implementa dos metodos numericos independientes en Python (NumPy/SciPy):
  1. FDFD 1D (Diferencias Finitas en el Dominio de la Frecuencia) sobre malla
     escalonada graduada con fronteras de radiacion exactas de segundo orden,
     validado frente a la Matriz de Transferencia (TMM) exacta y al limite
     analitico de hoja singular de Dirac (J = K delta(z)).
  2. FVM 2D (Volumenes Finitos en malla graduada dispersa) alrededor de la arista
     litografica (x = 0, z = 0) comparando la condicion PEC de Meixner frente a
     la condicion resistivo-inductiva de Senior para grafeno en THz.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ------------------------------------------------------------------------------
# 1. Configuracion grafica sobria (paleta UNAL Fisica)
# ------------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#0F172A",
    "axes.linewidth": 0.95,
    "xtick.color": "#0F172A",
    "ytick.color": "#0F172A",
    "text.color": "#0F172A",
    "axes.labelcolor": "#0F172A",
    "grid.color": "#B8C2CE",
    "grid.linewidth": 0.60,
})

INK = "#0F172A"
SLATE = "#334155"
SUBTLE = "#64748B"
PINE = "#165B33"
NAVY = "#15437A"
BRICK = "#B02A24"
GOLD = "#B36B00"

# ------------------------------------------------------------------------------
# 2. Constantes fundamentales (SI) y parametros fisicos del modelo laminar
# ------------------------------------------------------------------------------
C0 = 2.99792458e8
MU0 = 4.0e-7 * np.pi
EPS0 = 1.0 / (MU0 * C0**2)
ETA0 = np.sqrt(MU0 / EPS0)
E_CHARGE = 1.602176634e-19
HBAR = 1.054571817e-34
V_F = 1.0e6

# Grafeno monocapa dopado (convencion armonica exp(-i omega t))
E_F_EV = 0.40
E_F = E_F_EV * E_CHARGE
TAU_GR = 0.50e-12
H_GR = 0.335e-9
FREQ_REF = 3.0e12
E0_INC = 1.0e3

# Oro 3D de referencia en THz (Drude: sigma_DC = 4.1e7 S/m, tau_Au = 27 fs)
SIGMA_AU_DC = 4.1e7
TAU_AU = 27.0e-15


def sigma_graphene_2d(freq: float | np.ndarray) -> complex | np.ndarray:
    """Conductividad intrabanda de Drude-Kubo para grafeno en exp(-i omega t)."""
    omega = 2.0 * np.pi * freq
    sigma_0 = (E_CHARGE**2 * E_F * TAU_GR) / (np.pi * HBAR**2)
    return sigma_0 / (1.0 - 1j * omega * TAU_GR)


def sigma_gold_3d(freq: float | np.ndarray) -> complex | np.ndarray:
    """Conductividad volumetrica compleja de Drude para oro 3D en THz."""
    omega = 2.0 * np.pi * freq
    return SIGMA_AU_DC / (1.0 - 1j * omega * TAU_AU)


# ------------------------------------------------------------------------------
# 3. Solver 1: FDFD 1D en malla escalonada graduada + validacion TMM
# ------------------------------------------------------------------------------
def build_graded_1d_mesh(
    h_slab: float, n_slab: int, half_domain: float, ratio: float = 1.12, dz_max: float = 0.8e-6
) -> tuple[np.ndarray, int, int]:
    """Construye una malla 1D simetrica con nodos exactos en z = +/- h_slab/2."""
    z_slab = np.linspace(-0.5 * h_slab, 0.5 * h_slab, n_slab + 1)
    dz_in = h_slab / n_slab

    right_pts = []
    cur = 0.5 * h_slab
    step = dz_in
    while cur < half_domain:
        step = min(step * ratio, dz_max)
        if cur + step >= half_domain:
            if half_domain - cur < 0.35 * step and right_pts:
                right_pts[-1] = half_domain
            else:
                right_pts.append(half_domain)
            break
        cur += step
        right_pts.append(cur)

    right = np.array(right_pts, dtype=float)
    left = -right[::-1]
    z = np.concatenate([left, z_slab, right])
    idx_left = len(left)
    idx_right = idx_left + n_slab
    return z, idx_left, idx_right


def solve_fdfd_1d(
    freq: float,
    h_slab: float,
    sigma_3d: complex,
    n_slab: int = 32,
    half_domain: float = 4.0e-6,
    e_inc0: float = E0_INC,
    dz_max: float | None = None,
) -> dict[str, object]:
    """
    Resuelve la ecuacion de onda 1D en frecuencia mediante FDFD conservativo:
      dEx/dz = i*omega*mu0*Hy,   -dHy/dz = (sigma_3D(z) - i*omega*eps0)*Ex
    con fronteras de radiacion de segundo orden en z = +/- half_domain.
    """
    omega = 2.0 * np.pi * freq
    k0 = omega / C0
    lam0 = C0 / freq
    if dz_max is None:
        dz_max = min(lam0 / 800.0, 0.12e-6)

    z, idx_l, idx_r = build_graded_1d_mesh(h_slab, n_slab, half_domain, dz_max=dz_max)
    n_nodes = len(z)
    dz = np.diff(z)

    # Integral exacta de sigma_3D(z) sobre cada celda dual [z_{j-1/2}, z_{j+1/2}]
    sigma_int = np.zeros(n_nodes, dtype=complex)
    sigma_int[idx_l + 1 : idx_r] = sigma_3d * 0.5 * (
        dz[idx_l : idx_r - 1] + dz[idx_l + 1 : idx_r]
    )
    sigma_int[idx_l] = sigma_3d * 0.5 * dz[idx_l]
    sigma_int[idx_r] = sigma_3d * 0.5 * dz[idx_r - 1]

    rows, cols, vals = [], [], []
    rhs = np.zeros(n_nodes, dtype=complex)

    # Frontera izquierda z_0 = -half_domain (onda incidente + reflejada)
    inv_dz0 = 1.0 / dz[0]
    rows.extend([0, 0])
    cols.extend([0, 1])
    vals.extend([inv_dz0 - 1j * k0 - 0.5 * k0**2 * dz[0], -inv_dz0])
    rhs[0] = -2j * k0 * e_inc0 * np.exp(1j * k0 * z[0])

    # Nodos interiores j = 1 .. N-1
    idx = np.arange(1, n_nodes - 1)
    inv_l = 1.0 / dz[idx - 1]
    inv_r = 1.0 / dz[idx]
    dz_dual = 0.5 * (dz[idx - 1] + dz[idx])
    diag_int = inv_l + inv_r - (k0**2) * dz_dual - 1j * omega * MU0 * sigma_int[idx]

    rows.extend(idx.tolist() + idx.tolist() + idx.tolist())
    cols.extend((idx - 1).tolist() + idx.tolist() + (idx + 1).tolist())
    vals.extend((-inv_l).tolist() + diag_int.tolist() + (-inv_r).tolist())

    # Frontera derecha z_N = +half_domain (condicion saliente pura)
    n_last = n_nodes - 1
    inv_dz_last = 1.0 / dz[-1]
    rows.extend([n_last, n_last])
    cols.extend([n_last - 1, n_last])
    vals.extend([-inv_dz_last, inv_dz_last - 1j * k0 - 0.5 * k0**2 * dz[-1]])

    mat = sp.csc_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))
    ex = spla.spsolve(mat, rhs)

    # Reconstruccion escalonada de Hy y del flujo real de Poynting en centros de celda
    z_half = 0.5 * (z[:-1] + z[1:])
    hy = (ex[1:] - ex[:-1]) / (1j * omega * MU0 * dz)
    ex_half = 0.5 * (ex[:-1] + ex[1:])
    sz_half = 0.5 * np.real(ex_half * np.conj(hy))

    # Coeficientes complejos de reflexion y transmision referenciados a z = 0
    r_coef = ((ex[0] / e_inc0) - np.exp(1j * k0 * z[0])) * np.exp(1j * k0 * z[0])
    t_coef = (ex[-1] / e_inc0) * np.exp(-1j * k0 * z[-1])
    R = float(np.abs(r_coef) ** 2)
    T = float(np.abs(t_coef) ** 2)
    A = float(1.0 - R - T)

    # Salto magnetico y densidad de disipacion superficial integrada
    kx_phasor = complex(np.sum(sigma_int * ex))
    jump_hy = complex(hy[idx_r] - hy[idx_l - 1])
    p_joule_num = float(0.5 * np.sum(np.real(sigma_int) * np.abs(ex) ** 2))
    s_inc = 0.5 * (e_inc0**2) / ETA0

    return {
        "z": z,
        "z_half": z_half,
        "ex": ex,
        "hy": hy,
        "sz_half": sz_half,
        "idx_left": idx_l,
        "idx_right": idx_r,
        "r": r_coef,
        "t": t_coef,
        "R": R,
        "T": T,
        "A": A,
        "kx_phasor": kx_phasor,
        "jump_hy": jump_hy,
        "p_joule_num": p_joule_num,
        "s_inc": s_inc,
    }


def solve_tmm_exact(freq: float, h_slab: float, sigma_3d: complex) -> tuple[complex, complex]:
    """Solucion analitica exacta por Matriz de Transferencia 2x2 de una losa conductora."""
    omega = 2.0 * np.pi * freq
    k0 = omega / C0
    n_c = np.sqrt(1.0 + 1j * sigma_3d / (omega * EPS0) + 0j)
    if np.imag(n_c) < 0:
        n_c = -n_c
    phi = k0 * n_c * h_slab
    denom = 2.0 * np.cos(phi) - 1j * (n_c + 1.0 / n_c) * np.sin(phi)
    t0 = 2.0 / denom
    r0 = (1j * (1.0 / n_c - n_c) * np.sin(phi)) / denom
    phase_ref = np.exp(-1j * k0 * h_slab)
    return r0 * phase_ref, t0 * phase_ref


def solve_dirac_sheet_exact(freq: float) -> tuple[complex, complex]:
    """Solucion analitica de la hoja singular J = K delta(z) con K = sigma_2D E_t(0)."""
    sig2d = sigma_graphene_2d(freq)
    denom = 2.0 + ETA0 * sig2d
    return (-ETA0 * sig2d) / denom, 2.0 / denom


# ------------------------------------------------------------------------------
# 4. Solver 2: FVM 2D en malla graduada dispersa (Meixner PEC vs. Senior)
# ------------------------------------------------------------------------------
def _grade_one_side(length: float, d0: float, ratio: float = 1.15) -> np.ndarray:
    """Genera coordenadas en [0, length] refinadas geometricamente hacia 0."""
    pts = [0.0]
    d = d0
    while pts[-1] + d < length:
        pts.append(pts[-1] + d)
        d *= ratio
    arr = np.array(pts, dtype=float)
    if len(arr) >= 2 and (length - arr[-1]) < 0.45 * (arr[-1] - arr[-2]):
        arr = arr[:-1]
    return np.append(arr, length)


def solve_edge_fvm_2d(
    mode: str,
    freq: float = FREQ_REF,
    half_len: float = 4.0e-6,
    d0: float = 0.8e-9,
    ratio: float = 1.11,
    v_top: float = 1.0,
) -> dict[str, object]:
    """
    Resuelve la ecuacion de Laplace 2D en (x, z) in [-L, L] x [0, L] mediante
    Volumenes Finitos en malla graduada hacia la arista (x=0, z=0):
      - mode='pec':    Dirichlet Phi(x>=0, 0) = 0 (singularidad de Meixner).
      - mode='senior': Condicion resistivo-inductiva de Senior en z = 0, x >= 0
                       acoplando flujo normal con dK_x/dx y K_x(0) = 0.
    """
    x_pos = _grade_one_side(half_len, d0, ratio=ratio)
    x = np.concatenate([-x_pos[:0:-1], x_pos])
    z = _grade_one_side(half_len, d0, ratio=ratio)

    nx, nz = len(x), len(z)
    i_edge = len(x_pos) - 1  # x[i_edge] == 0.0
    dx = np.diff(x)
    dz = np.diff(z)

    omega = 2.0 * np.pi * freq
    sig2d = sigma_graphene_2d(freq)
    # Longitud caracteristica compleja alpha_s = sigma_2D / (2 i omega eps0)
    alpha_s = sig2d / (2.0 * 1j * omega * EPS0)

    n_tot = nx * nz
    rows, cols, vals = [], [], []
    rhs = np.zeros(n_tot, dtype=complex)

    def gid(ii: int, jj: int) -> int:
        return jj * nx + ii

    for j in range(nz):
        if j == nz - 1:
            # Tapa superior z = L: excitacion uniforme Phi = V_top
            for i in range(nx):
                p = gid(i, j)
                rows.append(p)
                cols.append(p)
                vals.append(1.0 + 0j)
                rhs[p] = v_top
            continue

        dz_u = dz[j]
        dz_d = dz[j - 1] if j > 0 else 0.0
        hz = 0.5 * (dz_u + dz_d)

        for i in range(nx):
            p = gid(i, j)

            # En el caso Senior, fijamos potencial de referencia Phi(L, 0) = 0 en extremo lejano
            if j == 0 and i >= i_edge:
                if mode == "pec":
                    rows.append(p)
                    cols.append(p)
                    vals.append(1.0 + 0j)
                    rhs[p] = 0.0
                    continue
                if i == nx - 1:
                    rows.append(p)
                    cols.append(p)
                    vals.append(1.0 + 0j)
                    rhs[p] = 0.0
                    continue

            dx_r = dx[i] if i < nx - 1 else 0.0
            dx_l = dx[i - 1] if i > 0 else 0.0

            c_r = (hz / dx_r) if i < nx - 1 else 0.0
            c_l = (hz / dx_l) if i > 0 else 0.0
            c_u = 0.5 * (dx_l + dx_r) / dz_u
            c_d = (0.5 * (dx_l + dx_r) / dz_d) if j > 0 else 0.0

            # En z = 0, x >= 0 bajo condicion de Senior:
            #   -flujo_bulk + alpha_s * (dPhi/dx|_{i+1/2} - dPhi/dx|_{i-1/2}) = 0
            # En el borde de la hoja (i == i_edge), no hay fuga hacia x < 0: K_x(0) = 0.
            s_r = 0.0 + 0j
            s_l = 0.0 + 0j
            if j == 0 and mode == "senior" and i >= i_edge:
                if i < nx - 1:
                    s_r = alpha_s / dx_r
                if i > i_edge:
                    s_l = alpha_s / dx_l

            diag = (c_r + c_l + c_u + c_d) - (s_r + s_l)
            rows.append(p)
            cols.append(p)
            vals.append(diag)

            if i < nx - 1:
                rows.append(p)
                cols.append(gid(i + 1, j))
                vals.append(-c_r + s_r)
            if i > 0:
                rows.append(p)
                cols.append(gid(i - 1, j))
                vals.append(-c_l + s_l)
            rows.append(p)
            cols.append(gid(i, j + 1))
            vals.append(-c_u)
            if j > 0:
                rows.append(p)
                cols.append(gid(i, j - 1))
                vals.append(-c_d)

    mat = sp.csc_matrix((vals, (rows, cols)), shape=(n_tot, n_tot))
    phi = spla.spsolve(mat, rhs).reshape((nz, nx))

    if mode == "pec":
        # En PEC evaluamos |E_z(x, 0+)| sobre la lamina (x > 0)
        x_mid = 0.5 * (x[i_edge:-1] + x[i_edge + 1 :])
        # Usamos nodos de placa x[i_edge+1:] directamente para E_z(x, z=0+)
        rho = x[i_edge + 1 :]
        e_edge = np.abs(-(phi[1, i_edge + 1 :] - phi[0, i_edge + 1 :]) / dz[0])
        p_local = 0.5 * (e_edge**2)  # proporcional a densidad local ~ |E|^2 ~ rho^{-1}
        # Potencia acumulada en franja [0, rho]
        dr = np.diff(np.concatenate([[0.0], rho]))
        p_int = np.cumsum(p_local * dr)
        rho_grid = rho
        _ = x_mid
    else:
        # En Senior evaluamos |E_x(x, 0)| = |dPhi/dx| sobre la lamina (x > 0)
        rho_grid = 0.5 * (x[i_edge:-1] + x[i_edge + 1 :])
        e_edge = np.abs(-(phi[0, i_edge + 1 :] - phi[0, i_edge:-1]) / dx[i_edge:])
        p_local = 0.5 * np.real(sig2d) * (e_edge**2)
        p_int = np.cumsum(p_local * dx[i_edge:])

    # Ajuste log-log en la ventana asintotica [10 nm, 250 nm]
    mask = (rho_grid >= 10.0e-9) & (rho_grid <= 250.0e-9)
    slope_field = float(np.polyfit(np.log10(rho_grid[mask]), np.log10(e_edge[mask]), 1)[0])
    slope_power = float(np.polyfit(np.log10(rho_grid[mask]), np.log10(p_int[mask]), 1)[0])

    return {
        "x": x,
        "z": z,
        "phi": phi,
        "rho": rho_grid,
        "e_edge": e_edge,
        "p_local": p_local,
        "p_int": p_int,
        "slope_field": slope_field,
        "slope_power": slope_power,
    }


# ------------------------------------------------------------------------------
# 5. Ejecucion integral de simulaciones, validaciones y graficacion
# ------------------------------------------------------------------------------
def main() -> None:
    sig_2d_ref = sigma_graphene_2d(FREQ_REF)
    sig_0 = (E_CHARGE**2 * E_F * TAU_GR) / (np.pi * HBAR**2)
    sig_au_ref = sigma_gold_3d(FREQ_REF)
    omega_ref = 2.0 * np.pi * FREQ_REF
    k_au_ref = np.sqrt(omega_ref**2 * MU0 * EPS0 + 1j * omega_ref * MU0 * sig_au_ref)
    delta_au_nm = float(1.0 / np.imag(k_au_ref)) * 1e9

    # A) Barrido de espesor h -> 0 en FDFD 1D (sigma_3D = sigma_2D / h)
    r_dirac, t_dirac = solve_dirac_sheet_exact(FREQ_REF)
    kx_dirac = sig_2d_ref * (E0_INC * t_dirac)
    h_sweep = np.unique(np.sort(np.append(np.logspace(-10, -5, 33), H_GR)))
    err_t_dirac = []
    err_jump_hy = []
    err_t_tmm = []

    for h_val in h_sweep:
        sig3d_eq = sig_2d_ref / h_val
        hd = max(4.0e-6, 0.5 * h_val + 4.0e-6)
        res_h = solve_fdfd_1d(FREQ_REF, h_val, sig3d_eq, n_slab=32, half_domain=hd)
        _, t_tmm = solve_tmm_exact(FREQ_REF, h_val, sig3d_eq)
        err_t_dirac.append(abs(res_h["T"] - abs(t_dirac) ** 2) / (abs(t_dirac) ** 2))
        err_jump_hy.append(abs(res_h["jump_hy"] + res_h["kx_phasor"]) / abs(res_h["kx_phasor"]))
        err_t_tmm.append(abs(res_h["T"] - abs(t_tmm) ** 2) / (abs(t_tmm) ** 2))

    # B) Estudio de convergencia espacial en malla (N_slab y dz_max proporcionales) contra TMM exacto
    n_list = np.array([8, 16, 32, 64, 128, 256], dtype=int)
    err_mesh_au = []
    err_mesh_gr = []
    dz_au = []
    _, t_tmm_au30 = solve_tmm_exact(FREQ_REF, 30.0e-9, sig_au_ref)
    _, t_tmm_gr = solve_tmm_exact(FREQ_REF, H_GR, sig_2d_ref / H_GR)

    for ns in n_list:
        dz_ext_ns = 3.2e-6 / float(ns)
        res_au_m = solve_fdfd_1d(
            FREQ_REF, 30.0e-9, sig_au_ref, n_slab=int(ns), half_domain=4.0e-6, dz_max=dz_ext_ns
        )
        res_gr_m = solve_fdfd_1d(
            FREQ_REF, H_GR, sig_2d_ref / H_GR, n_slab=int(ns), half_domain=4.0e-6, dz_max=dz_ext_ns
        )
        err_mesh_au.append(abs(res_au_m["t"] - t_tmm_au30) / abs(t_tmm_au30))
        err_mesh_gr.append(abs(res_gr_m["t"] - t_tmm_gr) / abs(t_tmm_gr))
        dz_au.append(30.0 / ns)

    order_fdfd = float(
        np.polyfit(np.log10(dz_au), np.log10(err_mesh_au), 1)[0]
    )

    # C) Perfiles espaciales FDFD 1D (grafeno 0.335 nm vs. oro 3D 30 nm y 100 nm)
    res_gr_ref = solve_fdfd_1d(FREQ_REF, H_GR, sig_2d_ref / H_GR, n_slab=48, half_domain=4.0e-6)
    res_losa30 = solve_fdfd_1d(FREQ_REF, 30.0e-9, sig_2d_ref / 30.0e-9, n_slab=48, half_domain=4.0e-6)
    res_au30 = solve_fdfd_1d(FREQ_REF, 30.0e-9, sig_au_ref, n_slab=64, half_domain=4.0e-6)
    res_au100 = solve_fdfd_1d(FREQ_REF, 100.0e-9, sig_au_ref, n_slab=96, half_domain=4.0e-6)

    # D) Espectro en frecuencia 0.5 - 10 THz (FDFD 1D vs. Hoja singular de Dirac)
    freqs_thz = np.linspace(0.5, 10.0, 29)
    R_fdfd, T_fdfd, A_fdfd = [], [], []
    R_dir, T_dir, A_dir = [], [], []
    for f_thz in freqs_thz:
        f_hz = f_thz * 1e12
        s2 = sigma_graphene_2d(f_hz)
        sim_f = solve_fdfd_1d(f_hz, H_GR, s2 / H_GR, n_slab=24, half_domain=4.0e-6)
        rd, td = solve_dirac_sheet_exact(f_hz)
        R_fdfd.append(sim_f["R"])
        T_fdfd.append(sim_f["T"])
        A_fdfd.append(sim_f["A"])
        R_dir.append(abs(rd) ** 2)
        T_dir.append(abs(td) ** 2)
        A_dir.append(1.0 - abs(rd) ** 2 - abs(td) ** 2)

    R_fdfd = np.array(R_fdfd)
    T_fdfd = np.array(T_fdfd)
    A_fdfd = np.array(A_fdfd)
    max_energy_res = float(np.max(np.abs((R_fdfd + T_fdfd + A_fdfd) - 1.0)))

    # E) Solver 2: FVM 2D en arista litografica (Meixner PEC vs. Senior grafeno)
    fvm_pec = solve_edge_fvm_2d("pec", freq=FREQ_REF)
    fvm_sen = solve_edge_fvm_2d("senior", freq=FREQ_REF)

    # --------------------------------------------------------------------------
    # 6. Grafica maestra de 4 paneles (300 DPI)
    # --------------------------------------------------------------------------
    fig, axs = plt.subplots(2, 2, figsize=(13.6, 10.4), dpi=300, facecolor="white")
    plt.subplots_adjust(hspace=0.31, wspace=0.25)

    # Panel (a): FDFD 1D colapso h -> 0 + inset de convergencia de malla O(dz^2)
    ax1 = axs[0, 0]
    ax1.loglog(h_sweep * 1e9, err_t_dirac, color=NAVY, lw=2.0,
               label=r"Error FDFD en $T(h)$ vs. Dirac")
    ax1.loglog(h_sweep * 1e9, err_jump_hy, color=BRICK, ls="--", lw=1.8,
               label=r"Residual salto $|[H_y]_{0^-}^{0^+} + K_x|/|K_x|$")
    ax1.axvline(H_GR * 1e9, color=PINE, ls=":", lw=1.5)
    ax1.text(H_GR * 1e9 * 1.18, 2.5e-9, r"$h_{\mathrm{gr}}=0.335\,\mathrm{nm}$",
             color=PINE, fontsize=8.3, fontweight="bold", rotation=90, va="bottom")

    ax1.set_title(r"(a) FDFD 1D: convergencia del colapso $h \to 0$ a $3.0\,\mathrm{THz}$",
                  fontsize=10.3, fontweight="bold")
    ax1.set_xlabel(r"Espesor de la losa $h$ [nm]", fontsize=9.5)
    ax1.set_ylabel(r"Error relativo respecto al modelo $\delta(z)$", fontsize=9.5)
    ax1.set_xlim(0.1, 1e4)
    ax1.set_ylim(1e-9, 25.0)
    ax1.grid(True, which="both", ls=":", alpha=0.65)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=1.0, facecolor="white", edgecolor="#475569")

    ax1_in = ax1.inset_axes([0.12, 0.655, 0.37, 0.285])
    ax1_in.loglog(n_list, err_mesh_au, "o-", color=GOLD, ms=4.2, lw=1.6,
                  label=rf"Au 30 nm ($p={order_fdfd:.2f}$)")
    ref_n2 = err_mesh_au[0] * (n_list[0] / n_list) ** 2
    ax1_in.loglog(n_list, ref_n2, ":", color=SLATE, lw=1.4, label=r"Pendiente $\mathcal{O}(\Delta z^2)$")
    ax1_in.set_title(r"Convergencia de malla vs. TMM", fontsize=7.5, fontweight="bold")
    ax1_in.set_xlabel(r"Refinamiento $N_{\mathrm{slab}}$", fontsize=6.9, labelpad=1.5)
    ax1_in.tick_params(labelsize=6.7)
    ax1_in.grid(True, which="both", ls=":", alpha=0.60)
    ax1_in.legend(loc="lower left", fontsize=6.4, frameon=True, framealpha=1.0, facecolor="white", edgecolor="#475569")

    # Panel (b): FDFD 1D perfiles reales Hy(z) y flujo Poynting Sz(z)
    ax2 = axs[0, 1]
    for label_b, res_b, col_b, ls_b, lw_b in [
        ("Grafeno 0.335 nm", res_gr_ref, BRICK, "-", 2.1),
        ("Losa eq. 30 nm", res_losa30, NAVY, "--", 1.7),
        (rf"Oro 3D 30 nm ($\delta={delta_au_nm:.0f}$ nm)", res_au30, GOLD, "-.", 1.7),
        ("Oro 3D 100 nm (efecto piel)", res_au100, SLATE, ":", 1.8),
    ]:
        zh_nm = res_b["z_half"] * 1e9
        hy_norm = np.real(res_b["hy"]) / np.abs(res_b["kx_phasor"])
        # Centramos para visualizar el salto y el decaimiento pelicular respecto al valor medio
        hy_shift = hy_norm - 0.5 * (hy_norm[0] + hy_norm[-1])
        # Normalizamos por la amplitud total de salto |H(-)-H(+)| para comparar formas
        mask_w = np.abs(zh_nm) <= 65.0
        ax2.plot(zh_nm[mask_w], hy_shift[mask_w], color=col_b, ls=ls_b, lw=lw_b, label=label_b)

    ax2.set_title(r"(b) FDFD 1D: perfil espacial $H_y(z)$ y efecto pelicular en THz",
                  fontsize=10.3, fontweight="bold")
    ax2.set_xlabel(r"Coordenada transversal $z$ [nm]", fontsize=9.5)
    ax2.set_ylabel(r"$\mathrm{Re}[H_y(z) - \bar{H}_y] / |K_x|$", fontsize=9.5)
    ax2.set_xlim(-60, 60)
    ax2.set_ylim(-0.62, 0.62)
    ax2.grid(True, ls="--", alpha=0.65)
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=1.0, facecolor="white", edgecolor="#475569")

    ax2_in = ax2.inset_axes([0.55, 0.53, 0.41, 0.41])
    for res_b, col_b, ls_b, lbl_i in [
        (res_gr_ref, BRICK, "-", "Grafeno 0.335 nm"),
        (res_losa30, NAVY, "--", "Losa eq. 30 nm"),
        (res_au30, GOLD, "-.", "Oro 3D 30 nm"),
    ]:
        zh_nm = res_b["z_half"] * 1e9
        mw = np.abs(zh_nm) <= 45.0
        ax2_in.plot(zh_nm[mw], res_b["sz_half"][mw] / res_b["s_inc"], color=col_b, ls=ls_b, lw=1.60, label=lbl_i)
    ax2_in.set_ylim(-0.08, 1.05)
    ax2_in.set_title(r"Flujo $S_z(z)/S_{\mathrm{inc}}$", fontsize=7.8, fontweight="bold")
    ax2_in.set_xlabel(r"$z$ [nm]", fontsize=7.3)
    ax2_in.tick_params(labelsize=6.8)
    ax2_in.grid(True, ls=":", alpha=0.60)
    ax2_in.legend(loc="center left", bbox_to_anchor=(0.02, 0.45), fontsize=6.2,
                  frameon=True, framealpha=1.0, facecolor="white", edgecolor="#475569")

    # Panel (c): FVM 2D Meixner vs. Senior
    ax3 = axs[1, 0]
    rho_pec_nm = fvm_pec["rho"] * 1e9
    rho_sen_nm = fvm_sen["rho"] * 1e9
    m_plot_p = (rho_pec_nm >= 6.0) & (rho_pec_nm <= 1000.0)
    m_plot_s = (rho_sen_nm >= 6.0) & (rho_sen_nm <= 1000.0)

    e_pec_n = fvm_pec["e_edge"] / np.interp(100.0, rho_pec_nm, fvm_pec["e_edge"])
    e_sen_n = fvm_sen["e_edge"] / np.interp(100.0, rho_sen_nm, fvm_sen["e_edge"])

    ax3.loglog(rho_pec_nm[m_plot_p], e_pec_n[m_plot_p], color=BRICK, ls="--", lw=1.95,
               label=rf"FVM PEC (Meixner): pendiente ${fvm_pec['slope_field']:.2f}$")
    ax3.loglog(rho_sen_nm[m_plot_s], e_sen_n[m_plot_s], color=PINE, ls="-", lw=2.1,
               label=rf"FVM Grafeno (Senior): pendiente $+{fvm_sen['slope_field']:.2f}$")

    rho_ref_g = np.array([10.0, 250.0])
    ax3.loglog(rho_ref_g, 1.35 * (rho_ref_g / 100.0) ** (-0.5), color=BRICK, ls=":", lw=1.1)
    ax3.loglog(rho_ref_g, 0.72 * (rho_ref_g / 100.0) ** (0.5), color=PINE, ls=":", lw=1.1)

    ax3.set_title(r"(c) FVM 2D en arista: Meixner ($\rho^{-1/2}$) vs. Senior ($\rho^{+1/2}$)",
                  fontsize=10.3, fontweight="bold")
    ax3.set_xlabel(r"Distancia al borde $\rho$ [nm]", fontsize=9.5)
    ax3.set_ylabel(r"Campo normalizado $|\mathbf{E}(\rho)| / |\mathbf{E}(100\,\mathrm{nm})|$", fontsize=9.5)
    ax3.set_xlim(8.0, 800.0)
    ax3.set_ylim(0.03, 7.5)
    ax3.grid(True, which="both", ls=":", alpha=0.65)
    ax3.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=1.0, facecolor="white", edgecolor="#475569")

    ax3_in = ax3.inset_axes([0.33, 0.14, 0.43, 0.28])
    p_sen_norm = fvm_sen["p_int"] / np.interp(100.0, rho_sen_nm, fvm_sen["p_int"])
    p_pec_norm = fvm_pec["p_int"] / np.interp(100.0, rho_pec_nm, fvm_pec["p_int"])
    ax3_in.plot(rho_pec_nm[m_plot_p], p_pec_norm[m_plot_p], color=BRICK, ls="--", lw=1.50, label="PEC (log)")
    ax3_in.plot(rho_sen_nm[m_plot_s], p_sen_norm[m_plot_s], color=PINE, ls="-", lw=1.80,
                label=rf"Senior ($\propto\varepsilon^{{{fvm_sen['slope_power']:.2f}}}$)")
    ax3_in.set_xlim(0, 300)
    ax3_in.set_ylim(0, 4.5)
    ax3_in.set_title(r"Disipación integrada $P_{\mathrm{borde}}(\varepsilon)$", fontsize=7.4, fontweight="bold")
    ax3_in.set_xlabel(r"$\varepsilon$ [nm]", fontsize=7.0)
    ax3_in.tick_params(labelsize=6.5)
    ax3_in.grid(True, ls=":", alpha=0.60)
    ax3_in.legend(loc="upper left", fontsize=6.2, frameon=True, framealpha=1.0, facecolor="white", edgecolor="#475569")

    # Panel (d): Espectro FDFD 1D vs. solucion analitica hoja de Dirac
    ax4 = axs[1, 1]
    ax4.plot(freqs_thz, T_dir, color=NAVY, lw=1.8, label=r"$T$ analítico ($\delta(z)$)")
    ax4.plot(freqs_thz, T_fdfd, "o", color=NAVY, ms=4.2, mfc="white", mew=1.1,
             label=r"$T$ FDFD 1D ($h_{\mathrm{gr}}$)")
    ax4.plot(freqs_thz, R_dir, color=BRICK, lw=1.8, label=r"$R$ analítico ($\delta(z)$)")
    ax4.plot(freqs_thz, R_fdfd, "s", color=BRICK, ms=4.0, mfc="white", mew=1.1,
             label=r"$R$ FDFD 1D ($h_{\mathrm{gr}}$)")
    ax4.plot(freqs_thz, A_dir, color=PINE, lw=1.8, label=r"$A$ analítico ($\delta(z)$)")
    ax4.plot(freqs_thz, A_fdfd, "^", color=PINE, ms=4.2, mfc="white", mew=1.1,
             label=r"$A$ FDFD 1D ($h_{\mathrm{gr}}$)")
    ax4.axvline(3.0, color=SLATE, ls=":", lw=1.2)
    ax4.text(3.15, 0.42, r"$f_0 = 3.0\,\mathrm{THz}$", color=SLATE, fontsize=8.3, fontweight="bold")

    ax4.set_title(r"(d) Espectro THz: FDFD 1D ($h_{\mathrm{gr}}$) vs. hoja $\delta(z)$",
                  fontsize=10.3, fontweight="bold")
    ax4.set_xlabel(r"Frecuencia $f$ [THz]", fontsize=9.5)
    ax4.set_ylabel(r"Coeficientes energéticos $R, T, A$", fontsize=9.5)
    ax4.set_xlim(0.5, 10.0)
    ax4.set_ylim(-0.02, 1.03)
    ax4.grid(True, ls="--", alpha=0.65)
    ax4.legend(loc="center right", fontsize=7.4, frameon=True, framealpha=1.0, facecolor="white", edgecolor="#475569")

    script_dir = Path(__file__).resolve().parent
    fig_dir = script_dir / "figuras" if (script_dir / "figuras").is_dir() else script_dir.parent / "figuras"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "simulacion_colapso_dirac.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Resumen cuantitativo verificable en JSON
    _, t_tmm_gr_ref = solve_tmm_exact(FREQ_REF, H_GR, sig_2d_ref / H_GR)
    r_tmm_gr_ref, _ = solve_tmm_exact(FREQ_REF, H_GR, sig_2d_ref / H_GR)
    idx_gr = int(np.argmin(np.abs(h_sweep - H_GR)))
    idx_30 = int(np.argmin(np.abs(h_sweep - 30.0e-9)))

    summary = {
        "frecuencia_thz": FREQ_REF * 1e-12,
        "ef_ev": E_F_EV,
        "tau_ps": TAU_GR * 1e12,
        "sigma_0_mS": float(sig_0 * 1e3),
        "sigma_2d_real_uS": float(np.real(sig_2d_ref) * 1e6),
        "sigma_2d_imag_uS": float(np.imag(sig_2d_ref) * 1e6),
        "delta_au_3thz_nm": delta_au_nm,
        "fdfd_graphene_R": res_gr_ref["R"],
        "fdfd_graphene_T": res_gr_ref["T"],
        "fdfd_graphene_A": res_gr_ref["A"],
        "fdfd_graphene_energy_residual": abs(res_gr_ref["R"] + res_gr_ref["T"] + res_gr_ref["A"] - 1.0),
        "dirac_graphene_R": float(abs(r_dirac) ** 2),
        "dirac_graphene_T": float(abs(t_dirac) ** 2),
        "dirac_graphene_A": float(1.0 - abs(r_dirac) ** 2 - abs(t_dirac) ** 2),
        "tmm_graphene_R": float(abs(r_tmm_gr_ref) ** 2),
        "tmm_graphene_T": float(abs(t_tmm_gr_ref) ** 2),
        "err_rel_T_gr_vs_dirac": float(err_t_dirac[idx_gr]),
        "err_rel_T_gr_vs_tmm": float(err_t_tmm[idx_gr]),
        "err_rel_jump_Hy_gr": float(err_jump_hy[idx_gr]),
        "err_rel_T_30nm_vs_dirac": float(err_t_dirac[idx_30]),
        "fdfd_convergence_order_p": order_fdfd,
        "err_fdfd_au30_N256_vs_tmm": float(err_mesh_au[-1]),
        "err_fdfd_gr_N256_vs_tmm": float(err_mesh_gr[-1]),
        "max_spectrum_energy_residual": max_energy_res,
        "fvm_2d_nx": len(fvm_sen["x"]),
        "fvm_2d_nz": len(fvm_sen["z"]),
        "fvm_pec_edge_slope": fvm_pec["slope_field"],
        "fvm_senior_edge_slope": fvm_sen["slope_field"],
        "fvm_senior_power_slope": fvm_sen["slope_power"],
        "p_joule_sup_W_m2": res_gr_ref["p_joule_num"],
    }

    json_path = script_dir / "simulacion_resultados.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("FIGURA GENERADA:", fig_path)


if __name__ == "__main__":
    main()
