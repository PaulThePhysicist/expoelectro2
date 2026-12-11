# Colapso del Volumen y Formulación Distribucional de Dirac en Grafeno Monocapa

Repositorio del proyecto semestral de **Electrodinámica Clásica II (SIA 2016659)** — Universidad Nacional de Colombia, Sede Bogotá (Semestre 2026-II).

- **Estudiante:** Paul Nicolás Martínez (`pamartinezp@unal.edu.co`)
- **Docente:** Prof. Juan Domingo Baena Doello, Ph.D. (`jdbaenad@unal.edu.co`)
- **Presentación interactiva en línea:** https://paulthephysicist.github.io/expoelectro2/

---

## Estructura del repositorio

```text
.
├── index.html                                      # Presentación interactiva (GitHub Pages)
├── .nojekyll
├── README.md
└── simulaciones/
    ├── solver_hito01_maxwell.py                    # Suite FDFD 1D (vs. TMM/Dirac) + FVM 2D en arista
    ├── mom_1d_borde.py                             # Validación integral MoM-Galerkin 1D en tira 2D
    ├── requirements.txt                            # Dependencias Python
    ├── simulacion_hito01_results.json              # Resumen numérico generado a 3.0 THz
    └── figuras/
        └── simulacion_hito01_colapso_dirac.png     # Gráfica maestra de 4 paneles (300 DPI)
```

---

## Descripción de los resolvedores numéricos

Parámetros físicos de referencia del grafeno monocapa dopado a $f_0 = 3{,}0\ \text{THz}$ ($e^{-i\omega t}$):
$E_F = 0{,}40\ \text{eV}$, $\tau = 0{,}50\ \text{ps}$, $h_{\mathrm{gr}} = 0{,}335\ \text{nm}$, $\sigma_{\mathrm{2D}}(\omega_0) \approx (262{,}09 + i\,2470{,}16)\ \mu\text{S}$.

1. **`simulaciones/solver_hito01_maxwell.py`**
   - **FDFD 1D en malla escalonada graduada:** resuelve las ecuaciones armónicas 1D de Maxwell con fronteras absorbentes de segundo orden en $z = \pm 4{,}0\ \mu\text{m}$, contrastado frente a la Matriz de Transferencia exacta (TMM), al límite analítico $\mathbf{J} = \mathbf{K}\delta(z)$ y a películas de oro 3D de Drude ($\sigma_{\mathrm{DC}} = 4{,}1\times 10^7\ \text{S/m}$, $\tau_{\mathrm{Au}} = 27\ \text{fs}$, $\delta_{\mathrm{Au}} \approx 39{,}9\ \text{nm}$).
   - **FVM 2D en malla graduada dispersa:** resuelve $\nabla\cdot(\varepsilon_0\nabla\Phi)=0$ en $[-4,4]\ \mu\text{m}\times[0,4]\ \mu\text{m}$ ($\Delta_0 = 0{,}8\ \text{nm}$, $123\times 62$ nodos) alrededor de la arista $(0,0)$, comparando la condición PEC de Meixner ($\Phi=0$ en $x\ge 0$) frente a la condición resistivo-inductiva de Senior con $K_x(0)=0$.
   - Genera `simulacion_hito01_results.json` y `figuras/simulacion_hito01_colapso_dirac.png`.

2. **`simulaciones/mom_1d_borde.py`**
   - **Método de Momentos (MoM-Galerkin 1D):** resuelve la ecuación integral EFIE sobre una tira bidimensional de ancho $w = 4{,}0\ \mu\text{m}$ con $N = 600$ funciones base triangulares (*rooftop*, $\Delta x = 6{,}66\ \text{nm}$) sin discretizar el vacío circundante, verificando el exponente de Senior en borde, su convergencia ($N=100\text{--}800$) y el realce inductivo-cinético de corriente frente al PEC ($\omega\tau \approx 9{,}42$).

---

## Métricas principales verificadas a $3{,}0\ \text{THz}$

| Método | Prueba / Magnitud | Valor numérico | Referencia teórica |
| :--- | :--- | :---: | :---: |
| FDFD 1D | Orden espacial frente a TMM (Au 30 nm) | $p = 1{,}992$ | $2{,}000$ ($\mathcal{O}(\Delta z^2)$) |
| FDFD 1D | Error relativo en $T$ ($h_{\mathrm{gr}} = 0{,}335\ \text{nm}$) | $3{,}87 \times 10^{-6}$ | $0$ ($h \to 0^+$) |
| FDFD 1D | Residual del salto magnético $\llbracket H_y\rrbracket$ | $2{,}33 \times 10^{-5}$ | $0$ ($\llbracket H_y\rrbracket = -K_x$) |
| FDFD 1D | $R / T / A$ grafeno | $0{,}1662 / 0{,}7589 / 0{,}0749$ | $0{,}1662 / 0{,}7589 / 0{,}0749$ |
| FDFD 1D | Conservación $|R + T + A - 1|$ ($0{,}5\text{--}10\ \text{THz}$) | $< 10^{-15}$ | $0$ |
| FVM 2D | Exponente de borde PEC (Meixner) | $-0{,}481$ | $-0{,}500$ |
| FVM 2D | Exponente de borde Senior (grafeno) | $+0{,}506$ | $+0{,}500$ |
| FVM 2D | Exponente $P_{\mathrm{borde}}(\varepsilon)$ Senior | $1{,}983$ | $2{,}000$ |
| MoM 1D | Exponente Senior y realce de pico $|K_x|$ | $+0{,}502 \;\cdot\; +31{,}3\%$ | $+0{,}500$ |

---

## Ejecución local

```bash
cd simulaciones
pip install -r requirements.txt
python solver_hito01_maxwell.py
python mom_1d_borde.py
```
