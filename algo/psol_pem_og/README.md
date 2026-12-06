# PSOL Consistency & Closed-Loop Prediction-Error Minimization (PEM) Prototype

Self-contained Python simulator, estimator benchmark, and figure generator illustrating passive optical-gain (`WFSfact = 1/g_true`) estimation from pseudo-open-loop (PSOL) consistency and closed-loop PEM, its lag-$d$ signature in `modalwhite`, and its bias-variance trade-off against CACAO's exogenous Instrumental-Variables probe (`cacao-fpsexec-modalog`).

## Files

- [`psol_pem_proto.py`](file:///home/guyon/src/cacao-work/algo/psol_pem_og/psol_pem_proto.py) — Closed-loop modal AO simulator (AR(1), AR(2), and Conan/von Kármán turbulence; leaky integrator and AR predictive controllers; integer and fractional latency $\tau$), passive PSOL/PEM estimators (`Raw`, $\Delta^1$, $\Delta^2$, fixed/adaptive AR($p$)), `modalwhite`-compatible ACF/XCF/Bartlett $\tilde{Q}$ diagnostics, `modalog`-compatible exogenous IV estimator, exact bias decomposition verifier, radial 40-mode benchmark, and 20-mode live online `WFSfact` tracker.
- [`make_figures.py`](file:///home/guyon/src/cacao-work/algo/psol_pem_og/make_figures.py) — Generates the four publication-grade PNG figures:
  1. [`fig1_step_leakage_anatomy.png`](file:///home/guyon/src/cacao-work/algo/psol_pem_og/fig1_step_leakage_anatomy.png) — Time-domain DM step leakage in `OL[t]`, causal lag-$d$ spike, `modalwhite` `MA(d-1)` cliff breakdown, and lag-$d$ diagnostics vs $\mathrm{WFSfact}\cdot g_{\mathrm{true}}$.
  2. [`fig2_pem_cost_and_whitening.png`](file:///home/guyon/src/cacao-work/algo/psol_pem_og/fig2_pem_cost_and_whitening.png) — Scaling trap (`Var(OL)` vs WFS-unit PEM), PEM cost valley vs whitening order & Szegő flattening, spectral pseudo-probe mechanism, and exact ensemble bias decomposition ($B_{\mathrm{turb}}$ vs $B_{\mathrm{noise}}$).
  3. [`fig3_passive_pem_vs_iv_bias.png`](file:///home/guyon/src/cacao-work/algo/psol_pem_og/fig3_passive_pem_vs_iv_bias.png) — Monte Carlo accuracy across turbulence/controllers, star brightness (SNR) sweep, $\deg(F) < \lfloor\tau\rfloor$ latency limit, and 40-mode radial OG resolution.
  4. [`fig4_online_passive_tracker.png`](file:///home/guyon/src/cacao-work/algo/psol_pem_og/fig4_online_passive_tracker.png) — 12 s live 20-mode closed-loop global/low-order `WFSfact` tracker under a two-sided seeing drop ($g: 0.80 \to 0.40$) and seeing surge ($g \to 1.38$).
- [`benchmark_results.json`](file:///home/guyon/src/cacao-work/algo/psol_pem_og/benchmark_results.json) — Quantitative numerical dump from the benchmark suite.

## Reproduce

```bash
source /home/guyon/src/cacao-work/env.sh
cd /home/guyon/src/cacao-work/algo/psol_pem_og
"$PYTHON_BIN" psol_pem_proto.py --out-dir .
"$PYTHON_BIN" make_figures.py --out-dir .
```

## Sign Convention Note

The prototype uses the prompt's sign convention ($u \approx +\phi$):

$$w[t] = g_{\mathrm{true}}\big(\phi[t] - u[t - d]\big) + n[t], \qquad \mathrm{OL}[t] = u[t - d] + \mathrm{WFSfact}\cdot w[t].$$

CACAO's [`modalfilter.c`](file:///home/guyon/src/cacao/AOloopControl/modalfilter.c#L1138-L1153) and [`modalwhite.c`](file:///home/guyon/src/cacao/AOloopControl/modalwhite.c#L758-L787) use the opposite DM sign $u_{\mathrm{DM}} = -u \approx -\phi$, giving $w[t] = g_{\mathrm{true}}(\phi[t] + u_{\mathrm{DM}}[t-d]) + n[t]$ and $\mathrm{OL}[t] = \mathrm{WFSfact}\cdot w[t] - u_{\mathrm{DM}}[t-d]$. Every identity is algebraically identical under $u_{\mathrm{DM}} = -u$, with `r_wu(d)` flipping sign (`compute_modalwhite_metrics(..., cacao_sign=True)`).
