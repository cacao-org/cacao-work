# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""SCExAO Non-Modulated PyWFS Two-Channel Real+Imaginary WFS-to-PSF study and report generator.

Study conventions:
  - Strictly non-modulated Pyramid WFS (`mod = 0 λ/D`) only (no modulated pyramid).
  - Strictly full `1/sqrt(I_ref)` whitened intensity (`Int`) mode only (no classical slopes).
  - Core model: `I(u, t) = (A_0(u) + e_R(u)^T a(t))^2 + (e_I(u)^T a(t))^2` (`2K + 1` params/px),
    learned via Stage 1 Stein spectral initialization + Stage 2 Levenberg-Marquardt.
"""
