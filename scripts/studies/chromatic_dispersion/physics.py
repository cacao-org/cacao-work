#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exact 3D Snell chromatic dispersion & AO188 ADC physics engine.

Models:
  1. Maunakea moist-air refractivity (Ciddor 1996) + spherical-atmosphere
     refraction (Seidelmann 1992) matching `cacaosim_disp.c` across 0.40-2.50 um.
  2. Exact 37-ray 3D vector Snell transmissive optical element ray tracer +
     Hamilton OPL Zernike fitter matching `cacaosim_optic.c` across all 8
     Subaru AO188 / LTAO / NIRWFS v2 / SCExAO hardware prescriptions, extended
     with exact converging-beam wedge exit-angle pupil shear.
  3. Exact 6-interface 3D vector Snell thick-prism ray tracer for the Subaru
     AO188 ADC (`AO188_112312.zmx` S28-S46, Ohara S-LAH60 / S-BAH27), yielding
     both sky angular deflection and thick-prism chromatic pupil shear across
     0.40-2.50 um, plus Egner (2009) Table 10/11 calibrated comparison curves.
  4. Full 2D `(elevation, azimuth)` ADC optimization (exact 3D Snell refinement
     over prism angles `(theta1, theta2)` / `(psi, PA_adc)`) comparing the
     default AO188 `whole` LUT against band-optimized total (atm + instrument)
     cancellation from zenith (90 deg) down to 20 deg elevation.
  5. Nanoscribe IP-S focal-plane cone-on-pedestal coronagraph mask chromatic
     dispersion `n_hybrid(lambda)`, PMMA vibrational extinction `k(lambda)`,
     optical phase delay, cone angular radius, and bulk absorption across
     0.60-2.40 um (matching `OpticsMaterials/optmat_ips.c` and
     `cacaosim_coro_engine.c`).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

RAD2MAS = 206264806.24709636
DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi

# Subaru Telescope / Maunakea summit canonical parameters (ao3k_scexao.bench)
TEL_DIAM_M = 7.95
SCEXAO_BEAM_MM = 18.0
AO188_BEAM_MM = 90.0
ADC_BEAM_MAG = TEL_DIAM_M / (AO188_BEAM_MM * 1.0e-3)  # 88.3333...
SITE_ALT_M = 4205.0
SITE_LAT_DEG = 19.8255
ATM_PRESSURE_HPA = 615.0
ATM_TEMP_C = 2.0
ATM_RH_PCT = 20.0
REF_LAM_UM = 1.65

# Unnormalized Wyant -> Noll RMS conversion factors on unit circular pupil disk
ZERN_NAMES = ("Z4_focus", "Z6_astig0", "Z5_astig45", "Z8_comax", "Z7_comay", "Z11_spher")
ZERN_NOLL_DIV = np.array(
    [
        math.sqrt(3.0),  # Z4:  2*r^2 - 1
        math.sqrt(6.0),  # Z6:  u^2 - v^2
        math.sqrt(6.0),  # Z5:  2*u*v
        math.sqrt(8.0),  # Z8:  (3*r^2 - 2)*u
        math.sqrt(8.0),  # Z7:  (3*r^2 - 2)*v
        math.sqrt(5.0),  # Z11: 6*r^4 - 6*r^2 + 1
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class SpectralBand:
    """Spectral passband definition for chromatic dispersion & aberration analysis."""

    key: str
    label: str
    short_label: str
    lam_min_um: float
    lam_max_um: float
    arm: str  # "vis" (reflected off 940 nm dichroic) or "ir" (transmitted through 940 nm dichroic)
    category: str  # "broad_vis", "broad_ir", or "filter_ir"
    notes: str

    @property
    def lam_cen_um(self) -> float:
        return 0.5 * (self.lam_min_um + self.lam_max_um)

    @property
    def ld_mas(self) -> float:
        """Diffraction limit lambda_c / D [mas] on Subaru 7.95 m primary."""
        return (self.lam_cen_um * 1.0e-6 / TEL_DIAM_M) * RAD2MAS


# All 8 spectral bands requested for the report
SPECTRAL_BANDS: tuple[SpectralBand, ...] = (
    SpectralBand(
        key="VIS_600_800",
        label="VIS 600-800 nm",
        short_label="VIS 600-800",
        lam_min_um=0.600,
        lam_max_um=0.800,
        arm="vis",
        category="broad_vis",
        notes="Visible PyWFS / VAMPIRES blue-red channel (reflected off 940 nm dichroic)",
    ),
    SpectralBand(
        key="VIS_800_900",
        label="VIS 800-900 nm",
        short_label="VIS 800-900",
        lam_min_um=0.800,
        lam_max_um=0.900,
        arm="vis",
        category="broad_vis",
        notes="Far-red visible channel below 940 nm VIS/IR dichroic cut",
    ),
    SpectralBand(
        key="VIS_600_900",
        label="VIS 600-900 nm",
        short_label="VIS 600-900",
        lam_min_um=0.600,
        lam_max_um=0.900,
        arm="vis",
        category="broad_vis",
        notes="Full broadband SCExAO visible arm (600-900 nm)",
    ),
    SpectralBand(
        key="IR_900_2500",
        label="IR 900-2500 nm",
        short_label="IR 900-2500",
        lam_min_um=0.900,
        lam_max_um=2.500,
        arm="ir",
        category="broad_ir",
        notes="Full broadband NIR science & IFS range (transmitted through 940 nm dichroic)",
    ),
    SpectralBand(
        key="I",
        label="I-band (700-900 nm)",
        short_label="I (700-900)",
        lam_min_um=0.700,
        lam_max_um=0.900,
        arm="vis",
        category="filter_ir",
        notes="Cousins/Subaru I filter (700-900 nm; reflects off 940 nm dichroic on SCExAO)",
    ),
    SpectralBand(
        key="J",
        label="J-band (1175-1345 nm)",
        short_label="J (1175-1345)",
        lam_min_um=1.175,
        lam_max_um=1.345,
        arm="ir",
        category="filter_ir",
        notes="MKO / Subaru AO188 Egner (2009) J filter (SCExAO IR transmitted path)",
    ),
    SpectralBand(
        key="H",
        label="H-band (1500-1780 nm)",
        short_label="H (1500-1780)",
        lam_min_um=1.500,
        lam_max_um=1.780,
        arm="ir",
        category="filter_ir",
        notes="MKO / Subaru AO188 Egner (2009) H coronagraphic science filter",
    ),
    SpectralBand(
        key="K",
        label="K-band (2030-2370 nm)",
        short_label="K (2030-2370)",
        lam_min_um=2.030,
        lam_max_um=2.370,
        arm="ir",
        category="filter_ir",
        notes="MKO / Subaru AO188 Egner (2009) K filter (strong SiO2 & ADC IR dispersion)",
    ),
)

BAND_BY_KEY: dict[str, SpectralBand] = {b.key: b for b in SPECTRAL_BANDS}


@dataclass(frozen=True)
class OpticSpec:
    """Transmissive internal optical component prescription (matches cacaosim_optic.c)."""

    preset_id: int
    key: str
    label: str
    default_in: bool
    arm_scope: str  # "common", "ir_only", "optional", "bs1_swap"
    mat1: str
    thick1_mm: float
    aoi1_deg: float
    azim1_deg: float = 0.0
    wedge1_deg: float = 0.0
    wedge1_azim_deg: float = 0.0
    mat2: str = ""
    thick2_mm: float = 0.0
    aoi2_deg: float = 0.0
    azim2_deg: float = 0.0
    wedge2_deg: float = 0.0
    wedge2_azim_deg: float = 0.0
    n_pass: int = 1
    f_num: float = 0.0
    z_foc_mm: float = 150.0
    beam_diam_mm: float = 18.0
    source_ref: str = ""


OPTIC_PRESETS: tuple[OpticSpec, ...] = (
    OpticSpec(
        preset_id=1,
        key="ao188_hwp",
        label="AO188 Superachromatic HWP",
        default_in=False,
        arm_scope="optional",
        mat1="Quartz",
        thick1_mm=1.653,
        aoi1_deg=0.0,
        mat2="MgF2",
        thick2_mm=1.291,
        aoi2_deg=0.0,
        f_num=13.6,
        z_foc_mm=150.0,
        source_ref="McIntosh et al. (2026); f/13.6 converging, OUT by default",
    ),
    OpticSpec(
        preset_id=2,
        key="ao188_bs_scexao",
        label="AO188 BS1 SCExAO",
        default_in=True,
        arm_scope="common",
        mat1="SiO2",
        thick1_mm=3.0,
        aoi1_deg=45.0,
        azim1_deg=0.0,
        f_num=13.92,
        z_foc_mm=676.12,
        source_ref="NBS_bs_config; 3.0 mm SiO2 @ 45 deg, f/13.92, IN by default",
    ),
    OpticSpec(
        preset_id=3,
        key="ao188_bs_ircs",
        label="AO188 BS1 IRCS",
        default_in=False,
        arm_scope="bs1_swap",
        mat1="CaF2",
        thick1_mm=20.43,
        aoi1_deg=45.007,
        azim1_deg=0.0,
        wedge1_deg=0.197,
        f_num=13.92,
        z_foc_mm=676.12,
        source_ref="AO188_112312.zmx S58-S64; 20.43 mm CaF2 @ 45.007 deg + 0.197 deg wedge",
    ),
    OpticSpec(
        preset_id=4,
        key="ao188_bs_ltao",
        label="AO188 BS1 LTAO",
        default_in=False,
        arm_scope="bs1_swap",
        mat1="SiO2",
        thick1_mm=20.0,
        aoi1_deg=45.0,
        azim1_deg=0.0,
        f_num=13.92,
        z_foc_mm=676.12,
        source_ref="NBS_bs_config_911; 20.0 mm SiO2 @ 45 deg, f/13.92",
    ),
    OpticSpec(
        preset_id=5,
        key="ltao_pickoff_comp",
        label="LTAO 589 nm Pickoff + BaF2 Comp.",
        default_in=False,
        arm_scope="optional",
        mat1="SiO2",
        thick1_mm=10.16,
        aoi1_deg=45.0,
        azim1_deg=0.0,
        mat2="BaF2",
        thick2_mm=11.0,
        aoi2_deg=45.0,
        azim2_deg=90.0,
        f_num=13.92,
        z_foc_mm=500.0,
        source_ref="10.16 mm SiO2 (az=0) + 11.0 mm BaF2 (az=90) crossed @ 45 deg, OUT by default",
    ),
    OpticSpec(
        preset_id=6,
        key="nirwfs_v2",
        label="NIRWFS v2 Pickoff Substrate",
        default_in=True,
        arm_scope="common",
        mat1="SiO2",
        thick1_mm=5.0,
        aoi1_deg=12.0,
        azim1_deg=0.0,
        f_num=-13.92,
        z_foc_mm=150.0,
        source_ref="5.0 mm IRFS @ 12 deg, f/-13.92 diverging (transmitted into SCExAO), IN",
    ),
    OpticSpec(
        preset_id=7,
        key="scexao_dm_window",
        label="SCExAO 2kDM Protective Window",
        default_in=True,
        arm_scope="common",
        mat1="SiO2",
        thick1_mm=12.0,
        aoi1_deg=5.0,
        azim1_deg=0.0,
        n_pass=2,
        f_num=0.0,
        beam_diam_mm=18.0,
        source_ref="Jovanovic (2015); 12.0 mm IRFS @ 5 deg, 2-pass, 18 mm coll., IN",
    ),
    OpticSpec(
        preset_id=8,
        key="scexao_vis_ir_dichro",
        label="SCExAO Main 940 nm VIS/IR Dichroic",
        default_in=True,
        arm_scope="ir_only",
        mat1="SiO2",
        thick1_mm=7.0,
        aoi1_deg=45.0,
        azim1_deg=0.0,
        n_pass=1,
        f_num=0.0,
        beam_diam_mm=18.0,
        source_ref="Jovanovic (2015); 7.0 mm IRFS @ 45 deg, 18 mm coll. (IR arm trans., VIS refl.)",
    ),
)

OPTIC_BY_KEY: dict[str, OpticSpec] = {o.key: o for o in OPTIC_PRESETS}


@dataclass(frozen=True)
class IpsConeFpmPreset:
    """SCExAO Nanoscribe IP-S cone-on-pedestal FPM preset (matches cacaosim_coro_engine.c)."""

    key: str
    label: str
    diam_um: float
    h_cone_um: float
    h_ped_um: float = 6.0
    f_num: float = 28.33
    r_apex_um: float = 1.0
    rough_nm: float = 7.5
    default_in: bool = False

    @property
    def radius_um(self) -> float:
        return 0.5 * self.diam_um

    @property
    def h_total_um(self) -> float:
        return self.h_cone_um + self.h_ped_um

    @property
    def h_apex_rounded_um(self) -> float:
        """Exact peak height at r=0 with hyperbolic apex rounding (cacaosim_coro_engine.c)."""
        r = self.radius_um
        return self.h_ped_um + (self.h_cone_um / r) * (math.hypot(r, self.r_apex_um) - self.r_apex_um)


IPS_FPM_PRESETS: tuple[IpsConeFpmPreset, ...] = (
    IpsConeFpmPreset(
        key="scexao_ips_170",
        label="SCExAO IP-S 170 μm (default)",
        diam_um=170.0,
        h_cone_um=7.37,
        default_in=True,
    ),
    IpsConeFpmPreset(
        key="scexao_ips_200",
        label="SCExAO IP-S 200 μm",
        diam_um=200.0,
        h_cone_um=8.14,
    ),
    IpsConeFpmPreset(
        key="scexao_ips_240",
        label="SCExAO IP-S 240 μm",
        diam_um=240.0,
        h_cone_um=10.14,
    ),
    IpsConeFpmPreset(
        key="scexao_ips_290",
        label="SCExAO IP-S 290 μm",
        diam_um=290.0,
        h_cone_um=12.06,
    ),
)

IPS_FPM_BY_KEY: dict[str, IpsConeFpmPreset] = {p.key: p for p in IPS_FPM_PRESETS}


# =====================================================================
# 1. VERIFIED SELLMEIER / GHOSH MATERIAL CATALOG, IP-S & CIDDOR AIR
# =====================================================================

# Nanoscribe IP-S hybrid dispersion (Schmid et al. 2019 AGF 1.00-1.65 um +
# offset-matched PMMA NIR 1.70-2.40 um) and PMMA vibrational absorption k(lam),
# matching OpticsMaterials/optmat_ips.c and cacaosim/src/optic/cacaosim_optic.c.
_IPS_LAM_UM = np.array(
    [1.00, 1.25, 1.40, 1.60, 1.65, 1.70, 1.75, 1.80, 1.90, 2.00, 2.10, 2.20, 2.30, 2.40],
    dtype=np.float64,
)
_IPS_N = np.array(
    [
        1.50172,
        1.49940,
        1.49797,
        1.49447,
        1.49256,
        1.49214,
        1.49186,
        1.49161,
        1.49168,
        1.49096,
        1.48720,
        1.48743,
        1.48613,
        1.48806,
    ],
    dtype=np.float64,
)
_IPS_K = np.array(
    [
        1.21e-07,
        1.18e-06,
        1.11e-05,
        5.14e-06,
        1.82e-05,
        6.74e-05,
        4.16e-05,
        2.56e-05,
        6.07e-05,
        2.34e-05,
        3.75e-05,
        8.09e-05,
        5.01e-03,
        5.18e-03,
    ],
    dtype=np.float64,
)
_IPS_CAUCHY_B = 0.00426  # Schmid et al. (2019) continuous Cauchy extension < 1.00 um


def ips_n_hybrid(lam_um: np.ndarray | float) -> np.ndarray:
    """Nanoscribe IP-S refractive index n_hybrid(lam) matching optmat_ips.c exactly."""
    lam = np.asarray(lam_um, dtype=np.float64)
    l_cauchy = np.maximum(0.35, lam)
    n_cauchy = _IPS_N[0] + _IPS_CAUCHY_B * (1.0 / (l_cauchy * l_cauchy) - 1.0)
    n_tab = np.interp(lam, _IPS_LAM_UM, _IPS_N)
    return np.where(lam < _IPS_LAM_UM[0], n_cauchy, n_tab)


def ips_extinction_k(lam_um: np.ndarray | float) -> np.ndarray:
    """Nanoscribe IP-S / PMMA vibrational extinction k(lam) matching optmat_ips.c exactly."""
    lam = np.asarray(lam_um, dtype=np.float64)
    return np.interp(lam, _IPS_LAM_UM, _IPS_K)

_MAT_TABLE: dict[str, tuple[int, tuple[float, ...]]] = {
    "sio2": (0, (0.6961663, 0.4079426, 0.8974794, 0.004679148, 0.013512063, 97.9340025)),
    "quartz_o": (1, (1.28604141, 1.07044083, 0.0100585997, 1.10202242, 100.0, 0.0)),
    "quartz_e": (1, (1.28851804, 1.09509924, 0.0102101864, 1.15662475, 100.0, 0.0)),
    "mgf2_o": (0, (0.48755108, 0.39875031, 2.3120353, 0.0018821784, 0.0089518885, 566.13559)),
    "mgf2_e": (0, (0.41344023, 0.50497499, 2.4904862, 0.0013573786, 0.0082376717, 565.10775)),
    "caf2": (0, (0.5675888, 0.4710914, 3.8484723, 0.002526430, 0.010078333, 1200.5560)),
    "baf2": (0, (0.64335600, 0.50676200, 3.82610000, 0.003339569, 0.012029702, 2151.6981)),
    "s-lah60": (
        0,
        (1.95243469, 0.307100210, 1.56578094, 0.0106442437, 0.0456735302, 110.281410),
    ),
    "s-bah27": (
        0,
        (1.68939052, 0.133081013, 1.41165515, 0.0103598193, 0.0533982239, 126.515503),
    ),
}


def glass_n(name: str, lam_um: np.ndarray | float) -> np.ndarray:
    """Evaluate refractive index of verified optical glass/crystal at `lam_um` [um]."""
    lam = np.maximum(0.25, np.asarray(lam_um, dtype=np.float64))
    key = name.strip().lower()
    if key in ("", "air", "vacuum"):
        return np.ones_like(lam)
    if key in ("ip-s", "ips", "nanoscribe_ip-s", "nanoscribe_ips"):
        return ips_n_hybrid(lam)
    if key == "quartz":
        return 0.5 * (glass_n("quartz_o", lam) + glass_n("quartz_e", lam))
    if key == "mgf2":
        return 0.5 * (glass_n("mgf2_o", lam) + glass_n("mgf2_e", lam))
    if key in ("fs", "irfs", "f_silica", "fusedsilica"):
        key = "sio2"
    model, c = _MAT_TABLE[key]
    l2 = lam * lam
    if model == 1:
        n2 = c[0] + (c[1] * l2) / (l2 - c[2]) + (c[3] * l2) / (l2 - c[4])
    else:
        n2 = (
            1.0
            + (c[0] * l2) / (l2 - c[3])
            + (c[1] * l2) / (l2 - c[4])
            + (c[2] * l2) / (l2 - c[5])
        )
    return np.sqrt(np.maximum(1.0, n2))


def ciddor_n_minus_1(
    lam_um: np.ndarray | float,
    pressure_hpa: float = ATM_PRESSURE_HPA,
    temp_c: float = ATM_TEMP_C,
    rh_pct: float = ATM_RH_PCT,
) -> np.ndarray:
    """Ciddor (1996, Appl. Opt. 35, 1566) moist-air refractivity matching `cacaosim_disp.c`."""
    lam = np.maximum(0.20, np.asarray(lam_um, dtype=np.float64))
    if pressure_hpa <= 0.0:
        return np.zeros_like(lam)
    sigma2 = 1.0 / (lam * lam)
    t_k = max(150.0, float(temp_c) + 273.15)
    p_pa = float(pressure_hpa) * 100.0
    xc = 415.0

    n_as_m1 = (5792105.0 / (238.0185 - sigma2) + 167917.0 / (57.362 - sigma2)) * 1.0e-8
    n_ax_m1 = n_as_m1 * (1.0 + 0.534e-6 * (xc - 450.0))
    n_ws_m1 = (
        1.022
        * (295.235 + sigma2 * (2.6422 + sigma2 * (-0.032380 + sigma2 * 0.004028)))
        * 1.0e-8
    )

    rh = max(0.0, min(100.0, float(rh_pct)))
    svp = math.exp(
        1.2378847e-5 * t_k * t_k - 1.9121316e-2 * t_k + 33.93711047 - 6.3431645e3 / t_k
    )
    f_enh = 1.00062 + 3.14e-8 * p_pa + 5.6e-7 * temp_c * temp_c
    p_v = min(p_pa, (rh * 0.01) * f_enh * svp)
    x_w = p_v / p_pa

    pt = p_pa / t_k
    z_c = (
        1.0
        - pt
        * (
            1.58123e-6
            - 2.9331e-8 * temp_c
            + 1.1043e-10 * temp_c * temp_c
            + (5.707e-6 - 2.051e-8 * temp_c) * x_w
            + (1.9898e-4 - 2.376e-6 * temp_c) * x_w * x_w
        )
        + pt * pt * (1.83e-11 - 0.765e-8 * x_w * x_w)
    )

    r_gas = 8.314510
    m_a = 1.0e-3 * (28.9635 + 12.011e-6 * (xc - 400.0))
    m_w = 0.018015
    rho_axs = (101325.0 * m_a) / (0.9995922115 * r_gas * 288.15)
    rho_ws = (1333.0 * m_w) / (0.999621 * r_gas * 293.15)
    rho_a = ((p_pa * m_a) / (z_c * r_gas * t_k)) * (1.0 - x_w)
    rho_w = ((p_pa * m_w) / (z_c * r_gas * t_k)) * x_w
    return (rho_a / rho_axs) * n_ax_m1 + (rho_w / rho_ws) * n_ws_m1


def atm_disp_mas(
    lam_um: np.ndarray | float,
    el_deg: float,
    ref_lam_um: float = REF_LAM_UM,
    pressure_hpa: float = ATM_PRESSURE_HPA,
    temp_c: float = ATM_TEMP_C,
    rh_pct: float = ATM_RH_PCT,
    sphere_corr: bool = True,
) -> np.ndarray:
    """Maunakea differential atmospheric dispersion [mas] along +Elevation vs `ref_lam_um`."""
    lam = np.asarray(lam_um, dtype=np.float64)
    z_deg = 90.0 - float(el_deg)
    if z_deg <= 1.0e-6:
        return np.zeros_like(lam)
    z_deg = min(80.0, z_deg)
    tz = math.tan(z_deg * DEG2RAD)
    fac = tz * (1.0 - 0.001254 * (1.0 + tz * tz)) if sphere_corr else tz
    dn = ciddor_n_minus_1(lam, pressure_hpa, temp_c, rh_pct) - float(
        ciddor_n_minus_1(ref_lam_um, pressure_hpa, temp_c, rh_pct)
    )
    return dn * fac * RAD2MAS


# =====================================================================
# 2. EXACT 3D VECTOR SNELL TRANSMISSIVE OPTIC ENGINE (37-RAY OPL FIT)
# =====================================================================


def _build_pupil_pinv() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 37-ray pupil disk grid & 9x37 Zernike pseudoinverse (cacaosim_optic.c)."""
    us = [0.0]
    vs = [0.0]
    for r_ring, n_ring in ((0.35, 6), (0.68, 12), (0.95, 18)):
        for k in range(n_ring):
            ph = 2.0 * math.pi * k / n_ring
            us.append(r_ring * math.cos(ph))
            vs.append(r_ring * math.sin(ph))
    u = np.asarray(us, dtype=np.float64)
    v = np.asarray(vs, dtype=np.float64)
    u2 = u * u
    v2 = v * v
    r2 = u2 + v2
    basis = np.column_stack(
        [
            np.ones_like(u),
            u,
            v,
            2.0 * r2 - 1.0,
            u2 - v2,
            2.0 * u * v,
            (3.0 * r2 - 2.0) * u,
            (3.0 * r2 - 2.0) * v,
            6.0 * r2 * r2 - 6.0 * r2 + 1.0,
        ]
    )
    pinv = np.linalg.inv(basis.T @ basis) @ basis.T
    return u, v, pinv


_RAY_U, _RAY_V, _RAY_PINV = _build_pupil_pinv()


def _v3_refract_batch(
    d: np.ndarray,
    n_hat: np.ndarray,
    n1: np.ndarray | float,
    n2: np.ndarray | float,
) -> np.ndarray:
    """Exact 3D vector Snell refraction for batched rays (..., 3)."""
    c = -np.sum(d * n_hat, axis=-1, keepdims=True)
    sign = np.where(c < 0.0, -1.0, 1.0)
    nh = n_hat * sign
    c = np.abs(c)
    eta = np.asarray(n1, dtype=np.float64) / np.asarray(n2, dtype=np.float64)
    if eta.ndim < d.ndim:
        eta = eta[..., None]
    k = np.maximum(0.0, 1.0 - eta * eta * (1.0 - c * c))
    out = eta * d + (eta * c - np.sqrt(k)) * nh
    norm = np.linalg.norm(out, axis=-1, keepdims=True)
    return np.where(norm > 1.0e-15, out / np.maximum(norm, 1.0e-15), out)


def _slab_normals(
    aoi_deg: float,
    azim_deg: float,
    wedge_deg: float,
    wedge_azim_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    a = aoi_deg * DEG2RAD
    p = azim_deg * DEG2RAD
    n1 = np.array([math.sin(a) * math.cos(p), math.sin(a) * math.sin(p), math.cos(a)])
    n2 = n1.copy()
    if abs(wedge_deg) > 1.0e-12:
        wa = (azim_deg + wedge_azim_deg) * DEG2RAD
        u = np.array([math.cos(wa), math.sin(wa), 0.0])
        tv = u - np.dot(u, n1) * n1
        tv = tv / np.linalg.norm(tv)
        w = wedge_deg * DEG2RAD
        n2 = math.cos(w) * n1 + math.sin(w) * tv
        n2 = n2 / np.linalg.norm(n2)
    return n1, n2


def _collect_slabs(spec: OpticSpec) -> list[tuple[str, float, np.ndarray, np.ndarray]]:
    slabs: list[tuple[str, float, np.ndarray, np.ndarray]] = []
    if spec.thick1_mm > 1.0e-6 and spec.mat1:
        n1, n2 = _slab_normals(spec.aoi1_deg, spec.azim1_deg, spec.wedge1_deg, spec.wedge1_azim_deg)
        slabs.append((spec.mat1, spec.thick1_mm, n1, n2))
    if spec.thick2_mm > 1.0e-6 and spec.mat2:
        n1, n2 = _slab_normals(spec.aoi2_deg, spec.azim2_deg, spec.wedge2_deg, spec.wedge2_azim_deg)
        slabs.append((spec.mat2, spec.thick2_mm, n1, n2))
    return slabs


def _optic_eval_raw_vec(
    spec: OpticSpec,
    lams_um: np.ndarray,
    tel_diam_m: float = TEL_DIAM_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Raw 3D Snell evaluation over `lams_um` -> (tx_rad, ty_rad, z6_um, px_frac, py_frac)."""
    nl = len(lams_um)
    slabs = _collect_slabs(spec)
    if not slabs:
        z = np.zeros(nl, dtype=np.float64)
        return z, z.copy(), np.zeros((nl, 6), dtype=np.float64), z.copy(), z.copy()

    n_pass = 2 if spec.n_pass >= 2 else 1

    if abs(spec.f_num) < 1.0e-3:
        # Collimated beam: exact single-pass or double-pass chief-ray trace
        bdiam_mm = spec.beam_diam_mm if spec.beam_diam_mm > 0.1 else 18.0
        p = np.broadcast_to(np.array([0.0, 0.0, -5.0]), (nl, 3)).copy()
        d = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (nl, 3)).copy()
        z_cursor = 0.0
        z_fronts: list[float] = []
        for mat, thick, n1, n2 in slabs:
            z_fronts.append(z_cursor)
            c1 = np.array([0.0, 0.0, z_cursor])
            dn1 = np.sum(d * n1, axis=-1, keepdims=True)
            s1 = np.sum((c1 - p) * n1, axis=-1, keepdims=True) / dn1
            p1 = p + s1 * d
            ng = glass_n(mat, lams_um)
            d_in = _v3_refract_batch(d, n1[None, :], 1.0, ng)
            c2 = c1 + thick * n1
            dn2 = np.sum(d_in * n2, axis=-1, keepdims=True)
            s2 = np.sum((c2 - p1) * n2, axis=-1, keepdims=True) / dn2
            p2 = p1 + s2 * d_in
            d = _v3_refract_batch(d_in, n2[None, :], ng, 1.0)
            p = p2
            z_cursor += thick / max(0.2, abs(n1[2])) + 5.0

        if n_pass == 2:
            z_mir = p[:, 2:3] + 10.0
            s_m = (z_mir - p[:, 2:3]) / d[:, 2:3]
            p = p + s_m * d
            d = np.column_stack([d[:, 0], d[:, 1], -d[:, 2]])
            for idx in range(len(slabs) - 1, -1, -1):
                mat, thick, n1, n2 = slabs[idx]
                c1 = np.array([0.0, 0.0, z_fronts[idx]])
                c2 = c1 + thick * n1
                dn2 = np.sum(d * n2, axis=-1, keepdims=True)
                s2 = np.sum((c2 - p) * n2, axis=-1, keepdims=True) / dn2
                p2 = p + s2 * d
                ng = glass_n(mat, lams_um)
                d_in = _v3_refract_batch(d, n2[None, :], 1.0, ng)
                dn1 = np.sum(d_in * n1, axis=-1, keepdims=True)
                s1 = np.sum((c1 - p2) * n1, axis=-1, keepdims=True) / dn1
                p = p2 + s1 * d_in
                d = _v3_refract_batch(d_in, n1[None, :], ng, 1.0)
            sr = (-5.0 - p[:, 2:3]) / d[:, 2:3]
            p = p + sr * d
            d = np.column_stack([d[:, 0], d[:, 1], -d[:, 2]])

        inv_mag = (bdiam_mm * 1.0e-3) / tel_diam_m
        tx_rad = np.arctan2(d[:, 0], d[:, 2]) * inv_mag
        ty_rad = np.arctan2(d[:, 1], d[:, 2]) * inv_mag
        px_frac = p[:, 0] / bdiam_mm
        py_frac = p[:, 1] / bdiam_mm
        return tx_rad, ty_rad, np.zeros((nl, 6), dtype=np.float64), px_frac, py_frac

    # Converging (f_num > 0) or diverging (f_num < 0): 37-ray batched Snell trace (nl, 37, 3)
    f_abs = abs(spec.f_num)
    na = 1.0 / math.sqrt(1.0 + 4.0 * f_abs * f_abs)
    z_abs = spec.z_foc_mm if spec.z_foc_mm > 1.0 else 150.0
    z_foc = z_abs if spec.f_num > 0.0 else -z_abs
    f0 = np.array([0.0, 0.0, z_foc])
    r_in = 10000.0 if spec.f_num > 0.0 else 0.0

    r2 = _RAY_U * _RAY_U + _RAY_V * _RAY_V
    cz = np.sqrt(1.0 - r2 * na * na)
    d0_single = np.column_stack([-_RAY_U * na, -_RAY_V * na, cz])  # (37, 3)
    p0_single = (f0[None, :] - r_in * d0_single) if spec.f_num > 0.0 else np.broadcast_to(
        f0[None, :], (37, 3)
    )

    p = np.broadcast_to(p0_single[None, :, :], (nl, 37, 3)).copy()
    d = np.broadcast_to(d0_single[None, :, :], (nl, 37, 3)).copy()
    opl = np.zeros((nl, 37), dtype=np.float64)
    z_cursor = 0.0

    for mat, thick, n1, n2 in slabs:
        c1 = np.array([0.0, 0.0, z_cursor])
        dn1 = np.sum(d * n1, axis=-1, keepdims=True)
        s1 = np.sum((c1 - p) * n1, axis=-1, keepdims=True) / dn1
        p1 = p + s1 * d
        opl += s1[..., 0]

        ng = glass_n(mat, lams_um)[:, None]  # (nl, 1)
        d_in = _v3_refract_batch(d, n1[None, None, :], 1.0, ng)
        c2 = c1 + thick * n1
        dn2 = np.sum(d_in * n2, axis=-1, keepdims=True)
        s2 = np.sum((c2 - p1) * n2, axis=-1, keepdims=True) / dn2
        p2 = p1 + s2 * d_in
        opl += s2[..., 0] * ng

        d = _v3_refract_batch(d_in, n2[None, None, :], ng, 1.0)
        p = p2
        z_cursor += thick / max(0.2, abs(n1[2])) + 5.0

    opl_eff_mm = opl - np.sum((p - f0[None, None, :]) * d, axis=-1) - r_in
    opds_um = opl_eff_mm * 1000.0 * float(n_pass)  # (nl, 37)
    coeffs = opds_um @ _RAY_PINV.T  # (nl, 9)

    um_to_rad = 2.0e-6 / tel_diam_m
    tx_rad = coeffs[:, 1] * um_to_rad
    ty_rad = coeffs[:, 2] * um_to_rad
    z6_um = coeffs[:, 3:9]

    # Exact downstream conjugate pupil shift from chief-ray angular deflection (k=0 is chief ray):
    # For plane-parallel plates d_out == d_in identically (px=py=0); for wedged plates (e.g.
    # BS_IRCS w=0.197 deg), exit angle delta_theta maps to pupil shift F# * delta_theta.
    d_chief = d[:, 0, :]
    px_frac = f_abs * np.arctan2(d_chief[:, 0], d_chief[:, 2]) * float(n_pass)
    py_frac = f_abs * np.arctan2(d_chief[:, 1], d_chief[:, 2]) * float(n_pass)
    return tx_rad, ty_rad, z6_um, px_frac, py_frac


def eval_optic_spectrum(
    spec: OpticSpec,
    lams_um: np.ndarray,
    ref_lam_um: float = REF_LAM_UM,
    subtract_ref: bool = True,
) -> dict[str, np.ndarray]:
    """Evaluate transmissive optic chromatic dispersion, Zernikes, and pupil shear vs lambda.

    Returns dict with keys:
      tx_mas, ty_mas:    sky angular dispersion [mas] relative to ref_lam_um
      z6_unnorm_nm:      (N, 6) unnormalized cacaosim Wyant Zernike coeffs [nm OPD]
      z6_rms_nm:         (N, 6) Noll-normalized Zernike RMS WFE [nm RMS]
      px_pct, py_pct:    lateral chromatic pupil shift [% of pupil diameter]
    """
    lams = np.asarray(lams_um, dtype=np.float64)
    all_lams = np.concatenate([lams, np.array([ref_lam_um], dtype=np.float64)])
    tx, ty, z6, px, py = _optic_eval_raw_vec(spec, all_lams)

    tx_rel = (tx[:-1] - tx[-1]) * RAD2MAS
    ty_rel = (ty[:-1] - ty[-1]) * RAD2MAS
    px_rel = (px[:-1] - px[-1]) * 100.0
    py_rel = (py[:-1] - py[-1]) * 100.0
    z6_rel = (z6[:-1] - z6[-1:]) if subtract_ref else z6[:-1]
    z6_unnorm_nm = z6_rel * 1000.0
    z6_rms_nm = z6_unnorm_nm / ZERN_NOLL_DIV[None, :]
    return {
        "tx_mas": tx_rel,
        "ty_mas": ty_rel,
        "z6_unnorm_nm": z6_unnorm_nm,
        "z6_rms_nm": z6_rms_nm,
        "px_pct": px_rel,
        "py_pct": py_rel,
    }


def eval_train_spectrum(
    optic_keys: list[str] | tuple[str, ...],
    lams_um: np.ndarray,
    ref_lam_um: float = REF_LAM_UM,
) -> dict[str, np.ndarray]:
    """Sum chromatic dispersion, Zernikes, and pupil shear across a list of internal optics."""
    nl = len(lams_um)
    out = {
        "tx_mas": np.zeros(nl, dtype=np.float64),
        "ty_mas": np.zeros(nl, dtype=np.float64),
        "z6_unnorm_nm": np.zeros((nl, 6), dtype=np.float64),
        "z6_rms_nm": np.zeros((nl, 6), dtype=np.float64),
        "px_pct": np.zeros(nl, dtype=np.float64),
        "py_pct": np.zeros(nl, dtype=np.float64),
    }
    for key in optic_keys:
        ev = eval_optic_spectrum(OPTIC_BY_KEY[key], lams_um, ref_lam_um=ref_lam_um)
        for k in out:
            out[k] += ev[k]
    return out


# =====================================================================
# 3. EXACT 6-INTERFACE 3D SNELL AO188 ZEMAX ADC + EGNER MODELS
# =====================================================================

# Egner (2009) Table 10 (nominal) & Table 11 (measured) calibrated polynomial coefficients [mas]
_EGNER_T10_C = (336.8307, 13.2420, 2.9890, -2.1854)
_EGNER_T11_C = (317.5423, 15.9328, -2.6620, -1.8637)

# Egner (2009) Table 1 7-band x 5-wavelength simultaneous broadband optimization grid
_EGNER_WHOLE_GRIDS = (
    (0.997, 1.015, 1.033, 1.051, 1.070),  # z
    (1.170, 1.210, 1.250, 1.290, 1.330),  # J
    (1.480, 1.555, 1.630, 1.705, 1.780),  # H
    (1.480, 1.685, 1.890, 2.095, 2.300),  # H+K'
    (1.945, 2.033, 2.120, 2.208, 2.295),  # K'
    (2.030, 2.115, 2.200, 2.285, 2.370),  # K
    (0.450, 0.563, 0.700, 0.813, 0.900),  # APDs
)
_EGNER_W5 = np.array([1.0, 1.0, 2.0, 1.0, 1.0], dtype=np.float64) / 6.0


def egner_dmax_mas(
    lam_um: np.ndarray | float,
    preset: str = "ao188",
    ref_lam_um: float = REF_LAM_UM,
) -> np.ndarray:
    """Egner (2009) calibrated max differential dispersion D_max(lam)-D_max(ref) [mas]."""
    c = _EGNER_T10_C if preset == "ao188_nominal" else _EGNER_T11_C

    def _raw(x: np.ndarray | float) -> np.ndarray:
        l = np.asarray(x, dtype=np.float64)
        l2 = l * l
        il2 = 1.0 / l2
        l02 = 0.49
        il02 = 1.0 / l02
        return (
            c[0] * (il2 - il02)
            + c[1] * (il2 * il2 - il02 * il02)
            + c[2] * (l2 - l02)
            + c[3] * (l2 * l2 - l02 * l02)
        )

    return _raw(lam_um) - float(_raw(ref_lam_um))


def trace_adc_zemax_thick_batch(
    lams_um: np.ndarray,
    th1_deg: np.ndarray | float,
    th2_deg: np.ndarray | float,
    ref_lam_um: float = REF_LAM_UM,
    t1_mm: float = 15.0,
    t2_mm: float = 15.0,
    gap_mm: float = 10.0,
    d_beam_mm: float = AO188_BEAM_MM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched exact 6-interface 3D Snell trace of AO188 Zemax ADC (S-LAH60 / S-BAH27).

    Inputs:
      lams_um: (N_lam,) wavelength array [um]
      th1_deg, th2_deg: broadcastable arrays of shape (...) in degrees.
        Convention (matching cacaosim_adc.c):
          theta1 = pa - 90 + psi, theta2 = pa + 90 - psi
          u(theta) = (sin(theta), cos(theta)) where pa=0 -> +Y (+Elevation), pa=90 -> +X (+Az)

    Returns `(tx_mas, ty_mas, px_pct, py_pct)` of shape `(*angle_shape, N_lam)`
    anchored to `ref_lam_um` (zero shift at `ref_lam_um`):
      tx_mas: deflection along +X (PA=90 deg, cross-elevation / azimuth) [mas]
      ty_mas: deflection along +Y (PA=0 deg, +elevation) [mas]
      px_pct, py_pct: lateral chromatic pupil shear at Prism 2 exit [% of 90 mm pupil]
    """
    lams = np.asarray(lams_um, dtype=np.float64)
    all_lams = np.concatenate([lams, np.array([ref_lam_um], dtype=np.float64)])
    n1_arr = glass_n("S-LAH60", all_lams)  # (NL+1,)
    n2_arr = glass_n("S-BAH27", all_lams)  # (NL+1,)

    th1_b, th2_b = np.broadcast_arrays(
        np.asarray(th1_deg, dtype=np.float64), np.asarray(th2_deg, dtype=np.float64)
    )
    orig_shape = th1_b.shape
    t1_flat = th1_b.ravel() * DEG2RAD
    t2_flat = th2_b.ravel() * DEG2RAD
    ngrid = len(t1_flat)
    nl_all = len(all_lams)

    a1 = 0.403 * DEG2RAD
    am = 4.729 * DEG2RAD
    a2 = 0.403 * DEG2RAD
    sa1, ca1 = math.sin(a1), math.cos(a1)
    sam, cam = math.sin(am), math.cos(am)
    sa2, ca2 = math.sin(a2), math.cos(a2)

    u1x, u1y = np.sin(t1_flat), np.cos(t1_flat)  # (G,)
    u2x, u2y = np.sin(t2_flat), np.cos(t2_flat)  # (G,)

    def _mk_n(sin_a: float, cos_a: float, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
        n = np.stack([sin_a * ux, sin_a * uy, np.full_like(ux, cos_a)], axis=-1)  # (G, 3)
        return n[:, None, :]  # (G, 1, 3)

    planes = (
        (0.0, _mk_n(sa1, ca1, u1x, u1y), 1.0, n1_arr[None, :]),
        (t1_mm, _mk_n(sam, cam, u1x, u1y), n1_arr[None, :], n2_arr[None, :]),
        (t1_mm + t2_mm, _mk_n(-sa2, ca2, u1x, u1y), n2_arr[None, :], 1.0),
        (t1_mm + t2_mm + gap_mm, _mk_n(sa2, ca2, u2x, u2y), 1.0, n2_arr[None, :]),
        (t1_mm + 2.0 * t2_mm + gap_mm, _mk_n(-sam, cam, u2x, u2y), n2_arr[None, :], n1_arr[None, :]),
        (2.0 * (t1_mm + t2_mm) + gap_mm, _mk_n(-sa1, ca1, u2x, u2y), n1_arr[None, :], 1.0),
    )

    p = np.zeros((ngrid, nl_all, 3), dtype=np.float64)
    p[:, :, 2] = -5.0
    d = np.zeros((ngrid, nl_all, 3), dtype=np.float64)
    d[:, :, 2] = 1.0

    for zc, nhat, ni, no in planes:
        c = np.array([0.0, 0.0, zc], dtype=np.float64)
        dn = np.sum(d * nhat, axis=-1, keepdims=True)
        s = np.sum((c - p) * nhat, axis=-1, keepdims=True) / dn
        p = p + s * d
        d = _v3_refract_batch(d, nhat, ni, no)

    z_exit = 2.0 * (t1_mm + t2_mm) + gap_mm + 5.0
    s_ex = (z_exit - p[:, :, 2:3]) / d[:, :, 2:3]
    p = p + s_ex * d

    mag = TEL_DIAM_M / (d_beam_mm * 1.0e-3)
    tx_all = (np.arctan2(d[:, :, 0], d[:, :, 2]) / mag) * RAD2MAS
    ty_all = (np.arctan2(d[:, :, 1], d[:, :, 2]) / mag) * RAD2MAS
    px_all = (p[:, :, 0] / d_beam_mm) * 100.0
    py_all = (p[:, :, 1] / d_beam_mm) * 100.0

    tx_rel = (tx_all[:, :-1] - tx_all[:, -1:]).reshape(*orig_shape, len(lams))
    ty_rel = (ty_all[:, :-1] - ty_all[:, -1:]).reshape(*orig_shape, len(lams))
    px_rel = (px_all[:, :-1] - px_all[:, -1:]).reshape(*orig_shape, len(lams))
    py_rel = (py_all[:, :-1] - py_all[:, -1:]).reshape(*orig_shape, len(lams))
    return tx_rel, ty_rel, px_rel, py_rel


def solve_default_whole_lut_psi(
    el_deg: float,
    adc_preset: str = "ao188_zemax",
) -> float:
    """Solve Egner (2009) default `whole` 7-band simultaneous atmospheric LUT angle psi [deg]."""
    if el_deg >= 90.0 - 1.0e-6:
        return 0.0
    num = 0.0
    den = 0.0
    for grid in _EGNER_WHOLE_GRIDS:
        g = np.asarray(grid, dtype=np.float64)
        a_v = atm_disp_mas(g, el_deg)
        if adc_preset == "ao188_zemax":
            _, ty, _, _ = trace_adc_zemax_thick_batch(g, 0.0, 0.0)
            d_v = -ty
        else:
            d_v = egner_dmax_mas(g, preset=adc_preset)
        ma = float(np.sum(_EGNER_W5 * a_v))
        md = float(np.sum(_EGNER_W5 * d_v))
        num += float(np.sum(_EGNER_W5 * (a_v - ma) * (d_v - md)))
        den += float(np.sum(_EGNER_W5 * (d_v - md) * (d_v - md)))
    s_opt = max(-1.0, min(1.0, num / den if den > 1.0e-30 else 0.0))
    return math.asin(s_opt) * RAD2DEG


def _band_metrics_2d(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 2D P-V span (diameter) and 2D RMS spot radius along last axis."""
    xm = x - np.mean(x, axis=-1, keepdims=True)
    ym = y - np.mean(y, axis=-1, keepdims=True)
    rms = np.sqrt(np.mean(xm * xm + ym * ym, axis=-1))
    dx = x[..., :, None] - x[..., None, :]
    dy = y[..., :, None] - y[..., None, :]
    pv = np.sqrt(np.max(dx * dx + dy * dy, axis=(-2, -1)))
    return pv, rms


def optimize_adc_2d_grid(
    lams_um: np.ndarray,
    pre_el_mas: np.ndarray,
    pre_az_mas: np.ndarray,
    n_refine: int = 3,
) -> dict[str, np.ndarray]:
    """Exact 2D ADC prism-angle optimization minimizing band 2D RMS residual dispersion.

    Sky coordinate convention:
      +Y_sky = +Elevation (zenith direction, PA = 0 deg)
      +X_sky = +Azimuth (cross-elevation orthogonal to zenith, PA = 90 deg)
      theta1 = pa_adc - 90 + psi, theta2 = pa_adc + 90 - psi

    Inputs:
      lams_um: (N_lam,)
      pre_el_mas, pre_az_mas: (..., N_lam) pre-ADC total dispersion in sky (El, Az) frame [mas].

    Returns dict with:
      psi_deg, pa_adc_deg, th1_deg, th2_deg, saturated,
      res_el_mas, res_az_mas, pv_mas, rms_mas,
      adc_pup_el_pct, adc_pup_az_pct
    """
    orig_shape = pre_el_mas.shape[:-1]
    nl = len(lams_um)
    p_el = pre_el_mas.reshape(-1, nl)
    p_az = pre_az_mas.reshape(-1, nl)

    # 1. Exact analytical global initializer on unit disk ||u|| <= 1 using D_max(lam)
    _, ty_max, _, _ = trace_adc_zemax_thick_batch(lams_um, 0.0, 0.0)
    dmax = -ty_max  # (NL,) positive for blue < 1.65 um
    dm = dmax - np.mean(dmax)
    den = float(np.sum(dm * dm))

    pel_c = p_el - np.mean(p_el, axis=-1, keepdims=True)
    paz_c = p_az - np.mean(p_az, axis=-1, keepdims=True)
    u_el = np.sum(pel_c * dm[None, :], axis=-1) / den
    u_az = np.sum(paz_c * dm[None, :], axis=-1) / den

    unorm = np.hypot(u_el, u_az)
    sat = unorm >= 1.0 - 1.0e-9
    scale = np.where(unorm > 1.0, 1.0 / np.maximum(unorm, 1.0e-30), 1.0)
    u_el_c = u_el * scale
    u_az_c = u_az * scale

    psi = np.arcsin(np.clip(np.hypot(u_el_c, u_az_c), 0.0, 1.0)) * RAD2DEG
    pa = np.arctan2(u_az_c, u_el_c) * RAD2DEG  # PA=0 along +El, PA=90 along +Az

    # 2. Vectorized Gauss-Newton refinement directly on the exact 6-interface 3D Snell engine
    eps_psi = 0.05
    eps_pa = 0.05
    for _ in range(n_refine):
        th1 = pa - 90.0 + psi
        th2 = pa + 90.0 - psi
        adc_az, adc_el, _, _ = trace_adc_zemax_thick_batch(lams_um, th1, th2)
        r_el = (p_el + adc_el) - np.mean(p_el + adc_el, axis=-1, keepdims=True)
        r_az = (p_az + adc_az) - np.mean(p_az + adc_az, axis=-1, keepdims=True)

        # Numerical Jacobian w.r.t. (psi, pa)
        psi_p = np.minimum(90.0, psi + eps_psi)
        psi_m = np.maximum(0.0, psi - eps_psi)
        dpsi = np.maximum(1.0e-6, psi_p - psi_m)
        az_pp, el_pp, _, _ = trace_adc_zemax_thick_batch(lams_um, pa - 90.0 + psi_p, pa + 90.0 - psi_p)
        az_pm, el_pm, _, _ = trace_adc_zemax_thick_batch(lams_um, pa - 90.0 + psi_m, pa + 90.0 - psi_m)
        jel_psi = ((el_pp - el_pm) - np.mean(el_pp - el_pm, axis=-1, keepdims=True)) / dpsi[:, None]
        jaz_psi = ((az_pp - az_pm) - np.mean(az_pp - az_pm, axis=-1, keepdims=True)) / dpsi[:, None]

        az_ap, el_ap, _, _ = trace_adc_zemax_thick_batch(
            lams_um, (pa + eps_pa) - 90.0 + psi, (pa + eps_pa) + 90.0 - psi
        )
        az_am, el_am, _, _ = trace_adc_zemax_thick_batch(
            lams_um, (pa - eps_pa) - 90.0 + psi, (pa - eps_pa) + 90.0 - psi
        )
        jel_pa = ((el_ap - el_am) - np.mean(el_ap - el_am, axis=-1, keepdims=True)) / (2.0 * eps_pa)
        jaz_pa = ((az_ap - az_am) - np.mean(az_ap - az_am, axis=-1, keepdims=True)) / (2.0 * eps_pa)

        # 2x2 normal equations H * [delta_psi, delta_pa] = -g
        h11 = np.sum(jel_psi * jel_psi + jaz_psi * jaz_psi, axis=-1) + 1.0e-12
        h22 = np.sum(jel_pa * jel_pa + jaz_pa * jaz_pa, axis=-1) + 1.0e-12
        h12 = np.sum(jel_psi * jel_pa + jaz_psi * jaz_pa, axis=-1)
        g1 = np.sum(r_el * jel_psi + r_az * jaz_psi, axis=-1)
        g2 = np.sum(r_el * jel_pa + r_az * jaz_pa, axis=-1)

        # On saturated boundary (psi == 90), optimize PA only (1D step)
        at_sat = psi >= 90.0 - 1.0e-5
        det = np.maximum(1.0e-18, h11 * h22 - h12 * h12)
        dp_free = -(h22 * g1 - h12 * g2) / det
        da_free = -(-h12 * g1 + h11 * g2) / det
        da_sat = -g2 / h22

        step_psi = np.where(at_sat, np.minimum(0.0, dp_free), dp_free)
        step_pa = np.where(at_sat, da_sat, da_free)
        # Guard step magnitude for stability near psi=0
        step_psi = np.clip(step_psi, -2.0, 2.0)
        step_pa = np.clip(step_pa, -5.0, 5.0)
        psi = np.clip(psi + step_psi, 0.0, 90.0)
        pa = ((pa + step_pa + 180.0) % 360.0) - 180.0

    # Final exact evaluation
    th1 = pa - 90.0 + psi
    th2 = pa + 90.0 - psi
    adc_az, adc_el, pup_az, pup_el = trace_adc_zemax_thick_batch(lams_um, th1, th2)
    res_el = p_el + adc_el
    res_az = p_az + adc_az
    pv, rms = _band_metrics_2d(res_el, res_az)
    sat_final = (psi >= 89.99) | sat

    return {
        "psi_deg": psi.reshape(orig_shape),
        "pa_adc_deg": pa.reshape(orig_shape),
        "th1_deg": th1.reshape(orig_shape),
        "th2_deg": th2.reshape(orig_shape),
        "saturated": sat_final.reshape(orig_shape),
        "res_el_mas": res_el.reshape(*orig_shape, nl),
        "res_az_mas": res_az.reshape(*orig_shape, nl),
        "pv_mas": pv.reshape(orig_shape),
        "rms_mas": rms.reshape(orig_shape),
        "adc_pup_el_pct": pup_el.reshape(*orig_shape, nl),
        "adc_pup_az_pct": pup_az.reshape(*orig_shape, nl),
    }


def eval_default_adc_grid(
    lams_um: np.ndarray,
    el_grid_deg: np.ndarray,
    pre_el_mas: np.ndarray,
    pre_az_mas: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate default AO188 `whole` LUT (atm-only along +El) over a grid of `(el, az)`.

    `el_grid_deg` must be broadcastable to `pre_el_mas.shape[:-1]`.
    """
    orig_shape = pre_el_mas.shape[:-1]
    nl = len(lams_um)
    el_b = np.broadcast_to(np.asarray(el_grid_deg, dtype=np.float64), orig_shape)

    # Solve default whole LUT psi per unique elevation
    uniq_el, inv_idx = np.unique(el_b.ravel(), return_inverse=True)
    psi_uniq = np.array([solve_default_whole_lut_psi(float(e)) for e in uniq_el], dtype=np.float64)
    psi = psi_uniq[inv_idx].reshape(orig_shape)
    pa = np.zeros(orig_shape, dtype=np.float64)  # Default LUT always aligns with +Elevation
    th1 = pa - 90.0 + psi
    th2 = pa + 90.0 - psi

    adc_az, adc_el, pup_az, pup_el = trace_adc_zemax_thick_batch(lams_um, th1, th2)
    res_el = pre_el_mas + adc_el
    res_az = pre_az_mas + adc_az
    pv, rms = _band_metrics_2d(res_el, res_az)
    return {
        "psi_deg": psi,
        "pa_adc_deg": pa,
        "th1_deg": th1,
        "th2_deg": th2,
        "saturated": psi >= 89.99,
        "res_el_mas": res_el,
        "res_az_mas": res_az,
        "pv_mas": pv,
        "rms_mas": rms,
        "adc_pup_el_pct": pup_el,
        "adc_pup_az_pct": pup_az,
    }


# =====================================================================
# 4. C LIBRARY BIT-LEVEL PARITY SELF-TEST (`libmilkcacaosim.so`)
# =====================================================================


def verify_against_cacaosim_c(lib_path: Path | None = None) -> dict[str, float]:
    """Cross-check Python physics engine against compiled `libmilkcacaosim.so` C functions."""
    if lib_path is None:
        cands = (
            Path(__file__).resolve().parents[4] / "cacaosim" / "_build" / "libmilkcacaosim.so",
            Path("/home/guyon/src/cacaosim/_build/libmilkcacaosim.so"),
        )
        lib_path = next((p for p in cands if p.is_file()), None)
    if lib_path is None or not lib_path.is_file():
        return {"verified": 0.0}

    lib = ctypes.CDLL(str(lib_path))

    class _OpticCfg(ctypes.Structure):
        _fields_ = [
            ("enabled", ctypes.c_int32),
            ("preset", ctypes.c_int32),
            ("mat1", ctypes.c_char * 32),
            ("thick1_mm", ctypes.c_float),
            ("aoi1_deg", ctypes.c_float),
            ("azim1_deg", ctypes.c_float),
            ("wedge1_deg", ctypes.c_float),
            ("wedge1_azim_deg", ctypes.c_float),
            ("mat2", ctypes.c_char * 32),
            ("thick2_mm", ctypes.c_float),
            ("aoi2_deg", ctypes.c_float),
            ("azim2_deg", ctypes.c_float),
            ("wedge2_deg", ctypes.c_float),
            ("wedge2_azim_deg", ctypes.c_float),
            ("n_pass", ctypes.c_int32),
            ("f_num", ctypes.c_float),
            ("z_foc_mm", ctypes.c_float),
            ("beam_diam_mm", ctypes.c_float),
            ("ref_lam_um", ctypes.c_float),
            ("subtract_ref", ctypes.c_int32),
            ("tput", ctypes.c_float),
            ("lambda_cut", ctypes.c_float),
            ("roll_um", ctypes.c_float),
        ]

    class _AtmCfg(ctypes.Structure):
        _fields_ = [
            ("enable", ctypes.c_int32),
            ("zenith_deg", ctypes.c_float),
            ("disp_pa_deg", ctypes.c_float),
            ("site_alt_m", ctypes.c_float),
            ("pressure_hpa", ctypes.c_float),
            ("temp_c", ctypes.c_float),
            ("rh_pct", ctypes.c_float),
            ("ref_lam_um", ctypes.c_float),
            ("sphere_corr", ctypes.c_int32),
        ]

    class _AdcCfg(ctypes.Structure):
        _fields_ = [
            ("preset", ctypes.c_int32),
            ("mode", ctypes.c_int32),
            ("opt_band", ctypes.c_int32),
            ("opt_lam1_um", ctypes.c_float),
            ("opt_lam2_um", ctypes.c_float),
            ("angle1_deg", ctypes.c_float),
            ("angle2_deg", ctypes.c_float),
            ("manual_use_psi", ctypes.c_int32),
            ("manual_psi_deg", ctypes.c_float),
            ("glass1", ctypes.c_char * 32),
            ("glass2", ctypes.c_char * 32),
            ("alpha1_deg", ctypes.c_float),
            ("alpha_mid_deg", ctypes.c_float),
            ("alpha2_deg", ctypes.c_float),
            ("beam_mag", ctypes.c_float),
            ("thick1_mm", ctypes.c_float),
            ("thick2_mm", ctypes.c_float),
            ("gap_mm", ctypes.c_float),
            ("g1_sellmeier", ctypes.c_double * 6),
            ("g2_sellmeier", ctypes.c_double * 6),
            ("lut_scale_err", ctypes.c_float),
            ("lut_pa_err_deg", ctypes.c_float),
            ("lut_p_err_hpa", ctypes.c_float),
            ("lut_t_err_c", ctypes.c_float),
            ("lut_use_nominal", ctypes.c_int32),
            ("ideal_mech", ctypes.c_int32),
            ("enc_step_deg", ctypes.c_float),
            ("max_slew_dps", ctypes.c_float),
            ("backlash_deg", ctypes.c_float),
            ("prism_offset_deg", ctypes.c_float),
            ("unit_rot_err_deg", ctypes.c_float),
            ("tput_enable", ctypes.c_int32),
            ("tput_base", ctypes.c_float),
        ]

    lib.cacaosim_optic_apply_preset.argtypes = [
        ctypes.POINTER(_OpticCfg),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.cacaosim_optic_eval_at.argtypes = [
        ctypes.POINTER(_OpticCfg),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.cacaosim_atm_disp_cfg_defaults.argtypes = [ctypes.POINTER(_AtmCfg)]
    lib.cacaosim_atm_disp_rad.argtypes = [ctypes.c_double, ctypes.POINTER(_AtmCfg)]
    lib.cacaosim_atm_disp_rad.restype = ctypes.c_double
    lib.cacaosim_adc_cfg_defaults.argtypes = [ctypes.POINTER(_AdcCfg)]
    lib.cacaosim_adc_eval_deflection_rad.argtypes = [
        ctypes.POINTER(_AdcCfg),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.cacaosim_adc_solve_lut.argtypes = [
        ctypes.POINTER(_AdcCfg),
        ctypes.POINTER(_AtmCfg),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    has_ips_c = hasattr(lib, "cacaosim_optic_glass_n") and hasattr(lib, "cacaosim_optic_glass_k")
    if has_ips_c:
        lib.cacaosim_optic_glass_n.argtypes = [ctypes.c_char_p, ctypes.c_double]
        lib.cacaosim_optic_glass_n.restype = ctypes.c_double
        lib.cacaosim_optic_glass_k.argtypes = [ctypes.c_char_p, ctypes.c_double]
        lib.cacaosim_optic_glass_k.restype = ctypes.c_double

    test_lams = np.array([0.60, 0.75, 0.90, 1.25, 1.65, 2.20, 2.50], dtype=np.float64)
    max_opt_disp_err = 0.0
    max_opt_z_err = 0.0
    for spec in OPTIC_PRESETS:
        cfg = _OpticCfg()
        cfg.ref_lam_um = float(REF_LAM_UM)
        cfg.subtract_ref = 1
        lib.cacaosim_optic_apply_preset(ctypes.byref(cfg), spec.preset_id, 1)
        py_ev = eval_optic_spectrum(spec, test_lams)
        for i, l in enumerate(test_lams):
            tx, ty, px, py = (
                ctypes.c_double(),
                ctypes.c_double(),
                ctypes.c_double(),
                ctypes.c_double(),
            )
            z6 = (ctypes.c_double * 6)()
            lib.cacaosim_optic_eval_at(
                ctypes.byref(cfg),
                TEL_DIAM_M,
                float(l),
                ctypes.byref(tx),
                ctypes.byref(ty),
                z6,
                ctypes.byref(px),
                ctypes.byref(py),
            )
            e_disp = math.hypot(
                py_ev["tx_mas"][i] - tx.value * RAD2MAS,
                py_ev["ty_mas"][i] - ty.value * RAD2MAS,
            )
            max_opt_disp_err = max(max_opt_disp_err, e_disp)
            for m in range(6):
                max_opt_z_err = max(
                    max_opt_z_err, abs(py_ev["z6_unnorm_nm"][i, m] - z6[m] * 1000.0)
                )

    atm = _AtmCfg()
    lib.cacaosim_atm_disp_cfg_defaults(ctypes.byref(atm))
    max_atm_err = 0.0
    for el in (90.0, 60.0, 45.0, 30.0, 20.0):
        atm.zenith_deg = float(90.0 - el)
        py_a = atm_disp_mas(test_lams, el)
        for i, l in enumerate(test_lams):
            c_a = lib.cacaosim_atm_disp_rad(float(l), ctypes.byref(atm)) * RAD2MAS
            max_atm_err = max(max_atm_err, abs(py_a[i] - c_a))

    adc = _AdcCfg()
    lib.cacaosim_adc_cfg_defaults(ctypes.byref(adc))
    adc.preset = 3  # ao188_zemax
    adc.beam_mag = float(ADC_BEAM_MAG)
    max_adc_err = 0.0
    max_lut_err = 0.0
    for psi_t, pa_t in ((0.0, 0.0), (25.0, 30.0), (60.0, -45.0), (90.0, 0.0)):
        th1, th2 = pa_t - 90.0 + psi_t, pa_t + 90.0 - psi_t
        tx_p, ty_p, _, _ = trace_adc_zemax_thick_batch(test_lams, th1, th2)
        tx0, ty0 = ctypes.c_double(), ctypes.c_double()
        lib.cacaosim_adc_eval_deflection_rad(
            ctypes.byref(adc), REF_LAM_UM, th1, th2, ctypes.byref(tx0), ctypes.byref(ty0)
        )
        for i, l in enumerate(test_lams):
            txc, tyc = ctypes.c_double(), ctypes.c_double()
            lib.cacaosim_adc_eval_deflection_rad(
                ctypes.byref(adc), float(l), th1, th2, ctypes.byref(txc), ctypes.byref(tyc)
            )
            e = math.hypot(
                tx_p[i] - (txc.value - tx0.value) * RAD2MAS,
                ty_p[i] - (tyc.value - ty0.value) * RAD2MAS,
            )
            max_adc_err = max(max_adc_err, e)

    for el in (80.0, 60.0, 45.0, 30.0, 25.0, 20.0):
        atm.zenith_deg = float(90.0 - el)
        t1, t2, psi_c = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        lib.cacaosim_adc_solve_lut(
            ctypes.byref(adc), ctypes.byref(atm), ctypes.byref(t1), ctypes.byref(t2), ctypes.byref(psi_c)
        )
        psi_p = solve_default_whole_lut_psi(el, adc_preset="ao188_zemax")
        max_lut_err = max(max_lut_err, abs(psi_p - psi_c.value))

    max_ips_n_err = 0.0
    max_ips_k_err = 0.0
    if has_ips_c:
        ips_test_lams = np.array(
            [0.60, 0.75, 0.90, 1.00, 1.25, 1.40, 1.60, 1.65, 1.75, 2.00, 2.20, 2.30, 2.40],
            dtype=np.float64,
        )
        n_py = ips_n_hybrid(ips_test_lams)
        k_py = ips_extinction_k(ips_test_lams)
        for i, l in enumerate(ips_test_lams):
            n_c = float(lib.cacaosim_optic_glass_n(b"IP-S", float(l)))
            k_c = float(lib.cacaosim_optic_glass_k(b"IP-S", float(l)))
            max_ips_n_err = max(max_ips_n_err, abs(float(n_py[i]) - n_c))
            max_ips_k_err = max(max_ips_k_err, abs(float(k_py[i]) - k_c))

    return {
        "verified": 1.0,
        "max_optic_disp_err_mas": max_opt_disp_err,
        "max_optic_zern_err_nm": max_opt_z_err,
        "max_atm_disp_err_mas": max_atm_err,
        "max_adc_disp_err_mas": max_adc_err,
        "max_lut_psi_err_deg": max_lut_err,
        "ips_verified": 1.0 if has_ips_c else 0.0,
        "max_ips_n_err": max_ips_n_err,
        "max_ips_k_err": max_ips_k_err,
    }


# =====================================================================
# 4b. NANOSCRIBE IP-S CONE-ON-PEDESTAL FPM CHROMATIC PHYSICS
# =====================================================================


def _cone_disk_mean_trans(
    alpha_inv_um: np.ndarray,
    h_ped_um: float,
    h_cone_um: float,
) -> np.ndarray:
    """Area-weighted mean intensity transmission across circular cone disk r in [0, R_cone].

    For h(r) = h_ped + h_cone * (1 - r / R), integrating exp(-alpha * h(r)) * (2r / R^2) dr:
      T_disk = exp(-alpha * h_ped) * 2 * [1 - (1 + x) * exp(-x)] / x^2,  x = alpha * h_cone.
    """
    t_ped = np.exp(-alpha_inv_um * h_ped_um)
    x = alpha_inv_um * h_cone_um
    # Taylor-safe evaluation for small x (x < 1e-4 -> 1 - x/3 + x^2/12)
    small = x < 1.0e-4
    x_safe = np.where(small, 1.0, x)
    exact = 2.0 * (1.0 - (1.0 + x_safe) * np.exp(-x_safe)) / (x_safe * x_safe)
    series = 1.0 - x / 3.0 + (x * x) / 12.0
    return t_ped * np.where(small, series, exact)


def analyze_ips_cone_fpm() -> dict[str, Any]:
    """Compute Nanoscribe IP-S cone-on-pedestal FPM chromaticity across 0.60-2.40 um & I/J/H/K.

    Matches `OpticsMaterials/optmat_ips.c` (`k_ips_lam_um`, `k_ips_n`, `k_ips_k`, Cauchy <1.0 um)
    and `cacaosim/src/coro/cacaosim_coro_engine.c` (4 SCExAO IP-S presets at f/28.33, h_ped=6.0 um,
    r_apex=1.0 um, rough=7.5 nm RMS).
    """
    lams = np.linspace(0.60, 2.40, 181)  # 10 nm step; hits all 14 optmat_ips.c knots exactly
    n_arr = ips_n_hybrid(lams)
    k_arr = ips_extinction_k(lams)
    alpha_arr = 4.0 * math.pi * k_arr / lams  # intensity absorption coeff [um^-1]

    h_ped = IPS_FPM_PRESETS[0].h_ped_um
    f_num = IPS_FPM_PRESETS[0].f_num
    rough_um = IPS_FPM_PRESETS[0].rough_nm * 1.0e-3

    phi_ped_waves = (n_arr - 1.0) * h_ped / lams
    phi_ped_rad = 2.0 * math.pi * phi_ped_waves
    t_ped_pct = 100.0 * np.exp(-alpha_arr * h_ped)
    rough_sigma_phi_rad = 2.0 * math.pi * (n_arr - 1.0) * rough_um / lams
    rough_scatter_loss_pct = 100.0 * (1.0 - np.exp(-(rough_sigma_phi_rad**2)))

    preset_curves: dict[str, dict[str, list[float]]] = {}
    for p in IPS_FPM_PRESETS:
        phi_peak_w = (n_arr - 1.0) * p.h_total_um / lams
        phi_peak_r = 2.0 * math.pi * phi_peak_w
        phi_rnd_w = (n_arr - 1.0) * p.h_apex_rounded_um / lams
        phi_cone_w = (n_arr - 1.0) * p.h_cone_um / lams
        r_cone_ld = p.radius_um / (p.f_num * lams)
        r_ring_rpup = 2.0 * p.f_num * (n_arr - 1.0) * (p.h_cone_um / p.radius_um)
        t_apex_pct = 100.0 * np.exp(-alpha_arr * p.h_total_um)
        t_disk_pct = 100.0 * _cone_disk_mean_trans(alpha_arr, p.h_ped_um, p.h_cone_um)
        preset_curves[p.key] = {
            "phi_peak_waves": phi_peak_w.tolist(),
            "phi_peak_rad": phi_peak_r.tolist(),
            "phi_peak_rounded_waves": phi_rnd_w.tolist(),
            "phi_cone_waves": phi_cone_w.tolist(),
            "r_cone_ld": r_cone_ld.tolist(),
            "r_ring_rpup": r_ring_rpup.tolist(),
            "T_apex_pct": t_apex_pct.tolist(),
            "abs_apex_pct": (100.0 - t_apex_pct).tolist(),
            "T_disk_mean_pct": t_disk_pct.tolist(),
        }

    # Band-by-band chromaticity across I, J, H, K + SCExAO H-band 18% coro passband
    ips_band_defs: tuple[tuple[str, str, float, float], ...] = (
        ("I", BAND_BY_KEY["I"].label, BAND_BY_KEY["I"].lam_min_um, BAND_BY_KEY["I"].lam_max_um),
        ("J", BAND_BY_KEY["J"].label, BAND_BY_KEY["J"].lam_min_um, BAND_BY_KEY["J"].lam_max_um),
        ("H", BAND_BY_KEY["H"].label, BAND_BY_KEY["H"].lam_min_um, BAND_BY_KEY["H"].lam_max_um),
        ("H_coro_18pct", "SCExAO Coro H (1.65 μm, 18% BW)", 1.5015, 1.7985),
        ("K", BAND_BY_KEY["K"].label, BAND_BY_KEY["K"].lam_min_um, BAND_BY_KEY["K"].lam_max_um),
    )

    by_band: dict[str, dict[str, Any]] = {}
    for bkey, blabel, lmin, lmax in ips_band_defs:
        blams = np.linspace(lmin, lmax, 41)
        lcen = 0.5 * (lmin + lmax)
        bn = ips_n_hybrid(blams)
        bk = ips_extinction_k(blams)
        balpha = 4.0 * math.pi * bk / blams
        nc = float(ips_n_hybrid(lcen))
        kc = float(ips_extinction_k(lcen))
        ac = 4.0 * math.pi * kc / lcen

        bphi_ped_w = (bn - 1.0) * h_ped / blams
        bt_ped = 100.0 * np.exp(-balpha * h_ped)
        phi_ped_c_w = (nc - 1.0) * h_ped / lcen
        t_ped_c = 100.0 * math.exp(-ac * h_ped)

        presets_b: dict[str, dict[str, float]] = {}
        for p in IPS_FPM_PRESETS:
            bp_w = (bn - 1.0) * p.h_total_um / blams
            bc_w = (bn - 1.0) * p.h_cone_um / blams
            br_ld = p.radius_um / (p.f_num * blams)
            bring = 2.0 * p.f_num * (bn - 1.0) * (p.h_cone_um / p.radius_um)
            bt_ap = 100.0 * np.exp(-balpha * p.h_total_um)
            bt_dk = 100.0 * _cone_disk_mean_trans(balpha, p.h_ped_um, p.h_cone_um)

            p_c_w = (nc - 1.0) * p.h_total_um / lcen
            c_c_w = (nc - 1.0) * p.h_cone_um / lcen
            r_c_ld = p.radius_um / (p.f_num * lcen)
            ring_c = 2.0 * p.f_num * (nc - 1.0) * (p.h_cone_um / p.radius_um)
            t_ap_c = 100.0 * math.exp(-ac * p.h_total_um)
            t_dk_c = float(
                100.0 * _cone_disk_mean_trans(np.array([ac]), p.h_ped_um, p.h_cone_um)[0]
            )
            presets_b[p.key] = {
                "r_cone_cen_ld": float(r_c_ld),
                "r_cone_min_ld": float(np.min(br_ld)),
                "r_cone_max_ld": float(np.max(br_ld)),
                "r_cone_pv_ld": float(np.ptp(br_ld)),
                "phi_peak_cen_waves": float(p_c_w),
                "phi_peak_cen_rad": float(2.0 * math.pi * p_c_w),
                "phi_peak_min_waves": float(np.min(bp_w)),
                "phi_peak_max_waves": float(np.max(bp_w)),
                "phi_peak_pv_waves": float(np.ptp(bp_w)),
                "phi_peak_pv_rad": float(2.0 * math.pi * np.ptp(bp_w)),
                "phi_cone_cen_waves": float(c_c_w),
                "phi_cone_pv_waves": float(np.ptp(bc_w)),
                "r_ring_cen_rpup": float(ring_c),
                "r_ring_pv_rpup": float(np.ptp(bring)),
                "T_apex_cen_pct": float(t_ap_c),
                "T_apex_min_pct": float(np.min(bt_ap)),
                "T_apex_max_pct": float(np.max(bt_ap)),
                "T_apex_mean_pct": float(np.mean(bt_ap)),
                "abs_apex_max_pct": float(100.0 - np.min(bt_ap)),
                "T_disk_mean_cen_pct": float(t_dk_c),
                "T_disk_mean_min_pct": float(np.min(bt_dk)),
            }

        by_band[bkey] = {
            "label": blabel,
            "lam_min_um": lmin,
            "lam_max_um": lmax,
            "lam_cen_um": lcen,
            "n_cen": nc,
            "n_min": float(np.min(bn)),
            "n_max": float(np.max(bn)),
            "dn_pv": float(np.ptp(bn)),
            "k_cen": kc,
            "k_min": float(np.min(bk)),
            "k_max": float(np.max(bk)),
            "phi_ped_cen_waves": float(phi_ped_c_w),
            "phi_ped_cen_rad": float(2.0 * math.pi * phi_ped_c_w),
            "phi_ped_pv_waves": float(np.ptp(bphi_ped_w)),
            "phi_ped_pv_rad": float(2.0 * math.pi * np.ptp(bphi_ped_w)),
            "T_ped_cen_pct": float(t_ped_c),
            "T_ped_min_pct": float(np.min(bt_ped)),
            "T_ped_max_pct": float(np.max(bt_ped)),
            "T_ped_mean_pct": float(np.mean(bt_ped)),
            "abs_ped_max_pct": float(100.0 - np.min(bt_ped)),
            "rough_sigma_phi_cen_mrad": float(
                2.0 * math.pi * (nc - 1.0) * rough_um / lcen * 1000.0
            ),
            "presets": presets_b,
        }

    # Exact key-wavelength snapshots (including 1.65 um H-band vs 2.20/2.30/2.40 um K-band)
    key_lams = (0.60, 0.75, 0.80, 1.00, 1.22, 1.25, 1.65, 1.70, 2.00, 2.20, 2.30, 2.40)
    snapshots: dict[str, dict[str, Any]] = {}
    for l_val in key_lams:
        nv = float(ips_n_hybrid(l_val))
        kv = float(ips_extinction_k(l_val))
        av = 4.0 * math.pi * kv / l_val
        p_ped_w = (nv - 1.0) * h_ped / l_val
        t_ped_v = 100.0 * math.exp(-av * h_ped)
        sig_mrad = 2.0 * math.pi * (nv - 1.0) * rough_um / l_val * 1000.0
        p_snap: dict[str, dict[str, float]] = {}
        for p in IPS_FPM_PRESETS:
            pw = (nv - 1.0) * p.h_total_um / l_val
            prnd = (nv - 1.0) * p.h_apex_rounded_um / l_val
            ta = 100.0 * math.exp(-av * p.h_total_um)
            td = float(100.0 * _cone_disk_mean_trans(np.array([av]), p.h_ped_um, p.h_cone_um)[0])
            p_snap[p.key] = {
                "phi_peak_waves": float(pw),
                "phi_peak_rad": float(2.0 * math.pi * pw),
                "phi_peak_rounded_waves": float(prnd),
                "r_cone_ld": float(p.radius_um / (p.f_num * l_val)),
                "r_ring_rpup": float(2.0 * p.f_num * (nv - 1.0) * (p.h_cone_um / p.radius_um)),
                "T_apex_pct": float(ta),
                "abs_apex_pct": float(100.0 - ta),
                "T_disk_mean_pct": float(td),
            }
        snapshots[f"{l_val:.2f}"] = {
            "lambda_um": l_val,
            "n_hybrid": nv,
            "k": kv,
            "alpha_inv_um": av,
            "phi_ped_waves": float(p_ped_w),
            "phi_ped_rad": float(2.0 * math.pi * p_ped_w),
            "T_ped_pct": float(t_ped_v),
            "abs_ped_pct": float(100.0 - t_ped_v),
            "rough_sigma_phi_mrad": float(sig_mrad),
            "presets": p_snap,
        }

    return {
        "material": "Nanoscribe IP-S (n_hybrid: Schmid 2019 AGF + PMMA NIR; k: PMMA vibrational)",
        "source_files": [
            "OpticsMaterials/optmat_ips.c",
            "cacaosim/src/coro/cacaosim_coro_engine.c",
            "benches/ao3k_scexao/ao3k_scexao.bench",
        ],
        "f_num": f_num,
        "h_ped_um": h_ped,
        "r_apex_um": IPS_FPM_PRESETS[0].r_apex_um,
        "rough_nm": IPS_FPM_PRESETS[0].rough_nm,
        "lyot_refl_diam_mm": 20.0,
        "pupil_diam_mm": 9.0,
        "lowfs_pup_diam": 2.2222,
        "tabulated_knots": {
            "lambda_um": _IPS_LAM_UM.tolist(),
            "n_hybrid": _IPS_N.tolist(),
            "k": _IPS_K.tolist(),
            "cauchy_b_um2": _IPS_CAUCHY_B,
        },
        "presets": [
            {
                "key": p.key,
                "label": p.label,
                "diam_um": p.diam_um,
                "radius_um": p.radius_um,
                "h_cone_um": p.h_cone_um,
                "h_ped_um": p.h_ped_um,
                "h_total_um": p.h_total_um,
                "h_apex_rounded_um": p.h_apex_rounded_um,
                "f_num": p.f_num,
                "r_apex_um": p.r_apex_um,
                "rough_nm": p.rough_nm,
                "default_in": p.default_in,
            }
            for p in IPS_FPM_PRESETS
        ],
        "lams_um": lams.tolist(),
        "curves": {
            "n_hybrid": n_arr.tolist(),
            "k": k_arr.tolist(),
            "alpha_inv_um": alpha_arr.tolist(),
            "phi_ped_waves": phi_ped_waves.tolist(),
            "phi_ped_rad": phi_ped_rad.tolist(),
            "T_ped_pct": t_ped_pct.tolist(),
            "rough_sigma_phi_rad": rough_sigma_phi_rad.tolist(),
            "rough_scatter_loss_pct": rough_scatter_loss_pct.tolist(),
            "presets": preset_curves,
        },
        "by_band": by_band,
        "snapshots": snapshots,
    }


# =====================================================================
# 5. FULL INSTRUMENT-ONLY & ADC + ATMOSPHERE + INSTRUMENT CAMPAIGN
# =====================================================================


def _summarize_optic_band(ev: dict[str, np.ndarray], band: SpectralBand) -> dict[str, float]:
    """Compute scalar per-band chromatic dispersion, pupil shear, and Zernike summary."""
    tx, ty = ev["tx_mas"], ev["ty_mas"]
    pv_disp, rms_disp = _band_metrics_2d(tx, ty)

    px, py = ev["px_pct"], ev["py_pct"]
    pv_pup, rms_pup = _band_metrics_2d(px, py)

    zr = ev["z6_rms_nm"]  # (NL, 6): Z4, Z6, Z5, Z8, Z7, Z11
    zu = ev["z6_unnorm_nm"]

    z4_pv_rms = float(np.ptp(zr[:, 0]))
    z4_std_rms = float(np.std(zr[:, 0]))
    z4_pv_unnorm = float(np.ptp(zu[:, 0]))

    astig_pv_rms, astig_std_rms = _band_metrics_2d(zr[:, 1], zr[:, 2])
    coma_pv_rms, coma_std_rms = _band_metrics_2d(zr[:, 3], zr[:, 4])
    spher_pv_rms = float(np.ptp(zr[:, 5]))
    spher_std_rms = float(np.std(zr[:, 5]))
    tot_wfe_std_rms = float(
        math.sqrt(
            z4_std_rms**2 + float(astig_std_rms) ** 2 + float(coma_std_rms) ** 2 + spher_std_rms**2
        )
    )

    return {
        "disp_pv_mas": float(pv_disp),
        "disp_rms_mas": float(rms_disp),
        "disp_pv_ld": float(pv_disp) / band.ld_mas,
        "dtx_mas": float(tx[0] - tx[-1]),
        "dty_mas": float(ty[0] - ty[-1]),
        "pup_shear_pv_pct": float(pv_pup),
        "pup_shear_rms_pct": float(rms_pup),
        "pup_shear_pv_um_18mm": float(pv_pup) * 0.01 * SCEXAO_BEAM_MM * 1000.0,
        "pup_shear_pv_mm_7p95m": float(pv_pup) * 0.01 * TEL_DIAM_M * 1000.0,
        "focus_z4_pv_nm_rms": z4_pv_rms,
        "focus_z4_std_nm_rms": z4_std_rms,
        "focus_z4_pv_nm_unnorm": z4_pv_unnorm,
        "astig_pv_nm_rms": float(astig_pv_rms),
        "astig_std_nm_rms": float(astig_std_rms),
        "coma_pv_nm_rms": float(coma_pv_rms),
        "coma_std_nm_rms": float(coma_std_rms),
        "spher_pv_nm_rms": spher_pv_rms,
        "total_wfe_std_nm_rms": tot_wfe_std_rms,
    }


DEFAULT_VIS_TRAIN = ("ao188_bs_scexao", "nirwfs_v2", "scexao_dm_window")
DEFAULT_IR_TRAIN = ("ao188_bs_scexao", "nirwfs_v2", "scexao_dm_window", "scexao_vis_ir_dichro")

TRAIN_CONFIGS: dict[str, dict[str, Any]] = {
    "default_scexao": {
        "label": "Default SCExAO (BS_SCExAO + NIRWFS v2 + 2kDM Win [+ Dichro IR])",
        "short_label": "Default SCExAO",
        "vis": ("ao188_bs_scexao", "nirwfs_v2", "scexao_dm_window"),
        "ir": ("ao188_bs_scexao", "nirwfs_v2", "scexao_dm_window", "scexao_vis_ir_dichro"),
    },
    "with_hwp": {
        "label": "Default SCExAO + AO188 HWP",
        "short_label": "+ AO188 HWP",
        "vis": ("ao188_hwp", "ao188_bs_scexao", "nirwfs_v2", "scexao_dm_window"),
        "ir": ("ao188_hwp", "ao188_bs_scexao", "nirwfs_v2", "scexao_dm_window", "scexao_vis_ir_dichro"),
    },
    "bs_ircs": {
        "label": "AO188 BS1 IRCS Swap (20.43 mm CaF2 + 0.197 deg wedge)",
        "short_label": "BS1 = IRCS (CaF2)",
        "vis": ("ao188_bs_ircs", "nirwfs_v2", "scexao_dm_window"),
        "ir": ("ao188_bs_ircs", "nirwfs_v2", "scexao_dm_window", "scexao_vis_ir_dichro"),
    },
    "bs_ltao": {
        "label": "AO188 BS1 LTAO Swap (20.0 mm SiO2)",
        "short_label": "BS1 = LTAO (20 mm)",
        "vis": ("ao188_bs_ltao", "nirwfs_v2", "scexao_dm_window"),
        "ir": ("ao188_bs_ltao", "nirwfs_v2", "scexao_dm_window", "scexao_vis_ir_dichro"),
    },
    "with_ltao_pickoff": {
        "label": "Default SCExAO + LTAO 589 nm Pickoff & Crossed BaF2 Comp.",
        "short_label": "+ LTAO Pickoff/Comp",
        "vis": ("ao188_bs_scexao", "ltao_pickoff_comp", "nirwfs_v2", "scexao_dm_window"),
        "ir": (
            "ao188_bs_scexao",
            "ltao_pickoff_comp",
            "nirwfs_v2",
            "scexao_dm_window",
            "scexao_vis_ir_dichro",
        ),
    },
}


def run_dispersion_campaign() -> dict[str, Any]:
    """Execute complete Part 1 (instrument-only) & Part 2 (ADC + atm + inst) campaign."""
    c_parity = verify_against_cacaosim_c()

    # ------------------------------------------------------------------
    # PART 1: INSTRUMENT-ONLY REPORT (EXCLUDING ADC)
    # ------------------------------------------------------------------
    lams_full = np.linspace(0.600, 2.500, 191)  # 10 nm step across 600-2500 nm

    comp_curves: dict[str, dict[str, list[float]]] = {}
    comp_by_band: dict[str, dict[str, dict[str, float]]] = {}
    for spec in OPTIC_PRESETS:
        ev_full = eval_optic_spectrum(spec, lams_full)
        comp_curves[spec.key] = {
            "tx_mas": ev_full["tx_mas"].tolist(),
            "ty_mas": ev_full["ty_mas"].tolist(),
            "z4_nm_rms": ev_full["z6_rms_nm"][:, 0].tolist(),
            "z6_nm_rms": ev_full["z6_rms_nm"][:, 1].tolist(),
            "z5_nm_rms": ev_full["z6_rms_nm"][:, 2].tolist(),
            "z8_nm_rms": ev_full["z6_rms_nm"][:, 3].tolist(),
            "z7_nm_rms": ev_full["z6_rms_nm"][:, 4].tolist(),
            "z11_nm_rms": ev_full["z6_rms_nm"][:, 5].tolist(),
            "px_pct": ev_full["px_pct"].tolist(),
            "py_pct": ev_full["py_pct"].tolist(),
        }
        comp_by_band[spec.key] = {}
        for b in SPECTRAL_BANDS:
            blams = np.linspace(b.lam_min_um, b.lam_max_um, 41)
            comp_by_band[spec.key][b.key] = _summarize_optic_band(
                eval_optic_spectrum(spec, blams), b
            )

    # Also evaluate DM window residual-wedge sensitivity (0.05 deg wedge on 12 mm double-pass)
    dm_win_base = OPTIC_BY_KEY["scexao_dm_window"]
    dm_win_wedge = OpticSpec(
        preset_id=0,
        key="scexao_dm_window_w0p05",
        label="SCExAO 2kDM Window (0.05 deg wedge)",
        default_in=False,
        arm_scope="sensitivity",
        mat1=dm_win_base.mat1,
        thick1_mm=dm_win_base.thick1_mm,
        aoi1_deg=dm_win_base.aoi1_deg,
        wedge1_deg=0.05,
        n_pass=2,
        f_num=0.0,
        beam_diam_mm=18.0,
    )
    dm_win_wedge_by_band = {
        b.key: _summarize_optic_band(
            eval_optic_spectrum(dm_win_wedge, np.linspace(b.lam_min_um, b.lam_max_um, 41)), b
        )
        for b in SPECTRAL_BANDS
    }

    # Composite instrument trains (excluding ADC)
    train_curves: dict[str, dict[str, list[float]]] = {}
    train_by_band: dict[str, dict[str, dict[str, float]]] = {}
    for ckey, cinfo in TRAIN_CONFIGS.items():
        ev_vis_full = eval_train_spectrum(cinfo["vis"], lams_full)
        ev_ir_full = eval_train_spectrum(cinfo["ir"], lams_full)
        train_curves[f"{ckey}_vis"] = {
            "tx_mas": ev_vis_full["tx_mas"].tolist(),
            "ty_mas": ev_vis_full["ty_mas"].tolist(),
            "z4_nm_rms": ev_vis_full["z6_rms_nm"][:, 0].tolist(),
            "z6_nm_rms": ev_vis_full["z6_rms_nm"][:, 1].tolist(),
            "z8_nm_rms": ev_vis_full["z6_rms_nm"][:, 3].tolist(),
            "px_pct": ev_vis_full["px_pct"].tolist(),
        }
        train_curves[f"{ckey}_ir"] = {
            "tx_mas": ev_ir_full["tx_mas"].tolist(),
            "ty_mas": ev_ir_full["ty_mas"].tolist(),
            "z4_nm_rms": ev_ir_full["z6_rms_nm"][:, 0].tolist(),
            "z6_nm_rms": ev_ir_full["z6_rms_nm"][:, 1].tolist(),
            "z8_nm_rms": ev_ir_full["z6_rms_nm"][:, 3].tolist(),
            "px_pct": ev_ir_full["px_pct"].tolist(),
        }
        train_by_band[ckey] = {}
        for b in SPECTRAL_BANDS:
            blams = np.linspace(b.lam_min_um, b.lam_max_um, 41)
            keys = cinfo[b.arm]
            train_by_band[ckey][b.key] = _summarize_optic_band(eval_train_spectrum(keys, blams), b)

    # ------------------------------------------------------------------
    # PART 2: ATMOSPHERE + INSTRUMENT + AO188 ADC PERFORMANCE
    # ------------------------------------------------------------------
    # Grids:
    #   - 2D (elevation, azimuth) map grid: el in [90, 88, ..., 20] (36 pts), phi in [0, 5, ..., 360] (73 pts)
    #   - 1D elevation curve grid: el in [90, 89, ..., 20] (71 pts) at phi in [0, 45, 90, 135, 180]
    #   - 2D focal-plane trajectory curves (Delta_el(lam), Delta_az(lam)) at el in [90, 60, 45, 30, 20],
    #     phi in [0, 90, 180]
    el_map = np.linspace(90.0, 20.0, 36)  # 2 deg step
    az_map = np.linspace(0.0, 360.0, 73)  # 5 deg step
    el_curve = np.linspace(90.0, 20.0, 71)  # 1 deg step
    az_slices = np.array([0.0, 45.0, 90.0, 135.0, 180.0], dtype=np.float64)
    traj_els = (90.0, 60.0, 45.0, 30.0, 20.0)
    traj_azs = (0.0, 90.0, 180.0)

    # Precompute default LUT psi on both elevation grids
    def_psi_map = np.array([solve_default_whole_lut_psi(float(e)) for e in el_map], dtype=np.float64)
    def_psi_curve = np.array(
        [solve_default_whole_lut_psi(float(e)) for e in el_curve], dtype=np.float64
    )

    # Also compare Egner Table 11 measured vs Zemax Snell at key elevations
    adc_model_cmp: list[dict[str, float]] = []
    for el_v in (90.0, 70.0, 60.0, 45.0, 35.0, 30.0, 26.0, 20.0):
        psi_zmx = solve_default_whole_lut_psi(el_v, "ao188_zemax")
        psi_t11 = solve_default_whole_lut_psi(el_v, "ao188")
        psi_t10 = solve_default_whole_lut_psi(el_v, "ao188_nominal")
        adc_model_cmp.append(
            {
                "el_deg": el_v,
                "z_deg": 90.0 - el_v,
                "psi_zemax_deg": psi_zmx,
                "psi_egner_t11_deg": psi_t11,
                "psi_egner_t10_deg": psi_t10,
                "atm_600_900_mas": float(
                    atm_disp_mas(0.60, el_v) - atm_disp_mas(0.90, el_v)
                ),
                "atm_900_2500_mas": float(
                    atm_disp_mas(0.90, el_v) - atm_disp_mas(2.50, el_v)
                ),
                "atm_h_mas": float(
                    atm_disp_mas(1.50, el_v) - atm_disp_mas(1.78, el_v)
                ),
                "atm_k_mas": float(
                    atm_disp_mas(2.03, el_v) - atm_disp_mas(2.37, el_v)
                ),
            }
        )

    band_results: dict[str, dict[str, Any]] = {}
    for b in SPECTRAL_BANDS:
        blams = np.linspace(b.lam_min_um, b.lam_max_um, 41)
        inst_keys = TRAIN_CONFIGS["default_scexao"][b.arm]
        inst_ev = eval_train_spectrum(inst_keys, blams)
        ix = inst_ev["tx_mas"]  # (NL,)
        iy = inst_ev["ty_mas"]  # (NL,)
        ipx = inst_ev["px_pct"]  # (NL,)
        ipy = inst_ev["py_pct"]  # (NL,)

        # --- 2D (el_map x az_map) grid ---
        atm_el_map = np.stack([atm_disp_mas(blams, float(e)) for e in el_map], axis=0)  # (NE, NL)
        c_az = np.cos(az_map * DEG2RAD)  # (NA,)
        s_az = np.sin(az_map * DEG2RAD)  # (NA,)
        # Instrument dispersion projected into sky (El, Az) frame: (NA, NL)
        inst_el_map = c_az[:, None] * ix[None, :] + s_az[:, None] * iy[None, :]
        inst_az_map = -s_az[:, None] * ix[None, :] + c_az[:, None] * iy[None, :]
        pre_el_map = atm_el_map[:, None, :] + inst_el_map[None, :, :]  # (NE, NA, NL)
        pre_az_map = np.broadcast_to(inst_az_map[None, :, :], pre_el_map.shape).copy()

        pre_pv_map, pre_rms_map = _band_metrics_2d(pre_el_map, pre_az_map)
        def_map = eval_default_adc_grid(blams, el_map[:, None], pre_el_map, pre_az_map)
        opt_map = optimize_adc_2d_grid(blams, pre_el_map, pre_az_map, n_refine=3)

        # Total pupil chromatic shear on 2D map (inst + ADC thick-prism in sky frame)
        inst_pel_map = c_az[:, None] * ipx[None, :] + s_az[:, None] * ipy[None, :]
        inst_paz_map = -s_az[:, None] * ipx[None, :] + c_az[:, None] * ipy[None, :]
        tot_pup_def_pv, _ = _band_metrics_2d(
            inst_pel_map[None, :, :] + def_map["adc_pup_el_pct"],
            inst_paz_map[None, :, :] + def_map["adc_pup_az_pct"],
        )
        tot_pup_opt_pv, _ = _band_metrics_2d(
            inst_pel_map[None, :, :] + opt_map["adc_pup_el_pct"],
            inst_paz_map[None, :, :] + opt_map["adc_pup_az_pct"],
        )
        adc_only_pup_def_pv, _ = _band_metrics_2d(
            def_map["adc_pup_el_pct"], def_map["adc_pup_az_pct"]
        )
        adc_only_pup_opt_pv, _ = _band_metrics_2d(
            opt_map["adc_pup_el_pct"], opt_map["adc_pup_az_pct"]
        )

        # --- 1D dense elevation curves (71 els x 5 az slices) ---
        atm_el_c = np.stack([atm_disp_mas(blams, float(e)) for e in el_curve], axis=0)
        c_s = np.cos(az_slices * DEG2RAD)
        s_s = np.sin(az_slices * DEG2RAD)
        inst_el_s = c_s[:, None] * ix[None, :] + s_s[:, None] * iy[None, :]
        inst_az_s = -s_s[:, None] * ix[None, :] + c_s[:, None] * iy[None, :]
        pre_el_c = atm_el_c[:, None, :] + inst_el_s[None, :, :]
        pre_az_c = np.broadcast_to(inst_az_s[None, :, :], pre_el_c.shape).copy()

        pre_pv_c, pre_rms_c = _band_metrics_2d(pre_el_c, pre_az_c)
        def_c = eval_default_adc_grid(blams, el_curve[:, None], pre_el_c, pre_az_c)
        opt_c = optimize_adc_2d_grid(blams, pre_el_c, pre_az_c, n_refine=3)

        # Also band-optimized ATM-ONLY (along +El, ignoring instrument) for diagnostic decomposition
        atm_only_opt = optimize_adc_2d_grid(
            blams, atm_el_c, np.zeros_like(atm_el_c), n_refine=2
        )
        # Apply that atm-only optimal psi to the true atm + inst pre-ADC beam
        th1_ao = -90.0 + atm_only_opt["psi_deg"][:, None]
        th2_ao = 90.0 - atm_only_opt["psi_deg"][:, None]
        az_ao, el_ao, _, _ = trace_adc_zemax_thick_batch(blams, th1_ao, th2_ao)
        ao_pv_c, ao_rms_c = _band_metrics_2d(pre_el_c + el_ao, pre_az_c + az_ao)

        # Total pupil chromatic shear along dense elevation curve
        inst_pel_s = c_s[:, None] * ipx[None, :] + s_s[:, None] * ipy[None, :]
        inst_paz_s = -s_s[:, None] * ipx[None, :] + c_s[:, None] * ipy[None, :]
        pup_def_c, _ = _band_metrics_2d(
            inst_pel_s[None, :, :] + def_c["adc_pup_el_pct"],
            inst_paz_s[None, :, :] + def_c["adc_pup_az_pct"],
        )
        pup_opt_c, _ = _band_metrics_2d(
            inst_pel_s[None, :, :] + opt_c["adc_pup_el_pct"],
            inst_paz_s[None, :, :] + opt_c["adc_pup_az_pct"],
        )
        adc_pup_def_c, _ = _band_metrics_2d(def_c["adc_pup_el_pct"], def_c["adc_pup_az_pct"])
        adc_pup_opt_c, _ = _band_metrics_2d(opt_c["adc_pup_el_pct"], opt_c["adc_pup_az_pct"])

        # Saturation elevation (first elevation from 90 down to 20 where psi >= 89.99) per slice
        sat_el_by_slice: dict[str, float | None] = {}
        for si, phi_v in enumerate(az_slices):
            sat_idx = np.where(opt_c["saturated"][:, si])[0]
            sat_el_by_slice[f"phi_{int(phi_v)}"] = (
                float(el_curve[sat_idx[0]]) if len(sat_idx) > 0 else None
            )

        # --- 2D focal-plane trajectory curves (Delta_el(lam), Delta_az(lam)) ---
        trajectories: dict[str, dict[str, Any]] = {}
        for el_t in traj_els:
            idx_e = int(np.argmin(np.abs(el_curve - el_t)))
            for phi_t in traj_azs:
                idx_a = int(np.argmin(np.abs(az_slices - phi_t)))
                tkey = f"el{int(el_t)}_phi{int(phi_t)}"
                # Center each trace on its band mean so focal-plane centroid overlap is exact
                p_e = pre_el_c[idx_e, idx_a] - np.mean(pre_el_c[idx_e, idx_a])
                p_a = pre_az_c[idx_e, idx_a] - np.mean(pre_az_c[idx_e, idx_a])
                d_e = def_c["res_el_mas"][idx_e, idx_a] - np.mean(def_c["res_el_mas"][idx_e, idx_a])
                d_a = def_c["res_az_mas"][idx_e, idx_a] - np.mean(def_c["res_az_mas"][idx_e, idx_a])
                o_e = opt_c["res_el_mas"][idx_e, idx_a] - np.mean(opt_c["res_el_mas"][idx_e, idx_a])
                o_a = opt_c["res_az_mas"][idx_e, idx_a] - np.mean(opt_c["res_az_mas"][idx_e, idx_a])
                trajectories[tkey] = {
                    "el_deg": el_t,
                    "phi_deg": phi_t,
                    "pre_el_mas": p_e.tolist(),
                    "pre_az_mas": p_a.tolist(),
                    "def_el_mas": d_e.tolist(),
                    "def_az_mas": d_a.tolist(),
                    "opt_el_mas": o_e.tolist(),
                    "opt_az_mas": o_a.tolist(),
                    "pre_pv_mas": float(pre_pv_c[idx_e, idx_a]),
                    "def_pv_mas": float(def_c["pv_mas"][idx_e, idx_a]),
                    "opt_pv_mas": float(opt_c["pv_mas"][idx_e, idx_a]),
                    "def_rms_mas": float(def_c["rms_mas"][idx_e, idx_a]),
                    "opt_rms_mas": float(opt_c["rms_mas"][idx_e, idx_a]),
                    "def_psi_deg": float(def_c["psi_deg"][idx_e, idx_a]),
                    "opt_psi_deg": float(opt_c["psi_deg"][idx_e, idx_a]),
                    "opt_pa_deg": float(opt_c["pa_adc_deg"][idx_e, idx_a]),
                    "atm_only_opt_pv_mas": float(ao_pv_c[idx_e, idx_a]),
                    "pup_def_pct": float(pup_def_c[idx_e, idx_a]),
                    "pup_opt_pct": float(pup_opt_c[idx_e, idx_a]),
                    "adc_pup_def_pct": float(adc_pup_def_c[idx_e, idx_a]),
                    "adc_pup_opt_pct": float(adc_pup_opt_c[idx_e, idx_a]),
                }

        band_results[b.key] = {
            "lams_um": blams.tolist(),
            "map_2d": {
                "pre_pv_mas": pre_pv_map.tolist(),
                "def_pv_mas": def_map["pv_mas"].tolist(),
                "def_rms_mas": def_map["rms_mas"].tolist(),
                "opt_pv_mas": opt_map["pv_mas"].tolist(),
                "opt_rms_mas": opt_map["rms_mas"].tolist(),
                "opt_psi_deg": opt_map["psi_deg"].tolist(),
                "opt_pa_deg": opt_map["pa_adc_deg"].tolist(),
                "opt_saturated": opt_map["saturated"].astype(int).tolist(),
                "def_pup_pv_pct": tot_pup_def_pv.tolist(),
                "opt_pup_pv_pct": tot_pup_opt_pv.tolist(),
                "adc_pup_def_pv_pct": adc_only_pup_def_pv.tolist(),
                "adc_pup_opt_pv_pct": adc_only_pup_opt_pv.tolist(),
            },
            "curves_el": {
                "pre_pv_mas": pre_pv_c.tolist(),
                "pre_rms_mas": pre_rms_c.tolist(),
                "def_pv_mas": def_c["pv_mas"].tolist(),
                "def_rms_mas": def_c["rms_mas"].tolist(),
                "opt_pv_mas": opt_c["pv_mas"].tolist(),
                "opt_rms_mas": opt_c["rms_mas"].tolist(),
                "atm_only_opt_pv_mas": ao_pv_c.tolist(),
                "def_psi_deg": def_c["psi_deg"][:, 0].tolist(),
                "opt_psi_deg": opt_c["psi_deg"].tolist(),
                "opt_pa_deg": opt_c["pa_adc_deg"].tolist(),
                "def_pup_pv_pct": pup_def_c.tolist(),
                "opt_pup_pv_pct": pup_opt_c.tolist(),
                "adc_pup_def_pv_pct": adc_pup_def_c.tolist(),
                "adc_pup_opt_pv_pct": adc_pup_opt_c.tolist(),
            },
            "sat_el_by_slice": sat_el_by_slice,
            "trajectories": trajectories,
        }

    # ------------------------------------------------------------------
    # PART 3: HARDWARE-SWAP TRADE STUDY (BS_SCExAO vs BS_IRCS vs BS_LTAO vs +LTAO PICKOFF)
    # ------------------------------------------------------------------
    swap_els = np.linspace(90.0, 20.0, 71)  # 1 deg step so el=45, 30, 20 are exact
    swap_phis = np.array([0.0, 90.0, 180.0], dtype=np.float64)
    swap_bands = ("VIS_600_900", "IR_900_2500", "H", "K")
    hardware_swaps: dict[str, dict[str, Any]] = {}
    for ckey in ("default_scexao", "with_hwp", "bs_ircs", "bs_ltao", "with_ltao_pickoff"):
        hardware_swaps[ckey] = {}
        for bkey in swap_bands:
            b = BAND_BY_KEY[bkey]
            blams = np.linspace(b.lam_min_um, b.lam_max_um, 41)
            iev = eval_train_spectrum(TRAIN_CONFIGS[ckey][b.arm], blams)
            atm_e = np.stack([atm_disp_mas(blams, float(e)) for e in swap_els], axis=0)
            cs = np.cos(swap_phis * DEG2RAD)
            ss = np.sin(swap_phis * DEG2RAD)
            iel = cs[:, None] * iev["tx_mas"][None, :] + ss[:, None] * iev["ty_mas"][None, :]
            iaz = -ss[:, None] * iev["tx_mas"][None, :] + cs[:, None] * iev["ty_mas"][None, :]
            pe = atm_e[:, None, :] + iel[None, :, :]
            pa = np.broadcast_to(iaz[None, :, :], pe.shape).copy()
            dm = eval_default_adc_grid(blams, swap_els[:, None], pe, pa)
            om = optimize_adc_2d_grid(blams, pe, pa, n_refine=3)
            hardware_swaps[ckey][bkey] = {
                "def_pv_mas": dm["pv_mas"].tolist(),
                "opt_pv_mas": om["pv_mas"].tolist(),
                "opt_psi_deg": om["psi_deg"].tolist(),
                "opt_pa_deg": om["pa_adc_deg"].tolist(),
            }

    ips_cone_fpm = analyze_ips_cone_fpm()

    return {
        "site": {
            "telescope": "Subaru Telescope (Nasmyth-IR, AO188/AO3k + SCExAO)",
            "tel_diam_m": TEL_DIAM_M,
            "scexao_beam_mm": SCEXAO_BEAM_MM,
            "ao188_beam_mm": AO188_BEAM_MM,
            "site_alt_m": SITE_ALT_M,
            "site_lat_deg": SITE_LAT_DEG,
            "pressure_hpa": ATM_PRESSURE_HPA,
            "temp_c": ATM_TEMP_C,
            "rh_pct": ATM_RH_PCT,
            "ref_lam_um": REF_LAM_UM,
            "adc_model": "AO188 Zemax exact 6-interface 3D Snell (S-LAH60 / S-BAH27)",
            "adc_default_lut": "Egner (2009) 7-band simultaneous 'whole' (0.45-2.37 um, atm-only)",
        },
        "c_parity": c_parity,
        "bands": [
            {
                "key": b.key,
                "label": b.label,
                "short_label": b.short_label,
                "lam_min_um": b.lam_min_um,
                "lam_max_um": b.lam_max_um,
                "lam_cen_um": b.lam_cen_um,
                "ld_mas": b.ld_mas,
                "arm": b.arm,
                "category": b.category,
                "notes": b.notes,
            }
            for b in SPECTRAL_BANDS
        ],
        "optics": [
            {
                "preset_id": o.preset_id,
                "key": o.key,
                "label": o.label,
                "default_in": o.default_in,
                "arm_scope": o.arm_scope,
                "mat1": o.mat1,
                "thick1_mm": o.thick1_mm,
                "aoi1_deg": o.aoi1_deg,
                "azim1_deg": o.azim1_deg,
                "wedge1_deg": o.wedge1_deg,
                "mat2": o.mat2,
                "thick2_mm": o.thick2_mm,
                "aoi2_deg": o.aoi2_deg,
                "azim2_deg": o.azim2_deg,
                "n_pass": o.n_pass,
                "f_num": o.f_num,
                "beam_diam_mm": o.beam_diam_mm,
                "source_ref": o.source_ref,
            }
            for o in OPTIC_PRESETS
        ],
        "lams_full_um": lams_full.tolist(),
        "instrument_only": {
            "component_curves": comp_curves,
            "component_by_band": comp_by_band,
            "dm_win_wedge_0p05_by_band": dm_win_wedge_by_band,
            "train_configs": {
                k: {
                    "label": v["label"],
                    "short_label": v["short_label"],
                    "vis": list(v["vis"]),
                    "ir": list(v["ir"]),
                }
                for k, v in TRAIN_CONFIGS.items()
            },
            "train_curves": train_curves,
            "train_by_band": train_by_band,
        },
        "grids": {
            "el_map_deg": el_map.tolist(),
            "az_map_deg": az_map.tolist(),
            "el_curve_deg": el_curve.tolist(),
            "az_slices_deg": az_slices.tolist(),
            "def_psi_map_deg": def_psi_map.tolist(),
            "def_psi_curve_deg": def_psi_curve.tolist(),
            "traj_els_deg": list(traj_els),
            "traj_azs_deg": list(traj_azs),
            "swap_els_deg": swap_els.tolist(),
            "swap_phis_deg": swap_phis.tolist(),
        },
        "adc_model_comparison": adc_model_cmp,
        "adc_performance": band_results,
        "hardware_swaps": hardware_swaps,
        "ips_cone_fpm": ips_cone_fpm,
    }
