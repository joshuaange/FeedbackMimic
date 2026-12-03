"""
Paper figures, in one consistent style, saved to results/polished_figs/ (PDF + PNG).

    python make_polished_figs.py                          # every figure
    python make_polished_figs.py --figs landscape curvature
    python make_polished_figs.py --figs landscape --no-ula-band   # skip the slow ULA band

Figures (--figs names):
  landscape     P(k)/P_LCDM at z=0 with the feedback and ULA "landscapes", and the
                halo mass function ratio in M and in M500c at --z-hmf
  curvature     the mass shift calM = M500c^NFW / M500c, its departure from the
                self-similar plane ln calM = a + b ln M500c + c ln E(z) that the tSZ
                scaling relation can absorb, and the q residual left after the best fit
  corner        full corner plot (Om, s8, SZ and WL parameters), seed 50
  corner_small  Om, s8, alpha_SZ only
  profiles      real-space density profiles at z=0
  counts        cluster counts of one mock catalogue per model, Poisson-normalised residuals

Inputs are the outputs of the pipeline in the README (results/halo_model,
results/feedback_models or results/profile_matching, results/mock_catalogs,
results/mcmc, results/hydro_sims/existing_spectra). Two expensive intermediate
products are cached in results/polished_figs/cache/ (delete a file, or pass
--recompute, to rebuild it):
  ula_landscape_z0.0.npz   axionHMcode P(k) for ULA models spanning the Ly-alpha
                           favoured region (about 2-3 min per model, 10 models)
  curvature_grid.npz       M500c, y0, q of the four models on the (M, z) grid
                           (needs the interpolated profiles in results/feedback_models)

Run from the repository root.
"""

import argparse
import glob
import os
import pickle
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.environ.get("FEEDBACKMIMIC_RESULTS", os.path.join(REPO_DIR, "results"))
OUT_DIR     = os.path.join(RESULTS_DIR, "polished_figs")
CACHE_DIR   = os.path.join(OUT_DIR, "cache")
HALO_DIR    = os.path.join(RESULTS_DIR, "halo_model")
CATALOG_DIR = os.path.join(RESULTS_DIR, "mock_catalogs")
MCMC_DIR    = os.path.join(RESULTS_DIR, "mcmc")
NOISE_FILE  = os.path.join(REPO_DIR, "cosmocnc_axionHMcode_jax", "cosmocnc_jax", "data",
                           "so_sim_sz_mf_noise.npy")
sys.path.insert(0, REPO_DIR)

from feedback_mimic import (                                       # noqa: E402
    dn_dlog10Mtot, get_some_quantities, get_realspace_profile, get_NFW_profile,
    get_FDM_profile, Mtot_to_MDelta, profile_to_q, dV_dz, get_feedback_sim_spectra,
)

# =============================================================================
# Style: one set of line conventions for every figure.
#   preferred pair = blue, extreme pair = red; FDM solid, the feedback model built to
#   mimic it dashed; LCDM = grey. Two palettes (--palette):
#   "original": the paper's current colours (sampled from the PDF: #4e78a2, #7ea8cc,
#               #b45a60, #d28a90), deepened in saturation and lightness
#   "vibrant" : deeper, more saturated pairs
# =============================================================================
PALETTES = {
    "original": dict(C_PREF_FDM="#2c5d92", C_PREF_FB="#6597c8", C_EXT_FDM="#a3343d",
                     C_EXT_FB="#cf6e76", C_HYDRO="#6ca27e", HYDRO_ALPHA=0.28,
                     C_ULA="#8d7bbf", ULA_ALPHA=0.20, C_LENS="#5f5f5f"),
    "vibrant":  dict(C_PREF_FDM="#1f4e89", C_PREF_FB="#5aa7d6", C_EXT_FDM="#b2182b",
                     C_EXT_FB="#f08a24", C_HYDRO="#93c47d", HYDRO_ALPHA=0.35,
                     C_ULA="#9b7fd1", ULA_ALPHA=0.22, C_LENS="#5f5f5f"),
}
C_LCDM       = "#3a3a3a"
C_LCDM_LIGHT = "#a8a8a8"   # LCDM in filled contours
globals().update(PALETTES["original"])


def apply_palette(name):
    """Switch every colour (including those already stored in MODELS)."""
    globals().update(PALETTES[name])
    for key, fdm_col, fb_col in (("pref", C_PREF_FDM, C_PREF_FB), ("ext", C_EXT_FDM, C_EXT_FB)):
        MODELS[f"{key}_fdm"]["color"] = fdm_col
        MODELS[f"{key}_fb"]["color"] = fb_col


plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 9,
    "legend.fontsize": 8, "legend.frameon": False, "legend.handlelength": 2.4,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "axes.linewidth": 0.6, "lines.linewidth": 1.3,
    "lines.dashed_pattern": [4.0, 2.0], "lines.dotted_pattern": [1.0, 1.6],
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
FULL_WIDTH = 6.3        # inches, JCAP text width

MODELS = {   # key: label, colour, linestyle, branch, FDM suffix, catalogue stem, chain name
    "lcdm":    dict(label=r"$\Lambda$CDM", color=C_LCDM, ls="-", branch="LCDM",
                    sfx="_preferred", cat="LCDM_DES", chain="LCDM_DES_50_cobaya"),
    "pref_fdm": dict(label="Preferred FDM", color=C_PREF_FDM, ls="-", branch="FDM",
                     sfx="_preferred", cat="FDM_preferred_DES",
                     chain="FDM_preferred_DES_mock_seed50"),
    "pref_fb":  dict(label="Preferred-like feedback", color=C_PREF_FB, ls="--", branch="feedback",
                     sfx="_preferred", cat="LCDM_hat0p0_DES",
                     chain="LCDM_hat0p0_DES_mock_seed50"),
    "ext_fdm":  dict(label="Extreme FDM", color=C_EXT_FDM, ls="-", branch="FDM",
                     sfx="_axfraction05", cat="FDM_axfraction05_DES",
                     chain="FDM_axfraction05_DES_mock_seed50"),
    "ext_fb":   dict(label="Extreme-like feedback", color=C_EXT_FB, ls="--", branch="feedback",
                     sfx="_axfraction05", cat="LCDM_hat0p0_axfraction05_DES",
                     chain="LCDM_hat0p0_axfraction05_DES_mock_seed50"),
}
NONLCDM = ["pref_fdm", "pref_fb", "ext_fdm", "ext_fb"]

# fiducial cosmology and SZ parameters (paper Sec. III; "Fiducial SZ Params" cells)
H_FID, OMEGA_M_FID, A_S_FID = 0.68, 0.143344, 2.1e-9
OM_FID, S8_FID = OMEGA_M_FID / H_FID**2, 0.82595
SZ_FID = dict(A_sz=-4.352890598769685, alpha_sz=1.1991734303623067, beta_sz=1.9996943667059135)
# weak-lensing prior centres used for the feedback chains (run_mcmc.py)
WL_PRIOR = {"pref_fb": dict(b_WL_0=-0.026529186318610246, b_WL_M=0.9813200674681225,
                            b_WL_z=-0.0020055694855883877),
            "ext_fb":  dict(b_WL_0=-0.05217854442372193, b_WL_M=0.9684987406289811,
                            b_WL_z=-0.018315771464976323)}

# grids identical to the pipeline, so str(z) file names match
Z_ALL = np.linspace(0.0, 2.0, 81)
K_ARR = np.logspace(-6, 6, 8192)
R_ARR = np.logspace(-4, np.log10(1.0 / K_ARR.min()), 1500)
M_TRANSITION = 10**12.5
ETAZ, GAMMA = 0.7, 0.0
BIAS_SZ, Q_TH, SIGMA_LN_Q, FSKY = 0.8, 5.0, 0.173, 0.4

# Ly-alpha favoured ULA region: edges of the 95% credible region in the
# (log10 m_ax, f_ax) plane of Rogers & Poulin (2025, PRR 7, 023018 / arXiv:2311.16377),
# Fig. 3 (Planck + BAO + SNe + eBOSS Ly-alpha), read off the figure by eye.
# Lower and upper f_ax edge at each mass. Edit here to change the band.
ULA_REGION = [(-26.0, 0.012), (-26.0, 0.028),
              (-25.5, 0.007), (-25.5, 0.019),
              (-25.0, 0.005), (-25.0, 0.016),
              (-24.5, 0.004), (-24.5, 0.015),
              (-24.0, 0.003), (-24.0, 0.011)]
# Approximate envelope of the hydrodynamical simulations (BAHAMAS, cosmo-OWLS, EAGLE,
# Horizon-AGN, Illustris, IllustrisTNG, SIMBA, FLAMINGO; van Daalen+20 powerlib and
# Schaller+25) at z = 0, traced by eye from the paper's original Fig. 1 that plotted them all.
# Deliberately coarse: it shows the range, not any one simulation. (log10 k [h/Mpc], ratio)
HYDRO_APPROX_LO = [(-2.0, 1.0), (-1.3, 0.998), (-1.0, 0.985), (-0.7, 0.945), (-0.5, 0.905),
                   (-0.3, 0.86), (0.0, 0.79), (0.3, 0.73), (0.5, 0.69), (0.75, 0.665),
                   (0.95, 0.69), (1.15, 0.75), (1.35, 0.82), (1.6, 0.90), (2.0, 1.0)]
HYDRO_APPROX_HI = [(-2.0, 1.004), (0.0, 1.002), (0.85, 1.0), (1.0, 1.03), (1.15, 1.12),
                   (1.3, 1.25), (1.6, 1.45), (2.0, 1.6)]
HYDRO_SMOOTH_DEX = 0.08     # Gaussian smoothing of the traced edges, in log10 k


# A_mod suppression preferred by DES Y3 cosmic shear with a Planck cosmology
# (Preston, Amon & Efstathiou 2023, MNRAS 525, 5554): A_mod = 0.858 +- 0.052, with
# P = P_lin + A_mod (P_nl - P_lin)  (Amon & Efstathiou 2022).
A_MOD, A_MOD_ERR = 0.858, 0.052


# =============================================================================
# Loaders (mirror generate_obs_catalog.load_slice and the "Figs 4+5" notebook cells)
# =============================================================================
def zgrid(z):
    """The pipeline's float for redshift z (file names use str() of it)."""
    return Z_ALL[np.argmin(np.abs(Z_ALL - z))]


def load_halo(z, kind, sfx):
    with open(f"{HALO_DIR}/{zgrid(z)}_data_{kind}_full2h{sfx}.pkl", "rb") as f:
        return pickle.load(f)


def feedback_file(sfx, z):
    """Interpolated profile if present, else the matched profile at a pivot redshift."""
    stem = "utilde" if sfx == "_preferred" else f"utilde{sfx}"
    model = f"etaz{ETAZ}{sfx}_cooled"
    cands = [f"{RESULTS_DIR}/feedback_models/{model}/{stem}_results_gamma{GAMMA}_z{zgrid(z)}.npy",
             f"{RESULTS_DIR}/profile_matching/{model}/{stem}_results_gamma{GAMMA}_25it_z{zgrid(z)}.npy"]
    for c in cands:
        if os.path.exists(c):
            return c
    raise FileNotFoundError("no feedback profile for " + sfx + f" at z={zgrid(z)}; looked for\n  "
                            + "\n  ".join(cands))


def load_feedback(sfx, z):
    return np.load(feedback_file(sfx, z), allow_pickle=True)[()][-1]


def load_slice(z, key):
    """Halo-model quantities of one model at one redshift, for M > M_TRANSITION.
    Returns dict(data, axion_dic, Mtot, hmf=dn/dlnM, rho, r_t)."""
    m = MODELS[key]
    if m["branch"] in ("LCDM", "feedback"):
        data = load_halo(z, "LCDM", m["sfx"])
        axion_dic = None
        r_t, _, _, _, r_s, _, _, _ = get_some_quantities(data)
        Mtot, hmf_log10 = dn_dlog10Mtot(data, "LCDM")
        hmf = hmf_log10 / np.log(10.0)
        if m["branch"] == "LCDM":
            rho = get_realspace_profile(u_k=get_NFW_profile(r_v=r_t, k_arr=K_ARR, r_s=r_s, r_t=r_t),
                                        r_arr=R_ARR, k_arr=K_ARR, M_arr=Mtot, r_t=r_t)
        else:
            prof = load_feedback(m["sfx"], z)
            hmf, rho, r_t = prof["hmf"] * Mtot, prof["rho_hat_unbiased"], prof["r_t_unbiased"]
    else:
        data = load_halo(z, "FDM", m["sfx"])
        axion_dic = data["axion_param"]
        Mtot, hmf_log10 = dn_dlog10Mtot(data, f"FDM{m['sfx']}")
        hmf = hmf_log10 / np.log(10.0)
        r_t = get_some_quantities(data, axion_dic=axion_dic)[0]
        rho_ax, rho_c = get_FDM_profile(data, r_arr=R_ARR, M_arr=data["M_CDM"], k_arr=K_ARR,
                                        full_output=True)
        rho = rho_ax + rho_c
    ok = Mtot > M_TRANSITION
    return dict(data=data, axion_dic=axion_dic, Mtot=Mtot[ok], hmf=hmf[ok], rho=rho[ok], r_t=r_t[ok])


def m500c(sl):
    M500, R500 = Mtot_to_MDelta(sl["data"], r_t=sl["r_t"], M_arr=sl["Mtot"], r_arr=R_ARR, Del=500,
                                reference_density="critical", axion_dic=sl["axion_dic"],
                                rho=sl["rho"], k_arr=K_ARR)
    return np.asarray(M500), np.asarray(R500)


def q_y0_sigma(sl):
    q, y0, sig, theta = profile_to_q(sl["data"], axion_dic=sl["axion_dic"], rho=sl["rho"], r_t=sl["r_t"],
                                 M_arr=sl["Mtot"], k_arr=K_ARR, r_arr=R_ARR, bias_sz=BIAS_SZ, dof=0.0,
                                 full_output=True, pressure_profile_prescription="ArnaudUPP",
                                 so_sim_sz_mf_noise_file_path=NOISE_FILE)
    return np.asarray(q), np.asarray(y0), np.asarray(sig), np.asarray(theta)


def lninterp(x_new, x, y):
    return np.exp(np.interp(np.log(x_new), np.log(x), np.log(y)))


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"))
    plt.close(fig)
    print(f"saved {os.path.relpath(os.path.join(OUT_DIR, name), REPO_DIR)}.pdf/.png")


def top_legend(fig, handles, ncol, pad=0.012):
    """Legend centred just above the highest axes of the figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    top = max(max(ax.get_position().y1,
                  inv.transform(ax.title.get_window_extent(renderer))[1, 1] if ax.get_title(loc="left")
                  or ax.get_title() else 0.0)
              for ax in fig.axes)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top + pad), ncol=ncol,
               fontsize=7.5, handlelength=2.6, columnspacing=1.2)


def model_handles(keys=("pref_fdm", "pref_fb", "ext_fdm", "ext_fb"), lcdm=True):
    h = [Line2D([], [], color=C_LCDM, lw=0.8, label=MODELS["lcdm"]["label"])] if lcdm else []
    return h + [Line2D([], [], color=MODELS[k]["color"], ls=MODELS[k]["ls"], label=MODELS[k]["label"])
                for k in keys]


# =============================================================================
# 1. Landscape: P(k) suppression + HMF
# =============================================================================
def ula_landscape(z, recompute=False):
    """P_ULA/P_LCDM (z) from axionHMcode for every point of ULA_REGION. Cached."""
    cache = os.path.join(CACHE_DIR, f"ula_landscape_z{zgrid(z)}.npz")
    if os.path.exists(cache) and not recompute:
        d = np.load(cache)
        pts = np.asarray(ULA_REGION)
        if d["points"].shape == pts.shape and np.allclose(d["points"], pts):
            return d["k"], d["ratios"]
        print("ULA_REGION changed since the cache was made: recomputing")

    from axionHMcode.axionCAMB_and_lin_PS import axionCAMB_wrapper, load_cosmology, lin_power_spectrum
    from axionHMcode.cosmology.overdensities import func_D_z_unnorm_int
    from axionHMcode.halo_model import HMcode_params, PS_nonlin_axion
    from axionHMcode.axion_functions import axion_params

    camb_exe = os.path.join(REPO_DIR, "axionCAMB")
    work = os.path.join(CACHE_DIR, "ula_landscape_work")
    os.makedirs(work, exist_ok=True)
    template = open(os.path.join(REPO_DIR, "axionHMcode_input",
                                 "axionHMcode_input_preferred.txt")).read()
    lcdm = load_halo(z, "LCDM", "_preferred")
    k_ref, P_ref = lcdm["power_spec_dic"]["k"], lcdm["P"]

    ratios = []
    for i, (lm, f) in enumerate(ULA_REGION):
        print(f"ULA landscape {i+1}/{len(ULA_REGION)}: log10 m_ax = {lm}, f_ax = {f}", flush=True)
        txt = re.sub(r"^ax_fraction\s*=.*$", f"ax_fraction = {f}", template, flags=re.M)
        txt = re.sub(r"^m_ax\s*=.*$", f"m_ax = 10**({lm})", txt, flags=re.M)
        inp = os.path.join(work, f"input_{i}.txt")
        open(inp, "w").write(txt)
        cosmos = load_cosmology.load_cosmology_input(inp)
        cosmos["z"] = float(zgrid(z))
        cosmos["G_a"] = func_D_z_unnorm_int(cosmos["z"], cosmos["Omega_m_0"], cosmos["Omega_w_0"])
        root = os.path.join(work, f"cosmos_{i}")
        if os.path.exists(root + "_transfer_out.dat"):
            os.remove(root + "_transfer_out.dat")
        axionCAMB_wrapper.axioncamb_params(os.path.join(work, f"params_{i}.txt"), cosmos,
                                           output_root=root, print_info=False,
                                           transfer_k_per_logint=60)
        axionCAMB_wrapper.run_axioncamb(os.path.join(work, f"params_{i}.txt"), camb_exe, cosmos,
                                        print_info=False)
        if not os.path.exists(root + "_transfer_out.dat"):
            raise RuntimeError(f"axionCAMB failed for {lm}, {f}; see {work}/params_{i}.txt")
        psd = lin_power_spectrum.func_power_spec_dic(root + "_transfer_out.dat", cosmos)
        M_arr = np.logspace(cosmos["M_min"], cosmos["M_max"], 300)
        hm = HMcode_params.HMCode_param_dic(cosmos, psd["k"], psd["power_cold"])
        hm["c_min"] = 5.196
        ax = axion_params.func_axion_param_dic(M_arr, cosmos, psd, hm, concentration_param=True)
        P = PS_nonlin_axion.func_full_halo_model_ax(
            M_arr, psd, cosmos, hm, ax, alpha=False, eta_given=False, one_halo_damping=True,
            two_halo_damping=False, concentration_param=True, full_2h=True, full_output=True)[0]
        ratios.append(lninterp(k_ref, psd["k"], P) / P_ref)
    ratios = np.array(ratios)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(cache, k=k_ref, ratios=ratios, points=np.asarray(ULA_REGION))
    return k_ref, ratios


def smooth_dlnM500_dlnM(Mtot, M500, deg=7):
    """d ln M500c / d ln M from a polynomial fit of ln M500c(ln M). M500c is found by root
    finding on a radial grid, so a point-by-point gradient is noisy (the jaggedness of the
    notebook's Fig. 4 bottom row); the fit removes that without changing the trend."""
    x = np.log(Mtot)
    c = np.polyfit(x - x.mean(), np.log(M500), deg)
    return np.polyval(np.polyder(c), x - x.mean())


def hmf_ratios(z):
    """dn/dlnM and dn/dlnM500c of every model relative to LCDM, on log10 M grids."""
    out = {}
    ref = load_slice(z, "lcdm")
    ref_M500, _ = m500c(ref)
    ref_h500 = ref["hmf"] / smooth_dlnM500_dlnM(ref["Mtot"], ref_M500)
    for key in NONLCDM:
        sl = load_slice(z, key)
        M500, _ = m500c(sl)
        h500 = sl["hmf"] / smooth_dlnM500_dlnM(sl["Mtot"], M500)
        out[key] = dict(
            logM=np.log10(sl["Mtot"]), r_vir=sl["hmf"] / lninterp(sl["Mtot"], ref["Mtot"], ref["hmf"]),
            logM500=np.log10(M500), r_500=h500 / lninterp(M500, ref_M500, ref_h500),
            ok500=(M500 >= ref_M500.min()) & (M500 <= ref_M500.max()))
    return out


def fig_landscape(z_hmf=0.5, ula_band=True, recompute=False, hydro="approx"):
    z = 0.0
    L  = load_halo(z, "LCDM", "_preferred")
    k  = L["power_spec_dic"]["k"]
    P0 = L["P"]
    P_lin = L["power_spec_dic"]["power_total"]

    fig = plt.figure(figsize=(FULL_WIDTH, 2.85))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.5, 1.0], wspace=0.30, hspace=0.07)
    axP = fig.add_subplot(gs[:, 0])
    axV = fig.add_subplot(gs[0, 1])
    ax5 = fig.add_subplot(gs[1, 1], sharex=axV)

    # --- landscapes -----------------------------------------------------------
    band_handles = []
    labels_h, ratios_h = (get_feedback_sim_spectra(k, z_target=z) if hydro == "data" else ([], []))
    if hydro == "approx" or not len(ratios_h):
        from scipy.interpolate import PchipInterpolator
        from scipy.ndimage import gaussian_filter1d
        lkh = np.linspace(-2.0, 2.0, 2001)
        sig = HYDRO_SMOOTH_DEX / (lkh[1] - lkh[0])
        lo = gaussian_filter1d(PchipInterpolator(*np.array(HYDRO_APPROX_LO).T)(lkh), sig, mode="nearest")
        hi = gaussian_filter1d(PchipInterpolator(*np.array(HYDRO_APPROX_HI).T)(lkh), sig, mode="nearest")
        axP.fill_between(10**lkh, lo, hi, color=C_HYDRO, alpha=HYDRO_ALPHA, lw=0, zorder=0)
        band_handles.append(Patch(color=C_HYDRO, alpha=HYDRO_ALPHA + 0.1,
                                  label="Hydrodynamical simulations"))
        print("landscape: hydro band = approximate envelope traced from the original Fig. 1")
    else:
        R = np.array([np.asarray(r, float) for r in ratios_h])
        lo, hi = np.nanmin(R, axis=0), np.nanmax(R, axis=0)
        good = np.isfinite(lo) & np.isfinite(hi)
        axP.fill_between(k[good], lo[good], hi[good], color=C_HYDRO, alpha=HYDRO_ALPHA, lw=0, zorder=0)
        band_handles.append(Patch(color=C_HYDRO, alpha=HYDRO_ALPHA + 0.1,
                                  label=f"Hydrodynamical simulations ({len(R)} runs)"))
        print(f"landscape: hydro envelope from {len(R)} runs: {', '.join(labels_h)}")
    # A_mod: P/P_nl = 1 - (1 - A_mod)(1 - P_lin/P_nl)
    amod = [1 - (1 - a) * (1 - P_lin / P0) for a in (A_MOD - A_MOD_ERR, A_MOD + A_MOD_ERR)]
    axP.fill_between(k, amod[0], amod[1], facecolor="none", edgecolor=C_LENS, hatch="////",
                     lw=0.0, alpha=0.5, zorder=2)
    band_handles.append(Patch(facecolor="none", edgecolor=C_LENS, hatch="////", alpha=0.6,
                              label=r"DES Y3 shear, $A_{\rm mod}=0.86\pm0.05$"))
    if ula_band:
        kU, RU = ula_landscape(z, recompute=recompute)
        axP.fill_between(kU, RU.min(0), RU.max(0), color=C_ULA, alpha=ULA_ALPHA, lw=0, zorder=1)
        for edge in (RU.min(0), RU.max(0)):
            axP.plot(kU, edge, color=C_ULA, lw=0.7, zorder=1)
        band_handles.append(Patch(facecolor=matplotlib.colors.to_rgba(C_ULA, ULA_ALPHA), edgecolor=C_ULA,
                                  lw=0.7,
                                  label=r"ULAs favoured by Ly$\alpha$ (95%)"))

    # --- the models -----------------------------------------------------------
    axP.axhline(1.0, color=C_LCDM, lw=0.7, zorder=3)
    for key in NONLCDM:
        m = MODELS[key]
        if m["branch"] == "FDM":
            r = load_halo(z, "FDM", m["sfx"])["P"] / P0
        else:
            try:
                r = load_feedback(m["sfx"], z)["P"] / P0
            except FileNotFoundError as e:
                print(f"landscape: {e}")
                continue
        axP.plot(k, r, color=m["color"], ls=m["ls"], zorder=5 if m["branch"] == "FDM" else 6)
    axP.set_xscale("log")
    axP.set_xlim(2e-2, 60)
    axP.set_ylim(0.66, 1.12)
    axP.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
    axP.set_ylabel(r"$P(k)\,/\,P^{\Lambda{\rm CDM}}(k)$")
    axP.text(0.03, 0.96, r"$z=0$", transform=axP.transAxes, va="top")
    axP.legend(handles=band_handles, loc="lower left", fontsize=7.5)

    # --- halo mass function ---------------------------------------------------
    H = hmf_ratios(z_hmf)
    for ax in (axV, ax5):
        ax.axhline(1.0, color=C_LCDM, lw=0.7)
    for key in NONLCDM:
        m, h = MODELS[key], H[key]
        axV.plot(h["logM"], h["r_vir"], color=m["color"], ls=m["ls"])
        ax5.plot(h["logM500"][h["ok500"]], h["r_500"][h["ok500"]], color=m["color"], ls=m["ls"])
    axV.set_xlim(14.0, 15.3)
    axV.set_ylim(0.86, 1.14)
    in_range = [h["r_500"][h["ok500"] & (h["logM500"] >= 14.0) & (h["logM500"] <= 15.3)] for h in H.values()]
    lo500 = min(r.min() for r in in_range if len(r))
    hi500 = max(r.max() for r in in_range if len(r))
    ax5.set_ylim(min(0.6, lo500 - 0.05), max(1.4, hi500 + 0.05))
    plt.setp(axV.get_xticklabels(), visible=False)
    axV.set_ylabel(r"$n\,/\,n_{\Lambda{\rm CDM}}$")
    ax5.set_ylabel(r"$n\,/\,n_{\Lambda{\rm CDM}}$")
    ax5.set_xlabel(r"$\log_{10} M\ [h^{-1}M_\odot]$")
    axV.text(0.04, 0.92, rf"$dn/d\ln M$ (total mass), $z={z_hmf:g}$", transform=axV.transAxes,
             va="top", fontsize=7.5)
    ax5.text(0.04, 0.06, rf"$dn/d\ln M_{{500c}}$, $z={z_hmf:g}$", transform=ax5.transAxes, fontsize=7.5)

    top_legend(fig, model_handles(), ncol=5)
    save(fig, "fig_landscape")

    for key in NONLCDM:
        h = H[key]
        print(f"landscape: {MODELS[key]['label']:25s} z={z_hmf}: dn/dlnM at 10^14.5 "
              f"{100*(np.interp(14.5, h['logM'], h['r_vir'])-1):+.1f}%, dn/dlnM500c at 10^14.5 "
              f"{100*(np.interp(14.5, h['logM500'][h['ok500']], h['r_500'][h['ok500']])-1):+.1f}%")


# =============================================================================
# 2. Curvature: is the mass shift self-similar (absorbable by A, alpha, beta)?
# =============================================================================
CURV_Z = Z_ALL[[4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 60]]   # 0.1 ... 1.5
M500_RANGE = (1e13, 5e15)


def E_of_z(data, z):
    Om0 = data["cosmos"]["omega_m_0"] / data["cosmos"]["h"] ** 2
    return np.sqrt(Om0 * (1.0 + z) ** 3 + (1.0 - Om0))


def selection_prob(q_mean, n_gh=25):
    from scipy.special import erfc
    x, w = np.polynomial.hermite_e.hermegauss(n_gh)
    q_true = np.asarray(q_mean)[..., None] * np.exp(SIGMA_LN_Q * x)
    p = 0.5 * erfc((Q_TH - q_true) / np.sqrt(2.0))
    return (p * w).sum(axis=-1) / np.sqrt(2.0 * np.pi)


def curvature_grid(recompute=False):
    """On the LCDM mass grid at each z in CURV_Z: NFW M500c and filter noise, and for every model
    its M500c, y0, q, sigma_y0 and dn/dlnM (interpolated in ln Mtot for FDM). Cached."""
    cache = os.path.join(CACHE_DIR, "curvature_grid.npz")
    if os.path.exists(cache) and not recompute:
        d = np.load(cache, allow_pickle=True)
        if np.allclose(d["z"], CURV_Z) and "theta_nfw" in d["grid"][()]:
            return d["grid"][()]
    grid = {"z": [], "lnE": [], "Mtot": [], "dVdz": [], "M500_nfw": [], "sig_nfw": [],
            "q_nfw": [], "hmf_lcdm": [], "theta_nfw": []}
    for key in NONLCDM:
        for q in ("M500", "y0", "q", "sig", "hmf", "theta"):
            grid[f"{key}_{q}"] = []
    for z in CURV_Z:
        ref = load_slice(z, "lcdm")
        M = ref["Mtot"]
        M500_nfw, _ = m500c(ref)
        q_nfw, _, sig_nfw, theta_nfw = q_y0_sigma(ref)
        grid["z"].append(np.full_like(M, zgrid(z)))
        grid["lnE"].append(np.full_like(M, np.log(E_of_z(ref["data"], zgrid(z)))))
        grid["Mtot"].append(M)
        grid["dVdz"].append(np.full_like(M, dV_dz(ref["data"])))
        grid["M500_nfw"].append(M500_nfw)
        grid["sig_nfw"].append(sig_nfw)
        grid["q_nfw"].append(q_nfw)
        grid["theta_nfw"].append(theta_nfw)
        grid["hmf_lcdm"].append(ref["hmf"])
        for key in NONLCDM:
            sl = load_slice(z, key)
            M500, _ = m500c(sl)
            q, y0, sig, theta = q_y0_sigma(sl)
            for name, arr in (("M500", M500), ("y0", y0), ("q", q), ("sig", sig), ("hmf", sl["hmf"]),
                              ("theta", theta)):
                grid[f"{key}_{name}"].append(lninterp(M, sl["Mtot"], arr))
        print(f"curvature: z={zgrid(z):.3f} done", flush=True)
    grid = {k: np.array(v) for k, v in grid.items()}       # shape (n_z, n_M)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(cache, z=CURV_Z, grid=grid)
    return grid


def wlstsq(X, Y, w):
    sw = np.sqrt(w)
    theta, *_ = np.linalg.lstsq(X * sw[:, None], Y * sw, rcond=None)
    return theta


def lcdm_reference_fit(G):
    """(A, alpha, beta) fitted to the NFW (LCDM) haloes' own q on the same grid: the reference
    that the models' best fits are compared with."""
    h70 = H_FID / 0.7
    dz = np.gradient(CURV_Z)[:, None]
    w = (G["hmf_lcdm"] * np.gradient(np.log(G["Mtot"]), axis=1) * G["dVdz"] * dz * FSKY
         * selection_prob(G["q_nfw"]))
    good = ((G["M500_nfw"] > M500_RANGE[0]) & (G["M500_nfw"] < M500_RANGE[1])
            & np.isfinite(G["q_nfw"]) & (G["q_nfw"] > 0))
    x_nfw = np.log(BIAS_SZ * (G["M500_nfw"] / 0.7) / 3e14)
    Xn = np.stack([np.full_like(x_nfw, np.log(10.0)), x_nfw, G["lnE"]], -1)
    Y = np.log(np.where(good, G["q_nfw"], 1.0)) + np.log(G["sig_nfw"]) + 0.5 * np.log(h70)
    return wlstsq(Xn[good], Y[good], np.where(good, w, 0.0)[good])


def curvature_analysis(G, key, ref=None):
    """Plane fit of ln calM and the best-fit tSZ relation, weighted by detected clusters.
    With ref = lcdm_reference_fit(G), also the mass shift the best-fit SZ parameters absorb:
        ln calM_SR = -[dA ln10 + dalpha x_NFW + dbeta ln E] / alpha_ref."""
    h70 = H_FID / 0.7
    lnE, z = G["lnE"], G["z"]
    M500 = G[f"{key}_M500"]
    lncalM = np.log(G["M500_nfw"] / M500)
    dz = np.gradient(CURV_Z)[:, None]
    w = (G[f"{key}_hmf"] * np.gradient(np.log(G["Mtot"]), axis=1) * G["dVdz"] * dz * FSKY
         * selection_prob(G[f"{key}_q"]))
    good = ((G["M500_nfw"] > M500_RANGE[0]) & (G["M500_nfw"] < M500_RANGE[1])
            & np.isfinite(G[f"{key}_q"]) & (G[f"{key}_q"] > 0))
    w = np.where(good, w, 0.0)
    x_mod = np.log(BIAS_SZ * (M500 / 0.7) / 3e14)
    x_nfw = np.log(BIAS_SZ * (G["M500_nfw"] / 0.7) / 3e14)

    # (i) the self-similarity criterion: ln calM = a + b ln M500c + c ln E(z)
    X = np.stack([np.ones_like(x_mod), x_mod, lnE], -1)
    th_plane = wlstsq(X[good], lncalM[good], w[good])
    plane = X @ th_plane

    # (ii) what the likelihood actually fits: q_SR = 10^A (..)^alpha E^beta / sigma(theta500^NFW)
    Xn = np.stack([np.full_like(x_nfw, np.log(10.0)), x_nfw, lnE], -1)
    Yq = np.log(np.where(good, G[f"{key}_q"], 1.0)) + np.log(G["sig_nfw"]) + 0.5 * np.log(h70)
    th_q = wlstsq(Xn[good], Yq[good], w[good])
    res_q = Yq - Xn @ th_q                                   # ln(q / q_SR,best)
    # (iii) the same, if the matched filter used the model's own theta500 (y0 channel only)
    Yy = np.log(np.where(good, G[f"{key}_y0"], 1.0)) + 0.5 * np.log(h70)
    th_y = wlstsq(Xn[good], Yy[good], w[good])
    res_y = Yy - Xn @ th_y

    # exact split of res_q at the q best fit: y0 (mass-shift) channel + filter-scale channel
    ch_y0 = (np.log(np.where(good, G[f"{key}_y0"], 1.0)) + 0.5 * np.log(h70)) - Xn @ th_q
    ch_filter = np.log(G["sig_nfw"]) - np.log(np.where(good, G[f"{key}_sig"], 1.0))
    ch_y0, ch_filter = np.where(good, ch_y0, 0.0), np.where(good, ch_filter, 0.0)
    res_q, res_y = np.where(good, res_q, 0.0), np.where(good, res_y, 0.0)
    if ref is not None:
        dA, dal, dbe = th_q - ref
        lncalM_sr = -(dA * np.log(10.0) + dal * x_nfw + dbe * lnE) / ref[1]
    else:
        lncalM_sr = np.full_like(lncalM, np.nan)
    wn = w / w.sum()
    return dict(lncalM=lncalM, plane=plane, th_plane=th_plane, res_q=res_q, res_y=res_y,
                lncalM_sr=lncalM_sr, ch_y0=ch_y0, ch_filter=ch_filter,
                rms_sr_vs_plane=np.sqrt(np.sum(wn * (lncalM_sr - plane) ** 2)),
                rms_calM_vs_sr=np.sqrt(np.sum(wn * (lncalM - lncalM_sr) ** 2)),
                th_q=th_q, w=w, good=good,
                rms_plane=np.sqrt(np.sum(wn * (lncalM - plane) ** 2)),
                rms_q=np.sqrt(np.sum(wn * res_q ** 2)), rms_y=np.sqrt(np.sum(wn * res_y ** 2)))


def at_mass(G, arr, logM500_nfw):
    """Value of a (n_z, n_M) array at fixed M500c^NFW, for every z."""
    return np.array([np.interp(logM500_nfw, np.log10(G["M500_nfw"][i]), arr[i])
                     for i in range(len(CURV_Z))])


def noise_curve():
    """SO matched-filter noise sigma_y0(theta500) exactly as feedback_mimic.profile_to_q uses it:
    cubic in ln theta, clamped to the file's range. theta in arcmin."""
    th, sg = np.load(NOISE_FILE)
    th = th * 180.0 * 60.0 / np.pi
    c = np.polyfit(np.log(th), np.log(sg), deg=3)
    return th.min(), th.max(), c


def fig_curvature(recompute=False, logM_fix=14.5, z_fix=0.5, dotted_line="plane", channels=False):
    """(a) calM against z at fixed mass and (b) against mass at fixed z, each with the best
    self-similar plane ln calM = a + b ln M500c + c ln E(z) (dotted), which a change of
    (A, alpha, beta) absorbs exactly; (c) the residual in q after fitting (A, alpha, beta) to q
    at fixed cosmology. With channels=True, (c) also splits the feedback residuals exactly into
    the y0 (mass-shift) channel and the matched-filter-scale channel."""
    G = curvature_grid(recompute=recompute)
    ref = lcdm_reference_fit(G)
    A = {key: curvature_analysis(G, key, ref) for key in NONLCDM}
    iz = int(np.argmin(np.abs(CURV_Z - z_fix)))
    zz = CURV_Z
    dotted = "lncalM_sr" if dotted_line == "sz" else "plane"

    fig, (ax_z, ax_m, ax_c) = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.4),
                                           gridspec_kw=dict(wspace=0.45))
    lm = np.log10(G["M500_nfw"][iz])
    msk = (10**lm > 6e13) & (10**lm < 1.5e15)
    for key in NONLCDM:
        m, a = MODELS[key], A[key]
        wz = np.maximum(a["w"].sum(1), 1e-300)
        mean = lambda arr: 100 * np.expm1((a["w"] * arr).sum(1) / wz)   # q/q_fit - 1 in %
        ax_z.plot(zz, np.exp(at_mass(G, a["lncalM"], logM_fix)), color=m["color"], ls=m["ls"])
        ax_z.plot(zz, np.exp(at_mass(G, a[dotted], logM_fix)), color=m["color"], ls=":", lw=1.0)
        ax_m.plot(lm[msk], np.exp(a["lncalM"][iz][msk]), color=m["color"], ls=m["ls"])
        ax_m.plot(lm[msk], np.exp(a[dotted][iz][msk]), color=m["color"], ls=":", lw=1.0)
        ax_c.plot(zz, mean(a["res_q"]), color=m["color"], ls=m["ls"])

    for ax in (ax_z, ax_m):
        ax.axhline(1.0, color=C_LCDM, lw=0.7)
    ax_c.axhline(0.0, color=C_LCDM, lw=0.7)
    ax_z.set_ylabel(r"$\mathcal{M}=M^{\rm NFW}_{500c}\,/\,M_{500c}$")
    ax_z.set_xlabel(r"$z$")
    ax_c.set_xlabel(r"$z$")
    ax_m.set_xlabel(r"$\log_{10} M^{\rm NFW}_{500c}\ [h^{-1}M_\odot]$")
    ax_c.set_ylabel(r"$q\,/\,q_{\rm fit}-1$  [%]")
    ax_z.set_title(rf"(a) $M^{{\rm NFW}}_{{500c}}=10^{{{logM_fix:g}}}\,h^{{-1}}M_\odot$", loc="left")
    ax_m.set_title(rf"(b) $z={zgrid(z_fix):g}$", loc="left")
    ax_c.set_title("(c) SZ signal the fit misses", loc="left")
    ax_z.set_xlim(0, zz.max())
    ax_c.set_xlim(0, zz.max())
    ax_c.yaxis.get_major_formatter().set_useOffset(False)

    # where the detected clusters are, behind (c)
    # expected LCDM detections per unit z (shape only): LCDM HMF x NFW q x selection; no dz
    # factor, so the uneven redshift grid does not distort it
    wL = (G["hmf_lcdm"] * np.gradient(np.log(G["Mtot"]), axis=1) * G["dVdz"]
          * selection_prob(G["q_nfw"])).sum(1)
    tw = ax_c.twinx()
    tw.fill_between(zz, 0, wL / wL.max(), color="0.9", lw=0, zorder=0)
    tw.set_ylim(0, 1.6)
    tw.set_yticks([])
    tw.tick_params(which="both", right=False)
    ax_c.set_zorder(tw.get_zorder() + 1)
    ax_c.patch.set_visible(False)

    dot_label = ("shift absorbed by best-fit SZ" if dotted_line == "sz" else "best self-similar plane")
    handles = model_handles(lcdm=False) + [Line2D([], [], color="0.35", ls=":", lw=1.0, label=dot_label),
                                           Patch(color="0.9", label=r"detected clusters, $dN/dz$ ($\Lambda$CDM)")]
    top_legend(fig, handles, ncol=3)
    save(fig, "fig_curvature")
    if channels:
        fig_curvature_channels(G, A, wL)

    print("curvature: weighted over detected clusters")
    print(f"  LCDM reference fit on the grid: A={ref[0]:.4f} alpha={ref[1]:.4f} beta={ref[2]:.4f}"
          f"  (catalogue fiducials: A={SZ_FID['A_sz']:.4f} alpha={SZ_FID['alpha_sz']:.4f} "
          f"beta={SZ_FID['beta_sz']:.4f})")
    for key in NONLCDM:
        a = A[key]
        print(f"  {MODELS[key]['label']:25s} best-fit SZ: A={a['th_q'][0]:.4f} alpha={a['th_q'][1]:.4f} "
              f"beta={a['th_q'][2]:.4f}   plane: a={a['th_plane'][0]:+.4f} b={a['th_plane'][1]:+.4f} "
              f"c={a['th_plane'][2]:+.4f}")
        for zt in (0.5, 1.0, 1.5):
            i = int(np.argmin(np.abs(zz - zt)))
            wz = a["w"][i] / a["w"][i].sum()
            pc = lambda arr: 100 * np.expm1(np.sum(wz * arr[i]))
            print(f"      z={zz[i]:.2f}: calM/plane - 1 {pc(a['lncalM'] - a['plane']):+.2f}%,"
                  f" q/q_fit - 1 {pc(a['res_q']):+.2f}%"
                  f" (via y0 {pc(a['ch_y0']):+.2f}%, via filter {pc(a['ch_filter']):+.2f}%)")


def fig_curvature_channels(G, A, wL):
    """The residual of fig_curvature (c), split exactly into its two sources, for all four
    models: (a) via y0, i.e. the mass shift acting through the y0-M relation; (b) via the
    matched-filter scale, i.e. the noise sigma_y0 evaluated at the model's theta500 instead of
    the NFW one. (1 + a)(1 + b) = 1 + total."""
    zz = CURV_Z
    fig, axes = plt.subplots(1, 2, figsize=(0.7 * FULL_WIDTH, 2.4), sharey=True,
                             gridspec_kw=dict(wspace=0.12))
    for ax, ch, title in zip(axes, ("ch_y0", "ch_filter"),
                             (r"(a) via $y_0$ (mass shift)", "(b) via filter scale")):
        tw = ax.twinx()
        tw.fill_between(zz, 0, wL / wL.max(), color="0.9", lw=0, zorder=0)
        tw.set_ylim(0, 1.6)
        tw.set_yticks([])
        tw.tick_params(which="both", right=False)
        ax.set_zorder(tw.get_zorder() + 1)
        ax.patch.set_visible(False)
        for key in NONLCDM:
            m, a = MODELS[key], A[key]
            wz = np.maximum(a["w"].sum(1), 1e-300)
            ax.plot(zz, 100 * np.expm1((a["w"] * a[ch]).sum(1) / wz), color=m["color"], ls=m["ls"])
        ax.axhline(0.0, color=C_LCDM, lw=0.7)
        ax.set_xlim(0, zz.max())
        ax.set_xlabel(r"$z$")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel(r"$q\,/\,q_{\rm fit}-1$  [%]")
    top_legend(fig, model_handles(lcdm=False) + [Patch(color="0.9", label="detected clusters, $dN/dz$")],
               ncol=3)
    save(fig, "fig_curvature_channels")


# =============================================================================
# 3. Corner plots
# =============================================================================
PARAM_LABELS = {
    "Om": r"\Omega_{\rm m}", "s8": r"\sigma_8", "S8": r"S_8",
    "A_sz": r"A_{\rm SZ}", "alpha_sz": r"\alpha_{\rm SZ}", "beta_sz": r"\beta_{\rm SZ}",
    "b_WL_0": r"b_{{\rm WL},0}", "b_WL_M": r"b_{{\rm WL},M}", "b_WL_z": r"b_{{\rm WL},z}",
}


def load_chain(name, burn=0.3):
    """As analysis_chains.load: drop the first 30% of each chain, add Om, s8 and S8.
    Chains written by reweight_chains.py (marker file <name>.reweighted) are already
    burnt in, so nothing is dropped."""
    import pandas as pd
    if os.path.exists(f"{MCMC_DIR}/{name}.reweighted"):
        burn = 0.0
    files = [f for f in sorted(glob.glob(f"{MCMC_DIR}/{name}.*.txt")) if f.split(".")[-2].isdigit()]
    if not files:
        raise FileNotFoundError(f"no chains {MCMC_DIR}/{name}.*.txt")
    dfs = []
    for f in files:
        hdr = open(f).readline().lstrip("#").split()
        d = pd.read_csv(f, sep=r"\s+", comment="#", names=hdr)
        dfs.append(d.iloc[int(burn * len(d)):])
    d = pd.concat(dfs, ignore_index=True)
    g, v = np.load(os.path.join(REPO_DIR, "s8grid.npy"))
    v = v * S8_FID / 0.8255004085884208
    d["Om"] = d.omega_m / H_FID**2
    d["s8"] = np.interp(d.omega_m, g, v) * np.sqrt(d.A_s / A_S_FID)
    d["S8"] = d["s8"] * np.sqrt(d["Om"] / 0.3)
    return d


def mcsamples(key, params):
    from getdist import MCSamples
    d = load_chain(MODELS[key]["chain"])
    return MCSamples(samples=d[params].values, weights=d["weight"].values, names=params,
                     labels=[PARAM_LABELS[p] for p in params], label=MODELS[key]["label"])


def corner(params, keys, width, name, legend_loc="upper right", fontscale=1.0):
    with plt.rc_context({"xtick.minor.visible": False, "ytick.minor.visible": False,
                         "xtick.top": False, "ytick.right": False}):
        return _corner(params, keys, width, name, legend_loc, fontscale)


def _corner(params, keys, width, name, legend_loc, fontscale):
    from getdist import plots
    samples = [mcsamples(k, params) for k in keys]
    colours = [C_LCDM_LIGHT if k == "lcdm" else MODELS[k]["color"] for k in keys]
    g = plots.get_subplot_plotter(width_inch=width)
    g.settings.axes_fontsize = 7.5 * fontscale
    g.settings.axes_labelsize = 10 * fontscale
    g.settings.legend_fontsize = 8.5 * fontscale
    g.settings.figure_legend_frame = False
    g.settings.alpha_filled_add = 0.75
    g.settings.solid_contour_palefactor = 0.55
    g.settings.linewidth_contour = 1.2
    g.settings.num_plot_contours = 2
    g.settings.tight_layout = True
    filled = [MODELS[k]["branch"] != "feedback" for k in keys]
    g.triangle_plot(
        samples, params, filled=filled,
        contour_colors=colours,
        contour_ls=[MODELS[k]["ls"] for k in keys],
        contour_lws=[1.0 if k == "lcdm" else 1.3 for k in keys],
        legend_labels=[MODELS[k]["label"] for k in keys], legend_loc=legend_loc,
        markers={p: v for p, v in dict(Om=OM_FID, s8=S8_FID, S8=S8_FID * np.sqrt(OM_FID / 0.3),
                                       **SZ_FID).items() if p in params},
        marker_args={"color": "0.45", "ls": ":", "lw": 0.8})
    # weak-lensing prior centres of the feedback chains
    n = len(params)
    for key, centres in WL_PRIOR.items():
        if key not in keys:
            continue
        for j, pj in enumerate(params):
            for i in range(j, n):
                ax = g.subplots[i, j]
                if ax is None:
                    continue
                if pj in centres:
                    ax.axvline(centres[pj], color=MODELS[key]["color"], ls=":", lw=0.8)
                if i != j and params[i] in centres:
                    ax.axhline(centres[params[i]], color=MODELS[key]["color"], ls=":", lw=0.8)
    for ext in ("pdf", "png"):
        g.export(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=300)
    plt.close("all")
    print(f"saved {os.path.relpath(os.path.join(OUT_DIR, name), REPO_DIR)}.pdf/.png")
    return samples


def corner_keys(with_lcdm):
    # The LCDM-catalogue chain is left out by default: its posterior is not Gaussian
    # (flat-topped / double-peaked in alpha_SZ in every LCDM seed), and the fiducial
    # values (grey dotted lines) already mark the truth. --corner-lcdm adds it.
    return (["lcdm"] if with_lcdm else []) + ["pref_fdm", "pref_fb", "ext_fdm", "ext_fb"]


def fig_corner(with_lcdm=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    params = ["Om", "s8", "A_sz", "alpha_sz", "beta_sz", "b_WL_0", "b_WL_M", "b_WL_z"]
    corner(params, corner_keys(with_lcdm), FULL_WIDTH, "fig_corner_full")


def fig_corner_small(with_lcdm=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    samples = corner(["Om", "s8", "alpha_sz"], corner_keys(with_lcdm),
                     4.2, "fig_corner_small", fontscale=1.0)
    for s in samples:
        st = s.getMargeStats()
        print("corner: " + f"{s.label:25s} " + "  ".join(
            f"{p}={st.parWithName(p).mean:.4f}+-{st.parWithName(p).err:.4f}" for p in ("Om", "s8", "alpha_sz")))


# =============================================================================
# 4. Density profiles
# =============================================================================
def fig_profiles(logM=14.5, z=0.0):
    fig, axes = plt.subplots(2, 2, figsize=(FULL_WIDTH, 3.9), sharex=True, sharey="row",
                             gridspec_kw=dict(height_ratios=[1.6, 1.0], hspace=0.06, wspace=0.06))
    for col, (fdm_key, fb_key, title) in enumerate((("pref_fdm", "pref_fb", "Preferred"),
                                                    ("ext_fdm", "ext_fb", "Extreme"))):
        sfx = MODELS[fdm_key]["sfx"]
        top, bot = axes[0, col], axes[1, col]
        # NFW (LCDM, no feedback)
        L = load_halo(z, "LCDM", sfx)
        r_v, _, _, _, r_s, _, _, _ = get_some_quantities(L)
        iL = int(np.argmin(np.abs(np.log10(L["M"]) - logM)))
        sl = slice(iL, iL + 1)
        rho_nfw = get_realspace_profile(u_k=get_NFW_profile(r_v=r_v[sl], k_arr=K_ARR, r_s=r_s[sl],
                                                            r_t=r_v[sl]),
                                        r_arr=R_ARR, k_arr=K_ARR, M_arr=L["M"][sl], r_t=r_v[sl])[0]
        # feedback, same total mass
        prof = load_feedback(sfx, z)
        rho_fb, rt_fb = prof["rho_hat_unbiased"][iL], prof["r_t_unbiased"][iL]
        # FDM: nearest total mass
        F = load_halo(z, "FDM", sfx)
        Mtot_F, _ = dn_dlog10Mtot(F, f"FDM{sfx}")
        iF = int(np.argmin(np.abs(np.log10(Mtot_F) - logM)))
        rho_ax, rho_c = get_FDM_profile(F, r_arr=R_ARR, M_arr=F["M_CDM"], k_arr=K_ARR, full_output=True)
        rho_ax, rho_c = rho_ax[iF], rho_c[iF]
        rv_F = get_some_quantities(F, axion_dic=F["axion_param"])[0][iF]
        rho_F = rho_ax + rho_c

        # r500c of each, to show where the tSZ aperture sits
        def r500(data, rho, r_t, M, axd=None):
            return np.asarray(Mtot_to_MDelta(data, r_t=np.atleast_1d(r_t), M_arr=np.atleast_1d(M),
                                             r_arr=R_ARR, Del=500, reference_density="critical",
                                             axion_dic=axd, rho=np.atleast_2d(rho), k_arr=K_ARR))[:, 0]
        M5n, R5n = r500(L, rho_nfw, r_v[iL], L["M"][iL])
        M5b, R5b = r500(L, rho_fb, rt_fb, L["M"][iL])
        M5f, R5f = r500(F, rho_F, rv_F, Mtot_F[iF], axd=F["axion_param"])

        rr = R_ARR
        x2 = rr**2
        inside = (rr < 0.97 * r_v[iL]) & (rho_nfw > 0)      # NFW is truncated at r_v
        cf, cb = MODELS[fdm_key]["color"], MODELS[fb_key]["color"]
        top.plot(rr, x2 * rho_nfw, color=C_LCDM, lw=1.8, alpha=0.5)
        top.plot(rr, x2 * rho_F, color=cf, ls="-")
        top.plot(rr, x2 * rho_ax, color=cf, ls=":", lw=1.3)
        top.plot(rr, x2 * rho_fb, color=cb, ls="--")
        bot.axhline(1.0, color=C_LCDM, lw=1.8, alpha=0.5)
        bot.plot(rr[inside], (rho_F / np.where(rho_nfw > 0, rho_nfw, 1))[inside], color=cf, ls="-")
        bot.plot(rr[inside], (rho_fb / np.where(rho_nfw > 0, rho_nfw, 1))[inside], color=cb, ls="--")
        # r500c markers: where the tSZ signal and M500c are defined
        for R5, c, ls in ((R5n, C_LCDM, "-"), (R5f, cf, "-"), (R5b, cb, "--")):
            bot.axvline(R5, color=c, ls=ls, lw=0.9, alpha=0.8, ymax=0.16)
        bot.text(min(R5n, R5b, R5f) * 0.9, 0.05, r"$r_{500c}$", transform=bot.get_xaxis_transform(),
                 ha="right", fontsize=7.5, color="0.35")
        for ax in (top, bot):
            ax.axvline(r_v[iL], color="0.6", ls=":", lw=0.8)
        top.text(r_v[iL] * 0.9, 0.95, r"$r_{\rm v}$", transform=top.get_xaxis_transform(),
                 ha="right", va="top", fontsize=7.5, color="0.45")
        top.text(0.04, 0.95, title, transform=top.transAxes, va="top", fontsize=9.5)
        top.set_yscale("log")
        bot.set_xscale("log")
        bot.set_xlabel(r"$r\ [h^{-1}{\rm Mpc}]$")
        print(f"profiles: {title}: M500c NFW={M5n:.3e} FDM={M5f:.3e} feedback={M5b:.3e}  "
              f"calM_FDM={M5n/M5f:.3f} calM_fb={M5n/M5b:.3f}")
    axes[0, 0].set_xlim(2e-3, 3.0)
    axes[0, 0].set_ylim(1e11, 6e13)
    axes[1, 0].set_ylim(0.6, 1.8)
    axes[0, 0].set_ylabel(r"$r^2\rho(r)\ [M_\odot\,{\rm Mpc}^{-1}]$")
    axes[1, 0].set_ylabel(r"$\rho\,/\,\rho_{\rm NFW}$")
    mstr = f"{10**logM:.1e}".split("e+")
    axes[0, 1].text(0.96, 0.05, rf"$M={mstr[0]}\times10^{{{int(mstr[1])}}}\,h^{{-1}}M_\odot$, $z={z:g}$",
                    transform=axes[0, 1].transAxes, ha="right", fontsize=8)
    handles = [Line2D([], [], color=C_LCDM, lw=1.8, alpha=0.5, label=r"$\Lambda$CDM (NFW)"),
               Line2D([], [], color="0.25", ls="-", label="FDM (total)"),
               Line2D([], [], color="0.25", ls=":", lw=1.3, label="FDM, axion component"),
               Line2D([], [], color="0.25", ls="--", label="Feedback")]
    top_legend(fig, handles, ncol=4)
    save(fig, "fig_profiles")


# =============================================================================
# 5. Cluster counts from the mock catalogues
# =============================================================================
def fig_counts(seed=50):
    """Cluster counts of ONE catalogue per model (the same seed for all), and the
    Poisson-normalised residual to LCDM, (N - N_LCDM) / sqrt(N_LCDM)."""
    keys = ["lcdm", "pref_fdm", "pref_fb", "ext_fdm", "ext_fb"]
    cats = {}
    for k in keys:
        p = f"{CATALOG_DIR}/{MODELS[k]['cat']}_mock_seed{seed}.pkl"
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        with open(p, "rb") as f:
            c = pickle.load(f)
        cats[k] = {v: np.asarray(c[v]) for v in ("z", "q_obs", "M200c_true")}

    variables = [("M200c_true", np.linspace(14.0, 15.4, 15), True,
                  r"$\log_{10} M_{200c}\ [h^{-1}M_\odot]$"),
                 ("z", np.linspace(0.0, 1.5, 16), False, r"$z$"),
                 ("q_obs", np.log10(np.geomspace(5.0, 60.0, 14)), True, r"$\log_{10} q_{\rm obs}$")]
    fig, axes = plt.subplots(2, 3, figsize=(FULL_WIDTH, 3.4), sharex="col",
                             gridspec_kw=dict(height_ratios=[1.6, 1.0], hspace=0.06, wspace=0.28))
    for col, (var, edges, logx, xlabel) in enumerate(variables):
        N = {k: np.histogram(np.log10(cats[k][var]) if logx else cats[k][var], edges)[0].astype(float)
             for k in keys}
        ref = N["lcdm"]
        r_lo, r_hi = -1.0, 1.0
        for k in keys:
            m = MODELS[k]
            lw = 0.8 if k == "lcdm" else 1.3
            axes[0, col].step(edges, np.r_[N[k], N[k][-1]], where="post", color=m["color"], ls=m["ls"], lw=lw)
            if k != "lcdm":
                r = np.where(ref > 0, (N[k] - ref) / np.sqrt(np.maximum(ref, 1e-9)), np.nan)
                axes[1, col].step(edges, np.r_[r, r[-1]], where="post", color=m["color"], ls=m["ls"], lw=1.3)
                r_lo, r_hi = min(r_lo, np.nanmin(r)), max(r_hi, np.nanmax(r))
        axes[1, col].axhspan(-1, 1, color="0.88", lw=0, zorder=0)
        axes[1, col].axhline(0.0, color=C_LCDM, lw=0.7)
        axes[0, col].set_yscale("log")
        axes[0, col].set_ylim(bottom=0.5)
        axes[1, col].set_xlabel(xlabel)
        axes[1, col].set_ylim(max(np.floor(r_lo - 1), -15), min(np.ceil(r_hi + 1), 15))
    axes[0, 0].set_ylabel(r"$N$ per bin")
    axes[1, 0].set_ylabel(r"$\Delta N/\sqrt{N_{\Lambda{\rm CDM}}}$")
    totals = {k: len(cats[k]["z"]) for k in keys}
    handles = [Line2D([], [], color=MODELS[k]["color"], ls=MODELS[k]["ls"], lw=1.3,
                      label=MODELS[k]["label"] + ("" if k == "lcdm" else
                                                  f" (${100*(totals[k]/totals['lcdm']-1):+.0f}\\%$)"))
               for k in keys]
    handles.append(Patch(color="0.88", label=r"$\pm1\sigma$ (Poisson)"))
    top_legend(fig, handles, ncol=3)
    save(fig, "fig_counts")
    print(f"counts (seed {seed}): N_sel " + ", ".join(f"{MODELS[k]['label']}={totals[k]}" for k in keys))


# =============================================================================
if __name__ == "__main__":
    FIGS = ["landscape", "curvature", "corner", "corner_small", "profiles", "counts"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figs", nargs="*", default=FIGS, choices=FIGS)
    ap.add_argument("--z-hmf", type=float, default=0.5, help="redshift of the HMF panels (landscape)")
    ap.add_argument("--no-ula-band", action="store_true", help="skip the (slow) ULA landscape band")
    ap.add_argument("--palette", choices=list(PALETTES), default="original",
                    help="colours: the paper's original figures (default) or a more vibrant set")
    ap.add_argument("--hydro", choices=["approx", "data"], default="approx",
                    help="hydro band: approximate traced envelope (default) or the downloaded spectra")
    ap.add_argument("--recompute", action="store_true", help="ignore the caches in polished_figs/cache")
    ap.add_argument("--profile-logM", type=float, default=14.5)
    ap.add_argument("--curvature-channels", action="store_true",
                    help="also make fig_curvature_channels: the (c) residual split into y0 and filter-scale parts, all models")
    ap.add_argument("--curvature-dotted", choices=["plane", "sz"], default="plane",
                    help="dotted lines in curvature (a): best self-similar plane (default) or the mass "
                         "shift absorbed by the best-fit SZ parameters")
    ap.add_argument("--seed", type=int, default=50, help="catalogue seed for the counts figure")
    ap.add_argument("--corner-lcdm", action="store_true", help="add the LCDM-catalogue chain to the corners")
    ap.add_argument("--mcmc-dir", default=None,
                    help="chains to plot (default results/mcmc; e.g. results/mcmc_reweighted)")
    args = ap.parse_args()
    if args.mcmc_dir:
        MCMC_DIR = os.path.abspath(args.mcmc_dir)
    apply_palette(args.palette)
    os.makedirs(OUT_DIR, exist_ok=True)

    jobs = {
        "landscape":    lambda: fig_landscape(args.z_hmf, not args.no_ula_band, args.recompute, args.hydro),
        "curvature":    lambda: fig_curvature(args.recompute, dotted_line=args.curvature_dotted,
                                              channels=args.curvature_channels),
        "corner":       lambda: fig_corner(args.corner_lcdm),
        "corner_small": lambda: fig_corner_small(args.corner_lcdm),
        "profiles":     lambda: fig_profiles(args.profile_logM),
        "counts":       lambda: fig_counts(args.seed),
    }
    failed = []
    for name in args.figs:
        print(f"\n=== {name} ===", flush=True)
        try:
            jobs[name]()
        except FileNotFoundError as e:
            print(f"SKIPPED {name}: missing input\n  {e}")
            failed.append(name)
    if failed:
        print(f"\nnot made (missing inputs): {failed}")
