"""
Robustness diagnostic for the feedback-induced bias (no MCMC).

For each feedback variant (FDM model, eta_z, gamma) this computes, at the
redshifts Z_FIT and for halos above M_TRANSITION:

  * M500c of the feedback profile and of the NFW profile of the same total mass,
    and the mass shift  calM = M500c_NFW / M500c_feedback
  * y0 and q of the feedback profile (UPP), i.e. what the catalogue contains
  * the best-fit power-law scaling relation (A_SZ, alpha_SZ, beta_SZ) in terms of
    the dark-matter-only M500c, i.e. what the likelihood can absorb
  * the residual in ln y0 and in q left after that fit (the unabsorbed part)
  * a weighted plane fit  ln calM = a + b x + c ln E(z),  x = ln[b_SZ M500c / (3e14 h70^-1 Msun)],
    its rms departure, and the SZ parameters it predicts through
        alpha = alpha0 / (1+b),  beta = beta0 - c*alpha,  A = A0 - a*alpha/ln10
    where (A0, alpha0, beta0) is the fit of the feedback y0 against its OWN M500c.

All weights are the expected number of DETECTED clusters per (z, M) node, so the
rms numbers describe the clusters that actually enter the catalogue.

Built from the "Pressure Profile Prescriptions Test" cell of output_plots.ipynb
(UPP only).  Run from the repository root, after the profiles exist in
results/feedback_models/<MODEL>/ for every variant you list.

    python robustness_diagnostic.py                      # default variant list
    python robustness_diagnostic.py --variants _axfraction05:0.7:0.0 _axfraction05:0.7:0.5
"""

import argparse
import csv
import os
import pickle

import numpy as np
from scipy.special import erfc

from feedback_mimic import (
    get_NFW_profile, get_realspace_profile, get_some_quantities,
    dn_dlog10Mtot, profile_to_q, Mtot_to_MDelta, dV_dz,
)

# ------------------------------------------------------------------ config --
# Paths: everything lives under RESULTS_DIR, which defaults to results/ next to
# this script. Set the FEEDBACKMIMIC_RESULTS environment variable to point elsewhere.
REPO_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.environ.get("FEEDBACKMIMIC_RESULTS", os.path.join(REPO_DIR, "results"))
HALO_INPUT_FILE     = os.path.join(RESULTS_DIR, "halo_model")
FEEDBACK_INPUT_FILE = os.path.join(RESULTS_DIR, "feedback_models")
# SO-like matched-filter noise; overrides the machine-specific default in feedback_mimic.profile_to_q
NOISE_FILE = os.path.join(REPO_DIR, "cosmocnc_axionHMcode_jax", "cosmocnc_jax", "data",
                          "so_sim_sz_mf_noise.npy")

K_ARR = np.logspace(-6, 6, 8192)
R_ARR = np.logspace(-4, np.log10(1.0 / K_ARR.min()), 1500)

M_TRANSITION = 10**12.5
BIAS_SZ      = 0.8
Q_TH         = 5.0
SIGMA_LN_Q   = 0.173
FSKY         = 0.4
M500C_RANGE  = (1e13, 5e15)          # same cut as the notebook fit

# Same grid and indices as the catalogues / notebook, so str(z) filenames match.
_Z_ALL = np.linspace(0.0, 2.0, 81)
_Z_ALL = _Z_ALL[_Z_ALL > 0]
Z_FIT  = _Z_ALL[[3, 11, 19, 29, 39, 49, 59]]      # 0.1, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5

# (FDM suffix, eta_z, gamma).  eta_z = 0.0 means "match the true FDM P(k,z) at
# every redshift" (the no_decay branch of match_profile_for_Pk.py).
DEFAULT_VARIANTS = [
    (fdm, etaz, gamma)
    for fdm in ("_preferred", "_axfraction05")
    for etaz, gamma in [(0.7, 0.0),    # fiducial (paper)
                        (0.7, 0.5),
                        (0.7, 1.0),
                        (0.17, 0.0),   # BCM value of Schneider+19
                        (0.0, 0.0)]    # FDM-matched redshift evolution
]


# --------------------------------------------------------------- helpers ----
def model_dir(fdm, etaz):
    return f"no_decay{fdm}_cooled" if etaz == 0.0 else f"etaz{etaz}{fdm}_cooled"


def profile_file(fdm, etaz, gamma, z):
    stem = "utilde" if fdm == "_preferred" else f"utilde{fdm}"
    return (f"{FEEDBACK_INPUT_FILE}/{model_dir(fdm, etaz)}/"
            f"{stem}_results_gamma{gamma}_z{z}.npy")


def E_of_z(data, z):
    Om0 = data["cosmos"]["omega_m_0"] / data["cosmos"]["h"] ** 2
    return np.sqrt(Om0 * (1.0 + z) ** 3 + (1.0 - Om0))


def selection_prob(q_mean, n_gh=25):
    x, w = np.polynomial.hermite_e.hermegauss(n_gh)
    q_true = np.asarray(q_mean)[..., None] * np.exp(SIGMA_LN_Q * x)
    p = 0.5 * erfc((Q_TH - q_true) / np.sqrt(2.0))
    return (p * w).sum(axis=-1) / np.sqrt(2.0 * np.pi)


def ln_mass_variable(M500c, data):
    """x = ln[b_SZ M500c / (3e14 h70^-1 Msun)], with M500c in Msun/h (as in Eq. 3.9)."""
    return np.log(BIAS_SZ * (M500c / 0.7) / 3e14)


def wlstsq(X, Y, w):
    sw = np.sqrt(w)
    theta, *_ = np.linalg.lstsq(X * sw[:, None], Y * sw, rcond=None)
    resid = Y - X @ theta
    wn = w / w.sum()
    return theta, resid, np.sqrt(np.sum(wn * resid**2))


# ------------------------------------------------------------------ gather --
def gather(fdm, etaz, gamma):
    out = {k: [] for k in ("z", "lnE", "M500_nfw", "M500_fb", "y0_fb", "q_fb",
                           "sigy0_nfw", "w")}
    dz = np.gradient(Z_FIT)                     # trapezoid-like z weights
    for iz, z in enumerate(Z_FIT):
        with open(f"{HALO_INPUT_FILE}/{z}_data_LCDM_full2h_preferred.pkl", "rb") as f:
            data = pickle.load(f)
        r_v, _, _, conc, r_s, _, _, _ = get_some_quantities(data)
        Mtot_all, hmf_log10 = dn_dlog10Mtot(data, "LCDM")
        dn_dlnM = hmf_log10 / np.log(10.0)       # HMF is unchanged by feedback

        sel = Mtot_all > M_TRANSITION
        Mtot = Mtot_all[sel]

        # dark-matter-only (NFW) halo of the same total mass
        rho_nfw = get_realspace_profile(
            u_k=get_NFW_profile(r_v=r_v[sel], k_arr=K_ARR, r_s=r_s[sel], r_t=r_v[sel]),
            r_arr=R_ARR, k_arr=K_ARR, M_arr=Mtot, r_t=r_v[sel])
        M500_nfw, _ = Mtot_to_MDelta(data, r_t=r_v[sel], M_arr=Mtot, r_arr=R_ARR,
                                     Del=500, reference_density="critical",
                                     axion_dic=None, rho=rho_nfw, k_arr=K_ARR)
        _, _, sigy0_nfw, _ = profile_to_q(
            data, axion_dic=None, rho=rho_nfw, r_t=r_v[sel], M_arr=Mtot,
            k_arr=K_ARR, r_arr=R_ARR, bias_sz=BIAS_SZ, dof=0.0, full_output=True,
            pressure_profile_prescription="ArnaudUPP",
            so_sim_sz_mf_noise_file_path=NOISE_FILE)

        # feedback profile
        prof = np.load(profile_file(fdm, etaz, gamma, z), allow_pickle=True)[()]
        rho_fb = prof[-1]["rho_hat_unbiased"][sel]
        rt_fb  = prof[-1]["r_t_unbiased"][sel]
        M500_fb, _ = Mtot_to_MDelta(data, r_t=rt_fb, M_arr=Mtot, r_arr=R_ARR,
                                    Del=500, reference_density="critical",
                                    axion_dic=None, rho=rho_fb, k_arr=K_ARR)
        q_fb, y0_fb, _, _ = profile_to_q(
            data, axion_dic=None, rho=rho_fb, r_t=rt_fb, M_arr=Mtot,
            k_arr=K_ARR, r_arr=R_ARR, bias_sz=BIAS_SZ, dof=0.0, full_output=True,
            pressure_profile_prescription="ArnaudUPP",
            so_sim_sz_mf_noise_file_path=NOISE_FILE)

        # expected DETECTED clusters per node: dn/dlnM * dlnM * dV/dz * dz * fsky * P(sel)
        w = (dn_dlnM[sel] * np.gradient(np.log(Mtot)) * dV_dz(data) * dz[iz]
             * FSKY * selection_prob(q_fb))

        for k, v in zip(out, [np.full_like(Mtot, z), np.full_like(Mtot, np.log(E_of_z(data, z))),
                              M500_nfw, M500_fb, y0_fb, q_fb, sigy0_nfw, w]):
            out[k].append(np.asarray(v))
        print(f"  {fdm} eta_z={etaz} gamma={gamma}: z={z:.3f} done", flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}, data


# -------------------------------------------------------------- analyse -----
def analyse(rec, data_ref):
    h70 = data_ref["cosmos"]["h"] / 0.7
    good = (np.isfinite(rec["y0_fb"]) & (rec["y0_fb"] > 0)
            & (rec["M500_nfw"] > M500C_RANGE[0]) & (rec["M500_nfw"] < M500C_RANGE[1]))
    w = np.where(good, np.maximum(rec["w"], 0.0), 0.0)
    lnE = rec["lnE"]
    Y = np.log(np.where(good, rec["y0_fb"], 1.0)) + 0.5 * np.log(h70)
    one = np.full_like(Y, np.log(10.0))

    # (1) what the likelihood absorbs: fit in terms of the DMO M500c
    x_nfw = ln_mass_variable(rec["M500_nfw"], data_ref)
    (A, alpha, beta), r_y0, rms_y0 = wlstsq(np.column_stack([one, x_nfw, lnE]), Y, w)

    # residual in q: data q vs q predicted from the fitted relation and the NFW filter noise
    ln_y0_pred = A * np.log(10) + alpha * x_nfw + beta * lnE - 0.5 * np.log(h70)
    q_pred = np.exp(ln_y0_pred) / rec["sigy0_nfw"]
    dlnq = np.log(np.where(good, rec["q_fb"], 1.0)) - np.log(np.where(good, q_pred, 1.0))
    wn = w / w.sum()
    rms_q = np.sqrt(np.sum(wn * dlnq**2))

    # (2) baseline: feedback y0 against its OWN M500c
    x_fb = ln_mass_variable(rec["M500_fb"], data_ref)
    (A0, alpha0, beta0), _, _ = wlstsq(np.column_stack([one, x_fb, lnE]), Y, w)

    # (3) plane fit of the mass shift and the SZ parameters it predicts
    lnM = np.log(rec["M500_nfw"] / rec["M500_fb"])
    (a, b, c), r_plane, rms_plane = wlstsq(np.column_stack([np.ones_like(x_fb), x_fb, lnE]), lnM, w)
    alpha_pred = alpha0 / (1.0 + b)
    beta_pred  = beta0 - c * alpha_pred
    A_pred     = A0 - a * alpha_pred / np.log(10.0)

    # typical mass shift where the detected clusters are, at z ~ 0.5
    s = good & (np.abs(rec["z"] - Z_FIT[2]) < 1e-9) & (w > 0)
    calM_z05 = (np.average(np.exp(lnM[s]), weights=w[s]) if s.any() else np.nan)

    return dict(A_SZ=A, alpha_SZ=alpha, beta_SZ=beta,
                rms_dlny0=rms_y0, rms_dlnq=rms_q,
                plane_a=a, plane_b=b, plane_c=c, plane_rms=rms_plane,
                A_pred=A_pred, alpha_pred=alpha_pred, beta_pred=beta_pred,
                A0=A0, alpha0=alpha0, beta0=beta0,
                calM_mean_z05=calM_z05, N_detected_weight=w.sum())


# ------------------------------------------------------------------- main ---
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*",
                    help='list of "fdm:etaz:gamma", e.g. _axfraction05:0.7:0.5')
    ap.add_argument("--out", default=os.path.join(RESULTS_DIR, "robustness_table.csv"))
    args = ap.parse_args()

    variants = DEFAULT_VARIANTS
    if args.variants:
        variants = [(v.split(":")[0], float(v.split(":")[1]), float(v.split(":")[2]))
                    for v in args.variants]

    rows = []
    for fdm, etaz, gamma in variants:
        try:
            rec, data_ref = gather(fdm, etaz, gamma)
        except FileNotFoundError as e:
            print(f"SKIP {fdm} eta_z={etaz} gamma={gamma}: {e}")
            continue
        r = analyse(rec, data_ref)
        r.update(fdm=fdm, eta_z=etaz, gamma=gamma)
        rows.append(r)

    cols = ["fdm", "eta_z", "gamma", "calM_mean_z05", "plane_b", "plane_c", "plane_rms",
            "alpha_SZ", "alpha_pred", "beta_SZ", "beta_pred", "A_SZ", "A_pred",
            "rms_dlny0", "rms_dlnq"]
    print("\n" + " ".join(f"{c:>13s}" for c in cols))
    for r in rows:
        print(" ".join(f"{r[c]:>13}" if isinstance(r[c], str) else f"{r[c]:13.4f}" for c in cols))

    with open(args.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else cols)
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nwritten {args.out}")
