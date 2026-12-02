"""
Check that every FDM halo-model file was built from the right axionCAMB run.

Both FDM modes used to write axionCAMB's scratch files to the same names
(axionHMcode_work_directory/{z}_cosmos_transfer_out.dat), so a run could read the
other mode's linear power spectrum. This looks at the linear FDM/LCDM ratio at
k = 10 h/Mpc in each results/halo_model/{z}_data_FDM_full2h{mode}.pkl file:
    preferred    (f_ax = 0.0127) -> about 0.89
    axfraction05 (f_ax = 0.05)   -> about 0.63

    python check_halo_model_files.py

It prints the Z_INDICES to rerun for each mode, if any.
"""

import os
import pickle
import numpy as np

REPO_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.environ.get("FEEDBACKMIMIC_RESULTS", os.path.join(REPO_DIR, "results"))
HALO_DIR    = os.path.join(RESULTS_DIR, "halo_model")

Z_ARR = np.linspace(0.0, 2.0, 81)          # same grid as run_halo_model.py
K_TEST = 10.0                               # h/Mpc, well above both Jeans scales
THRESHOLD = 0.76                            # halfway between ~0.89 and ~0.63
MODES = {"preferred": "_preferred", "axfraction05": "_axfraction05"}


def linear_ratio(z, suffix):
    with open(f"{HALO_DIR}/{z}_data_FDM_full2h{suffix}.pkl", "rb") as f:
        fdm = pickle.load(f)
    with open(f"{HALO_DIR}/{z}_data_LCDM_full2h{suffix}.pkl", "rb") as f:
        lcdm = pickle.load(f)
    k = lcdm["power_spec_dic"]["k"]
    r = fdm["power_spec_dic"]["power_total"] / lcdm["power_spec_dic"]["power_total"]
    return float(np.interp(K_TEST, k, r)), fdm["cosmos"]["omega_ax_0"] / (
        fdm["cosmos"]["omega_ax_0"] + fdm["cosmos"]["omega_d_0"])


if __name__ == "__main__":
    print(f"linear P_FDM/P_LCDM at k = {K_TEST} h/Mpc  (preferred ~0.89, axfraction05 ~0.63)\n")
    print(f"{'z':>6}  {'preferred':>10}  {'axfraction05':>12}")
    bad = {m: [] for m in MODES}
    missing = {m: [] for m in MODES}
    for i, z in enumerate(Z_ARR):
        row = []
        for mode, suffix in MODES.items():
            try:
                r, f_ax = linear_ratio(z, suffix)
            except FileNotFoundError:
                missing[mode].append(i)
                row.append(f"{'missing':>10}")
                continue
            # which linear spectrum is actually in the file?
            looks_like = "preferred" if r > THRESHOLD else "axfraction05"
            flag = "" if looks_like == mode else " WRONG"
            if flag:
                bad[mode].append(i)
            row.append(f"{r:10.3f}{flag}")
        print(f"{z:6.3f}  " + "  ".join(row))

    print()
    for mode in MODES:
        if bad[mode]:
            print(f"{mode}: {len(bad[mode])} file(s) built from the wrong linear spectrum. Rerun with")
            print(f"    Z_INDICES={','.join(map(str, bad[mode]))} FDM_MODE={mode} python run_halo_model.py")
        else:
            print(f"{mode}: all present files OK")
        if missing[mode]:
            print(f"    ({len(missing[mode])} redshift(s) missing: Z_INDICES={','.join(map(str, missing[mode]))})")
