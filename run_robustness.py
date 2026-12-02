"""
Build the feedback profiles needed for the robustness table, then run the
diagnostic.  No MCMC.  Run from the FeedbackMimic repository root:

    python run_robustness.py

Prerequisite: results/halo_model/{z}_data_{LCDM,FDM}_full2h{_preferred,_axfraction05}.pkl
for every pivot redshift below (the fiducial run already made these).
"""

import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

# How many profile-matching runs to do at once on this machine.
N_PARALLEL = 4

PIVOTS = [0.0, 0.5, 1.0, 1.5, 2.0]
FDMS = ["_preferred", "_axfraction05"]

# eta_z -> gammas to build for it.  The fiducial (0.7, gamma 0) already exists.
#   0.0 = FDM-matched redshift evolution (no_decay branch: targets the true FDM P(k,z))
GAMMAS = {
    0.7:  [0.5, 1.0],
    0.17: [0.0],
    0.0:  [0.0],
}


# Run everything from the directory this file is in, so the scripts are found
# wherever the repository lives.
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR  = os.path.join(REPO_DIR, "logs")


def run(cmd, log=None):
    print("running:", " ".join(cmd), flush=True)
    if log is None:
        subprocess.run(cmd, check=True, cwd=REPO_DIR)
    else:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, log), "w") as f:
            subprocess.run(cmd, check=True, cwd=REPO_DIR, stdout=f, stderr=subprocess.STDOUT)
    return cmd


def match_job(fdm, etaz, z):
    cmd = [sys.executable, "match_profile_for_Pk.py", "--fdm", fdm, "--etaz", str(etaz),
           "--z", str(z), "--gammas", *[str(g) for g in GAMMAS[etaz]]]
    return run(cmd, log=f"logs_match_{fdm}_eta{etaz}_z{z}.txt")


if __name__ == "__main__":
    # 1. profile matching at the pivot redshifts (the expensive step)
    jobs = [(fdm, etaz, z) for fdm in FDMS for etaz in GAMMAS for z in PIVOTS]
    with ProcessPoolExecutor(max_workers=N_PARALLEL) as pool:
        for done in pool.map(match_job, *zip(*jobs)):
            print("finished:", " ".join(done[1:]), flush=True)

    # 2. interpolate to the 7 diagnostic redshifts (cheap)
    #    drop --fit-z-only if you later want full catalogues for a variant
    for fdm in FDMS:
        for etaz, gammas in GAMMAS.items():
            run([sys.executable, "interpolate_profile_across_z.py", "--fdm", fdm,
                 "--etaz", str(etaz), "--gammas", *[str(g) for g in gammas], "--fit-z-only"])

    # 3. diagnostic table (includes the fiducial for reference)
    run([sys.executable, "robustness_diagnostic.py"])
