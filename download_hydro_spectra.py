"""
Download the public hydrodynamical-simulation power spectra used by
feedback_mimic.get_feedback_sim_spectra, into
    results/hydro_sims/existing_spectra/<simulation>/
with the file names that function expects. Standard library only.

    python download_hydro_spectra.py

Sources
  * van Daalen, McCarthy & Schaye (2020) power spectrum library:
        https://powerlib.strw.leidenuniv.nl/files/powtables/
  * FLAMINGO (Schaye+23, Schaller+25) total matter power spectra:
        https://ftp.strw.leidenuniv.nl/FLAMINGO/power_spectra/

Files that already exist are skipped, so it is safe to re-run.
"""

import os
import re
import sys
import shutil
import unicodedata
import urllib.request
from urllib.parse import urljoin, unquote

REPO_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.environ.get("FEEDBACKMIMIC_RESULTS", os.path.join(REPO_DIR, "results"))
OUTPUT_DIR  = os.path.join(RESULTS_DIR, "hydro_sims", "existing_spectra")

POWERLIB_URL = "https://powerlib.strw.leidenuniv.nl/files/powtables/"
FLAMINGO_URL = "https://ftp.strw.leidenuniv.nl/FLAMINGO/power_spectra/"

# folder -> powtable names (without .dat), exactly as in get_feedback_sim_spectra
POWERLIB_FILES = {
    "BAHAMAS": ["powtable_BAHAMAS_Theat7.6_nu0_WMAP9",
                "powtable_BAHAMAS_Theat8.0_nu0_WMAP9",
                "powtable_DMONLY_2fluid_nu0_WMAP9_L400N1024"],
    "Cosmo-OWLS": ["powtable_C-OWLS_AGN_Theat8.3_WMAP7",
                   "powtable_C-OWLS_AGN_Theat8.5_WMAP7",
                   "powtable_C-OWLS_AGN_Theat8.7_WMAP7",
                   "powtable_DMONLY_WMAP7_L400N1024"],
    "EAGLE": ["powtable_EAGLE_REF", "powtable_EAGLE_DMONLY_L100N1504"],
    "Horizon-AGN": ["powtable_Hz-AGN", "powtable_Hz-DM"],
    "Illustris": ["powtable_Illustris-1", "powtable_Illustris-1-DM"],
    "Illustris-TNG": ["powtable_TNG100-1", "powtable_TNG100-1-DM",
                      "powtable_TNG300-1", "powtable_TNG300-1-DM"],
    "SIMBA": ["powtable_SIMBA", "powtable_SIMBA_DM_L100N1024"],
}

# local FLAMINGO file name (as in get_feedback_sim_spectra) -> accepted server names,
# after normalisation (lower case, sigma spelled out, '*' -> '_', no 'L1_m9_' prefix)
FLAMINGO_FILES = {
    "L1_m9.hdf5":         ["l1_m9"],
    "L1_m9_DMO.hdf5":     ["dmo", "l1_m9_dmo"],
    "fgas-8σ.hdf5":       ["fgas-8sigma"],
    "fgas-4σ.hdf5":       ["fgas-4sigma"],
    "fgas-2σ.hdf5":       ["fgas-2sigma"],
    "fgas+2σ.hdf5":       ["fgas+2sigma"],
    "Jet.hdf5":           ["jet"],
    "Jet_fgas-4σ.hdf5":   ["jet_fgas-4sigma"],
    "M_-σ.hdf5":          ["m_-sigma", "m_-1sigma"],
    "M_-σ_fgas-4σ.hdf5":  ["m_-sigma_fgas-4sigma", "m_-1sigma_fgas-4sigma"],
}


# Some servers refuse Python's default "Python-urllib" user agent with 403 Forbidden.
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) FeedbackMimic-downloader"}


def open_url(url, timeout):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout)


def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"  exists   {os.path.relpath(dest, REPO_DIR)}")
        return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    try:
        with open_url(url, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, dest)
        print(f"  got      {os.path.relpath(dest, REPO_DIR)}")
        return True
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        print(f"  FAILED   {url}  ({e})")
        return False


def normalise(name):
    s = unicodedata.normalize("NFC", unquote(os.path.basename(name)))
    s = re.sub(r"\.hdf5$", "", s, flags=re.I).lower()
    s = s.replace("σ", "sigma").replace("*", "_")
    if s.startswith("l1_m9_") and s != "l1_m9_dmo":
        s = s[len("l1_m9_"):]
    return s


def list_hdf5(url, depth=2):
    """All .hdf5 links under a plain directory-listing page (one level of sub-folders)."""
    try:
        with open_url(url, timeout=60) as r:
            html = r.read().decode("utf-8", "replace")
    except Exception as e:
        print(f"  could not list {url} ({e})")
        return []
    links = [urljoin(url, h) for h in re.findall(r'href="([^"?#]+)"', html)]
    files = [l for l in links if l.lower().endswith(".hdf5")]
    if depth > 1:
        for sub in links:
            if sub.endswith("/") and sub.startswith(url) and sub != url:
                files += list_hdf5(sub, depth - 1)
    return files


if __name__ == "__main__":
    failed = []

    print("van Daalen et al. (2020) power spectrum library")
    for folder, names in POWERLIB_FILES.items():
        for name in names:
            if not download(POWERLIB_URL + name + ".dat",
                            os.path.join(OUTPUT_DIR, folder, name + ".dat")):
                failed.append(name)

    print("\nFLAMINGO")
    remote = list_hdf5(FLAMINGO_URL)
    by_name = {}
    for url in remote:
        # only the 1 Gpc, m9-resolution box (L1_m9 and its variations)
        if "l2p8" in url.lower() or "l5p6" in url.lower() or "m8" in url.lower() or "m10" in url.lower():
            continue
        by_name.setdefault(normalise(url), url)
    for local, accepted in FLAMINGO_FILES.items():
        url = next((by_name[a] for a in accepted if a in by_name), None)
        if url is None:
            print(f"  NOT FOUND on server: {local}")
            failed.append(local)
            continue
        if not download(url, os.path.join(OUTPUT_DIR, "FLAMINGO", local)):
            failed.append(local)

    if failed:
        print(f"\n{len(failed)} file(s) missing: {failed}")
        if remote:
            print("FLAMINGO files the server lists (for matching by hand):")
            for url in remote:
                print("  ", unquote(url))
        sys.exit(1)
    print(f"\nAll files in {OUTPUT_DIR}")