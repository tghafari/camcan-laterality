# -*- coding: utf-8 -*-
"""S03: Caud/Beta and Hipp/Delta source-volume Spearman correlations.

Run after S01 and S02. Uses identical participants for source and sensor
maps within each target, reports exclusions, and saves unthresholded rho,
pointwise p and permutation max-|rho| FWER p across source grid points.
A second Bonferroni factor of two covers the two planned source maps.
Sensor comparison is descriptive (previously selected associations).
Do not use --qc-only for scientific inference: it is a ten-subject pilot.
Permutation assumes independent, exchangeable participants; no covariates.
"""
import mne
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t
from S01_source_recon import (TARGETS, common_parser, paths_from_args,
    cohort_and_qc, read_subject_table, volume_plot)
from S02_source_lateralisation import (sensor_table, sensor_info, right_stc,
    compare_maps)


def rank_normalize(x):
    """Centered unit-norm ranks; constant columns are marked invalid."""
    r = rankdata(x, axis=0)
    r = r - r.mean(axis=0)
    norm = np.linalg.norm(r, axis=0)
    return np.divide(r, norm, out=np.zeros_like(r), where=norm>0), norm>0


def spearman_map(x, y, permutations, seed=42):
    """Vectorised Spearman and refitted permutation maximum statistic.

    Ranking is invariant to row permutation, so permuting the ranked
    outcome is exactly equivalent to recomputing Spearman each time.
    """
    xr, valid = rank_normalize(x)
    yr, yvalid = rank_normalize(y)
    if not yvalid:
        raise ValueError("Constant lateralised volume")
    rho = np.clip(yr @ xr, -1, 1)
    n = len(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = rho * np.sqrt((n-2)/(1-rho**2))
    p = 2*t.sf(np.abs(stat), df=n-2)
    rng = np.random.default_rng(seed)
    null = np.empty(permutations)
    for start in range(0, permutations, 64):
        stop = min(start+64, permutations)
        yp = np.stack([rng.permutation(yr) for _ in range(stop-start)])
        null[start:stop] = np.max(np.abs(yp @ xr), axis=1)
    # Search sorted null to avoid a permutations-by-vertices allocation.
    count = permutations - np.searchsorted(np.sort(null), np.abs(rho), side="left")
    corrected = (1+count)/(permutations+1)
    rho[~valid] = np.nan
    p[~valid] = np.nan
    corrected[~valid] = np.nan
    return rho, p, corrected, null


def main():
    p = common_parser(__doc__)
    p.add_argument("--qc-only", action="store_true")
    p.add_argument("--permutations", type=int, default=5000)
    a = p.parse_args()
    if a.permutations < 1:
        raise ValueError("At least one permutation required")
    paths = paths_from_args(a)
    ids, qc = cohort_and_qc(paths)
    if a.qc_only:
        ids = qc
    out = paths["out"]/("correlations_pilot" if a.qc_only else "correlations")
    out.mkdir(exist_ok=True)
    src = mne.read_source_spaces(paths["template"])
    pairs = pd.read_csv(paths["out"]/"grid_pairs.csv")
    lv = read_subject_table(paths["lv"])
    background = paths["fs"]/"fsaverage/mri/T1.mgz"
    for band, structure in TARGETS.items():
        sensor, right = sensor_table(paths, band)
        source_rows, sensor_rows, outcomes, used, audit = [], [], [], [], []
        for sid in ids:
            folder = paths["out"]/f"sub-CC{sid}"
            try:
                if not (folder/"recon_complete.json").is_file():
                    raise ValueError("S01 reconstruction incomplete")
                grid = pd.read_csv(folder/f"{band}_lateralised_grid.csv")
                if not np.array_equal(grid[["right_vertex","left_vertex"]].to_numpy(),
                                      pairs[["right_vertex","left_vertex"]].to_numpy()):
                    raise ValueError("Source grid pair mismatch")
                x = grid.lateralised_power.to_numpy(float)
                s = sensor.loc[sid].to_numpy(float)
                y = float(lv.loc[sid,structure])
                if not (np.isfinite(x).all() and np.isfinite(s).all() and np.isfinite(y)):
                    raise ValueError("Nonfinite source, sensor or LV values")
                source_rows.append(x)
                sensor_rows.append(s)
                outcomes.append(y)
                used.append(sid)
                audit.append(dict(SubjectID=sid,status="INCLUDED"))
            except Exception as exc:
                audit.append(dict(SubjectID=sid,status="EXCLUDED",reason=str(exc)))
        name = f"{structure}_{band}_grad"
        pd.DataFrame(audit).to_csv(out/f"{name}_participants.csv",index=False)
        if len(used)<4:
            raise ValueError(f"{name}: insufficient matched participants")
        print(f"{name}: N={len(used)} of {len(ids)}")
        y = np.asarray(outcomes)
        rho, pv, pf, null = spearman_map(np.stack(source_rows), y, a.permutations)
        sr, sp, sf, snull = spearman_map(np.stack(sensor_rows), y, a.permutations)
        result = pairs.copy()
        result["rho"], result["p_uncorrected"], result["p_fwer_map"] = rho,pv,pf
        result["p_fwer_two_maps"] = np.minimum(2*pf,1)
        result["n_subjects"] = len(used)
        result.to_csv(out/f"{name}_source_correlations.csv",index=False)
        pd.DataFrame(dict(sensor_pair=sensor.columns,right_sensor=right,rho=sr,
            p_uncorrected=sp,p_fwer_map=sf,n_subjects=len(used))).to_csv(
            out/f"{name}_sensor_correlations.csv",index=False)
        np.savez_compressed(out/f"{name}_permutation_null.npz",source=null,sensor=snull)
        # Invalid and unmatched vertices are zero only for display, never tested.
        stc = right_stc(src,pairs.right_vertex,np.nan_to_num(rho))
        stc.save(out/f"{name}_rho",ftype="h5",overwrite=True)
        stc.save_as_volume(out/f"{name}_rho.nii.gz",src,dest="mri",mri_resolution=False,
                           format="nifti1")
        sig = np.where(result.p_fwer_two_maps.to_numpy()<.05,rho,0)
        sig_stc = right_stc(src,pairs.right_vertex,np.nan_to_num(sig))
        sig_stc.save_as_volume(out/f"{name}_rho_FWER05.nii.gz",src,dest="mri",
                               mri_resolution=False,format="nifti1")
        title = f"{structure} / {band} gradiometers | Spearman rho | N={len(used)}"
        if a.qc_only:
            title = "PILOT ONLY: "+title
        if np.isfinite(sr).all():
            compare_maps(stc,src,background,sr,sensor_info(paths,used[0],right),
                         out/f"{name}_source_vs_sensor_rho.png",title,
                         sensor_title="Sensor Spearman rho (unthresholded)")
        else:
            volume_plot(stc,src,background,out/f"{name}_source_rho.png",title,signed=True)
            print("Sensor plot skipped: constant sensor column(s); see CSV")
        if np.any(sig):
            volume_plot(sig_stc,src,background,out/f"{name}_source_FWER05.png",
                        title+" | FWER < .05 across both maps",signed=True)
        print(f"{name}: {np.count_nonzero(sig)} source vertices survive FWER correction")


if __name__ == "__main__":
    main()
