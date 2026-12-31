# -*- coding: utf-8 -*-
"""S03: source-volume Spearman correlations and 3D cluster permutation.

Caud/Beta and Hipp/Delta only; gradiometers only. Same matched participants
for source and sensor maps within each target. Source tests use a two-sided
uncorrected t threshold (alpha=.05, df=N-2), 6-neighbour (face-sharing)
5-mm grid adjacency, and separate positive/negative clusters. Cluster mass
is the sum of absolute t values within a same-sign cluster. For each
permutation, shuffle LV across subjects once for the whole grid and retain
the largest cluster mass across both signs (zero if no clusters).
Cluster p = (1 + number of null maxima >= observed mass)/(B+1).
Each map has its own FWER control; no correction across the two maps.
Sensor correlations are descriptive only (no sensor permutation tests).
Assumes independent exchangeable participants; no covariates. The t
transformation supplies a cluster-forming threshold, not exact Spearman
inference. Inference is at cluster level, not individual grid points.
Pilot results are not scientific inference. Outputs are isolated from
previous maximum-statistic results.
"""
import json
import mne
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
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


def grid_adjacency(pairs, spacing_mm=5.0, tolerance_mm=0.01):
    """Face neighbours only: distance 5 mm, not diagonals or across holes."""
    xyz = pairs[["x_mm", "y_mm", "z_mm"]].to_numpy(float)
    if not np.isfinite(xyz).all() or len(np.unique(xyz, axis=0)) != len(xyz):
        raise ValueError("Invalid or duplicate right-grid coordinates")
    if np.any(xyz[:, 0] <= 0):
        raise ValueError("Expected right-hemisphere grid only")
    edges = cKDTree(xyz).query_pairs(spacing_mm+tolerance_mm, output_type="ndarray")
    if len(edges):
        dist = np.linalg.norm(xyz[edges[:,0]]-xyz[edges[:,1]], axis=1)
        edges = edges[np.abs(dist-spacing_mm)<=tolerance_mm]
    if not len(edges):
        raise ValueError("No 5-mm neighbours: check template grid spacing")
    row = np.r_[edges[:,0], edges[:,1]]
    col = np.r_[edges[:,1], edges[:,0]]
    adj = csr_matrix((np.ones(len(row), dtype=np.int8), (row,col)),
                     shape=(len(xyz),len(xyz)))
    return adj


def rho_to_t(rho, n):
    # Finite clipping prevents infinite mass for perfect rank correlations.
    r = np.clip(rho, -1+1e-15, 1-1e-15)
    return r*np.sqrt((n-2)/(1-r*r))


def cluster_components(stat, valid, adjacency, threshold):
    """Return (sign, grid-row indices, mass) for each same-sign component."""
    for sign in (1, -1):
        idx = np.flatnonzero(valid & (sign*stat > threshold))
        if not len(idx):
            continue
        ncomp, labels = connected_components(adjacency[idx][:,idx],
                                             directed=False)
        for label in range(ncomp):
            nodes = idx[labels==label]
            yield sign, nodes, float(np.abs(stat[nodes]).sum())


def spearman_map(x, y):
    """Descriptive Spearman rho only; constant columns are NaN."""
    xr, valid = rank_normalize(x)
    yr, yvalid = rank_normalize(y)
    if not yvalid:
        raise ValueError("Constant lateralised volume")
    rho = np.clip(yr @ xr, -1, 1)
    rho[~valid] = np.nan
    return rho


def cluster_permutation(x, y, adjacency, permutations=10000, seed=42,
                        cluster_alpha=.05):
    """Two-sided spatial cluster mass permutation on a fixed source grid."""
    xr, valid = rank_normalize(x)
    yr, yvalid = rank_normalize(y)
    if not yvalid or not valid.any():
        raise ValueError("Constant LV or no nonconstant source features")
    n = len(y)
    threshold = float(t.ppf(1-cluster_alpha/2, df=n-2))
    rho = np.clip(yr @ xr, -1, 1)
    stat = rho_to_t(rho,n)
    observed = list(cluster_components(stat,valid,adjacency,threshold))
    rng = np.random.default_rng(seed)
    null = np.zeros(permutations)
    for start in range(0, permutations, 64):
        stop = min(start+64, permutations)
        yp = np.stack([rng.permutation(yr) for _ in range(stop-start)])
        perm_t = rho_to_t(yp @ xr,n)
        for i, ts in enumerate(perm_t):
            null[start+i] = max((mass for _,_,mass in
                cluster_components(ts,valid,adjacency,threshold)), default=0.)
    cluster_id = np.zeros(len(rho), dtype=int)
    cluster_p = np.full(len(rho), np.nan)
    records = []
    for cid,(sign,nodes,mass) in enumerate(observed,1):
        p = (1+np.count_nonzero(null>=mass))/(permutations+1)
        cluster_id[nodes] = cid
        cluster_p[nodes] = p
        peak = nodes[np.argmax(np.abs(rho[nodes]))]
        records.append(dict(cluster_id=cid, sign="positive" if sign==1 else "negative",
                            n_vertices=len(nodes), cluster_mass=mass,
                            p_cluster_fwer=p, peak_row=int(peak),
                            peak_rho=float(rho[peak])))
    rho[~valid] = np.nan
    stat[~valid] = np.nan
    clusters = pd.DataFrame(records, columns=["cluster_id","sign","n_vertices",
                            "cluster_mass","p_cluster_fwer","peak_row","peak_rho"])
    return rho,stat,cluster_id,cluster_p,clusters,null,threshold


def main():
    p = common_parser(__doc__)
    p.add_argument("--qc-only", action="store_true")
    p.add_argument("--permutations", type=int, default=10000)
    a = p.parse_args()
    if a.permutations < 1:
        raise ValueError("At least one permutation required")
    paths = paths_from_args(a)
    ids, qc = cohort_and_qc(paths)
    if a.qc_only:
        ids = qc
    out = paths["out"]/("correlations_cluster_pilot" if a.qc_only else "correlations_cluster")
    out.mkdir(exist_ok=True)
    src = mne.read_source_spaces(paths["template"])
    pairs = pd.read_csv(paths["out"]/"grid_pairs.csv")
    adjacency = grid_adjacency(pairs)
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
        rho, stat, cid, cp, clusters, null, threshold = cluster_permutation(
            np.stack(source_rows), y, adjacency, a.permutations)
        sr = spearman_map(np.stack(sensor_rows), y)
        result = pairs.copy()
        result["rho"], result["t_stat"] = rho,stat
        result["cluster_id"], result["p_cluster_fwer"] = cid,cp
        result["cluster_significant"] = cp < .05
        result["n_subjects"] = len(used)
        result.to_csv(out/f"{name}_source_correlations.csv",index=False)
        for axis in ("x","y","z"):
            clusters[f"peak_{axis}_mm"] = [pairs.iloc[i][f"{axis}_mm"]
                                          for i in clusters.peak_row]
        clusters["peak_right_vertex"] = [pairs.iloc[i].right_vertex
                                         for i in clusters.peak_row]
        clusters.to_csv(out/f"{name}_source_clusters.csv",index=False)
        pd.DataFrame(dict(sensor_pair=sensor.columns,right_sensor=right,rho=sr,
            n_subjects=len(used))).to_csv(out/f"{name}_sensor_correlations.csv",index=False)
        np.savez_compressed(out/f"{name}_permutation_null.npz",source=null)
        (out/f"{name}_cluster_settings.json").write_text(json.dumps(dict(
            method="two_sided_cluster_mass", permutations=a.permutations, seed=42,
            n_subjects=len(used), df=len(used)-2, cluster_forming_alpha=.05,
            t_threshold=threshold, cluster_alpha=.05, adjacency="6-neighbour 5 mm",
            n_edges=adjacency.nnz//2, across_maps_correction=False,
            sensor_permutation=False),indent=2))
        # Invalid and unmatched vertices are zero only for display, never tested.
        stc = right_stc(src,pairs.right_vertex,np.nan_to_num(rho))
        stc.save(out/f"{name}_rho",ftype="h5",overwrite=True)
        stc.save_as_volume(out/f"{name}_rho.nii.gz",src,dest="mri",mri_resolution=False,
                           format="nifti1")
        sig = np.where(result.cluster_significant.to_numpy(),rho,0)
        sig_stc = right_stc(src,pairs.right_vertex,np.nan_to_num(sig))
        sig_stc.save_as_volume(out/f"{name}_rho_cluster_FWER05.nii.gz",src,dest="mri",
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
            volume_plot(sig_stc,src,background,out/f"{name}_source_cluster_FWER05.png",
                        title+" | cluster FWER < .05 (within map)",signed=True)
        print(f"{name}: {(clusters.p_cluster_fwer<.05).sum()} significant clusters; "
              f"{np.count_nonzero(sig)} vertices within significant clusters")


if __name__ == "__main__":
    main()
