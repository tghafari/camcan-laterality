# -*- coding: utf-8 -*-
"""S02: right-minus-left source power on a common fsaverage grid.

Run after S01 with the same platform/root arguments. --qc-only uses the
persisted ten subjects. All other runs process the final cohort.
Pairing uses reciprocal nearest neighbours after reflecting MRI RAS x,
within 5 mm; unmatched and midline points are excluded, never reused.
Sensor maps use the original noise-corrected LI CSV and right-channel
positions from the layout sheet. Signed planar values are plotted at
corresponding magnetometer positions to avoid MNE's RMS combination.
"""
import traceback
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from S01_source_recon import (BANDS, common_parser, paths_from_args,
    cohort_and_qc, read_subject_table, save_fig, safe_qc, volume_plot)


def grid_pairs(src, tolerance_mm=5.):
    """Return unique reciprocal mirrored pairs in template MRI surface RAS."""
    if len(src) != 1 or src[0]["type"] != "vol":
        raise ValueError("Expected a single volume source space")
    s = src[0]
    vertices = np.asarray(s["vertno"])
    xyz = s["rr"][vertices] * 1000
    right = np.flatnonzero(xyz[:, 0] > 1e-3)
    left = np.flatnonzero(xyz[:, 0] < -1e-3)
    mirrored = xyz[right].copy()
    mirrored[:, 0] *= -1
    distance, nearest = cKDTree(xyz[left]).query(mirrored)
    _, back = cKDTree(mirrored).query(xyz[left])
    keep = (distance <= tolerance_mm) & (back[nearest] == np.arange(len(right)))
    r, l = right[keep], left[nearest[keep]]
    if not len(r):
        raise ValueError("No valid mirrored pairs")
    pairs = pd.DataFrame(dict(right_vertex=vertices[r], left_vertex=vertices[l],
        x_mm=xyz[r,0], y_mm=xyz[r,1], z_mm=xyz[r,2],
        left_x_mm=xyz[l,0], left_y_mm=xyz[l,1], left_z_mm=xyz[l,2],
        mirror_error_mm=distance[keep]))
    print(f"Matched {len(r)}/{len(right)} right and {len(left)} left vertices")
    return pairs


def sensor_table(paths, band):
    df = read_subject_table(paths["li"] /
        f"{band}_lateralised_power_allsens_subtraction_nonoise_no-vol-outliers.csv")
    layout = pd.read_csv(paths["layout"])
    clean = lambda s: str(s).replace(" ", "").strip()
    pair_to_right = {}
    for _, row in layout.dropna(subset=["left_sensors","right_sensors"]).iterrows():
        l, r = clean(row.left_sensors), clean(row.right_sensors)
        if l.endswith("2") and r.endswith("2"):
            if l[:7] == r[:7]:
                continue
            pair_to_right[l+"_"+r] = r
            pair_to_right[r+"_"+l] = r
    cols = [c for c in df if clean(c) in pair_to_right]
    if not cols:
        raise ValueError(f"No combined grad pair columns in {band} LI")
    right = [pair_to_right[clean(c)] for c in cols]
    if len(set(right)) != len(right):
        raise ValueError("Duplicate right sensor positions")
    return df[cols].apply(pd.to_numeric, errors="raise"), right


def sensor_info(paths, sid, right):
    """Use actual magnetometer locations for signed combined-grad values."""
    epo = paths["epochs"]/f"sub-CC{sid}_ses-rest_task-rest_megtransdef_epo.fif"
    info = mne.read_epochs(epo, preload=False, verbose="ERROR").info
    lookup = {ch.replace(" ",""): i for i,ch in enumerate(info["ch_names"])}
    picks = [lookup[ch[:-1]+"1"] for ch in right]
    picked = mne.pick_info(info, picks)
    # Coordinates only; data are grad lateralisation, not magnetometer power.
    picked["bads"] = []
    return picked


def signed_topomap(ax, values, info, title):
    values = np.asarray(values, float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite sensor map")
    lim = max(float(np.max(np.abs(values))), np.finfo(float).tiny)
    im, _ = mne.viz.plot_topomap(values, info, axes=ax, show=False,
                    cmap="RdBu_r", contours=0, vlim=(-lim,lim))
    ax.set_title(title)
    ax.set_xlim(left=0)
    return im


def right_stc(src, vertices, values):
    all_vertices = np.asarray(src[0]["vertno"])
    lookup = {v:i for i,v in enumerate(all_vertices)}
    data = np.zeros((len(all_vertices),1))
    data[[lookup[v] for v in vertices],0] = values
    return mne.VolSourceEstimate(data, [all_vertices], tmin=0, tstep=1,
                                 subject="fsaverage")


def compare_maps(stc, src, background, sensor_values, info, output, title,
                 sensor_title="Sensor R-L power", signed=True):
    """Combine anatomical slices and sensor topomap with separate colour scales."""
    import tempfile
    import matplotlib.image as mpimg
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        image = Path(tmp)/"source.png"
        volume_plot(stc, src, background, image, "Source: "+title, signed=signed)
        fig, axes = plt.subplots(1,2,figsize=(14,5), gridspec_kw={"width_ratios":[2,1]})
        axes[0].imshow(mpimg.imread(image))
        axes[0].axis("off")
        im = signed_topomap(axes[1], sensor_values, info, sensor_title)
        fig.colorbar(im, ax=axes[1], orientation="horizontal", shrink=.8)
        fig.suptitle(title)
        save_fig(fig, output)


def main():
    p = common_parser(__doc__)
    p.add_argument("--qc-only", action="store_true")
    a = p.parse_args()
    paths = paths_from_args(a)
    ids, qc = cohort_and_qc(paths)
    src = mne.read_source_spaces(paths["template"])
    pairs = grid_pairs(src)
    pairs.to_csv(paths["out"]/"grid_pairs.csv", index=False)
    sensor = {band:sensor_table(paths,band) for band in BANDS}
    results = []
    for sid in (qc if a.qc_only else ids):
        folder = paths["out"]/f"sub-CC{sid}"
        try:
            if not (folder/"recon_complete.json").is_file():
                raise FileNotFoundError("S01 reconstruction incomplete")
            for band in BANDS:
                stc = mne.read_source_estimate(folder/f"{band}_fsaverage-stc.h5")
                lookup = {v:i for i,v in enumerate(stc.vertices[0])}
                r = [lookup[v] for v in pairs.right_vertex]
                l = [lookup[v] for v in pairs.left_vertex]
                values = stc.data[r,0] - stc.data[l,0]
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite lateralised source power")
                table = pairs.copy()
                table["right_power"] = stc.data[r,0]
                table["left_power"] = stc.data[l,0]
                table["lateralised_power"] = values
                table.to_csv(folder/f"{band}_lateralised_grid.csv", index=False)
                lat = right_stc(src, pairs.right_vertex, values)
                lat.save(folder/f"{band}_lateralised", ftype="h5", overwrite=True)
                if sid in qc:
                    def plot():
                        df, right = sensor[band]
                        compare_maps(lat, src, paths["fs"]/"fsaverage/mri/T1.mgz",
                            df.loc[sid].to_numpy(float), sensor_info(paths,sid,right),
                            folder/f"06_{band}_source_vs_sensor_LI.png", f"{sid} {band}")
                    safe_qc(band+" lateralisation", folder, plot)
            results.append(dict(SubjectID=sid,status="PASS"))
        except Exception as exc:
            results.append(dict(SubjectID=sid,status="FAIL",error=str(exc)))
            print(sid, traceback.format_exc())
    pd.DataFrame(results).to_csv(paths["out"]/("S02_qc_status.csv" if a.qc_only else "S02_status.csv"),index=False)


if __name__ == "__main__":
    main()
