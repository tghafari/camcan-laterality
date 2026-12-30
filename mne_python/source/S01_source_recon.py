# -*- coding: utf-8 -*-
"""S01: gradiometer-only volumetric DICS for Caud/Beta and Hipp/Delta.

Run from repository root:
 python mne_python/source/S01_source_recon.py --platform mac --qc-only
 python mne_python/source/S01_source_recon.py --platform bluebear

The first command is a 10-subject pilot; the second reconstructs the complete
final cohort. Both use the same seeded QC sample, stored in the output folder.
No existing source derivatives or subject lists are modified.

Methods: automatic fiducial + ICP coregistration, single-layer MEG BEM,
5-mm volume grid, 2-s segments with 1-s overlap, multitaper CSD (1-Hz
bandwidth), frequency-specific DICS (reg=.01, max-power orientation,
unit-noise-gain), average power across bins, morph to fsaverage 5-mm volume.
Bands include both endpoints to match St01 sensor band extraction.
Requires MNE, numpy, pandas, scipy, matplotlib, nibabel, nilearn, dipy, h5io;
PyVista/Qt or an offscreen VTK environment is needed for 3D alignment QC.
"""
import argparse
import json
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.beamformer import make_dics, apply_dics_csd
from mne.time_frequency import csd_multitaper

BANDS = {"Beta": (14., 40.), "Delta": (1., 4.)}
TARGETS = {"Beta": "Caud", "Delta": "Hipp"}
SEED = 42


def setup_paths(platform="mac", quinna_root=None, sub2ctx_root=None, output=None):
    if platform == "mac":
        q, s = "/Volumes/quinna-camcan", "/Volumes/jenseno-sub2ctx/camcan"
    else:
        q, s = "/rds/projects/q/quinna-camcan", "/rds/projects/j/jenseno-sub2ctx/camcan"
    q, s = Path(quinna_root or q), Path(sub2ctx_root or s)
    fs = q / "cc700/mri/pipeline/release004/BIDS_20190411/anat"
    return dict(quinna=q, sub2ctx=s, fs=fs,
                epochs=s / "derivatives/meg/sensor/epoched-7min50",
                subjects=q / "dataman/data_information/last_FINAL_sublist-vol-outliers-removed.csv",
                layout=q / "dataman/data_information/combined_sensors_layout_names.csv",
                li=s / "derivatives/meg/sensor/lateralized_index/bands",
                lv=s / "derivatives/mri/lateralized_index/lateralization_volumes_no-vol-outliers.csv",
                out=Path(output) if output else s / "derivatives/meg/source/dics_grad_caud_beta_hipp_delta",
                template=fs / "fsaverage/bem/fsaverage-vol-5-src.fif")


def read_subject_table(path):
    """Read IDs as strings, reject duplicates rather than silently merging."""
    df = pd.read_csv(path, dtype=str)
    cols = [c for c in df if c.lower().replace("_", "") in ("subjectid", "subid", "subject")]
    if len(cols) != 1:
        raise ValueError(f"Expected one subject-ID column in {path}: {list(df)}")
    df = df.rename(columns={cols[0]: "SubjectID"})
    df["SubjectID"] = df.SubjectID.str.strip().str.replace(r"^sub-CC|^CC", "", regex=True)
    if df.SubjectID.isna().any() or df.SubjectID.duplicated().any():
        raise ValueError(f"Missing or duplicate subject IDs in {path}")
    return df.set_index("SubjectID")


def cohort_and_qc(paths):
    ids = read_subject_table(paths["subjects"]).index.tolist()
    if len(ids) < 10:
        raise ValueError("Need at least ten participants")
    out = paths["out"]
    out.mkdir(parents=True, exist_ok=True)
    qc_path = out / "qc_subjects.csv"
    if qc_path.exists():
        qc = pd.read_csv(qc_path, dtype=str).SubjectID.tolist()
        if len(qc) != 10 or len(set(qc)) != 10 or not set(qc) <= set(ids):
            raise ValueError("Existing QC list is incompatible with final cohort")
    else:
        qc = sorted(np.random.default_rng(SEED).choice(sorted(ids), 10, replace=False))
        pd.DataFrame({"SubjectID": qc}).to_csv(qc_path, index=False)
    return ids, qc


def save_fig(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def volume_plot(stc, src, background, filename, title, signed=False):
    """Save anatomical orthogonal slices through maximum absolute power."""
    from nilearn import plotting
    import nibabel as nib
    img = stc.as_volume(src, dest="mri", mri_resolution=False, format="nifti1")
    data = img.get_fdata()
    if data.ndim == 4:
        data = data[..., 0]
        img = nib.Nifti1Image(data, img.affine)
    finite = np.isfinite(data)
    if not finite.any() or np.max(np.abs(data[finite])) == 0:
        raise ValueError("Empty source map")
    peak = np.unravel_index(np.argmax(np.where(finite, np.abs(data), -1)), data.shape)
    xyz = nib.affines.apply_affine(img.affine, peak)
    vmax = float(np.max(np.abs(data[finite])))
    display = plotting.plot_stat_map(img, bg_img=str(background), cut_coords=xyz,
                                     title=title, cmap="RdBu_r" if signed else "hot",
                                     symmetric_cbar=signed, vmax=vmax,
                                     threshold=1e-12 * vmax, colorbar=True)
    display.savefig(str(filename), dpi=150)
    display.close()


def safe_qc(label, folder, fn):
    """A graphics failure must not discard otherwise valid numerical data."""
    try:
        fn()
    except Exception:
        with (folder / "qc_plot_errors.log").open("a") as f:
            f.write(label + "\n" + traceback.format_exc() + "\n")


def coregister(info, subject, fs, folder, qc):
    coreg = mne.coreg.Coregistration(info, subject=subject, subjects_dir=fs,
                                    fiducials="estimated")
    coreg.fit_fiducials()
    before = coreg.compute_dig_mri_distances() * 1000
    coreg.fit_icp(n_iterations=6, nasion_weight=1.)
    coreg.omit_head_shape_points(distance=.005)
    coreg.fit_icp(n_iterations=20, nasion_weight=10.)
    after = coreg.compute_dig_mri_distances() * 1000
    if not len(after) or not np.isfinite(after).all():
        raise ValueError("Invalid coregistration distances")
    mne.write_trans(folder / "coreg-trans.fif", coreg.trans, overwrite=True)
    if qc:
        def plot_distances():
            fig, ax = plt.subplots()
            ax.hist(before, bins=30, alpha=.5, label="After fiducials")
            ax.hist(after, bins=30, alpha=.5, label="After ICP / omission")
            ax.set(xlabel="Digitisation to scalp distance (mm)", ylabel="Count")
            ax.legend()
            save_fig(fig, folder / "01_coreg_distances.png")
        safe_qc("coreg distances", folder, plot_distances)
        def alignment():
            fig = mne.viz.plot_alignment(info, trans=coreg.trans, subject=subject,
                    subjects_dir=fs, surfaces="head-dense", dig=True, eeg=False,
                    meg="sensors", coord_frame="head", show_axes=True)
            try:
                for view, azimuth in (("front", 90), ("side", 0)):
                    mne.viz.set_3d_view(fig, azimuth=azimuth, elevation=90)
                    fig.plotter.screenshot(str(folder / f"01_coreg_{view}.png"))
            finally:
                mne.viz.close_3d_figure(fig)
        safe_qc("3D alignment", folder, alignment)
    return coreg.trans, float(np.mean(after)), float(np.max(after))


def segment_epochs(long_epochs):
    """Use every long epoch, without concatenating across boundaries."""
    sf = long_epochs.info["sfreq"]
    n = int(round(2 * sf))
    hop = int(round(sf))
    data = long_epochs.get_data()
    blocks = [epoch[:, start:start+n] for epoch in data
              for start in range(0, epoch.shape[-1]-n+1, hop)]
    if not blocks:
        raise ValueError("No complete 2-s segments")
    return mne.EpochsArray(np.stack(blocks), long_epochs.info.copy(), tmin=0,
                           baseline=None, proj=False, verbose=False)


def plot_forward(fwd, folder):
    lead = fwd["sol"]["data"]
    nsrc = fwd["nsource"]
    strength = np.linalg.norm(lead.reshape(lead.shape[0], nsrc, -1), axis=(0, 2))
    rr = fwd["source_rr"] * 1000
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (a,b) in zip(axes, [(0,1),(0,2),(1,2)]):
        im = ax.scatter(rr[:,a], rr[:,b], c=np.log10(np.maximum(strength, 1e-300)), s=3)
        ax.set(xlabel="XYZ"[a]+" (mm)", ylabel="XYZ"[b]+" (mm)", aspect="equal")
    fig.colorbar(im, ax=axes, label="log10 lead-field norm")
    save_fig(fig, folder / "02_forward_leadfield.png")


def plot_csd(csd, folder, band):
    mats = np.stack([csd.get_data(index=i) for i in range(len(csd.frequencies))])
    mean = mats.mean(axis=0)
    diag = np.maximum(mean.diagonal().real, 0)
    denom = np.sqrt(np.outer(diag, diag))
    coherence = np.divide(np.abs(mean), denom, out=np.zeros_like(denom), where=denom>0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    im = axes[0].imshow(coherence, vmin=0, vmax=1, cmap="viridis")
    fig.colorbar(im, ax=axes[0], label="Normalised |CSD|")
    axes[0].set(title=f"{band} CSD", xlabel="Channel", ylabel="Channel")
    axes[1].plot(csd.frequencies, mats.diagonal(axis1=1, axis2=2).real.mean(axis=1))
    axes[1].set(xlabel="Frequency (Hz)", ylabel="Mean diagonal CSD")
    save_fig(fig, folder / f"03_{band}_CSD.png")


def process_subject(sid, paths, src_to, qc, jobs):
    fs = paths["fs"]
    subject = f"sub-CC{sid}_T1w"
    folder = paths["out"] / f"sub-CC{sid}"
    folder.mkdir(exist_ok=True)
    done = folder / "recon_complete.json"
    if done.exists():
        done.unlink()
    epo = paths["epochs"] / f"sub-CC{sid}_ses-rest_task-rest_megtransdef_epo.fif"
    long = mne.read_epochs(epo, preload=True, proj=False, verbose="ERROR")
    info = long.info.copy()
    trans, mean_mm, max_mm = coregister(info, subject, fs, folder, qc)
    bem = mne.make_bem_solution(mne.make_bem_model(subject=subject, ico=4,
                                  conductivity=(.3,), subjects_dir=fs))
    mne.write_bem_solution(folder / "head-bem-sol.fif", bem, overwrite=True)
    src = mne.setup_volume_source_space(subject=subject, pos=5., mri="T1.mgz",
                surface=fs / subject / "bem/inner_skull.surf", mindist=5.,
                subjects_dir=fs, add_interpolator=True)
    mne.write_source_spaces(folder / "volume-src.fif", src, overwrite=True)
    long.pick("grad", exclude="bads")
    fwd = mne.make_forward_solution(long.info, trans=trans, src=src, bem=bem,
                    meg=True, eeg=False, mindist=5., n_jobs=jobs)
    mne.write_forward_solution(folder / "volume-fwd.fif", fwd, overwrite=True)
    if qc:
        safe_qc("forward leadfield", folder, lambda: plot_forward(fwd, folder))
        def bem_plot():
            fig = mne.viz.plot_bem(subject=subject, subjects_dir=fs,
                                   src=fwd["src"], orientation="coronal", show=False)
            save_fig(fig, folder / "02_BEM_source_grid.png")
        safe_qc("BEM/source grid", folder, bem_plot)
    short = segment_epochs(long)
    del long
    rank = mne.compute_rank(short, tol=1e-6, tol_kind="relative", proj=False)
    morph = mne.compute_source_morph(fwd["src"], subject_from=subject,
                src_to=src_to, subject_to="fsaverage", subjects_dir=fs,
                niter_sdr=(40,20,10), niter_affine=(100,100,50), zooms="auto")
    morph.save(folder / "to_fsaverage", overwrite=True)
    for band, (lo, hi) in BANDS.items():
        # Slight padding handles implementations with strict frequency endpoints.
        csd = csd_multitaper(short, fmin=lo-1e-7, fmax=hi+1e-7,
                    n_fft=int(round(2*short.info["sfreq"])), bandwidth=1.,
                    low_bias=True, adaptive=False, n_jobs=jobs, verbose=False)
        expected = np.arange(lo, hi+.25, .5)
        if not np.allclose(csd.frequencies, expected):
            raise ValueError(f"Unexpected {band} bins: {csd.frequencies}")
        csd.save(folder / f"{band}-csd.h5", overwrite=True)
        if qc:
            safe_qc(f"{band} CSD", folder, lambda: plot_csd(csd, folder, band))
        filters = make_dics(short.info, fwd, csd, reg=.01, noise_csd=None,
                            pick_ori="max-power", reduce_rank=True, real_filter=True,
                            rank=rank, depth=None, inversion="matrix",
                            weight_norm="unit-noise-gain")
        filters.save(folder / f"{band}-dics.h5", overwrite=True)
        stc, frequencies = apply_dics_csd(csd, filters)
        if not np.isfinite(stc.data).all():
            raise ValueError(f"Nonfinite {band} source power")
        band_stc = mne.VolSourceEstimate(stc.data.mean(axis=1, keepdims=True),
                     stc.vertices, tmin=0, tstep=1, subject=subject)
        band_stc.save(folder / f"{band}_native", ftype="h5", overwrite=True)
        morphed = morph.apply(band_stc)
        morphed.save(folder / f"{band}_fsaverage", ftype="h5", overwrite=True)
        if qc:
            safe_qc(f"{band} native DICS", folder, lambda: volume_plot(
                band_stc, fwd["src"], fs/subject/"mri/T1.mgz",
                folder/f"04_{band}_native_DICS.png", f"{sid} {band} DICS"))
            safe_qc(f"{band} morphed DICS", folder, lambda: volume_plot(
                morphed, src_to, fs/"fsaverage/mri/T1.mgz",
                folder/f"05_{band}_fsaverage_DICS.png", f"{sid} {band} fsaverage"))
    meta = dict(SubjectID=sid, mean_coreg_mm=mean_mm, max_coreg_mm=max_mm,
                n_segments=len(short), rank={k:int(v) for k,v in rank.items()},
                mne_version=mne.__version__, qc=qc)
    done.write_text(json.dumps(meta, indent=2))
    return meta


def common_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--platform", choices=("mac","bluebear"), default="mac")
    p.add_argument("--quinna-root")
    p.add_argument("--sub2ctx-root")
    p.add_argument("--output")
    return p


def paths_from_args(a):
    return setup_paths(a.platform, a.quinna_root, a.sub2ctx_root, a.output)


def main():
    p = common_parser(__doc__)
    p.add_argument("--qc-only", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--resume", action="store_true", help="Skip completed non-QC subjects")
    a = p.parse_args()
    paths = paths_from_args(a)
    ids, qc = cohort_and_qc(paths)
    if not paths["template"].is_file():
        raise FileNotFoundError(f"Install fsaverage including {paths['template']}")
    src_to = mne.read_source_spaces(paths["template"])
    order = qc if a.qc_only else qc + [sid for sid in ids if sid not in qc]
    results = []
    for sid in order:
        folder = paths["out"] / f"sub-CC{sid}"
        print(f"Reconstructing {sid}", flush=True)
        try:
            if a.resume and sid not in qc and (folder/"recon_complete.json").exists():
                meta = json.loads((folder/"recon_complete.json").read_text())
            else:
                meta = process_subject(sid, paths, src_to, sid in qc, a.jobs)
            results.append(dict(meta, status="PASS"))
        except Exception as exc:
            folder.mkdir(exist_ok=True)
            (folder/"recon_error.log").write_text(traceback.format_exc())
            results.append(dict(SubjectID=sid, status="FAIL", error=str(exc)))
            print(f"FAIL {sid}: {exc}", flush=True)
        pd.DataFrame(results).to_csv(paths["out"]/("S01_qc_status.csv" if a.qc_only else "S01_status.csv"), index=False)


if __name__ == "__main__":
    main()
