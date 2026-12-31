# -*- coding: utf-8 -*-
"""Run the three source-analysis stages and compile two multipage PDF reports.

Examples (from repository root):
  python mne_python/source/S04_source_reports.py --platform mac --qc-only
  python mne_python/source/S04_source_reports.py --platform mac --jobs 2 --resume
  python mne_python/source/S04_source_reports.py --platform mac --reports-only

--qc-only runs S01/S02 for the fixed ten subjects and writes only the QC PDF.
--reports-only assembles existing results without recomputing anything.
A full run executes S01/S02/S03 and writes both PDFs. The full group report
is never built from correlations_cluster_pilot. Existing numerical outputs are not
modified by report generation. Missing figures are explicitly marked.
Requires only the existing pipeline dependencies (including matplotlib).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from S01_source_recon import setup_paths, read_subject_table, TARGETS

HERE = Path(__file__).resolve().parent
QC_PDF = "QC_10_subjects_source_reconstruction.pdf"
GROUP_PDF = "Group_source_sensor_correlations_cluster.pdf"


def page(pdf, title, subtitle, panels, footer="", columns=2):
    """One landscape A4 page; each panel is an image path or explanatory text."""
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(11.69, 8.27), squeeze=False)
    fig.subplots_adjust(left=.045, right=.955, top=.83, bottom=.12,
                        hspace=.27, wspace=.12)
    fig.text(.045, .95, title, fontsize=17, weight="bold", va="top")
    fig.text(.045, .895, subtitle, fontsize=10, va="top")
    for ax, (label, item) in zip(axes.flat, panels):
        ax.axis("off")
        ax.set_title(label, fontsize=10, loc="left", pad=7)
        if isinstance(item, Path):
            try:
                if not item.is_file():
                    raise FileNotFoundError(item.name)
                ax.imshow(plt.imread(item))
            except Exception as exc:
                ax.text(.5, .5, textwrap.fill(f"Figure unavailable: {exc}", 45),
                        ha="center", va="center", transform=ax.transAxes,
                        fontsize=10, color="#a33333")
        else:
            ax.text(.02, .95, "\n".join(textwrap.fill(line, 54)
                    for line in str(item).splitlines()), va="top",
                    transform=ax.transAxes, fontsize=10, linespacing=1.5)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.text(.045, .06, textwrap.fill(footer, 150), fontsize=8, va="bottom")
    fig.text(.955, .035, str(pdf.get_pagecount()+1), ha="right", fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def stage_status(out, stage, sid):
    """Prefer the newest status record containing this participant."""
    candidates = sorted([p for p in (out/f"{stage}_status.csv",
                        out/f"{stage}_qc_status.csv") if p.is_file()],
                        key=lambda p:p.stat().st_mtime, reverse=True)
    for path in candidates:
        df = pd.read_csv(path, dtype={"SubjectID":str})
        row = df.loc[df.SubjectID == sid]
        if len(row):
            return str(row.iloc[-1].status), str(row.iloc[-1].get("error",""))
    return "UNKNOWN", "No stage status record"


def qc_report(paths):
    out = paths["out"]
    ids = pd.read_csv(out/"qc_subjects.csv", dtype=str).SubjectID.tolist()
    if len(ids) != 10 or len(set(ids)) != 10:
        raise ValueError("QC list must contain ten unique participants")
    expected = read_subject_table(paths["subjects"]).index
    if not set(ids) <= set(expected):
        raise ValueError("QC list not contained in final cohort")
    target = out/QC_PDF
    with PdfPages(target) as pdf:
        lines = []
        for sid in ids:
            s1, _ = stage_status(out,"S01",sid)
            s2, _ = stage_status(out,"S02",sid)
            lines.append(f"CC{sid}: reconstruction {s1}; lateralisation {s2}")
        page(pdf,"Source reconstruction | quality control",
             "Gradiometers only | ten prespecified random participants",
             [("Participant inventory","\n".join(lines)),
              ("Methods and scope",
               "Automatic fiducials + ICP; single-layer BEM; 5-mm volume grid.\n"
               "2-s multitaper CSD segments with 50% overlap.\n"
               "DICS: Beta 14-40 Hz; Delta 1-4 Hz.\n"
               "Morph to fsaverage; reciprocal mirrored grid pairing; R-L power.\n"
               "QC is descriptive, not an inferential analysis. Missing figures "
               "or failed stages are reported rather than omitted.")])
        for sid in ids:
            folder = out/f"sub-CC{sid}"
            s1,e1 = stage_status(out,"S01",sid)
            s2,e2 = stage_status(out,"S02",sid)
            meta_path = folder/"recon_complete.json"
            meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
            subtitle = f"CC{sid} | reconstruction {s1} | lateralisation {s2}"
            def img(name, stage="S01"):
                status = s1 if stage=="S01" else s2
                return folder/name if status=="PASS" else f"{stage}: {status}; image not used."
            footer = (f"Coreg mean: {meta.get('mean_coreg_mm','NA')} mm; "
                      f"max: {meta.get('max_coreg_mm','NA')} mm; "
                      f"segments: {meta.get('n_segments','NA')}; "
                      f"rank: {meta.get('rank','NA')}.")
            page(pdf,"01 | Coregistration",subtitle,
                 [("Frontal alignment",img("01_coreg_front.png")),
                  ("Lateral alignment",img("01_coreg_side.png")),
                  ("Digitisation-to-scalp distances",img("01_coreg_distances.png")),
                  ("QC status",footer+"\n"+(e1 if s1!="PASS" else "")+
                   "\n"+(e2 if s2!="PASS" else ""))],
                 "Inspect scalp alignment and digitisation distances before accepting reconstruction.")
            page(pdf,"02 | BEM and forward model",subtitle,
                 [("BEM and source grid",img("02_BEM_source_grid.png")),
                  ("Lead-field strength",img("02_forward_leadfield.png"))],
                 footer)
            for band in TARGETS:
                page(pdf,f"03-05 | {band}: CSD, DICS and morphing",subtitle,
                     [("Multitaper CSD",img(f"03_{band}_CSD.png")),
                      ("Native DICS power",img(f"04_{band}_native_DICS.png")),
                      ("fsaverage DICS power",img(f"05_{band}_fsaverage_DICS.png")),
                      ("Processing parameters",f"{band} | {TARGETS[band]} follow-up\n"
                       "Frequency-specific DICS; reg=0.01; max-power orientation; "
                       "unit-noise-gain; average power across bins.")],footer)
                page(pdf,f"06 | {band}: lateralised power",subtitle,
                     [("Source and sensor comparison",
                       img(f"06_{band}_source_vs_sensor_LI.png","S02"))],
                     "Right-minus-left source power; existing sensor LI has high-frequency "
                     "noise correction. The two colour scales and units are not interchangeable.",
                     columns=1)
            if s1!="PASS" or s2!="PASS" or (folder/"qc_plot_errors.log").is_file():
                log = folder/"qc_plot_errors.log"
                detail = log.read_text(errors="replace")[-1800:] if log.is_file() else ""
                page(pdf,"QC exceptions",subtitle,
                     [("Reconstruction",e1 if s1!="PASS" else "PASS"),
                      ("Lateralisation",e2 if s2!="PASS" else "PASS"),
                      ("Plotting log (last 1800 characters)",detail or "No plotting log.")],
                     "Consult the complete per-subject log for tracebacks.")
    print(f"Saved {target}")
    return target


def group_report(paths):
    out = paths["out"]
    folder = out/"correlations_cluster"
    expected = set(read_subject_table(paths["subjects"]).index)
    records = []
    for band, structure in TARGETS.items():
        name = f"{structure}_{band}_grad"
        audit = pd.read_csv(folder/f"{name}_participants.csv",dtype={"SubjectID":str})
        if audit.SubjectID.duplicated().any() or set(audit.SubjectID)!=expected:
            raise ValueError(f"{name}: audit does not cover exactly the full final cohort")
        n = int((audit.status=="INCLUDED").sum())
        src = pd.read_csv(folder/f"{name}_source_correlations.csv")
        sens = pd.read_csv(folder/f"{name}_sensor_correlations.csv")
        clusters = pd.read_csv(folder/f"{name}_source_clusters.csv")
        settings = json.loads((folder/f"{name}_cluster_settings.json").read_text())
        if not (src.n_subjects.eq(n).all() and sens.n_subjects.eq(n).all()
                and settings["n_subjects"]==n):
            raise ValueError(f"{name}: inconsistent sample size")
        with np.load(folder/f"{name}_permutation_null.npz") as null:
            maxima = null["source"].copy()
        if len(maxima)!=settings["permutations"]:
            raise ValueError(f"{name}: permutation count mismatch")
        records.append((name,band,structure,audit,n,src,sens,clusters,settings,maxima))
    target = out/GROUP_PDF
    with PdfPages(target) as pdf:
        summary = "\n".join(f"{name}: N={n}/{len(expected)}; "
                   f"{int((clusters.p_cluster_fwer<.05).sum())} significant clusters"
                   for name,band,structure,audit,n,src,sens,clusters,settings,null in records)
        page(pdf,"Source and sensor | group correlations",
             "Full final-cohort analysis | gradiometers only",
             [("Results overview",summary),
              ("Statistical interpretation",
               "Spearman rho across matched participants.\n"
               "Source: two-sided 3D cluster-mass permutation; face-sharing "
               "5-mm neighbours; positive and negative clusters separate.\n"
               "FWER controlled within each source map, not across maps.\n"
               "Sensor maps are descriptive; no sensor permutation testing.\n"
               "Follow-up localisation, not independent confirmation.")])
        for name,band,structure,audit,n,src,sens,clusters,settings,null in records:
            subtitle = f"{structure} / {band} | included {n} of {len(expected)}"
            comparison = folder/f"{name}_source_vs_sensor_rho.png"
            if not comparison.is_file():
                comparison = folder/f"{name}_source_rho.png"
            page(pdf,f"{structure} - {band} | unthresholded correlations",subtitle,
                 [("Source and sensor Spearman rho",comparison)],
                 "Descriptive maps; sensor correlations are not permutation tested.",columns=1)
            sig = clusters.loc[clusters.p_cluster_fwer<.05]
            corrected = (folder/f"{name}_source_cluster_FWER05.png" if len(sig) else
                         "No source clusters survived within-map FWER < 0.05.")
            stats = (f"Permutations: {len(null)}\n"
                     f"Cluster-forming |t| > {settings['t_threshold']:.3f}\n"
                     f"Tested source vertices: {src.rho.notna().sum()}\n"
                     f"Tested sensor pairs: {sens.rho.notna().sum()}\n"
                     f"Observed clusters: {len(clusters)}\n"
                     f"Significant clusters: {len(sig)}\n"
                     f"Vertices in significant clusters: {sig.n_vertices.sum()}\n"
                     f"Excluded: {len(audit)-n} (see audit CSV)")
            page(pdf,f"{structure} - {band} | cluster-corrected results",subtitle,
                 [("Source map masked by significant clusters",corrected),
                  ("Statistical summary",stats)],
                 "Inference is at cluster level; individual vertices are not "
                 "independently significant. No correction across the two maps.")
            if len(sig):
                # Keep cluster listings legible; at most 12 clusters per page.
                for start in range(0,len(sig),12):
                    rows = sig.sort_values("p_cluster_fwer").iloc[start:start+12]
                    fig, ax = plt.subplots(figsize=(11.69,8.27))
                    ax.axis("off")
                    values = [[str(int(c.cluster_id)),c.sign,str(int(c.n_vertices)),
                               f"{c.cluster_mass:.2f}",f"{c.p_cluster_fwer:.4g}",
                               f"{c.peak_rho:.3f}",
                               f"{c.peak_x_mm:.1f}, {c.peak_y_mm:.1f}, {c.peak_z_mm:.1f}"]
                              for c in rows.itertuples()]
                    table = ax.table(cellText=values,
                        colLabels=["ID","Sign","Vertices","Mass","Cluster p","Peak rho","Peak xyz (mm)"],
                        loc="center",cellLoc="center",colWidths=[.07,.12,.11,.12,.12,.12,.25])
                    table.auto_set_font_size(False)
                    table.set_fontsize(10)
                    table.scale(1,1.7)
                    fig.text(.045,.95,f"{structure} - {band} | significant clusters",
                             fontsize=17,weight="bold",va="top")
                    fig.text(.045,.895,subtitle,fontsize=10,va="top")
                    fig.text(.955,.035,str(pdf.get_pagecount()+1),ha="right",fontsize=9)
                    pdf.savefig(fig)
                    plt.close(fig)
            fig, ax = plt.subplots(figsize=(11.69,8.27))
            fig.subplots_adjust(left=.12,right=.92,top=.80,bottom=.16)
            ax.hist(null,bins=35,color="#66788a",edgecolor="white")
            if len(clusters):
                ax.axvline(clusters.cluster_mass.max(),color="#a33333",lw=2,
                           label="Largest observed cluster mass")
            ax.axvline(np.quantile(null,.95),color="#333333",ls="--",
                       label="95th percentile (illustrative)")
            ax.set(xlabel="Maximum cluster mass per permutation (both signs)",ylabel="Count")
            ax.legend()
            fig.text(.045,.95,f"{structure} - {band} | permutation null",
                     fontsize=17,weight="bold",va="top")
            fig.text(.045,.895,subtitle,fontsize=10,va="top")
            fig.text(.955,.035,str(pdf.get_pagecount()+1),ha="right",fontsize=9)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Saved {target}")
    return target


def run_stage(script, args, extra):
    command = [sys.executable,str(HERE/script),"--platform",args.platform]
    for flag in ("quinna_root","sub2ctx_root","output"):
        value = getattr(args,flag)
        if value:
            command.extend(["--"+flag.replace("_","-"),value])
    subprocess.run(command+extra,check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--platform",choices=("mac","bluebear"),default="mac")
    p.add_argument("--quinna-root")
    p.add_argument("--sub2ctx-root")
    p.add_argument("--output")
    p.add_argument("--qc-only",action="store_true")
    p.add_argument("--reports-only",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--jobs",type=int,default=1)
    p.add_argument("--permutations",type=int,default=10000)
    a = p.parse_args()
    if a.jobs<1 or a.permutations<1:
        p.error("jobs and permutations must be positive")
    paths = setup_paths(a.platform,a.quinna_root,a.sub2ctx_root,a.output)
    if not a.reports_only:
        extra = ["--qc-only"] if a.qc_only else []
        run_stage("S01_source_recon.py",a,extra+["--jobs",str(a.jobs)]+
                  (["--resume"] if a.resume else []))
        run_stage("S02_source_lateralisation.py",a,extra)
    qc_report(paths)
    if not a.qc_only:
        if not a.reports_only:
            run_stage("S03_source_volume_correlations.py",a,
                      ["--permutations",str(a.permutations)])
        group_report(paths)


if __name__=="__main__":
    main()
