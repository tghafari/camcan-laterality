"""Participant-level PLI versus LV scatter plots for Caud-Beta and Hipp-Delta.

Use explicit significant-cluster CSVs from St01. Default frequency selection
is the full tested band; optional frequency lists select exact spectral bins.
These plots are descriptive because sensors were selected on the same data.
"""
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, linregress
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from textwrap import wrap

BANDS = {'Beta': (14, 40), 'Delta': (1, 4)}
NAMES = {'Caud': 'Caudate', 'Hipp': 'Hippocampus'}
DEFAULT_CAUD_CSV = 'Caud_Beta_grad_signif_sensors_after_cluster_perm-17122026-101846.csv'
DEFAULT_HIPP_CSV = 'Hipp_Delta_grad_signif_sensors_after_cluster_perm-17122026-094722.csv'


def setup_paths(platform, rds_root=None):
    """Resolve mounted RDS paths, not SMB URLs, with an optional root override."""
    if rds_root is not None:
        root = Path(rds_root).expanduser()
    elif platform == 'bluebear':
        root = Path('/rds/projects/j/jenseno-sub2ctx/camcan')
    else:
        candidates = [
            Path('/Volumes/jenseno-sub2ctx/camcan'),
            Path('/Volumes/rdsprojects/j/jenseno-sub2ctx/camcan'),
            Path('/Volumes/jenseno-sub2ctx-1/camcan'),
        ]
        root = next((p for p in candidates if (p / 'derivatives').is_dir()), candidates[0])
    if not (root / 'derivatives').is_dir():
        raise FileNotFoundError(f'RDS data root not found: {root}. Mount the SMB share or use --rds-root.')

    d = root / 'derivatives'
    li = d / 'meg/sensor/lateralized_index'
    return dict(clusters=d / 'correlations/sensor_bands/bands_significant_sensors_cluster-perm',
                lv=d / 'mri/lateralized_index/lateralization_volumes_no-vol-outliers.csv',
                bands=li / 'bands',
                spectra=li / 'all_sensors_all_subs_all_freqs_subtraction_nonoise_no-vol-outliers_combnd-grads')


def indexed_csv(path):
    """Read participant IDs as strings and reject duplicate or missing IDs."""
    df = pd.read_csv(path, dtype={'subject_ID': str, 'Unnamed: 0': str})
    if 'subject_ID' not in df:
        df = df.rename(columns={'Unnamed: 0': 'subject_ID'})
    if df['subject_ID'].isna().any():
        raise ValueError(f'Missing participant IDs: {path}')
    return df.set_index('subject_ID', verify_integrity=True)


def add_regression_line(ax, data, rho, annotate=True):
    """Draw descriptive OLS fit on raw values; annotate Spearman rank r."""
    x = data['LV'].to_numpy()
    y = data['mean_PLI'].to_numpy()
    fit = linregress(x, y)
    x_line = np.array([x.min(), x.max()])
    ax.plot(x_line, fit.intercept + fit.slope * x_line,
            color='#333333', linewidth=1.3, zorder=4)
    if annotate:
        ax.text(.04, .96, f'Spearman r = {rho:.3f}\nN = {len(data)}',
                transform=ax.transAxes, va='top', fontsize=9,
                bbox=dict(facecolor='white', edgecolor='none', alpha=.8))


def plot_association(paths, substr, band, cluster_csv, out, frequencies=None, report=None):
    clusters = pd.read_csv(cluster_csv)
    if clusters.empty:
        raise ValueError(f'No significant clusters in {cluster_csv}')
    if not (clusters['structure'].eq(substr) & clusters['band'].eq(band)).all():
        raise ValueError(f'Wrong structure or band in {cluster_csv}')
    if 'significant' in clusters and not clusters['significant'].astype(str).str.lower().eq('true').all():
        raise ValueError('Use the significant-only St01 CSV')
    # Plot each cluster separately, avoiding cancellation of opposite signs.
    li = indexed_csv(paths['bands'] / f'{band}_lateralised_power_allsens_subtraction_nonoise_no-vol-outliers.csv')
    lv = indexed_csv(paths['lv'])
    # Reproduce St01 complete-case sample across all band-power columns.
    merged = li.join(lv[[substr]], how='inner').dropna()
    merged = merged.apply(pd.to_numeric, errors='raise')
    if not np.isfinite(merged.to_numpy()).all():
        raise ValueError('Nonfinite values in St01 sample')
    for _, row in clusters.iterrows():
        sensors = list(dict.fromkeys(str(row['sensor_names']).split(';')))
        pairs = []
        for sensor in sensors:
            matches = [c for c in li.columns if c.split('_')[-1] == sensor.strip()]
            if len(matches) != 1:
                raise ValueError(f'Expected one pair for {sensor}, got {matches}')
            pairs.append(matches[0])
        if 'n_subjects' in row and len(merged) != int(row['n_subjects']):
            raise ValueError('Participant count differs from St01; check input versions')
        if frequencies is None:
            pli = merged[pairs].mean(axis=1)
            freq_label = f'{BANDS[band][0]}-{BANDS[band][1]} Hz (full band)'
        else:
            # Exact half-Hz bins from participant-level spectra, not r spectra.
            lo, hi = BANDS[band]
            if not frequencies or any(not np.isfinite(f) or f < lo or f > hi for f in frequencies):
                raise ValueError(f'Frequency bins must be within {band}')
            frequencies = sorted(set(frequencies))
            per_pair = []
            for pair in pairs:
                spec = indexed_csv(paths['spectra'] / f'{pair}.csv')
                mapping = {float(c): c for c in spec.columns}
                cols = [mapping[f] for f in frequencies]
                values = spec.reindex(merged.index)[cols].apply(pd.to_numeric, errors='raise')
                if not np.isfinite(values.to_numpy()).all():
                    raise ValueError(f'Missing/nonfinite selected spectral data: {pair}')
                per_pair.append(values.mean(axis=1))
            pli = pd.concat(per_pair, axis=1).mean(axis=1)
            freq_label = ', '.join(f'{f:g}' for f in frequencies) + ' Hz'
        data = pd.DataFrame({'LV': merged[substr], 'mean_PLI': pli})
        if len(data) < 3 or data.nunique().min() < 2:
            raise ValueError('Insufficient variation for scatter correlation')
        rho = spearmanr(data['LV'], data['mean_PLI']).statistic
        fig, ax = plt.subplots(figsize=(3.5, 3.2))
        color = '#4393c3' if rho < 0 else '#d6604d'
        ax.scatter(data['LV'], data['mean_PLI'], s=9, alpha=.55,
                   color=color, edgecolors='none')
        ax.axhline(0, color='0.6', lw=.5)
        ax.axvline(0, color='0.6', lw=.5)
        ax.set_xlabel(f'{NAMES[substr]} LV', fontsize=9)
        ax.set_ylabel(f'Mean {band.lower()} PLI', fontsize=9)
        ax.set_title(f'{NAMES[substr]} - {band}', fontsize=9)
        add_regression_line(ax, data, rho)
        ax.tick_params(labelsize=9)
        fig.tight_layout()
        stem = f'{substr}_{band}_{sensors[0][-1]}_{row["cluster"]}'
        for ext in ('png', 'tiff', 'svg'):
            fig.savefig(out / f'{stem}.{ext}', dpi=800, bbox_inches='tight')
        plt.close(fig)
        data.to_csv(out / f'{stem}_participants.csv')
        if report is not None:
            # One report page per cluster; preserve the standalone plot style.
            page = plt.figure(figsize=(8.27, 11.69))
            page.suptitle(f'{NAMES[substr]} - {band} | {row["cluster"]}',
                          fontsize=16, y=.96)
            plot_ax = page.add_axes([.19, .53, .62, .36])
            plot_ax.scatter(data['LV'], data['mean_PLI'], s=9, alpha=.55,
                            color=color, edgecolors='none')
            plot_ax.axhline(0, color='0.6', lw=.5)
            plot_ax.axvline(0, color='0.6', lw=.5)
            plot_ax.set_xlabel(f'{NAMES[substr]} LV')
            plot_ax.set_ylabel(f'Mean {band.lower()} PLI')
            plot_ax.tick_params(labelsize=9)
            add_regression_line(plot_ax, data, rho)
            lines = [
                f'Participants: {len(data)}',
                f'Descriptive Spearman r: {rho:.6f}',
                'Line: ordinary least-squares fit to raw LV and PLI (descriptive).',
                f'St01 corrected cluster p: {row.get("cluster_p_value", "Not recorded")}',
                f'Method: {row.get("method", "Not recorded")} | q: {row.get("t_power", "Not recorded")}',
                f'Frequency selection: {freq_label}',
                f'Sensor pairs ({len(pairs)}): ' + ', '.join(pairs),
                f'Cluster source: {cluster_csv}',
                'Sensors selected on the same dataset; scatter correlation is descriptive, not an independent significance test.',
            ]
            # Paginate metadata rather than clipping long paths or sensor lists.
            wrapped = [line for item in lines for line in wrap(item, width=85)]
            for offset in range(0, len(wrapped), 23):
                current = page if offset == 0 else plt.figure(figsize=(8.27, 11.69))
                if offset:
                    current.suptitle(f'{NAMES[substr]} - {band} | {row["cluster"]} (continued)',
                                     fontsize=14, y=.96)
                current.text(.08, .46 if offset == 0 else .90,
                             '\n'.join(wrapped[offset:offset+23]),
                             fontsize=9, va='top', linespacing=1.4)
                report.savefig(current)
                plt.close(current)
        print(f'{stem}: N={len(data)}, r={rho:.3f}; {freq_label}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--caud-csv', type=Path, help='Override default Caud-Beta cluster CSV')
    parser.add_argument('--hipp-csv', type=Path, help='Override default Hipp-Delta cluster CSV')
    parser.add_argument('--caud-frequencies', type=float, nargs='+')
    parser.add_argument('--hipp-frequencies', type=float, nargs='+')
    parser.add_argument('--platform', choices=['mac', 'bluebear'], default='mac')
    parser.add_argument('--rds-root', type=Path, help='Override mounted CamCAN root')
    parser.add_argument('--out-dir', type=Path,
                        default=Path('/Users/taraghafari/Desktop/Desktop - Tara’s MacBook Pro/BEAR_outage/CamCAN/manuscript/Figures/PLI_LV_scatterplots'),
                        help='Output directory; a timestamped subfolder is created')
    args = parser.parse_args()
    paths = setup_paths(args.platform, args.rds_root)
    caud_csv = args.caud_csv or paths['clusters'] / DEFAULT_CAUD_CSV
    hipp_csv = args.hipp_csv or paths['clusters'] / DEFAULT_HIPP_CSV
    for csv in (caud_csv, hipp_csv):
        if not csv.is_file():
            raise FileNotFoundError(f'Cluster CSV not found: {csv}. Check RDS mount or override CSV path.')
    print(f'Caudate cluster CSV: {caud_csv}')
    print(f'Hippocampus cluster CSV: {hipp_csv}')
    out = args.out_dir / datetime.now().strftime('%Y%m%d-%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family': 'Arial', 'svg.fonttype': 'none'})
    report_path = out / 'PLI_LV_scatter_report.pdf'
    with PdfPages(report_path) as report:
        plot_association(paths, 'Caud', 'Beta', caud_csv, out, args.caud_frequencies, report=report)
        plot_association(paths, 'Hipp', 'Delta', hipp_csv, out, args.hipp_frequencies, report=report)
    print(f'PDF report: {report_path.resolve()}')
    print(f'Saved to {out.resolve()}')


if __name__ == '__main__':
    main()
