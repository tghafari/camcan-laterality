"""
===========================================================
Unified script for computing lateralized MEG-sensor correlations with subcortical volumes,
performing cluster-based permutation testing on sensor-level correlations,
and visualizing significant clusters via topographic maps.

Steps:
1. **Setup file paths** based on platform ('mac' or 'bluebear').

## Steps 2 and 3 only need to be run once ##
2. **Extract lateralized power** per frequency band (Delta, Theta, Alpha, Beta) for each sensor pair.
3. **Compute Spearman correlations** between band power and subcortical volume lateralization for specified mappings.
########

4. **Read MEG sensor info** and build a custom adjacency for the selected channel type (mag or grad).
5. **For each band-structure combination**:
   a. Load lateralized power data for sensors.
   b. Compute observed Spearman correlations across subjects.
   c. Shuffle participant LVs and compute t-transformed Spearman correlations.
   d. Compute two-sided cluster-level permutation p-values.
   e. Identify significant sensors (p < 0.05).
   f. Cluster significant sensors using the adjacency matrix (connected components).
   g. Visualize results: topographic map of correlation values, mask significant sensors, and annotate clusters.

Requirements:
- `li_data`: lateralized index data per sensor (subjects × sensors).
- `lv_vals`: lateralized volume values per subject.
- `info`: MNE Info object with selected channels.
- `adjacency`: sparse adjacency matrix for sensor neighborhoods.


Written by: Tara Ghafari
tara.ghafari@gmail.com
==============================================================
"""

import os
import os.path as op
import numpy as np
import pandas as pd

import scipy.stats as stats
from scipy.stats import spearmanr
from scipy import sparse
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend: never open figure windows.
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from datetime import datetime
from itertools import product

import mne
from mne.channels import find_ch_adjacency
from mne.channels import find_layout
from mne.channels.layout import _find_topomap_coords

def setup_paths(platform='mac'):
    """Set up and return file paths based on the system platform."""
    if platform == 'bluebear':
        quinna_dir = '/rds/projects/q/quinna-camcan/'
        sub2ctx_dir = '/rds/projects/j/jenseno-sub2ctx/camcan'
        jenseno_dir = '/rds/projects/j/jenseno-avtemporal-attention/Projects/'
    elif platform == 'mac':
        quinna_dir = '/Volumes/quinna-camcan/'
        sub2ctx_dir = '/Volumes/jenseno-sub2ctx/camcan'
        jenseno_dir = '/Volumes/jenseno-avtemporal-attention/Projects/'
    else:
        raise ValueError("Unsupported platform. Use 'mac' or 'bluebear'.")

    paths = {
        'LI_dir': op.join(sub2ctx_dir, 'derivatives/meg/sensor/lateralized_index/bands'),
        'LV_csv': op.join(sub2ctx_dir, 'derivatives/mri/lateralized_index/lateralization_volumes_no-vol-outliers.csv'),  # vol outliers (< 0.01 quantile) removed
        'sub_list': op.join(quinna_dir, 'dataman/data_information/dblCheck_last_FINAL_sublist-vol-outliers-removed.csv'),  # this is just to ensure correct subjects are being used for the final analysis (last_FINAL_sublist-vol-outliers-removed.csv)
        'correlation_dir': op.join(sub2ctx_dir, 'derivatives/correlations/bands_sensor_pairs_subtraction_nooutlier-psd'),
        'signif_correlation_dir': op.join(sub2ctx_dir, 'derivatives/correlations/bands/bands_signif_correlations_subtraction_nooutlier-psd'), # for alph thal, puta beta, hipp delta
        'all_correlation_dir': op.join(sub2ctx_dir, 'derivatives/correlations/sensor_bands/bands_all_correlations_subtraction_nonoise_no-vol-outliers'),  # for all combinations of bands and substrs only excludeing vol outliers
        'sample_meg_file': op.join(quinna_dir, 'cc700/meg/pipeline/release005/BIDSsep/derivatives_rest/aa/AA_movecomp/aamod_meg_maxfilt_00002/sub-CC110033/mf2pt2_sub-CC110033_ses-rest_task-rest_meg.fif'),
        'sensor_layout': op.join(quinna_dir, 'dataman/data_information/combined_sensors_layout_names.csv'),  # combined grads end in '2', there is no sensor ending in '3'
        'spectra_dir': op.join(sub2ctx_dir, 'derivatives/meg/sensor/lateralized_index/all_sensors_all_subs_all_freqs_subtraction_nonoise_no-vol-outliers_combnd-grads'),  # we use vol outliers removed list now (30/07/2025)
        'cluster_perm_signif_sensors': op.join(sub2ctx_dir, 'derivatives/correlations/sensor_bands/bands_significant_sensors_cluster-perm'),
    }
    return paths


def working_df_maker(spectra_dir, left_sensor, right_sensor, substr_lat_df):
    """Combines spectra and volume lateralization data for one sensor pair."""
    pair_file = op.join(spectra_dir, f'{left_sensor}_{right_sensor}.csv')
    spectrum_df = pd.read_csv(pair_file).rename(columns={'Unnamed: 0': 'subject_ID'})
    working_df = spectrum_df.merge(substr_lat_df, on='subject_ID').dropna()
    freqs = [float(f) for f in spectrum_df.columns[1:]]
    return working_df, freqs


def calculate_band_power(working_df, freqs, band):
    """Computes average power for a given frequency band from the DataFrame."""
    band_freqs = [str(round(f, 1)) for f in freqs if band[0] <= f <= band[1] and str(round(f, 1)) in working_df.columns]
    if not band_freqs:
        raise ValueError(f"No frequencies found for band {band}.")
    return working_df[band_freqs].mean(axis=1)


def extract_all_band_power(paths):
    """Extracts band power values from sensor pairs and saves them per band."""
    sensor_pairs = pd.read_csv(paths['sensor_layout'])[['left_sensors', 'right_sensors']].dropna()
    substr_lat_df = pd.read_csv(paths['LV_csv'])
    bands = {'Delta': (1, 4), 'Theta': (4, 8), 'Alpha': (8, 14), 'Beta': (14, 40)}

    band_li_dict = {band: [] for band in bands}
    label_dict = {band: [] for band in bands}
    subject_ids = None

    for _, row in sensor_pairs.iterrows():
        left_sensor, right_sensor = row['left_sensors'], row['right_sensors']
        working_df, freqs = working_df_maker(paths['spectra_dir'], left_sensor, right_sensor, substr_lat_df)
        if subject_ids is None:
            subject_ids = working_df['subject_ID']
        for band, frange in bands.items():
            band_power = calculate_band_power(working_df, freqs, frange)
            band_li_dict[band].append(band_power.values)
            label_dict[band].append(f'{left_sensor}_{right_sensor}')

    for band, data in band_li_dict.items():
        matrix = np.stack(data, axis=1)
        df_out = pd.DataFrame(matrix, columns=label_dict[band])
        df_out.insert(0, 'subject_ID', subject_ids.values)
        df_out.to_csv(op.join(paths['LI_dir'], f'{band}_lateralised_power_allsens_subtraction_nonoise_no-vol-outliers.csv'), index=False)


def save_spearman_correlations(paths):
    """Computes Spearman r-values between MEG band power and subcortical LVs and saves:
    1. CSVs with correlation and p-values per sensor pair,
    2. CSV of matched subject_IDs used in the analysis.
    """
        
    bands = ['Delta', 'Theta', 'Alpha', 'Beta']
    structures = ['Thal', 'Caud', 'Puta', 'Pall', 'Hipp', 'Amyg', 'Accu']
    lv_df = pd.read_csv(paths['LV_csv'])
    used_subjects = set()

    for band, substr in product(bands, structures):
        band_file = op.join(paths['LI_dir'], f'{band}_lateralised_power_allsens_subtraction_nonoise_no-vol-outliers.csv')
        if not op.exists(band_file):
            print(f"Missing band file: {band_file}")
            continue

        band_df = pd.read_csv(band_file)
        if substr not in lv_df.columns:
            print(f"Missing structure {substr} in LV file.")
            continue

        merged = band_df.merge(lv_df[['subject_ID', substr]], on='subject_ID', how='inner').dropna()
        if merged.empty:
            print(f"No overlapping subjects for {band}-{substr}")
            continue

        lv_vals = merged[substr].values
        used_subjects.update(merged['subject_ID'].tolist())

        rval_list = []
        pval_list = []

        for col in band_df.columns[1:]:  # Skip subject_ID
            r, p = spearmanr(merged[col], lv_vals)
            rval_list.append(r)
            pval_list.append(p)

        out_df = pd.DataFrame({
            'sensor_pair': band_df.columns[1:],
            f'{band.lower()}_rval': rval_list,
            f'{band.lower()}_pval': pval_list
        })
        out_df.to_csv(op.join(paths['all_correlation_dir'], f'{substr}_allpairs_{band}_spearmanr.csv'), index=False)
    
    # Save subject IDs used in the merged data (intersection of LI and LV with no NaNs)
    subject_df = pd.DataFrame(sorted(used_subjects), columns=['subject_ID'])
    subject_df.to_csv(paths['sub_list'], index=False)

def r_to_t(r_vals, n):
    """Convert Spearman r-values to t-values."""
    r_vals = np.asarray(r_vals)
    return r_vals * np.sqrt((n - 2) / (1 - r_vals**2))

def read_raw_info(paths, ch_type):
    """Reads sensor info from a MEG file for adjacency computation.
    raw_mag.info is only for illustration purposes of grads, as planars are combined."""

    raw = mne.io.read_raw_fif(paths['sample_meg_file'])
    layout = pd.read_csv(paths['sensor_layout'])
    right_sensors = layout['right_sensors'].dropna().tolist()

    if ch_type == 'mag':
        channels = [ch for ch in right_sensors if ch.endswith('1')]
        raw.pick('mag').pick(channels)
        
        return raw, raw.info
    
    else:
        channels_mag = [ch for ch in right_sensors if ch.endswith('1')]
        raw_mag = raw.copy().pick('mag').pick(channels_mag)
        channels = [ch for ch in right_sensors if ch.endswith('2')]
        raw.pick('grad').pick(channels)
        # bear in mind that plotting grads requires a mag info to plot positive and negative values
        # it also requires grad info for adjacency info
        
        return raw, raw.info, raw_mag.info


def get_topomap_positions(paths, sensor_names):
    """Return accurate 2D topomap coordinates for sensor_names.

    Coordinates are projected from the complete MEG sensor geometry rather than
    from an already right-hemisphere-only Info object. This preserves each
    sensor's location relative to the full head and prevents right-sided sensors
    from being visually compressed toward the midline.

    The returned rows follow sensor_names exactly, so they remain aligned with
    filtered_df, t_obs and the significance mask.
    """
    raw_full = mne.io.read_raw_fif(
        paths['sample_meg_file'], preload=False, verbose=False
    )

    missing = [ch for ch in sensor_names if ch not in raw_full.ch_names]
    if missing:
        raise RuntimeError(
            "Topomap sensor(s) missing from the sample MEG file: "
            + ", ".join(missing)
        )

    picks = [raw_full.ch_names.index(ch) for ch in sensor_names]

    # Project the original 3-D sensor positions onto MNE's 2-D topomap
    # coordinate system, using the full recording geometry.
    return _find_topomap_coords(raw_full.info, picks=picks, sphere=None)


def find_custom_adjacency(info, ch_type, plot_all=False):
    """Returns sparse adjacency matrix and channel names for selected sensor type."""
    full_adj, full_names = find_ch_adjacency(info, ch_type=ch_type)
    mask = [name in info['ch_names'] for name in full_names]
    adjacency = full_adj[mask][:, mask]
    names = [name for name in full_names if name in info['ch_names']]
    adjacency = sparse.csr_matrix(adjacency)

    if plot_all:
        pos = np.array([info['chs'][info['ch_names'].index(name)]['loc'][:2] for name in names])

        for i, name in enumerate(names):
            connected = adjacency[i].toarray().flatten()
            neighbor_idx = np.where(connected)[0]

            fig, ax = plt.subplots()
            ax.set_title(f"Sensor: {name} and its neighbors")
            ax.scatter(pos[:, 0], pos[:, 1], color='lightgray', label='All Sensors')
            ax.scatter(pos[i, 0], pos[i, 1], color='red', label='Current Sensor', zorder=3)
            ax.scatter(pos[neighbor_idx, 0], pos[neighbor_idx, 1], color='blue', label='Neighbors', zorder=2)

            for idx in neighbor_idx:
                ax.plot([pos[i, 0], pos[idx, 0]], [pos[i, 1], pos[idx, 1]], color='blue', alpha=0.5)

            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.legend()
            plt.axis('equal')
            plt.tight_layout()
            plt.show()

    return adjacency, names

def find_signed_clusters(t, adjacency, eligible, threshold):
    """Find connected components separately for positive and negative t values."""
    clusters = []
    for sign in (1, -1):
        indices = np.flatnonzero(eligible & (sign * t > threshold))
        if indices.size:
            n, labels = connected_components(
                adjacency[indices][:, indices], directed=False)
            clusters.extend(indices[labels == k] for k in range(n))
    return clusters


def tfce_scores(t, adjacency, eligible, H=2.0, E=0.5):
    """Signed TFCE, integrating exactly between distinct statistic heights.

    At height h, each connected component contributes extent**E * h**H
    to each member. Positive and negative components are processed separately.
    """
    scores = np.zeros(len(t), dtype=float)
    for sign in (1, -1):
        heights = np.unique(sign * t[eligible & (sign * t > 0)])
        lower = 0.0
        for upper in heights:
            indices = np.flatnonzero(eligible & (sign * t >= upper))
            count, labels = connected_components(
                adjacency[indices][:, indices], directed=False)
            extent = np.bincount(labels, minlength=count)[labels]
            weight = (upper**(H + 1) - lower**(H + 1)) / (H + 1)
            scores[indices] += sign * extent**E * weight
            lower = upper
    return scores


def run_tfce_report(paths, substr, band, ch_type, n_permutations, report,
                    run_date, alpha, n, sensors, t_obs, compute_t, yr,
                    adjacency, eligible):
    """Two-sided max-TFCE permutation inference at sensor level."""
    observed = tfce_scores(t_obs, adjacency, eligible)
    rng = np.random.RandomState(42)
    null = np.zeros(n_permutations)
    for i in range(n_permutations):
        scores = tfce_scores(compute_t(rng.permutation(yr)), adjacency, eligible)
        null[i] = np.max(np.abs(scores))
    p = np.full(len(sensors), np.nan)
    for j in np.flatnonzero(eligible):
        p[j] = (1 + np.count_nonzero(null >= abs(observed[j]))) / (n_permutations + 1)
    mask = eligible & (p <= alpha)
    results = pd.DataFrame(dict(band=band, structure=substr, ch_type=ch_type,
        sensor_index=np.arange(len(sensors)), sensor_names=sensors,
        t_stat=t_obs, tfce_score=observed, sensor_p_value=p,
        eligible=eligible, significant=mask, n_subjects=n, method='tfce'))
    out = paths['cluster_perm_signif_sensors']
    os.makedirs(out, exist_ok=True)
    stem = f'{substr}_{band}_{ch_type}_tfce'
    results.to_csv(op.join(out, f'{stem}_all_sensors-{run_date}.csv'), index=False, mode='x')
    results.loc[mask].to_csv(op.join(out, f'{stem}_significant_sensors-{run_date}.csv'),
                             index=False, mode='x')
    pos = get_topomap_positions(paths, sensors)
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.3))
    fig.suptitle(f'{substr} | {band} | {ch_type} | TFCE | N={n}, permutations={n_permutations}')
    for ax, values, marks, title in zip(axes[0], (t_obs, observed),
            (np.zeros(len(sensors), dtype=bool), mask),
            ('Original t statistics', 'TFCE scores and corrected sensors')):
        vmax = max(np.max(np.abs(values)), 1e-9)
        im, _ = mne.viz.plot_topomap(values, pos, mask=marks,
            mask_params=dict(marker='o', markerfacecolor='white',
                             markeredgecolor='black', markersize=6),
            vlim=(-vmax, vmax), contours=0, image_interp='nearest',
            cmap='RdBu_r', show=False, axes=ax)
        ax.set_xlim(left=0)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, orientation='horizontal', shrink=.7,
                     label='Signed TFCE' if ax is axes[0, 1] else 't (from Spearman r)')
    ax = axes[1, 0]
    ax.hist(null, bins=30, color='lightgray', edgecolor='gray')
    ax.axvline(np.quantile(null, 1-alpha), color='black', linestyle='--',
               label='Null quantile (illustrative)')
    for j in np.flatnonzero(mask):
        ax.axvline(abs(observed[j]), color='green', alpha=.6)
    ax.legend(fontsize=8)
    ax.set(xlabel='Maximum absolute TFCE score', ylabel='Permutations',
           title='Two-sided permutation null')
    ax = axes[1, 1]
    ax.axis('off')
    lines = ['TFCE: H=2, E=0.5; exact height integration',
             f'Alpha={alpha:g} | Tested sensors: {eligible.sum()}',
             f'Significant sensors: {mask.sum()}',
             'Sensor       TFCE score    Corrected p']
    for j in np.flatnonzero(mask)[:14]:
        lines.append(f'{sensors[j]:12s} {observed[j]:10.3f}    {p[j]:.4f}')
    if mask.sum() > 14:
        lines.append('Remaining sensors: see CSV.')
    if not mask.any():
        lines.append('No corrected significant sensors.')
    ax.text(0, 1, '\n'.join(lines), va='top', fontsize=9, family='monospace')
    fig.tight_layout(rect=(0, 0, 1, .94))
    try:
        if report is not None:
            report.savefig(fig)
    finally:
        plt.close(fig)
    return results


def run_cluster_test_from_raw_corr(paths, substr, band, ch_type,
                                   n_permutations=1000, report=None,
                                   run_date=None, alpha=0.05, method='cluster_mass'):
    """Two-sided maximum-absolute-cluster-mass permutation test."""
    if ch_type not in ('mag', 'grad') or n_permutations < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid sensor type, permutation count or alpha")
    run_date = run_date or datetime.now().strftime('%d%m%Y-%H%M%S')
    suffix = '1' if ch_type == 'mag' else '2'
    li = pd.read_csv(op.join(paths['LI_dir'],
        f'{band}_lateralised_power_allsens_subtraction_nonoise_no-vol-outliers.csv'))
    lv = pd.read_csv(paths['LV_csv'])
    # Preserve the original correlation CSV sensor order for downstream indices.
    corr = pd.read_csv(op.join(paths['all_correlation_dir'],
        f'{substr}_allpairs_{band}_spearmanr.csv'))
    pairs = corr.loc[corr['sensor_pair'].str.endswith(suffix), 'sensor_pair'].tolist()
    sensors = [pair.split('_')[-1] for pair in pairs]
    if not pairs or len(set(sensors)) != len(sensors):
        raise ValueError("Empty or duplicate sensor list")
    # Use identical complete cases and column order for observed and shuffled data.
    merged = li.merge(lv[['subject_ID', substr]], on='subject_ID',
                      validate='one_to_one')
    all_power = [c for c in li.columns if c != 'subject_ID']
    merged = merged.dropna(subset=all_power + [substr])
    x = merged[pairs].to_numpy(dtype=float)
    y = merged[substr].to_numpy(dtype=float)
    n = len(y)
    if n < 3 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Insufficient or nonfinite participant data")
    # Rank once; permuting ranks is equivalent to recomputing Spearman r.
    xr = stats.rankdata(x, axis=0)
    yr = stats.rankdata(y)
    xr -= xr.mean(axis=0)
    yr -= yr.mean()
    denom = np.linalg.norm(xr, axis=0) * np.linalg.norm(yr)
    if np.any(denom == 0):
        raise ValueError("Constant LV or PLI: Spearman correlation undefined")
    def compute_t(ranks):
        r = np.clip((ranks @ xr) / denom, -1 + 1e-15, 1 - 1e-15)
        return r_to_t(r, n)
    t_obs = compute_t(yr)
    _, info, *_ = read_raw_info(paths, ch_type)
    adjacency, names = find_custom_adjacency(info, ch_type)
    order = [names.index(ch) for ch in sensors]
    adjacency = adjacency[order][:, order].tocsr()
    central = {f'MEG{site}{suffix}' for site in ('081', '101', '212')}
    eligible = np.array([ch not in central for ch in sensors])
    if method == 'tfce':
        return run_tfce_report(paths, substr, band, ch_type, n_permutations,
            report, run_date, alpha, n, sensors, t_obs, compute_t, yr,
            adjacency, eligible)
    if method != 'cluster_mass':
        raise ValueError('Unknown inference method')
    threshold = stats.t.ppf(1 - alpha / 2, n - 2)
    clusters = find_signed_clusters(t_obs, adjacency, eligible, threshold)
    rng = np.random.RandomState(42)
    null = np.zeros(n_permutations)
    for i in range(n_permutations):
        t_null = compute_t(rng.permutation(yr))
        shuffled = find_signed_clusters(t_null, adjacency, eligible, threshold)
        null[i] = max((abs(t_null[c].sum()) for c in shuffled), default=0.)
    rows = []
    mask = np.zeros(len(sensors), dtype=bool)
    initial = eligible & (np.abs(t_obs) > threshold)
    for k, indices in enumerate(clusters):
        mass = t_obs[indices].sum()
        p = (1 + np.count_nonzero(null >= abs(mass))) / (n_permutations + 1)
        significant = p <= alpha
        if significant:
            mask[indices] = True
        rows.append(dict(band=band, structure=substr, cluster=f'cluster_{k}',
                         sensors=';'.join(map(str, indices)),
                         sensor_names=';'.join(sensors[j] for j in indices),
                         cluster_p_value=p, cluster_mass=mass,
                         significant=significant, n_subjects=n))
    columns = ['band', 'structure', 'cluster', 'sensors', 'sensor_names',
               'cluster_p_value', 'cluster_mass', 'significant', 'n_subjects']
    results = pd.DataFrame(rows, columns=columns)
    out = paths['cluster_perm_signif_sensors']
    os.makedirs(out, exist_ok=True)
    stem = f'{substr}_{band}_{ch_type}'
    results.to_csv(op.join(out, f'{stem}_all_clusters-{run_date}.csv'), index=False, mode='x')
    results.loc[results['significant'].astype(bool)].to_csv(
        op.join(out, f'{stem}_signif_sensors_after_cluster_perm-{run_date}.csv'),
        index=False, mode='x')
    pos = get_topomap_positions(paths, sensors)
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.3))
    fig.suptitle(f'{substr} | {band} | {ch_type}   —   Cluster mass | N={n}, permutations={n_permutations}')
    vmax = max(np.max(np.abs(t_obs)), 1e-9)
    for ax, marks, title in zip(axes[0], (initial, mask),
                               ('Before correction', 'After correction')):
        im, _ = mne.viz.plot_topomap(
            t_obs, pos, mask=marks, mask_params=dict(marker='o',
            markerfacecolor='white', markeredgecolor='black', markersize=6),
            vlim=(-vmax, vmax), contours=0, image_interp='nearest',
            cmap='RdBu_r', show=False, axes=ax)
        ax.set_xlim(left=0)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, orientation='horizontal', shrink=.7,
                     label='t (from Spearman r)')
    ax = axes[1, 0]
    ax.hist(null, bins=30, color='lightgray', edgecolor='gray')
    ax.axvline(np.quantile(null, 1-alpha), color='black', linestyle='--',
               label='95% quantile' if alpha == .05 else 'Null quantile')
    for row in rows:
        ax.axvline(abs(row['cluster_mass']), color='green' if row['significant']
                   else 'gray', alpha=.8)
    ax.legend(fontsize=8)
    ax.set(xlabel='Maximum absolute cluster mass', ylabel='Permutations',
           title='Two-sided permutation null')
    ax = axes[1, 1]
    ax.axis('off')
    lines = [f"Sensor threshold: ±{threshold:.3f} (df={n-2})",
             f"Cluster alpha: {alpha:g} | Tested sensors: {eligible.sum()}",
             f"Significant clusters: {int(mask.any()) if not rows else sum(r['significant'] for r in rows)}",
             "Cluster     Signed mass     Corrected p"]
    lines += [f"{r['cluster']:12s} {r['cluster_mass']:9.2f}     {r['cluster_p_value']:.4f}"
              + (" *" if r['significant'] else "") for r in rows[:14]]
    if len(rows) > 14:
        lines.append("Remaining clusters: see all-clusters CSV.")
    if not rows:
        lines.append("No suprathreshold clusters.")
    ax.text(0, 1, '\n'.join(lines), va='top', fontsize=9, family='monospace')
    fig.tight_layout(rect=(0, 0, 1, .94))
    try:
        if report is not None:
            report.savefig(fig)
    finally:
        plt.close(fig)
    return results


def cluster_permutation(method='cluster_mass', n_permutations=10000):
    """Run all combinations and save a single multipage PDF report."""
    paths = setup_paths('mac')
    out = paths['cluster_perm_signif_sensors']
    os.makedirs(out, exist_ok=True)
    run_date = datetime.now().strftime('%d%m%Y-%H%M%S')
    report_path = op.join(out, f'cluster_permutation_report-{method}-{run_date}.pdf')
    if op.exists(report_path):
        raise FileExistsError(report_path)
    substrs = ['Thal', 'Caud', 'Puta', 'Pall', 'Hipp', 'Amyg', 'Accu']
    bands = ['Delta', 'Theta', 'Alpha', 'Beta']
    ch_types = ['grad', 'mag']
    with PdfPages(report_path) as report:
        combinations = list(product(substrs, bands, ch_types))
        for i, (substr, band, ch_type) in enumerate(combinations, 1):
            print(f'[{i}/{len(combinations)}] Running {substr}-{band}-{ch_type}', flush=True)
            run_cluster_test_from_raw_corr(paths, substr, band, ch_type,
                                           report=report, run_date=run_date,
                                           method=method, n_permutations=n_permutations)
    print(f'Report saved: {report_path}')


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Two-sided MEG permutation inference")
    parser.add_argument("--method", choices=["cluster_mass", "tfce"], default="cluster_mass")
    parser.add_argument("--n-permutations", type=int, default=10000)
    args = parser.parse_args()
    cluster_permutation(method=args.method, n_permutations=args.n_permutations)
