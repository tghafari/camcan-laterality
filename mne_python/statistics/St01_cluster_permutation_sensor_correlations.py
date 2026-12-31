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

def magnetometer_site_adjacency(info, sensors):
    """Map magnetometer template edges onto combined planar sensor sites.

    Rows and columns follow the supplied combined gradiometer order exactly.
    Only spatial connectivity is borrowed; no magnetometer data are used.
    """
    mag_adj, mag_names = find_ch_adjacency(info, ch_type='mag')
    mag_order = [mag_names.index(ch[:-1] + '1') for ch in sensors]
    return sparse.csr_matrix(mag_adj)[mag_order][:, mag_order].tocsr()


def alternative_grad_adjacencies(paths, sensors):
    """Return two site-level alternatives, aligned to combined grad names."""
    raw = mne.io.read_raw_fif(paths['sample_meg_file'], preload=False, verbose=False)
    try:
        mapped = magnetometer_site_adjacency(raw.info, sensors)
        grad_adj, grad_names = find_ch_adjacency(raw.info, ch_type='grad')
        # Each combined site represents both orthogonal planar channels.
        # A site edge exists if any of the four channel pairs is adjacent.
        order = [grad_names.index(ch[:-1] + suffix)
                 for ch in sensors for suffix in ('2', '3')]
        full = sparse.csr_matrix(grad_adj)[order][:, order].toarray() != 0
        n = len(sensors)
        collapsed = full.reshape(n, 2, n, 2).any(axis=(1, 3))
        collapsed = collapsed | collapsed.T
        return mapped.tocsr(), sparse.csr_matrix(collapsed)
    finally:
        raw.close()


def inspect_adjacency(paths, adjacency, sensors, eligible, out_dir, ch_type,
                      ax=None, pos=None):
    """Draw the actual eligible clustering graph on a projected MEG head."""
    indices = np.flatnonzero(eligible)
    names = [sensors[i] for i in indices]
    if not names:
        raise ValueError("No eligible sensors")
    graph = adjacency[indices][:, indices].copy().tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    binary = graph.toarray() != 0
    # Clustering uses directed=False, so draw the undirected union of edges.
    binary = binary | binary.T
    if pos is None:
        pos = get_topomap_positions(paths, names)
    counts = binary.sum(axis=1)
    components, _ = connected_components(graph, directed=False)
    print(f"{ch_type}: {len(names)} eligible sensors, "
          f"{np.triu(binary, 1).sum()} edges, {components} components; "
          f"neighbours min={counts.min()}, max={counts.max()}, mean={counts.mean():.2f}")
    os.makedirs(out_dir, exist_ok=True)
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 7))
    else:
        fig = ax.figure
    try:
        # Use MNE's head outline in the same coordinate system as the data.
        mne.viz.plot_topomap(np.zeros(len(names)), pos, axes=ax, show=False,
                             sensors=False, contours=0, cmap='Greys',
                             vlim=(0, 1), image_interp='nearest',
                             extrapolate='head', sphere=(0, 0, 0, .095))
        for i, j in zip(*np.where(np.triu(binary, 1))):
            ax.plot(pos[[i, j], 0], pos[[i, j], 1],
                    color='#555555', lw=.8, alpha=.8, zorder=4)
        ax.scatter(pos[:, 0], pos[:, 1], s=22, color='#2166ac',
                   edgecolors='white', linewidths=.4, zorder=5)
        ax.set_title(f"{ch_type.upper()} | {len(names)} eligible sensors | "
                     f"{np.triu(binary, 1).sum()} connections")
        if standalone:
            fig.tight_layout()
            for ext in ('png', 'svg', 'tiff'):
                fig.savefig(op.join(out_dir, f'{ch_type}_adjacency_connections.{ext}'),
                            dpi=300, bbox_inches='tight')
    finally:
        if standalone:
            plt.close(fig)


def plot_adjacency_once(paths, out_dir):
    """Use the same graph construction as inference, once per sensor type.

    Check that all structure/band CSVs have the same sensor set before
    representing them by a single graph per sensor type.
    """
    for ch_type, suffix in (('mag', '1'), ('grad', '2')):
        sensors = None
        for substr, band in product(
                ['Thal', 'Caud', 'Puta', 'Pall', 'Hipp', 'Amyg', 'Accu'],
                ['Delta', 'Theta', 'Alpha', 'Beta']):
            corr = pd.read_csv(op.join(paths['all_correlation_dir'],
                f'{substr}_allpairs_{band}_spearmanr.csv'), usecols=['sensor_pair'])
            names = corr.loc[corr['sensor_pair'].str.endswith(suffix),
                             'sensor_pair'].str.split('_').str[-1].tolist()
            if not names or len(set(names)) != len(names):
                raise ValueError(f'Empty or duplicate sensors: {substr}-{band}-{ch_type}')
            if sensors is None:
                sensors = names
            elif set(names) != set(sensors):
                raise ValueError(f'Sensor sets differ for {substr}-{band}-{ch_type}; '
                                 'one graph cannot represent all combinations.')
        _, info, *_ = read_raw_info(paths, ch_type)
        adjacency, names = find_custom_adjacency(info, ch_type)
        order = [names.index(ch) for ch in sensors]
        adjacency = adjacency[order][:, order].tocsr()
        central = {f'MEG{site}{suffix}' for site in ('081', '101', '212')}
        eligible = np.array([ch not in central for ch in sensors])
        if ch_type == 'mag':
            inspect_adjacency(paths, adjacency, sensors, eligible, out_dir, ch_type)
        else:
            mapped, collapsed = alternative_grad_adjacencies(paths, sensors)
            pos = get_topomap_positions(paths, [ch for ch, keep in zip(sensors, eligible) if keep])
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            try:
                for ax, graph, label in zip(axes, (adjacency, mapped, collapsed),
                        ('grad_original', 'grad_magnetometer (used)', 'grad_collapsed')):
                    inspect_adjacency(paths, graph, sensors, eligible, out_dir,
                                      label, ax=ax, pos=pos)
                fig.suptitle('Combined gradiometer adjacency comparison', fontsize=16)
                fig.tight_layout(rect=(0, 0, 1, .94))
                for ext in ('png', 'svg', 'tiff'):
                    fig.savefig(op.join(out_dir, f'grad_adjacency_comparison.{ext}'),
                                dpi=300, bbox_inches='tight')
            finally:
                plt.close(fig)


def find_signed_clusters(t, adjacency, eligible, threshold, min_cluster_size=2):
    """Keep same-sign connected components with at least min_cluster_size sensors."""
    if not isinstance(min_cluster_size, (int, np.integer)) or min_cluster_size < 1:
        raise ValueError("min_cluster_size must be a positive integer")
    clusters = []
    for sign in (1, -1):
        indices = np.flatnonzero(eligible & (sign * t > threshold))
        if indices.size:
            n, labels = connected_components(
                adjacency[indices][:, indices], directed=False)
            for k in range(n):
                cluster = indices[labels == k]
                if len(cluster) >= min_cluster_size:
                    clusters.append(cluster)
    return clusters


BAND_LIMITS = {'Delta': (1, 4), 'Theta': (4, 8),
               'Alpha': (8, 14), 'Beta': (14, 40)}


def save_publication_figure(fig, folder, stem):
    """Save editable SVG and high-resolution raster versions."""
    os.makedirs(folder, exist_ok=True)
    for ext in ('tiff', 'png', 'svg'):
        fig.savefig(op.join(folder, f'{stem}.{ext}'), dpi=800,
                    bbox_inches='tight')


def cluster_frequency_correlations(paths, pairs, ids, y):
    """Recompute per-pair Spearman r from participant spectra on the test sample.

    Average r across selected pairs at each original frequency, then average
    the half-Hz bins within each integer Hz interval. This is descriptive,
    not a frequency-wise significance test or a correlation of averaged PLI.
    """
    series = []
    for pair in pairs:
        df = pd.read_csv(op.join(paths['spectra_dir'], f'{pair}.csv'))
        if 'subject_ID' not in df:
            df = df.rename(columns={'Unnamed: 0': 'subject_ID'})
        df = df.set_index('subject_ID')
        if not df.index.is_unique:
            raise ValueError(f'Duplicate spectral participant IDs: {pair}')
        df = df.loc[ids]
        frequencies = np.array([float(c) for c in df.columns])
        keep = (frequencies >= 1) & (frequencies <= 60)
        values = df.iloc[:, keep].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite spectral data: {pair}')
        r = [spearmanr(values[:, j], y).statistic for j in range(values.shape[1])]
        if not np.isfinite(r).all():
            raise ValueError(f'Undefined spectral correlation: {pair}')
        series.append(pd.Series(r, index=frequencies[keep], name=pair))
    aligned = pd.concat(series, axis=1, join='outer').sort_index()
    if aligned.empty or aligned.isna().any().any():
        raise ValueError('Spectral frequency grids differ or are empty')
    mean_r = aligned.mean(axis=1)
    return mean_r.groupby(np.floor(mean_r.index).astype(int)).mean()


def export_cluster_figures(paths, root, substr, band, ch_type, rows,
                           sensors, pairs, t_obs, pos, ids, y):
    """Export each locally significant or borderline cluster separately.

    Selection uses within-relationship permutation p, not BH/global p.
    Frequency shading denotes the tested band, not significant individual bins.
    """
    for row in rows:
        p = row['cluster_p_value']
        if p >= .06:
            continue
        significant = row['significant']
        main = significant and ch_type == 'grad' and (substr, band) in (
            ('Caud', 'Beta'), ('Hipp', 'Delta'))
        category = ('main_manuscript' if main else
                    'supplementary_significant' if significant else
                    'supplementary_borderline')
        folder = op.join(root, category)
        stem = f"{substr}_{band}_{ch_type}_{row['cluster']}"
        indices = np.array([int(i) for i in row['sensors'].split(';')])
        mask = np.zeros(len(sensors), dtype=bool)
        mask[indices] = True
        color = '#d6604d' if row['cluster_mass'] > 0 else '#4393c3'
        status = 'Cluster significant' if significant else 'Borderline (not significant)'
        # Convert the original t map back to signed Spearman r.
        r_obs = t_obs / np.sqrt(t_obs**2 + len(y) - 2)
        vmax = max(np.max(np.abs(r_obs)), 1e-9)
        with plt.rc_context({'font.family': 'Arial', 'font.size': 9,
                             'svg.fonttype': 'none'}):
            fig, ax = plt.subplots(figsize=(3.5, 3.5))
            try:
                im, _ = mne.viz.plot_topomap(
                    r_obs, pos, mask=mask, mask_params=dict(marker='o',
                    markerfacecolor='white', markeredgecolor='black', markersize=5),
                    vlim=(-vmax, vmax), contours=0, image_interp='nearest',
                    cmap='RdBu_r', show=False, axes=ax)
                ax.set_xlim(left=0)
                ax.set_title(f'{substr} – {band} ({ch_type})\n{status}, p = {p:.4f}', fontsize=9)
                fig.colorbar(im, ax=ax, orientation='horizontal', shrink=.75,
                             label='Spearman r')
                save_publication_figure(fig, folder, stem + '_topomap')
            finally:
                plt.close(fig)
            spectrum = cluster_frequency_correlations(
                paths, [pairs[i] for i in indices], ids, y)
            fig, ax = plt.subplots(figsize=(3.5, 2.7))
            try:
                ax.axvspan(*BAND_LIMITS[band], color=color, alpha=.15, zorder=0)
                ax.plot(spectrum.index, spectrum.values, color=color,
                        marker='o', markersize=2.5, linewidth=.8)
                ax.axhline(0, color='0.5', linewidth=.5)
                ax.set(xlim=(0, 60), xlabel='Frequency (Hz)', ylabel='Spearman r')
                ax.set_title(f'{substr} – {band} ({ch_type})\n{status}, p = {p:.4f}', fontsize=9)
                ax.grid(True, alpha=.25)
                fig.tight_layout()
                save_publication_figure(fig, folder, stem + '_frequency')
            finally:
                plt.close(fig)


def run_cluster_test_from_raw_corr(paths, substr, band, ch_type,
                                   n_permutations=10000, report=None,
                                   run_date=None, alpha=0.05, min_cluster_size=2,
                                   joint=None, publication_root=None):
    """Two-sided permutation test using maximum absolute conventional cluster mass."""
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
    if joint is not None:
        # Preserve the first relationship's participant order. Every subsequent
        # relationship must contain exactly the same IDs, not merely the same N.
        ids = merged['subject_ID'].tolist()
        if merged['subject_ID'].isna().any():
            raise ValueError('Missing participant ID in global permutation sample')
        if 'ids' not in joint:
            joint['ids'] = ids
        elif set(ids) != set(joint['ids']):
            raise ValueError('Global permutation requires identical complete-case participants across all 28 tests. Harmonise input samples before rerunning.')
        merged = merged.set_index('subject_ID').loc[joint['ids']].reset_index()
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
    if ch_type == 'grad':
        raw_full = mne.io.read_raw_fif(paths['sample_meg_file'],
                                       preload=False, verbose=False)
        try:
            adjacency = magnetometer_site_adjacency(raw_full.info, sensors)
        finally:
            raw_full.close()
    else:
        _, info, *_ = read_raw_info(paths, ch_type)
        adjacency, names = find_custom_adjacency(info, ch_type)
        order = [names.index(ch) for ch in sensors]
        adjacency = adjacency[order][:, order].tocsr()
    central = {f'MEG{site}{suffix}' for site in ('081', '101', '212')}
    eligible = np.array([ch not in central for ch in sensors])
    threshold = stats.t.ppf(1 - alpha / 2, n - 2)
    clusters = find_signed_clusters(t_obs, adjacency, eligible, threshold, min_cluster_size)
    rng = np.random.RandomState(42)
    null = np.zeros(n_permutations)
    for i in range(n_permutations):
        # Resetting the same RNG seed for each relationship and using the same
        # ordered IDs gives the identical index permutation at iteration i.
        # This jointly permutes the seven LV variables relative to all PLIs.
        t_null = compute_t(yr[rng.permutation(n)])
        shuffled = find_signed_clusters(t_null, adjacency, eligible, threshold, min_cluster_size)
        null[i] = max((abs(t_null[c].sum()) for c in shuffled), default=0.)
    if joint is not None:
        joint['maxima'] = np.maximum(joint.get('maxima', np.zeros(n_permutations)), null)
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
                         method='cluster_mass', min_cluster_size=min_cluster_size, n_sensors=len(indices),
                         direction='positive' if mass > 0 else 'negative',
                         significant=significant, n_subjects=n))
    columns = ['band', 'structure', 'cluster', 'sensors', 'sensor_names',
               'cluster_p_value', 'cluster_mass', 'significant', 'n_subjects',
               'method', 'direction', 'min_cluster_size', 'n_sensors']
    results = pd.DataFrame(rows, columns=columns)
    out = paths['cluster_perm_signif_sensors']
    os.makedirs(out, exist_ok=True)
    stem = f'{substr}_{band}_{ch_type}'
    if min_cluster_size != 1:
        stem += f'_min{min_cluster_size}'
    # Export CSVs only for relationships with at least one corrected significant cluster.
    significant_results = results.loc[results['significant'].astype(bool)]
    if not significant_results.empty:
        results.to_csv(op.join(out, f'{stem}_all_clusters-{run_date}.csv'),
                       index=False, mode='x')
        significant_results.to_csv(
            op.join(out, f'{stem}_signif_sensors_after_cluster_perm-{run_date}.csv'),
            index=False, mode='x')
    else:
        print(f'{stem}: no significant clusters; skipping CSV exports.')
    pos = get_topomap_positions(paths, sensors)
    if publication_root is not None:
        export_cluster_figures(paths, publication_root, substr, band, ch_type,
                               rows, sensors, pairs, t_obs, pos,
                               merged['subject_ID'].tolist(), y)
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
    lines = [f"Minimum cluster size: {min_cluster_size} sensors",
             "Adjacency: magnetometer site template" if ch_type == "grad" else "Adjacency: original magnetometer",
             f"Sensor threshold: ±{threshold:.3f} (df={n-2})",
             f"Cluster alpha: {alpha:g} | Tested sensors: {eligible.sum()}",
             f"Significant clusters: {int(mask.any()) if not rows else sum(r['significant'] for r in rows)}",
             "Cluster     Signed mass  Corrected p",
             "(Within relationship; Within relationship only; across-relationship correction is optional)"]
    lines += [f"{r['cluster']:12s} {r['cluster_mass']:9.2f}     {r['cluster_p_value']:.4f}"
              + (" *" if r['significant'] else "") for r in rows[:14]]
    if len(rows) > 14:
        lines.append("Additional clusters omitted from this page.")
    if not rows:
        lines.append("No clusters meeting threshold and minimum size.")
    ax.text(0, 1, '\n'.join(lines), va='top', fontsize=9, family='monospace')
    fig.tight_layout(rect=(0, 0, 1, .94))
    try:
        if report is not None:
            report.savefig(fig)
    finally:
        plt.close(fig)
    return results


def summarise_grad_fdr(records, out, run_date, min_cluster_size, n_permutations, report,
                       fdr=False, global_perm=False):
    """Apply BH FDR to the complete family of 28 gradiometer relationships.

    Each relationship contributes the smallest cluster-corrected p-value,
    equivalent to testing its maximum observed absolute cluster mass against
    its own permutation maxima. No eligible observed clusters implies p=1.
    BH controls relationship-level FDR under independence or suitable positive
    dependence; it does not confer FDR significance on individual clusters.
    """
    summary = pd.DataFrame(records)
    if len(summary) != 28 or summary[['structure', 'band']].duplicated().any():
        raise ValueError('FDR requires all 28 distinct gradiometer relationships')
    p = summary['relationship_p'].to_numpy(dtype=float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid relationship p-values')
    if fdr:
        # Benjamini-Hochberg step-up adjusted p-values; no extra dependency.
        order = np.argsort(p)
        adjusted_sorted = np.minimum.accumulate(
            (p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        adjusted = np.empty_like(p)
        adjusted[order] = np.clip(adjusted_sorted, 0, 1)
        summary['p_fdr_bh'] = adjusted
        summary['significant_fdr'] = adjusted <= .05
    summary['min_cluster_size'] = min_cluster_size
    summary['n_permutations'] = n_permutations
    summary = summary.sort_values('relationship_p', kind='stable')
    correction = 'FDR_BH_global' if fdr and global_perm else 'FDR_BH' if fdr else 'global'
    filename = op.join(out, f'grad_relationships_{correction}-min{min_cluster_size}-{run_date}.csv')
    summary.to_csv(filename, index=False, mode='x')
    fig, ax = plt.subplots(figsize=(11.7, 8.3))
    try:
        ax.axis('off')
        fig.suptitle(f'Gradiometer relationships: {correction} (28 tests)', fontsize=15)
        ax.set_title(f'7 structures × 4 bands | {n_permutations:,} permutations | minimum {min_cluster_size} sensors', fontsize=10)
        columns = ['structure', 'band', 'relationship_p']
        labels = ['Structure', 'Band', 'Cluster-corrected p']
        if fdr:
            columns += ['p_fdr_bh', 'significant_fdr']
            labels += ['BH-adjusted p', 'FDR significant']
        if global_perm:
            columns += ['p_global_perm', 'significant_global']
            labels += ['Global perm p', 'Global significant']
        cells = [[('Yes' if v else 'No') if c.startswith('significant_')
                  else f'{v:.6f}' if c.endswith('_p') or c.startswith('p_')
                  else str(v) for c, v in zip(columns, row)]
                 for row in summary[columns].itertuples(index=False, name=None)]
        table = ax.table(cellText=cells, colLabels=labels, cellLoc='center',
                         bbox=[0, .09, 1, .86])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        ax.text(0, .045, 'Summary p-values refer to relationships; individual pages show within-relationship correction.',
                transform=ax.transAxes, fontsize=9)
        ax.text(0, .015, ('BH assumes independence or suitable positive dependence. ' if fdr else '') + 'No observed clusters: p = 1.',
                transform=ax.transAxes, fontsize=9)
        report.savefig(fig)
    finally:
        plt.close(fig)
    print(f'Across-relationship correction summary: {filename}')
    return summary


def cluster_permutation(n_permutations=10000, min_cluster_size=2,
                        inspect=False, adjacency_only=False, figure_root=None,
                        include_mag_figures=True, fdr=False, global_perm=False):
    """Run local cluster tests; across-relationship corrections are opt-in.

    FDR and global permutation are independent options for the 28 grad tests.
    Default inference corrects sensors and both tails within each relationship only.
    """
    if not isinstance(min_cluster_size, (int, np.integer)) or min_cluster_size < 1:
        raise ValueError('min_cluster_size must be a positive integer')
    paths = setup_paths('mac')
    out = paths['cluster_perm_signif_sensors']
    os.makedirs(out, exist_ok=True)
    run_date = datetime.now().strftime('%d%m%Y-%H%M%S')
    correction = 'FDR-global' if fdr and global_perm else 'FDR' if fdr else 'global' if global_perm else 'local-only'
    report_path = op.join(out, f'cluster_permutation_report-cluster_mass-grad-{correction}-min{min_cluster_size}-{run_date}.pdf')
    if op.exists(report_path):
        raise FileExistsError(report_path)
    substrs = ['Thal', 'Caud', 'Puta', 'Pall', 'Hipp', 'Amyg', 'Accu']
    bands = ['Delta', 'Theta', 'Alpha', 'Beta']
    # Manuscript family: combined gradiometers only (7 structures × 4 bands).
    ch_types = ['grad']
    if inspect or adjacency_only:
        diagnostic_dir = op.join(out, f'adjacency_diagnostics-{run_date}')
        plot_adjacency_once(paths, diagnostic_dir)
        print(f'Adjacency plots saved: {diagnostic_dir}')
    if adjacency_only:
        return
    if figure_root is None:
        figure_root = '/Users/taraghafari/Desktop/Desktop - Tara’s MacBook Pro/BEAR_outage/CamCAN/manuscript/Figures'
    publication_root = op.join(figure_root, f'cluster_figures-min{min_cluster_size}-{run_date}')
    records = []
    joint = {} if global_perm else None
    cluster_tables = []
    with PdfPages(report_path) as report:
        combinations = list(product(substrs, bands, ch_types))
        for i, (substr, band, ch_type) in enumerate(combinations, 1):
            print(f'[{i}/{len(combinations)}] Running {substr}-{band}-{ch_type}', flush=True)
            results = run_cluster_test_from_raw_corr(paths, substr, band, ch_type,
                                           report=report, run_date=run_date,
                                           n_permutations=n_permutations, min_cluster_size=min_cluster_size, joint=joint,
                                           publication_root=publication_root)
            cluster_tables.append(results.assign(ch_type=ch_type))
            records.append(dict(structure=substr, band=band, ch_type=ch_type,
                                relationship_p=float(results['cluster_p_value'].min()) if not results.empty else 1.0,
                                n_clusters=len(results),
                                n_significant_clusters=int(results['significant'].sum())))
        if global_perm:
            # Global maximum across all 28 relationships for each synchronized shuffle.
            # This is a single-step max-statistic test of the joint exchangeable null.
            # Strong FWER control under partial alternatives additionally requires
            # suitable joint-null invariance (e.g. subset pivotality).
            global_null = joint['maxima']
            sorted_null = np.sort(global_null)
            def global_p(mass):
                return (1 + n_permutations - np.searchsorted(
                    sorted_null, abs(mass), side='left')) / (n_permutations + 1)
            all_clusters = pd.concat(cluster_tables, ignore_index=True)
            all_clusters['p_global_perm'] = all_clusters['cluster_mass'].map(global_p)
            all_clusters['significant_global'] = all_clusters['p_global_perm'] <= .05
            for record, clusters in zip(records, cluster_tables):
                record['p_global_perm'] = (global_p(clusters['cluster_mass'].abs().max())
                                           if not clusters.empty else 1.0)
                record['significant_global'] = record['p_global_perm'] <= .05
                record['n_subjects'] = len(joint['ids'])
            if not all_clusters.empty:
                all_clusters.to_csv(op.join(out, f'grad_global_clusters-min{min_cluster_size}-{run_date}.csv'),
                                    index=False, mode='x')
            pd.DataFrame({'permutation': np.arange(1, n_permutations + 1),
                          'maximum_absolute_cluster_mass': global_null}).to_csv(
                op.join(out, f'grad_global_null-min{min_cluster_size}-{run_date}.csv'),
                index=False, mode='x')
            fig, ax = plt.subplots(figsize=(11.7, 8.3))
            try:
                ax.hist(global_null, bins=40, color='lightgray', edgecolor='gray')
                ax.axvline(np.quantile(global_null, .95), color='black', linestyle='--',
                           label='95th percentile (illustrative)')
                for row in all_clusters.loc[all_clusters['significant'].astype(bool)].itertuples():
                    ax.axvline(abs(row.cluster_mass), color='green' if row.significant_global else 'gray',
                               alpha=.8, label=f'{row.structure}-{row.band} {row.cluster}: p={row.p_global_perm:.4g}')
                ax.set(title='Global permutation null: 28 gradiometer relationships',
                       xlabel='Maximum absolute cluster mass across all relationships',
                       ylabel='Permutations')
                ax.legend(fontsize=8)
                fig.tight_layout()
                report.savefig(fig)
            finally:
                plt.close(fig)
        if fdr or global_perm:
            summarise_grad_fdr(records, out, run_date, min_cluster_size, n_permutations, report, fdr=fdr, global_perm=global_perm)
        # Magnetometers are supplementary only: do not enter the 28-test
        # gradiometer BH family or synchronized global maximum distribution.
        if include_mag_figures:
            for substr, band in product(substrs, bands):
                print(f'Supplementary magnetometers: {substr}-{band}', flush=True)
                run_cluster_test_from_raw_corr(paths, substr, band, 'mag',
                    report=report, run_date=run_date, n_permutations=n_permutations,
                    min_cluster_size=min_cluster_size, publication_root=publication_root)
    print(f'Report saved: {report_path}')


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Two-sided MEG permutation inference")
    parser.add_argument("--n-permutations", type=int, default=10000)
    parser.add_argument('--inspect-adjacency', action='store_true',
                        help='Save magnetometer and three-panel grad adjacency comparison alongside results')
    parser.add_argument('--adjacency-only', '--adjacenct-only', action='store_true',
                        help='Compare three grad adjacency definitions and plot mags without permutations')
    parser.add_argument('--min-cluster-size', type=int, default=2,
                        help='Minimum connected suprathreshold sensors per cluster (default: 2)')
    parser.add_argument('--figure-root', default=None, help='Publication figure output directory')
    parser.add_argument('--no-mag-figures', action='store_true', help='Skip supplementary magnetometer tests and figures')
    parser.add_argument('--fdr', action='store_true', help='Opt in to BH FDR across 28 grad relationships')
    parser.add_argument('--global-permutation', action='store_true', help='Opt in to synchronized global max-cluster correction across 28 grad relationships')
    args = parser.parse_args()
    if args.min_cluster_size < 1:
        parser.error('--min-cluster-size must be a positive integer')
    cluster_permutation(n_permutations=args.n_permutations, min_cluster_size=args.min_cluster_size,
                        inspect=args.inspect_adjacency, adjacency_only=args.adjacency_only,
                        figure_root=args.figure_root, include_mag_figures=not args.no_mag_figures, fdr=args.fdr,
                        global_perm=args.global_permutation)
