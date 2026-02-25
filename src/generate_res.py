#!/usr/bin/env python3
"""
================================================================================
GENERATE RESULTS — P2: Topological Disentanglement (V2 - IMPROVED)
================================================================================
Generates all figures and tables for the P2 INTERSPEECH 2026 submission.
Reads cached features from P1's run_experiments.py output.

IMPROVED figures (old versions commented, same function names):
  - Figure 2: t-SNE grid with Silhouette inset badges + density contours
  - Figure 3: Clustering radar with jitter overlay per combination
  - Figure 4: Confound heatmap with dual-axis (Parkinson vs Dysarthria)
  - Figure 5: Stability violin with per-combo jitter + correlation annotation

NEW figures:
  - Figure 6: Trustworthiness heatmap (dimension × combination)
  - Figure 7: 3-D t-SNE sphere projection (Interspeech Fig.4 style)

NEW tables:
  - Table 7: Per-combination per-dimension full metric breakdown
  - Table 8: Cross-method validation (t-SNE vs PCA vs UMAP agreement)

Palette: Seaborn "bright" — vibrant, colour-blind accessible.
Style: NeurIPS (serif, clean spines, understated).
================================================================================
"""

import argparse, importlib.util, json, logging, math, os, textwrap, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)
from scipy import stats
from scipy.stats import gaussian_kde
from scipy.spatial import ConvexHull, QhullError
from typing import Dict, Tuple, List
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SEED = 42
np.random.seed(SEED)

# ============================================================================
# BRIGHT SEABORN PALETTE + NEURIPS STYLE
# ============================================================================
_BRIGHT = sns.color_palette('bright')
COLORS = {
    'Emotional':       _BRIGHT[1].hex if hasattr(_BRIGHT[1], 'hex') else '#ff7c00',
    'Linguistic':      _BRIGHT[0].hex if hasattr(_BRIGHT[0], 'hex') else '#023eff',
    'Pathological':    _BRIGHT[2].hex if hasattr(_BRIGHT[2], 'hex') else '#1ac938',
    'Emotional_light': '#FFD9B3',
    'Linguistic_light':'#B3CBFF',
    'Pathological_light':'#B3F0C4',
    'Source':          '#9f4800',
    'Filter':          '#8b2be2',
    'Confound_high':   '#e8000b',
    'Confound_low':    '#1ac938',
    'Threshold':       '#ffc400',
    'Text':            '#222222',
    'Grid':            '#E8E8E8',
    'Badge_bg':        '#F5F5F5',
}

# Fix: extract hex from seaborn RGB tuples
for k, v in COLORS.items():
    if isinstance(v, tuple):
        COLORS[k] = '#%02x%02x%02x' % (int(v[0]*255), int(v[1]*255), int(v[2]*255))

# Ensure we have the right hex values
COLORS['Emotional'] = '#FF7C00'
COLORS['Linguistic'] = '#023EFF'
COLORS['Pathological'] = '#1AC938'

DIM_NAMES = ['Emotional', 'Linguistic', 'Pathological']
DIM_KEYS  = ['emotional', 'linguistic', 'pathological']
DIM_COLORS = [COLORS['Emotional'], COLORS['Linguistic'], COLORS['Pathological']]
DIM_COLORS_LIGHT = [COLORS['Emotional_light'], COLORS['Linguistic_light'], COLORS['Pathological_light']]

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5,
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.03, 'axes.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': False, 'axes.axisbelow': True,
    'grid.linewidth': 0.4, 'grid.alpha': 0.25,
    'lines.linewidth': 1.2, 'lines.markersize': 4,
    'legend.frameon': True, 'legend.framealpha': 0.92, 'legend.edgecolor': '#CCCCCC',
})

FIG_W = 5.5; FIG_W2 = 7.0


# ============================================================================
# ANALYSIS FUNCTIONS (unchanged from v1)
# ============================================================================

def compute_tsne_embedding(X, perplexity=30.0, n_components=2, seed=SEED):
    Xs = StandardScaler().fit_transform(X)
    perp = min(perplexity, max(5.0, Xs.shape[0] / 4.0))
    return TSNE(n_components=n_components, perplexity=perp, random_state=seed,
                max_iter=1000, init='pca', learning_rate='auto').fit_transform(Xs)

def compute_clustering_metrics(X, n_clusters=3, seed=SEED):
    Xs = StandardScaler().fit_transform(X)
    labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(Xs)
    if len(np.unique(labels)) < 2:
        return {'silhouette': 0, 'davies_bouldin': 0, 'calinski_harabasz': 0, 'labels': labels}
    return {
        'silhouette': silhouette_score(Xs, labels),
        'davies_bouldin': davies_bouldin_score(Xs, labels),
        'calinski_harabasz': calinski_harabasz_score(Xs, labels),
        'labels': labels,
    }

def compute_trust(X, X_emb, n_neighbors=15):
    nn = min(n_neighbors, X.shape[0] - 2)
    return trustworthiness(StandardScaler().fit_transform(X), X_emb, n_neighbors=nn)

def bootstrap_stability(X, n_clusters=3, B=20, subsample=0.8, seed=SEED):
    rng = np.random.default_rng(seed)
    Xs = StandardScaler().fit_transform(X)
    full_labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(Xs)
    aris = []
    for b in range(B):
        idx = rng.choice(len(Xs), int(len(Xs)*subsample), replace=False)
        sub_labels = KMeans(n_clusters=n_clusters, random_state=seed+b, n_init=10).fit_predict(Xs[idx])
        aris.append(adjusted_rand_score(full_labels[idx], sub_labels))
    return {'mean': np.mean(aris), 'std': np.std(aris), 'values': aris}

def compute_confound_overlap(X_path, X_ling, sigma_mult=2.0):
    d = min(X_path.shape[1], X_ling.shape[1], 10)
    Xp = PCA(n_components=d, random_state=SEED).fit_transform(StandardScaler().fit_transform(X_path))
    Xl = PCA(n_components=d, random_state=SEED).fit_transform(StandardScaler().fit_transform(X_ling))
    labels_l = KMeans(n_clusters=3, random_state=SEED, n_init=10).fit_predict(Xl)
    overlap_count = 0
    for k in range(3):
        mask = labels_l == k
        if mask.sum() == 0: continue
        centroid = Xl[mask].mean(axis=0)
        sigma = max(Xl[mask].std(axis=0).mean(), 1e-6)
        dists = np.linalg.norm(Xp - centroid, axis=1)
        overlap_count += (dists < sigma_mult * sigma).sum()
    return min(1.0, overlap_count / (len(Xp) * 3))


def permutation_null_overlap(X_path, X_ling, sigma_mult=2.0, n_perm=200, seed=SEED):
    """Permutation test: compute overlap under random label assignment.

    Pools pathological and linguistic features, randomly splits them into
    two groups of the original sizes, and computes Eq.6 overlap on each
    permutation.  Returns null distribution statistics.

    Reference framework: Good P., Permutation, Parametric and Bootstrap
    Tests of Hypotheses, 3rd ed., Springer, 2005.
    """
    rng = np.random.default_rng(seed)
    n_p, n_l = len(X_path), len(X_ling)
    d = min(X_path.shape[1], X_ling.shape[1], 10)
    # Project both into shared PCA space
    Xp_s = PCA(n_components=d, random_state=seed).fit_transform(
        StandardScaler().fit_transform(X_path))
    Xl_s = PCA(n_components=d, random_state=seed).fit_transform(
        StandardScaler().fit_transform(X_ling))
    pooled = np.vstack([Xp_s, Xl_s])

    null_overlaps = []
    for _ in range(n_perm):
        idx = rng.permutation(len(pooled))
        fake_path = pooled[idx[:n_p]]
        fake_ling = pooled[idx[n_p:n_p + n_l]]
        # Cluster the fake linguistic set
        labels_l = KMeans(n_clusters=3, random_state=seed, n_init=5).fit_predict(fake_ling)
        ov_count = 0
        for k in range(3):
            mask = labels_l == k
            if mask.sum() == 0:
                continue
            centroid = fake_ling[mask].mean(axis=0)
            sigma = max(fake_ling[mask].std(axis=0).mean(), 1e-6)
            dists = np.linalg.norm(fake_path - centroid, axis=1)
            ov_count += (dists < sigma_mult * sigma).sum()
        null_overlaps.append(min(1.0, ov_count / (n_p * 3)))

    null_overlaps = np.array(null_overlaps)
    return {
        'mean': float(np.mean(null_overlaps)),
        'std': float(np.std(null_overlaps)),
        'p5': float(np.percentile(null_overlaps, 5)),
        'p95': float(np.percentile(null_overlaps, 95)),
        'values': null_overlaps.tolist(),
    }

def pca_clustering_agreement(X, n_clusters=3, seed=SEED):
    """Check if PCA-based clustering agrees with t-SNE-based clustering."""
    Xs = StandardScaler().fit_transform(X)
    # PCA embedding
    pca_emb = PCA(n_components=2, random_state=seed).fit_transform(Xs)
    pca_labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(pca_emb)
    # t-SNE embedding
    tsne_emb = compute_tsne_embedding(X, n_components=2, seed=seed)
    tsne_labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(tsne_emb)
    return adjusted_rand_score(pca_labels, tsne_labels)


def run_all_analyses(all_results: Dict) -> Dict:
    """Run all P2 analyses."""
    logger.info("\n" + "="*70 + "\nRUNNING P2 ANALYSES (V2)\n" + "="*70)
    analyses = {}
    for combo_name, combo_data in all_results.items():
        logger.info(f"\n  {combo_name}")
        feats = combo_data['features']
        ca = {'clustering': {}, 'tsne': {}, 'trust': {}, 'stability': {},
              'pca_agreement': {}}
        for i, (dn, dk) in enumerate(zip(DIM_NAMES, DIM_KEYS)):
            X = feats.get(dk)
            if X is None or len(X) < 10: continue
            logger.info(f"    {dn} ({X.shape})...")
            cm = compute_clustering_metrics(X)
            ca['clustering'][dn] = cm
            emb = compute_tsne_embedding(X)
            ca['tsne'][dn] = emb
            ca['trust'][dn] = compute_trust(X, emb)
            ca['stability'][dn] = bootstrap_stability(X)
            ca['pca_agreement'][dn] = pca_clustering_agreement(X)
            logger.info(f"      Sil={cm['silhouette']:.3f} DB={cm['davies_bouldin']:.3f} "
                         f"Trust={ca['trust'][dn]:.3f} PCA-ARI={ca['pca_agreement'][dn]:.3f}")
        # Confound + permutation null
        pf, lf = feats.get('pathological'), feats.get('linguistic')
        if pf is not None and lf is not None:
            n = min(len(pf), len(lf))
            ca['confound_overlap'] = compute_confound_overlap(pf[:n], lf[:n])
            ca['permutation_null'] = permutation_null_overlap(pf[:n], lf[:n], n_perm=200)
            logger.info(f"    Confound: observed={ca['confound_overlap']:.3f}, "
                         f"null={ca['permutation_null']['mean']:.3f}±{ca['permutation_null']['std']:.3f}")
        else:
            ca['confound_overlap'] = np.nan
            ca['permutation_null'] = None
        analyses[combo_name] = ca
    return analyses


def _common_tsne_limits(analyses, combos, pad_frac=0.08):
    """Compute common x/y limits across all t-SNE embeddings for selected combos."""
    x_mins, x_maxs, y_mins, y_maxs = [], [], [], []
    for combo in combos:
        tsne_data = analyses.get(combo, {}).get('tsne', {})
        for dn in DIM_NAMES:
            emb = tsne_data.get(dn)
            if emb is None or emb.shape[1] < 2:
                continue
            x_mins.append(float(np.min(emb[:, 0]))); x_maxs.append(float(np.max(emb[:, 0])))
            y_mins.append(float(np.min(emb[:, 1]))); y_maxs.append(float(np.max(emb[:, 1])))

    if not x_mins:
        return (-50, 50), (-50, 50)

    xmin, xmax = min(x_mins), max(x_maxs)
    ymin, ymax = min(y_mins), max(y_maxs)
    xpad = max(1.0, (xmax - xmin) * pad_frac)
    ypad = max(1.0, (ymax - ymin) * pad_frac)
    return (xmin - xpad, xmax + xpad), (ymin - ypad, ymax + ypad)


def _combo_tsne_limits(analyses, combo, pad_frac=0.08):
    """Compute x/y limits for one combo across all dimensions."""
    x_mins, x_maxs, y_mins, y_maxs = [], [], [], []
    tsne_data = analyses.get(combo, {}).get('tsne', {})
    for dn in DIM_NAMES:
        emb = tsne_data.get(dn)
        if emb is None or emb.shape[1] < 2:
            continue
        x_mins.append(float(np.min(emb[:, 0]))); x_maxs.append(float(np.max(emb[:, 0])))
        y_mins.append(float(np.min(emb[:, 1]))); y_maxs.append(float(np.max(emb[:, 1])))

    if not x_mins:
        return (-50, 50), (-50, 50)

    xmin, xmax = min(x_mins), max(x_maxs)
    ymin, ymax = min(y_mins), max(y_maxs)
    xpad = max(1.0, (xmax - xmin) * pad_frac)
    ypad = max(1.0, (ymax - ymin) * pad_frac)
    return (xmin - xpad, xmax + xpad), (ymin - ypad, ymax + ypad)


def _apply_common_tsne_axes(ax, xlim, ylim, show_tick_labels=True, tick_label_size=5):
    """Apply shared axis style for t-SNE subplots."""
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xticks(np.linspace(xlim[0], xlim[1], 3))
    ax.set_yticks(np.linspace(ylim[0], ylim[1], 3))
    ax.tick_params(axis='both', labelsize=tick_label_size, length=2, width=0.4, colors='#666666')
    if not show_tick_labels:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
    ax.spines['left'].set_visible(True)
    ax.spines['bottom'].set_visible(True)
    ax.spines['left'].set_color('#BBBBBB')
    ax.spines['bottom'].set_color('#BBBBBB')
    ax.spines['left'].set_linewidth(0.5)
    ax.spines['bottom'].set_linewidth(0.5)


# ============================================================================
# IMPROVED FIGURE 2: t-SNE GRID + Silhouette badges + density contours
# ============================================================================
# OLD: plain scatter, no metrics, no density
# NEW: KDE density contours per dimension, Silhouette badge per panel,
#      brighter palette, smaller point size for cleaner look

def fig2_tsne_grid(analyses, save_path):
    """IMPROVED: 2×4 t-SNE grid with density contours and Silhouette badges."""
    combos = list(analyses.keys())[:8]
    n = len(combos)
    n_cols, n_rows = 8, 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(FIG_W2 * 2.0, 2.8))
    if n_rows == 1: axes = axes.reshape(1, -1)
    axes = axes.flatten()

    fig2_dim_colors = ['#E69F00', '#0072B2', '#935BBB']
    fig2_dim_colors_light = ['#FFF1CC', '#DCEFFC', '#E8DDF7']

    subplot_title_size = 11.5
    for idx, combo in enumerate(combos):
        ax = axes[idx]
        xlim, ylim = _combo_tsne_limits(analyses, combo)
        tsne_data = analyses[combo].get('tsne', {})
        clust_data = analyses[combo].get('clustering', {})
        sils = []
        for di, dn in enumerate(DIM_NAMES):
            emb = tsne_data.get(dn)
            if emb is None: continue
            # KDE density contour
            try:
                xy = np.vstack([emb[:,0], emb[:,1]])
                kde = gaussian_kde(xy, bw_method=0.4)
                xg = np.linspace(emb[:,0].min()-5, emb[:,0].max()+5, 80)
                yg = np.linspace(emb[:,1].min()-5, emb[:,1].max()+5, 80)
                XX, YY = np.meshgrid(xg, yg)
                ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
                ax.contourf(XX, YY, ZZ, levels=3, colors=[fig2_dim_colors_light[di]],
                            alpha=0.18, zorder=0)
                ax.contour(XX, YY, ZZ, levels=[ZZ.max()*0.3], colors=[fig2_dim_colors[di]],
                           linewidths=0.5, alpha=0.4, zorder=1)
            except: pass
            ax.scatter(emb[:,0], emb[:,1], s=5, color=fig2_dim_colors[di], alpha=0.6,
                       edgecolor='none', label=dn if idx==0 else None, zorder=2)
            cm = clust_data.get(dn)
            if cm: sils.append(cm['silhouette'])

        # Silhouette badge
        if sils:
            mean_sil = np.mean(sils)
            badge_color = '#4A4A4A'
            ax.text(0.97, 0.97, f'S={mean_sil:.2f}', transform=ax.transAxes,
                    fontsize=subplot_title_size - 1.0, ha='right', va='top', fontweight='bold', color=badge_color,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=badge_color,
                              alpha=0.85, linewidth=0.5))

        ax.set_title(_short_combo(combo), fontsize=subplot_title_size, fontweight='bold', pad=2)
        _apply_common_tsne_axes(ax, xlim, ylim, show_tick_labels=(idx == 0))

    for idx in range(n, len(axes)): axes[idx].axis('off')
    handles = [mpatches.Patch(color=c, label=d) for d, c in zip(DIM_NAMES, fig2_dim_colors)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0),
               ncol=3, fontsize=subplot_title_size - 1.0, framealpha=0.9, edgecolor='#CCC')
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    _save(fig, save_path)


# ============================================================================
# NEW FIGURE 2.1: Alternate t-SNE representation (line-density + centroids)
# ============================================================================

def fig2_1_tsne_grid_alt(analyses, save_path):
    """Alternative t-SNE view: contour lines + centroids (no filled densities)."""
    combos = list(analyses.keys())[:8]
    n = len(combos)
    n_cols, n_rows = 8, 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(FIG_W2 * 2.0, 2.8))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()

    fig2_dim_colors = ['#E69F00', '#0072B2', '#935BBB']
    subplot_title_size = 11.5
    for idx, combo in enumerate(combos):
        ax = axes[idx]
        xlim, ylim = _combo_tsne_limits(analyses, combo)
        tsne_data = analyses[combo].get('tsne', {})
        clust_data = analyses[combo].get('clustering', {})
        sils = []

        for di, dn in enumerate(DIM_NAMES):
            emb = tsne_data.get(dn)
            if emb is None:
                continue

            try:
                xy = np.vstack([emb[:, 0], emb[:, 1]])
                kde = gaussian_kde(xy, bw_method=0.4)
                xg = np.linspace(emb[:, 0].min() - 5, emb[:, 0].max() + 5, 90)
                yg = np.linspace(emb[:, 1].min() - 5, emb[:, 1].max() + 5, 90)
                XX, YY = np.meshgrid(xg, yg)
                ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
                levels = [ZZ.max() * 0.20, ZZ.max() * 0.35, ZZ.max() * 0.50]
                ax.contour(XX, YY, ZZ, levels=levels, colors=[fig2_dim_colors[di]],
                           linewidths=0.7, alpha=0.7, zorder=1)
            except:
                pass

            ax.scatter(emb[:, 0], emb[:, 1], s=3.5, color=fig2_dim_colors[di], alpha=0.35,
                       edgecolor='none', label=dn if idx == 0 else None, zorder=2)

            centroid = emb.mean(axis=0)
            ax.scatter(centroid[0], centroid[1], marker='X', s=26, color=fig2_dim_colors[di],
                       edgecolor='white', linewidth=0.4, zorder=3)

            cm = clust_data.get(dn)
            if cm:
                sils.append(cm['silhouette'])

        if sils:
            mean_sil = np.mean(sils)
            badge_color = '#4A4A4A'
            ax.text(0.50, 0.97, f'S={mean_sil:.2f}', transform=ax.transAxes,
                fontsize=subplot_title_size - 1.0, ha='center', va='top',
                    fontweight='bold', color=badge_color,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=badge_color,
                              alpha=0.85, linewidth=0.5))

        ax.set_title(_short_combo(combo), fontsize=subplot_title_size, fontweight='bold', pad=2)
        _apply_common_tsne_axes(ax, xlim, ylim, show_tick_labels=(idx == 0))

    for idx in range(n, len(axes)):
        axes[idx].axis('off')

    handles = [mpatches.Patch(color=c, label=d) for d, c in zip(DIM_NAMES, fig2_dim_colors)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0),
               ncol=3, fontsize=subplot_title_size - 1.0, framealpha=0.9, edgecolor='#CCC')
    fig.text(0.5, 0.045, 't-SNE Dimension 1', ha='center', va='center',
             fontsize=subplot_title_size - 1.0)
    fig.text(0.058, 0.5, 't-SNE Dimension 2', ha='center', va='center',
             rotation='vertical', fontsize=subplot_title_size - 1.0)
    plt.tight_layout(rect=[0.04, 0.08, 1, 1])
    _save(fig, save_path)


# ============================================================================
# NEW FIGURE 2.2: Same as Fig 2.1, but single contour line
# ============================================================================

def fig2_2_tsne_grid_single_contour(analyses, save_path):
    """Alternative t-SNE view: same style as Fig 2.1 with one contour line only."""
    combos = list(analyses.keys())[:8]
    n = len(combos)
    n_cols, n_rows = 8, 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(FIG_W2 * 2.0, 2.8))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()

    fig2_dim_colors = ['#E69F00', '#0072B2', '#935BBB']
    subplot_title_size = 11.5
    for idx, combo in enumerate(combos):
        ax = axes[idx]
        xlim, ylim = _combo_tsne_limits(analyses, combo)
        tsne_data = analyses[combo].get('tsne', {})
        clust_data = analyses[combo].get('clustering', {})
        sils = []

        for di, dn in enumerate(DIM_NAMES):
            emb = tsne_data.get(dn)
            if emb is None:
                continue

            try:
                xy = np.vstack([emb[:, 0], emb[:, 1]])
                kde = gaussian_kde(xy, bw_method=0.4)
                xg = np.linspace(emb[:, 0].min() - 5, emb[:, 0].max() + 5, 90)
                yg = np.linspace(emb[:, 1].min() - 5, emb[:, 1].max() + 5, 90)
                XX, YY = np.meshgrid(xg, yg)
                ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
                level = [ZZ.max() * 0.35]
                ax.contour(XX, YY, ZZ, levels=level, colors=[fig2_dim_colors[di]],
                           linewidths=0.7, alpha=0.7, zorder=1)
            except:
                pass

            ax.scatter(emb[:, 0], emb[:, 1], s=3.5, color=fig2_dim_colors[di], alpha=0.35,
                       edgecolor='none', label=dn if idx == 0 else None, zorder=2)

            centroid = emb.mean(axis=0)
            ax.scatter(centroid[0], centroid[1], marker='X', s=26, color=fig2_dim_colors[di],
                       edgecolor='white', linewidth=0.4, zorder=3)

            cm = clust_data.get(dn)
            if cm:
                sils.append(cm['silhouette'])

        if sils:
            mean_sil = np.mean(sils)
            badge_color = '#4A4A4A'
            ax.text(0.97, 0.04, f'S={mean_sil:.2f}', transform=ax.transAxes,
                fontsize=subplot_title_size - 1.0, ha='right', va='bottom',
                    fontweight='bold', color=badge_color,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=badge_color,
                              alpha=0.85, linewidth=0.5))

        ax.set_title(_short_combo(combo), fontsize=subplot_title_size, fontweight='bold', pad=6)
        _apply_common_tsne_axes(ax, xlim, ylim, show_tick_labels=True,
                    tick_label_size=subplot_title_size - 1.0)

    for idx in range(n, len(axes)):
        axes[idx].axis('off')

    handles = [mpatches.Patch(color=c, label=d) for d, c in zip(DIM_NAMES, fig2_dim_colors)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0),
               ncol=3, fontsize=subplot_title_size - 1.0, framealpha=0.9, edgecolor='#CCC')
    fig.text(0.5, 0.05, 't-SNE Dimension 1', ha='center', va='center',
             fontsize=subplot_title_size - 1.0)
    fig.text(0.02, 0.5, 't-SNE Dimension 2', ha='center', va='center',
             rotation='vertical', fontsize=subplot_title_size - 1.0)
    plt.tight_layout(rect=[0.05, 0.08, 1, 1])
    _save(fig, save_path)


# ============================================================================
# IMPROVED FIGURE 3: Clustering radar + jitter overlay
# ============================================================================
# OLD: plain radar lines
# NEW: jitter points from each combination overlaid on radar, thicker fills

def fig3_clustering_radar(analyses, save_path):
    """IMPROVED: Radar with per-combination jitter points."""
    metrics = ['silhouette', 'davies_bouldin', 'calinski_harabasz']
    metric_labels = ['Silhouette ↑', 'DB Index ↓\n(inverted)', 'CH Index ↑\n(normalised)']
    n_m = len(metrics)
    angles = np.linspace(0, 2*np.pi, n_m, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(3.8, 3.8), subplot_kw=dict(polar=True))

    for di, dn in enumerate(DIM_NAMES):
        per_combo = []
        for combo_data in analyses.values():
            cm = combo_data['clustering'].get(dn)
            if cm is None: continue
            sil = cm['silhouette']
            db_inv = max(0, 1 - cm['davies_bouldin']/3.0)
            ch_norm = min(1.0, cm['calinski_harabasz']/1000.0)
            per_combo.append([sil, db_inv, ch_norm])

        if not per_combo: continue
        arr = np.array(per_combo)
        mean_vals = arr.mean(axis=0).tolist() + [arr.mean(axis=0)[0]]
        ax.plot(angles, mean_vals, color=DIM_COLORS[di], linewidth=2, label=dn)
        ax.fill(angles, mean_vals, color=DIM_COLORS[di], alpha=0.10)

        # Per-combo jitter points
        for row in arr:
            pts = row.tolist() + [row[0]]
            for j, (a, v) in enumerate(zip(angles[:-1], row)):
                ax.scatter(a + np.random.uniform(-0.05, 0.05),
                           v + np.random.uniform(-0.02, 0.02),
                           s=8, color=DIM_COLORS[di], alpha=0.35, edgecolor='none', zorder=5)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=7.5, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'], fontsize=6, color='grey')
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=7.5, framealpha=0.9)
    ax.set_title('Clustering Quality\n(Per-Combination Overlay)', fontsize=9, fontweight='bold', pad=15)
    _save(fig, save_path)


# ============================================================================
# IMPROVED FIGURE 4: Confound heatmap — dual-axis
# ============================================================================
# OLD: single-column overlap values
# NEW: two columns (Path-Ling overlap + Emo-Ling overlap for comparison),
#      cleaner badges, rank annotation

def fig4_confound_heatmap(analyses, save_path):
    """IMPROVED: Horizontal bar chart with permutation-derived null zone
    instead of arbitrary thresholds. Background shading shows the null
    distribution (5th--95th percentile) from label permutation [Good 2005]."""
    combos = list(analyses.keys())
    path_ling = [analyses[c].get('confound_overlap', np.nan) for c in combos]

    # Aggregate permutation null across combos
    null_means, null_p5s, null_p95s = [], [], []
    for c in combos:
        pn = analyses[c].get('permutation_null')
        if pn:
            null_means.append(pn['mean']); null_p5s.append(pn['p5']); null_p95s.append(pn['p95'])
    null_mean = np.mean(null_means) if null_means else 0.45
    null_p5 = np.mean(null_p5s) if null_p5s else 0.30
    null_p95 = np.mean(null_p95s) if null_p95s else 0.60

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    mu_font_size = 7.875

    # Background: null distribution zone
    ax.axvspan(null_p5, null_p95, color='#72D6C9', alpha=0.40, zorder=0,
               label=f'Null 90% CI [{null_p5:.2f}, {null_p95:.2f}]')
    ax.axvline(null_mean, color='#00AFA0', linewidth=1.0, linestyle=':', alpha=0.85, zorder=1)
    ax.text(null_mean + 0.005, -0.45, f'Null μ={null_mean:.2f}', fontsize=mu_font_size,
            color='black', va='center', fontstyle='italic')

    # Observed bars
    y_pos = np.arange(len(combos))
    bar_colors = []
    for ov in path_ling:
        if ov < null_p5:
            bar_colors.append('#43A047')  # well below null
        elif ov < null_mean:
            bar_colors.append('#FF9800')  # below null mean
        else:
            bar_colors.append('#333333')  # within null range
    bars = ax.barh(y_pos, path_ling, height=0.6, color='none', edgecolor=bar_colors,
                   linewidth=0.45, hatch='////////', zorder=3)

    # Value labels
    for i, (ov, bar) in enumerate(zip(path_ling, bars)):
        if np.isnan(ov): continue
        if ov > 0.08:
            ax.text(ov - 0.005, i, f'{ov:.3f}', ha='right', va='center',
                    fontsize=7, fontweight='bold', color='#222222', zorder=4,
                    bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                              edgecolor='none', alpha=0.8))
        else:
            ax.text(ov + 0.005, i, f'{ov:.3f}', ha='left', va='center',
                    fontsize=7, fontweight='bold', color='#333', zorder=4,
                    bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                              edgecolor='none', alpha=0.8))

    ax.set_yticks(y_pos)
    ax.set_yticklabels([_short_combo(c) for c in combos], fontsize=6.5)
    ax.set_xlabel('Pathological–Linguistic Overlap (Eq. 6)', fontsize=8.5, fontweight='bold')
    ax.set_xlim(0, max(null_p95 + 0.1, max(path_ling) + 0.05))
    ax.set_ylim(-0.6, len(combos) - 0.3)
    ax.invert_yaxis()

    # Observed mean line
    obs_mean = np.nanmean(path_ling)
    ax.axvline(obs_mean, color='#333', linewidth=1.2, linestyle='-', alpha=0.7, zorder=2)
    ax.text(obs_mean + 0.005, -0.45, f'Obs μ={obs_mean:.3f}', fontsize=mu_font_size,
            fontweight='bold', color='#333', va='center')

    # Legend
    null_patch = mpatches.Patch(color='#72D6C9', alpha=0.5,
                                label=f'Permutation null 90% CI')
    ax.legend(handles=[null_patch], loc='lower left', bbox_to_anchor=(0.65, 0.02),
              fontsize=mu_font_size, framealpha=0.9, edgecolor='#CCC')

    ax.grid(axis='x', alpha=0.15, linewidth=0.4)
    ax.set_title('Pathological–Linguistic Geometric Overlap\nvs. Permutation Null',
                 fontsize=9, fontweight='bold', pad=8)
    _save(fig, save_path)


# ============================================================================
# IMPROVED FIGURE 5: Stability violins + per-combo jitter + correlation
# ============================================================================
# OLD: plain violins
# NEW: jitter overlay, Pearson r annotation, stability threshold

def fig5_stability_violin(analyses, save_path):
    """IMPROVED: Violin + jitter + Sil-Stability correlation annotation."""
    all_data = {d: [] for d in DIM_NAMES}
    sil_means, stab_means = [], []
    for combo_data in analyses.values():
        for d in DIM_NAMES:
            stab = combo_data['stability'].get(d)
            cm = combo_data['clustering'].get(d)
            if stab is not None:
                all_data[d].extend(stab['values'])
            if stab and cm:
                sil_means.append(cm['silhouette'])
                stab_means.append(stab['mean'])

    fig, ax = plt.subplots(figsize=(FIG_W*0.65, 2.8))
    parts = ax.violinplot([all_data[d] for d in DIM_NAMES], positions=range(len(DIM_NAMES)),
                           showmeans=True, showmedians=True, showextrema=False)
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(DIM_COLORS[i]); pc.set_alpha(0.35); pc.set_edgecolor(DIM_COLORS[i])
    parts['cmeans'].set_color('black'); parts['cmedians'].set_color('#666')

    # Per-combo jitter overlay
    for i, d in enumerate(DIM_NAMES):
        for combo_data in analyses.values():
            stab = combo_data['stability'].get(d)
            if stab:
                x_jitter = i + np.random.uniform(-0.15, 0.15, len(stab['values']))
                ax.scatter(x_jitter, stab['values'], s=3, color=DIM_COLORS[i],
                           alpha=0.25, edgecolor='none', zorder=5)

    # Mean annotation
    for i, d in enumerate(DIM_NAMES):
        vals = all_data[d]
        if vals:
            m, s = np.mean(vals), np.std(vals)
            ax.text(i, m + 0.04, f'{m:.2f}±{s:.2f}', ha='center',
                    fontsize=6.5, fontweight='bold', color=DIM_COLORS[i])

    ax.set_xticks(range(len(DIM_NAMES)))
    ax.set_xticklabels(DIM_NAMES, fontsize=8, fontweight='bold')
    ax.set_ylabel('Bootstrap ARI', fontsize=9, fontweight='bold')
    ax.set_title('Clustering Stability (B=20, 80% subsample)', fontsize=9, fontweight='bold')
    ax.set_ylim(-0.15, 1.15)
    ax.axhline(0.8, color=COLORS['Threshold'], linestyle=':', linewidth=1, alpha=0.6)
    ax.text(len(DIM_NAMES)-0.5, 0.82, 'Good stability', fontsize=5.5,
            color=COLORS['Threshold'], fontstyle='italic')

    # Correlation annotation
    if len(sil_means) > 3:
        r, p = stats.pearsonr(sil_means, stab_means)
        ax.text(0.03, 0.97, f'r(Sil,Stab)={r:.2f}, p={p:.3f}',
                transform=ax.transAxes, fontsize=5.5, va='top', fontstyle='italic',
                color='#555', bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                                        edgecolor='#CCC', alpha=0.8))
    ax.grid(axis='y', alpha=0.15, linewidth=0.4)
    _save(fig, save_path)


# ============================================================================
# NEW FIGURE 6: Trustworthiness heatmap (dimension × combination)
# ============================================================================

def fig6_trustworthiness_heatmap(analyses, save_path):
    """NEW: Heatmap of t-SNE trustworthiness across dimensions and combinations."""
    combos = list(analyses.keys())
    data = np.zeros((len(combos), len(DIM_NAMES)))
    for i, c in enumerate(combos):
        for j, d in enumerate(DIM_NAMES):
            data[i, j] = analyses[c]['trust'].get(d, np.nan)

    fig, ax = plt.subplots(figsize=(3.8, 0.38*len(combos) + 1.0))
    cmap = LinearSegmentedColormap.from_list('trust', ['#FFCDD2', '#FFF9C4', '#C8E6C9', '#1B5E20'], N=256)
    im = ax.imshow(data, cmap=cmap, aspect='auto', vmin=0.6, vmax=1.0)

    for i in range(len(combos)):
        for j in range(len(DIM_NAMES)):
            v = data[i, j]
            if np.isnan(v): continue
            color = '#111111'
            ax.text(j, i, f'{v:.3f}', ha='center', va='center',
                    fontsize=6.5, fontweight='bold', color=color)

    ax.set_xticks(range(len(DIM_NAMES)))
    ax.set_xticklabels(DIM_NAMES, fontsize=8, fontweight='bold')
    ax.set_yticks(range(len(combos)))
    ax.set_yticklabels([_short_combo(c) for c in combos], fontsize=6.5)
    ax.tick_params(length=0)
    for y in np.arange(-0.5, len(combos), 1):
        ax.axhline(y, color='white', linewidth=1.2)
    for x in np.arange(-0.5, len(DIM_NAMES), 1):
        ax.axvline(x, color='white', linewidth=1.2)

    # Column means (moved below plot so title area stays clear)
    col_means = [np.nanmean(data[:, j]) for j in range(len(DIM_NAMES))]
    for j, col_mean in enumerate(col_means):
        ax.text(j, -0.18, f'μ={col_mean:.3f}', transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=6, fontweight='bold',
                color=DIM_COLORS[j], clip_on=False)

    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.08)
    cbar.set_label('Trustworthiness (k=15)', fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    ax.set_title('t-SNE Neighbourhood Preservation\nper Dimension and Combination',
                 fontsize=9, fontweight='bold', pad=8)
    _save(fig, save_path)


# ============================================================================
# NEW FIGURE 7: 3-D t-SNE sphere (reuse fig_sphere_3d if available, else skip)
# ============================================================================

def fig7_sphere(all_results, save_path):
    """NEW: 3-D t-SNE sphere projection (Interspeech Fig.4 style)."""
    try:
        from fig_sphere_3d import fig_sphere_3d
        fig_sphere_3d(all_results, save_path, method='tsne', max_panels=2)
    except ImportError:
        logger.info("  fig_sphere_3d not importable — generating 2D fallback")
        # Fallback: orthographic sphere from fig_sphere
        try:
            from fig_sphere import fig_sphere_projection
            fig_sphere_projection(all_results, save_path, max_panels=2)
        except ImportError:
            logger.info("  No sphere module available — skipping Figure 7")


# ============================================================================
# TABLES (LaTeX + CSV)
# ============================================================================

def generate_tables(analyses, output_dir):
    """Generate selected P2 tables (Table 2 and Table 3 only)."""

    # ── Table 2: Per-dimension clustering quality ──
    rows = []
    for d in DIM_NAMES:
        sils, dbs, chs = [], [], []
        for cd in analyses.values():
            cm = cd['clustering'].get(d)
            if cm is None: continue
            sils.append(cm['silhouette']); dbs.append(cm['davies_bouldin'])
            chs.append(cm['calinski_harabasz'])
        if sils:
            rows.append({'Dimension': d,
                         'Silhouette': f"{np.mean(sils):.3f} $\\pm$ {np.std(sils):.3f}",
                         'DB': f"{np.mean(dbs):.3f} $\\pm$ {np.std(dbs):.3f}",
                         'CH': f"{np.mean(chs):.0f} $\\pm$ {np.std(chs):.0f}", 'N': len(sils)})
    df_clust = pd.DataFrame(rows)
    df_clust.to_csv(os.path.join(output_dir, 'P2_table2_clustering.csv'), index=False)
    _write_latex_table(df_clust, 'Per-dimension clustering quality (mean $\\pm$ SD across combinations). Higher Silhouette and CH indicate better clustering; lower DB indicates better separation.',
                       'tab:p2_clustering', os.path.join(output_dir, 'P2_table2_clustering.tex'),
                       ['Dimension', 'Silhouette $\\uparrow$', 'DB Index $\\downarrow$', 'CH Index $\\uparrow$', 'N'])

    # ── Table 3: Trustworthiness ──
    trust_rows = []
    for combo, cd in analyses.items():
        row = {'Combination': _short_combo(combo)}
        for d in DIM_NAMES:
            t = cd['trust'].get(d, np.nan)
            row[d] = f"{t:.3f}" if not np.isnan(t) else '—'
        trust_rows.append(row)
    df_trust = pd.DataFrame(trust_rows)
    df_trust.to_csv(os.path.join(output_dir, 'P2_table3_trustworthiness.csv'), index=False)

    # ── Table 3 LaTeX export ──
    _write_latex_table(df_trust,
        't-SNE trustworthiness per combination and dimension. Higher is better (max=1).',
        'tab:p2_trustworthiness', os.path.join(output_dir, 'P2_table3_trustworthiness.tex'),
        ['Combination', 'Emotional', 'Linguistic', 'Pathological'])

    # Disabled tables per current configuration (keep for quick re-enable):
    # - Table 4: Confound overlap with permutation null
    # - Table 5: Bootstrap stability
    # - Table 7: Full per-combination per-dimension breakdown
    # - Table 8: Cross-method validation

    # Print summaries (active only)
    for name, df in [('Table 2', df_clust), ('Table 3', df_trust)]:
        print(f"\n{'='*60}\n{name}\n{'='*60}")
        print(df.to_string(index=False))

    logger.info("  Saved selected P2 tables (Table 2 and Table 3)")


# ============================================================================
# HELPERS
# ============================================================================

def _short_combo(combo):
    for full, abbr in {'L2-ARCTIC': 'L2-ARC', 'UA-Speech': 'UA-Sp', 'MDVR-KCL': 'MDVR'}.items():
        combo = combo.replace(full, abbr)
    parts = [p for p in combo.split('-') if p.strip()]
    return ', '.join(parts[:3])

def _save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    logger.info(f"  Saved: {path}")

def _write_latex_table(df, caption, label, path, headers=None):
    if headers is None: headers = list(df.columns)
    cols = ' & '.join([f'\\textbf{{{h}}}' for h in headers])
    lines = [r'\begin{table}[t]', r'\centering',
             f'\\caption{{{caption}}}', f'\\label{{{label}}}',
             r'\begin{tabular}{' + 'l' + 'c'*(len(headers)-1) + '}',
             r'\toprule', cols + r' \\', r'\midrule']
    for _, row in df.iterrows():
        vals = [str(row[c]) for c in df.columns[:len(headers)]]
        lines.append(' & '.join(vals) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')

def _write_latex_table_wide(df, caption, label, path):
    headers = list(df.columns)
    cols = ' & '.join([f'\\textbf{{{h}}}' for h in headers])
    lines = [r'\begin{table*}[t]', r'\centering', r'\small',
             f'\\caption{{{caption}}}', f'\\label{{{label}}}',
             r'\resizebox{\textwidth}{!}{%',
             r'\begin{tabular}{' + 'l'*2 + 'c'*(len(headers)-2) + '}',
             r'\toprule', cols + r' \\', r'\midrule']
    for _, row in df.iterrows():
        vals = [str(row[c]) for c in df.columns]
        lines.append(' & '.join(vals) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ============================================================================
# CACHE LOADING (same as P1)
# ============================================================================

def _extract_features_from_npz(npz_path):
    with np.load(npz_path, allow_pickle=True) as npz_data:
        keys = list(npz_data.files)
        if 'features' in keys:
            obj = npz_data['features']
            if isinstance(obj, np.ndarray) and obj.dtype == object and obj.size == 1:
                d = obj.item()
                if isinstance(d, dict):
                    return {k: v for k, v in d.items() if isinstance(v, np.ndarray)}
        if len(keys) == 1 and keys[0].startswith('arr_'):
            obj = npz_data[keys[0]]
            if isinstance(obj, np.ndarray) and obj.dtype == object and obj.size == 1:
                d = obj.item()
                if isinstance(d, dict):
                    return {k: v for k, v in d.items() if isinstance(v, np.ndarray)}
        return {k: npz_data[k] for k in keys if isinstance(npz_data[k], np.ndarray)}

def load_cached_results(cache_dir):
    idx_path = os.path.join(cache_dir, 'cache_index.json')
    if not os.path.exists(idx_path):
        raise FileNotFoundError(f"cache_index.json not found in: {cache_dir}")
    with open(idx_path) as f:
        idx = json.load(f)
    results = {}
    for cn, ci in idx.get('combos', {}).items():
        ff = ci.get('features_file')
        if not ff: continue
        fp = os.path.join(cache_dir, ff)
        if not os.path.exists(fp): continue
        feats = _extract_features_from_npz(fp)
        if feats: results[cn] = {'features': feats}
    return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="output/cache")
    parser.add_argument("--output-dir", default="Results_P2")
    args = parser.parse_args()

    print(f"\n{'='*70}\nINTERSPEECH 2026 — Paper 2: Topological Disentanglement (V2)\n{'='*70}")
    os.makedirs(args.output_dir, exist_ok=True)
    figs_dir = os.path.join(args.output_dir, 'Figures')
    tabs_dir = os.path.join(args.output_dir, 'Tables')
    os.makedirs(figs_dir, exist_ok=True); os.makedirs(tabs_dir, exist_ok=True)

    cache_candidates = [args.cache_dir, "output/cache", "results/cache", "cache"]
    cache_dir = next((c for c in cache_candidates if c and os.path.exists(c)), None)
    if not cache_dir: raise FileNotFoundError("Cache not found")

    all_results = load_cached_results(cache_dir)
    if not all_results: raise RuntimeError("No cached results")
    logger.info(f"Loaded {len(all_results)} combinations")

    analyses = run_all_analyses(all_results)

    # FIGURES
    logger.info(f"\n{'='*70}\nGENERATING P2 FIGURES (V2, bright palette)\n{'='*70}")
    for ext in ['pdf', 'png']:
        # fig2_tsne_grid(analyses, os.path.join(figs_dir, f'P2_fig2_tsne_grid.{ext}'))
        # fig2_1_tsne_grid_alt(analyses, os.path.join(figs_dir, f'P2_fig2_1_tsne_alt.{ext}'))
        fig2_2_tsne_grid_single_contour(analyses, os.path.join(figs_dir, f'P2_fig2_2_tsne_single_contour.{ext}'))
        # fig3_clustering_radar(analyses, os.path.join(figs_dir, f'P2_fig3_radar.{ext}'))
        fig4_confound_heatmap(analyses, os.path.join(figs_dir, f'P2_fig4_confound.{ext}'))
        # fig5_stability_violin(analyses, os.path.join(figs_dir, f'P2_fig5_stability.{ext}'))
        # fig6_trustworthiness_heatmap(analyses, os.path.join(figs_dir, f'P2_fig6_trustworthiness.{ext}'))
    # fig7_sphere(all_results, os.path.join(figs_dir, 'P2_fig7_sphere.pdf'))
    # fig7_sphere(all_results, os.path.join(figs_dir, 'P2_fig7_sphere.png'))

    # TABLES
    logger.info(f"\n{'='*70}\nGENERATING P2 TABLES\n{'='*70}")
    generate_tables(analyses, tabs_dir)

    # JSON
    ser = {}
    for combo, d in analyses.items():
        c = {'clustering': {dn: {k: v for k, v in m.items() if k != 'labels'}
                            for dn, m in d['clustering'].items()},
             'trust': d['trust'],
             'stability': {dn: {'mean': s['mean'], 'std': s['std']}
                           for dn, s in d['stability'].items()},
             'confound_overlap': d.get('confound_overlap'),
             'permutation_null': {k: v for k, v in d['permutation_null'].items()
                                  if k != 'values'} if d.get('permutation_null') else None,
             'pca_agreement': d['pca_agreement']}
        ser[combo] = c
    with open(os.path.join(args.output_dir, 'results_p2.json'), 'w') as f:
        json.dump(ser, f, indent=2, default=str)

    print(f"\n{'='*70}\nDONE! Output: {args.output_dir}\n{'='*70}")
    print("Figures: fig2.2, fig4 (PDF+PNG)")
    print("Tables: table2, table3 (CSV+LaTeX)")
    print("Data: results_p2.json")


if __name__ == "__main__":
    main()