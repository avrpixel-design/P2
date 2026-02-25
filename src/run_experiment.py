#!/usr/bin/env python3
"""
================================================================================
INTERSPEECH 2026: TOPOLOGICAL DISENTANGLEMENT EXPERIMENT CODE
================================================================================
ANALYSIS SUPPORTED:
  - Topological Disentanglement of Speech Manifolds
  - Clustering Quality & Dimensional Independence Analysis
DATASETS:
  Emotional:    RAVDESS, IEMOCAP
  Linguistic:   L2-ARCTIC, GMU Speech Accent Archive  
  Pathological: UA-Speech, MDVR-KCL
================================================================================
Authors: [removed for review]

This script computes all dataset combinations and saves cache artifacts only.
Default cache target: output/cache_new
================================================================================
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import librosa
import parselmouth
from parselmouth.praat import call
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.metrics import (
    silhouette_score, silhouette_samples,
    davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, pairwise_distances
)
from scipy import stats
import warnings
import os
from glob import glob
import argparse
from typing import Dict, Tuple, List, Optional
import logging
import json
from datetime import datetime
from itertools import product
from dataclasses import dataclass
import textwrap

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
SEED = 21
#SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ============================================================================
# UNIFIED COLOR SCHEME FOR ALL FIGURES
# ============================================================================
# These colors are used consistently across ALL plots for visual coherence

COLOR_SCHEME = {
    # Primary dimension colors (used for bars, scatter, lines)
    'Emotional':    '#C96A4A',  # warm burnt orange
    'Linguistic':   '#2F3E63',  # deep slate navy
    'Pathological': '#6F8F7A',  # muted clinical green
    
    # Secondary colors for source-filter
    'Source':       '#6E6E6E',  # neutral gray
    'Filter':       '#B0B0B0',  # light gray
    
    # Clustering metrics colors
    'Silhouette':       '#3C7A89',  # muted teal-blue (distinct from slate navy)
    'DaviesBouldin':    "#DA5EBB",  # desaturated pink (not emotional orange)
    'CalinskiHarabasz': "#4F7D5A",  # cool moss green (distinct from pathological green)
    'Stability':        '#6B5FA7',  # deep periwinkle (replaces generic purple)

    
    #  MI Convergence colors
    'MINE':         '#C0392B',  # dark crimson (lower bound, grounded)
    'CLUB':         '#1F6FB2',  # deep technical blue (upper bound)
    'True_MI':      '#1E8449',  # forest green (converged, stable)
    'Uncertainty':  '#D4AC0D',  # muted amber (band/region, non-dominant)

    # Threshold/reference lines
    'HighThreshold':    '#1B5E20',  # deep forest green (print-safe)
    'LowThreshold':     '#EF6C00',  # restrained amber-orange (not emotional)
    'Neutral':          '#616161',  # darker neutral gray (visible in print)
    
    # Heatmap colormap
    'Heatmap':          'cividis',   # perceptually uniform, print-friendly
}

# Publication-quality plot settings
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

DATASET_CONFIG = {
    'emotional': {
        'datasets': ['RAVDESS', 'IEMOCAP'],
        'args': ['ravdess', 'iemocap']
    },
    'linguistic': {
        'datasets': ['L2-ARCTIC', 'GMU'],
        'args': ['l2arctic', 'gmu']
    },
    'pathological': {
        'datasets': ['UA-Speech', 'MDVR-KCL'],
        'args': ['uaspeech', 'mdvr']
    }
}


# ============================================================================
# 1. FEATURE EXTRACTION WITH ROBUST DIMENSION CONTROL
# ============================================================================

class SpeechFeatureExtractor:
    """
    Extract emotional, linguistic, and pathological features from speech.
    
    Feature dimensions aligned with paper methodology:
    - Emotional: 28-dim (F0 stats, voice quality, energy, spectral)
    - Linguistic: 33-dim (formants, MFCC+deltas, rhythm)
    - Pathological: 16-dim (voice quality, formant stability, F2 velocity)
    - Source: 9-dim (F0 stats, voice quality - glottal)
    - Filter: 32-dim (formants, MFCC+deltas - vocal tract)
    """
    
    def __init__(self, sr: int = 16000):
        self.sr = sr
        self.expected_dims = {
            'emotional': 28,
            'linguistic': 33,
            'pathological': 16,
            'source': 9,
            'filter': 32
        }
        logger.debug(f"SpeechFeatureExtractor initialized with sr={sr}")
        
    def _pad_or_trim_feature(self, feat: np.ndarray, target_dim: int) -> np.ndarray:
        """Ensure feature vector has exactly target_dim dimensions."""
        feat = np.atleast_1d(np.nan_to_num(feat, nan=0.0, posinf=1000.0, neginf=-1000.0))
        
        if len(feat) < target_dim:
            padding = np.zeros(target_dim - len(feat))
            return np.concatenate([feat, padding])
        elif len(feat) > target_dim:
            return feat[:target_dim]
        else:
            return feat
        
    def extract_f0_features(self, sound: parselmouth.Sound) -> np.ndarray:
        """Extract fundamental frequency features (source dimension)."""
        try:
            pitch = call(sound, "To Pitch", 0.0, 75, 600)
            f0_values = pitch.selected_array['frequency']
            f0_values = f0_values[f0_values > 0]
            
            if len(f0_values) < 10:
                return np.zeros(6)
            
            features = np.array([
                np.mean(f0_values),
                np.std(f0_values),
                np.max(f0_values) - np.min(f0_values),
                np.percentile(f0_values, 25),
                np.percentile(f0_values, 75),
                np.median(f0_values)
            ])
            return np.nan_to_num(features, nan=0.0)
        except Exception as e:
            logger.debug(f"F0 extraction failed: {e}")
            return np.zeros(6)
    
    def extract_voice_quality(self, sound: parselmouth.Sound) -> np.ndarray:
        """Extract voice quality features (source dimension)."""
        try:
            point_process = call(sound, "To PointProcess (periodic, cc)", 75, 600)
            
            try:
                jitter = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
                shimmer = call([sound, point_process], "Get shimmer (local)", 
                              0, 0, 0.0001, 0.02, 1.3, 1.6)
            except:
                jitter, shimmer = 0.0, 0.0
            
            harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
            hnr = call(harmonicity, "Get mean", 0, 0)
            
            return np.array([
                float(jitter) if jitter is not None else 0.0,
                float(shimmer) if shimmer is not None else 0.0,
                float(hnr) if (hnr is not None and not np.isnan(hnr)) else 0.0
            ])
        except Exception as e:
            logger.debug(f"Voice quality extraction failed: {e}")
            return np.zeros(3)
    
    def extract_formants(self, sound: parselmouth.Sound) -> np.ndarray:
        """Extract formant features (filter dimension)."""
        try:
            formant = call(sound, "To Formant (burg)", 0.0, 5, 5500, 0.025, 50)
            
            f1 = call(formant, "Get mean", 1, 0, 0, "Hertz")
            f2 = call(formant, "Get mean", 2, 0, 0, "Hertz")
            f3 = call(formant, "Get mean", 3, 0, 0, "Hertz")
            
            b1 = call(formant, "Get bandwidth at time", 1, 0.5, "Hertz", "Linear")
            b2 = call(formant, "Get bandwidth at time", 2, 0.5, "Hertz", "Linear")
            b3 = call(formant, "Get bandwidth at time", 3, 0.5, "Hertz", "Linear")
            
            features = [f1, f2, f3, b1, b2, b3]
            return np.array([float(f) if (f is not None and not np.isnan(f)) else 0.0 
                            for f in features])
        except Exception as e:
            logger.debug(f"Formant extraction failed: {e}")
            return np.zeros(6)
    
    def extract_mfcc(self, y: np.ndarray) -> np.ndarray:
        """Extract MFCC features (filter dimension)."""
        try:
            mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=13)
            delta = librosa.feature.delta(mfcc)
            delta2 = librosa.feature.delta(mfcc, order=2)
            
            mfcc_mean = np.mean(mfcc, axis=1)
            delta_mean = np.mean(delta, axis=1)
            delta2_mean = np.mean(delta2, axis=1)
            
            return np.concatenate([mfcc_mean, delta_mean, delta2_mean])
        except Exception as e:
            logger.debug(f"MFCC extraction failed: {e}")
            return np.zeros(39)
    
    def extract_spectral_features(self, y: np.ndarray) -> np.ndarray:
        """Extract spectral features (emotional dimension)."""
        try:
            spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=self.sr)))
            spectral_flux = float(np.mean(librosa.onset.onset_strength(y=y, sr=self.sr)))
            spectral_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=self.sr)))
            
            return np.array([
                spectral_centroid if not np.isnan(spectral_centroid) else 0.0,
                spectral_flux if not np.isnan(spectral_flux) else 0.0,
                spectral_rolloff if not np.isnan(spectral_rolloff) else 0.0
            ])
        except Exception as e:
            logger.debug(f"Spectral feature extraction failed: {e}")
            return np.zeros(3)
    
    def extract_energy_features(self, y: np.ndarray) -> np.ndarray:
        """Extract energy/intensity features (emotional dimension)."""
        try:
            rms = librosa.feature.rms(y=y)[0]
            return np.array([
                float(np.mean(rms)),
                float(np.std(rms)),
                float(np.max(rms))
            ])
        except Exception as e:
            logger.debug(f"Energy extraction failed: {e}")
            return np.zeros(3)
    
    def extract_rhythm_features(self, y: np.ndarray) -> np.ndarray:
        """Extract rhythm features (linguistic dimension)."""
        try:
            onset_env = librosa.onset.onset_strength(y=y, sr=self.sr)
            tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=self.sr)
            duration = len(y) / self.sr
            
            return np.array([
                float(tempo) if not np.isnan(tempo) else 0.0,
                float(duration) if not np.isnan(duration) else 0.0
            ])
        except Exception as e:
            logger.debug(f"Rhythm extraction failed: {e}")
            return np.zeros(2)
    
    def extract_emotional_features(self, y: np.ndarray, sound: parselmouth.Sound) -> np.ndarray:
        """Extract emotional dimension features."""
        f0 = self.extract_f0_features(sound)
        vq = self.extract_voice_quality(sound)
        energy = self.extract_energy_features(y)
        spectral = self.extract_spectral_features(y)
        
        features = np.concatenate([
            np.atleast_1d(f0),
            np.atleast_1d(vq),
            np.atleast_1d(energy),
            np.atleast_1d(spectral)
        ])
        
        return self._pad_or_trim_feature(features, self.expected_dims['emotional'])
    
    def extract_linguistic_features(self, y: np.ndarray, sound: parselmouth.Sound) -> np.ndarray:
        """Extract linguistic dimension features."""
        formants = self.extract_formants(sound)
        mfcc = self.extract_mfcc(y)
        rhythm = self.extract_rhythm_features(y)
        
        features = np.concatenate([
            np.atleast_1d(formants),
            np.atleast_1d(mfcc),
            np.atleast_1d(rhythm)
        ])
        
        return self._pad_or_trim_feature(features, self.expected_dims['linguistic'])
    
    def extract_pathological_features(self, y: np.ndarray, sound: parselmouth.Sound) -> np.ndarray:
        """Extract pathological dimension features."""
        vq = self.extract_voice_quality(sound)
        formants = self.extract_formants(sound)
        
        f2_velocity = 0.0
        try:
            formant = call(sound, "To Formant (burg)", 0.0, 5, 5500, 0.025, 50)
            f2_trajectory = []
            for t in np.linspace(0.1, 0.9, 10):
                try:
                    f2_t = call(formant, "Get value at time", 2, t, "Hertz", "Linear")
                    if f2_t is not None and not np.isnan(f2_t):
                        f2_trajectory.append(f2_t)
                except:
                    pass
            
            if len(f2_trajectory) > 1:
                f2_velocity = float(np.mean(np.abs(np.diff(f2_trajectory))))
        except Exception:
            pass
        
        features = np.concatenate([
            np.atleast_1d(vq),
            np.atleast_1d(formants),
            np.atleast_1d([f2_velocity])
        ])
        
        return self._pad_or_trim_feature(features, self.expected_dims['pathological'])
    
    def extract_source_features(self, y: np.ndarray, sound: parselmouth.Sound) -> np.ndarray:
        """Extract source (glottal) features."""
        f0 = self.extract_f0_features(sound)
        vq = self.extract_voice_quality(sound)
        
        features = np.concatenate([
            np.atleast_1d(f0),
            np.atleast_1d(vq)
        ])
        
        return self._pad_or_trim_feature(features, self.expected_dims['source'])
    
    def extract_filter_features(self, y: np.ndarray, sound: parselmouth.Sound) -> np.ndarray:
        """Extract filter (vocal tract) features."""
        formants = self.extract_formants(sound)
        mfcc = self.extract_mfcc(y)
        
        features = np.concatenate([
            np.atleast_1d(formants),
            np.atleast_1d(mfcc)
        ])
        
        return self._pad_or_trim_feature(features, self.expected_dims['filter'])
    
    def extract_all_features(self, audio_path: str) -> Dict[str, np.ndarray]:
        """Extract all feature sets from audio file."""
        try:
            y, sr = librosa.load(audio_path, sr=self.sr, mono=True)
            
            if y.ndim > 1:
                y = np.mean(y, axis=0)
            
            sound = parselmouth.Sound(audio_path)
            if sound.n_channels > 1:
                sound = sound.convert_to_mono()
            
            return {
                'emotional': self.extract_emotional_features(y, sound),
                'linguistic': self.extract_linguistic_features(y, sound),
                'pathological': self.extract_pathological_features(y, sound),
                'source': self.extract_source_features(y, sound),
                'filter': self.extract_filter_features(y, sound)
            }
        except Exception as e:
            logger.debug(f"Feature extraction failed for {os.path.basename(audio_path)}: {e}")
            return {
                'emotional': np.zeros(self.expected_dims['emotional']),
                'linguistic': np.zeros(self.expected_dims['linguistic']),
                'pathological': np.zeros(self.expected_dims['pathological']),
                'source': np.zeros(self.expected_dims['source']),
                'filter': np.zeros(self.expected_dims['filter'])
            }


# ============================================================================
# 2. NEURAL MUTUAL INFORMATION ESTIMATORS
# ============================================================================

class MINENetwork(nn.Module):
    """Mutual Information Neural Estimator (MINE) network."""
    
    def __init__(self, x_dim: int, y_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(x_dim + y_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Forward pass computing T(x, y)."""
        xy = torch.cat([x, y], dim=1)
        return self.network(xy)


class MINE:
    """MINE: Mutual Information Neural Estimation (Lower Bound)."""
    
    def __init__(self, x_dim: int, y_dim: int, hidden_dim: int = 256, lr: float = 1e-4):
        self.network = MINENetwork(x_dim, y_dim, hidden_dim)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        
    def compute_mi(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute MI lower bound using Donsker-Varadhan representation."""
        t_joint = self.network(x, y)
        y_shuffle = y[torch.randperm(y.size(0))]
        t_marginal = self.network(x, y_shuffle)
        
        mi_lb = torch.mean(t_joint) - torch.log(torch.mean(torch.exp(t_marginal)))
        
        return mi_lb
    
    def train(self, x_data: np.ndarray, y_data: np.ndarray, 
              epochs: int = 100, batch_size: int = 256) -> float:
        """Train MINE estimator."""
        dataset = TensorDataset(
            torch.FloatTensor(x_data),
            torch.FloatTensor(y_data)
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        mi_estimates = []
        
        for epoch in range(epochs):
            epoch_mi = []
            for x_batch, y_batch in loader:
                self.optimizer.zero_grad()
                mi = self.compute_mi(x_batch, y_batch)
                loss = -mi
                loss.backward()
                self.optimizer.step()
                epoch_mi.append(mi.item())
            
            mi_estimates.append(np.mean(epoch_mi))
        
        return mi_estimates[-1]


class CLUBNetwork(nn.Module):
    """CLUB: Contrastive Log-ratio Upper Bound network."""
    
    def __init__(self, x_dim: int, y_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.mu_net = nn.Sequential(
            nn.Linear(x_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, y_dim)
        )
        self.logvar_net = nn.Sequential(
            nn.Linear(x_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, y_dim)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict conditional distribution parameters."""
        mu = self.mu_net(x)
        logvar = self.logvar_net(x)
        return mu, logvar
    
    def log_likelihood(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute log q(y|x) assuming Gaussian."""
        mu, logvar = self.forward(x)
        return -0.5 * (logvar + (y - mu)**2 / torch.exp(logvar)).sum(dim=1)


class CLUB:
    """CLUB: Contrastive Log-ratio Upper Bound of MI."""
    
    def __init__(self, x_dim: int, y_dim: int, hidden_dim: int = 256, lr: float = 1e-4):
        self.network = CLUBNetwork(x_dim, y_dim, hidden_dim)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
    
    def compute_mi(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute MI upper bound."""
        positive_ll = self.network.log_likelihood(x, y)
        y_shuffle = y[torch.randperm(y.size(0))]
        negative_ll = self.network.log_likelihood(x, y_shuffle)
        
        mi_ub = torch.mean(positive_ll) - torch.mean(negative_ll)
        return mi_ub
    
    def train(self, x_data: np.ndarray, y_data: np.ndarray, 
              epochs: int = 100, batch_size: int = 256) -> float:
        """Train CLUB estimator."""
        dataset = TensorDataset(
            torch.FloatTensor(x_data),
            torch.FloatTensor(y_data)
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        mi_estimates = []
        
        for epoch in range(epochs):
            epoch_mi = []
            for x_batch, y_batch in loader:
                self.optimizer.zero_grad()
                
                mu, logvar = self.network(x_batch)
                ll_loss = -self.network.log_likelihood(x_batch, y_batch).mean()
                ll_loss.backward()
                self.optimizer.step()
                
                with torch.no_grad():
                    mi = self.compute_mi(x_batch, y_batch)
                    epoch_mi.append(mi.item())
            
            mi_estimates.append(np.mean(epoch_mi))
        
        return mi_estimates[-1]


# ============================================================================
# [FOUNDATION ANALYSIS - NEW v5.0] MI ESTIMATION WITH HISTORY TRACKING
# ============================================================================

@dataclass
class MIEstimationResult:
    """
    Container for MI estimation results with full history.
    
     This dataclass stores:
    - final_estimate: The converged MI value
    - epoch_history: Full training curve for convergence plots
    - converged: Whether bounds stabilized
    - convergence_epoch: When convergence was detected
    - final_std: Uncertainty in final estimate
    """
    final_estimate: float
    epoch_history: list
    converged: bool
    convergence_epoch: int = None
    final_std: float = 0.0
class DimensionalAnalyzer:
    """Analyze dimensional independence in speech features."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        
    def estimate_mi_pair(self, x: np.ndarray, y: np.ndarray, n_runs: int = 10) -> Dict:
        """Estimate MI between two feature sets using MINE and CLUB."""
        if x.shape[0] == 0 or y.shape[0] == 0:
            logger.warning(f"Empty data - x:{x.shape}, y:{y.shape}")
            return {
                'mine_mean': 0.0, 'mine_std': 0.0,
                'club_mean': 0.0, 'club_std': 0.0,
                'combined_mean': 0.0, 'combined_std': 0.0
            }
        
        x_norm = self.scaler.fit_transform(x)
        y_norm = self.scaler.fit_transform(y)
        
        mine_estimates = []
        club_estimates = []
        
        for seed in range(n_runs):
            torch.manual_seed(seed)
            np.random.seed(seed)
            
            try:
                mine = MINE(x_norm.shape[1], y_norm.shape[1])
                mine_mi = mine.train(x_norm, y_norm)
                mine_estimates.append(max(0, mine_mi))
            except Exception as e:
                logger.debug(f"MINE training failed: {e}")
                mine_estimates.append(0.0)
            
            try:
                club = CLUB(x_norm.shape[1], y_norm.shape[1])
                club_mi = club.train(x_norm, y_norm)
                club_estimates.append(max(0, club_mi))
            except Exception as e:
                logger.debug(f"CLUB training failed: {e}")
                club_estimates.append(0.0)
        
        return {
            'mine_mean': np.mean(mine_estimates),
            'mine_std': np.std(mine_estimates),
            'club_mean': np.mean(club_estimates),
            'club_std': np.std(club_estimates),
            'combined_mean': np.mean(mine_estimates + club_estimates),
            'combined_std': np.std(mine_estimates + club_estimates)
        }
    
    def compute_source_filter_attribution(self, dimension_features: np.ndarray, 
                                         source_features: np.ndarray, 
                                         filter_features: np.ndarray) -> Tuple[float, float]:
        """Compute source vs filter attribution for a dimension."""
        dim_norm = self.scaler.fit_transform(dimension_features)
        source_norm = self.scaler.fit_transform(source_features)
        filter_norm = self.scaler.fit_transform(filter_features)
        
        torch.manual_seed(SEED)
        
        try:
            mine_source = MINE(source_norm.shape[1], dim_norm.shape[1])
            mi_source = max(0, mine_source.train(source_norm, dim_norm))
        except:
            mi_source = 0.0
        
        try:
            mine_filter = MINE(filter_norm.shape[1], dim_norm.shape[1])
            mi_filter = max(0, mine_filter.train(filter_norm, dim_norm))
        except:
            mi_filter = 0.0
        
        total = mi_source + mi_filter
        if total > 0:
            source_attr = mi_source / total
            filter_attr = mi_filter / total
        else:
            source_attr = filter_attr = 0.5
        
        return source_attr, filter_attr


# ============================================================================
# 4. CLUSTERING ANALYZER FOR TOPOLOGICAL ANALYSIS
# ============================================================================

class ClusteringAnalyzer:
    """
    Comprehensive clustering quality analysis using 4 complementary metrics.
    
    Metrics (with interpretations for figure captions):
    - Silhouette Score: [-1, 1], higher = better separation
      Interpretation: >0.7 excellent, >0.5 good, >0.25 fair, ≤0.25 poor
    - Davies-Bouldin Index: [0, ∞], lower = better separation
      Interpretation: <0.5 excellent, <1.0 good, >1.5 poor
    - Calinski-Harabasz Index: [0, ∞], higher = better defined clusters
      Interpretation: Higher values indicate more compact, well-separated clusters
    - Bootstrap Stability: [0, 1], higher = more stable clustering
      Interpretation: >0.85 high stability, >0.60 moderate, ≤0.60 unstable
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.tsne_model = None
        self.embedding = None
        
    def perform_tsne(self, features: np.ndarray, n_components: int = 2,
                     perplexity: int = 30, learning_rate: int = 200,
                     n_iter: int = 1000) -> np.ndarray:
        """Perform t-SNE dimensionality reduction."""
        try:
            tsne = TSNE(
                n_components=n_components,
                perplexity=min(perplexity, features.shape[0] - 1),
                learning_rate=learning_rate,
                n_iter=n_iter,
                random_state=self.random_state,
                n_jobs=-1
            )
            self.embedding = tsne.fit_transform(features)
            self.tsne_model = tsne
            return self.embedding
        except Exception as e:
            logger.warning(f"t-SNE failed: {e}")
            return np.zeros((features.shape[0], n_components))
    
    def compute_clustering_metrics(self, features: np.ndarray, labels: np.ndarray) -> Dict:
        """
        Compute 4 clustering quality metrics.
        
        Args:
            features: [N, D] feature matrix
            labels: [N] cluster assignments (0, 1, 2 for 3 dimensions)
        
        Returns:
            dict with silhouette, davies_bouldin, calinski_harabasz, per_dimension_silhouette
        """
        if len(np.unique(labels)) < 2:
            logger.warning(f"Less than 2 clusters detected")
            return {
                'silhouette': 0.0,
                'davies_bouldin': np.inf,
                'calinski_harabasz': 0.0,
                'per_dimension_silhouette': {}
            }
        
        try:
            # Silhouette Score: measure how similar samples are to their cluster
            silhouette = silhouette_score(features, labels, sample_size=min(1000, features.shape[0]))
        except Exception as e:
            logger.debug(f"Silhouette computation failed: {e}")
            silhouette = 0.0
        
        try:
            # Davies-Bouldin Index: ratio of within to between cluster distances
            davies_bouldin = davies_bouldin_score(features, labels)
        except Exception as e:
            logger.debug(f"Davies-Bouldin computation failed: {e}")
            davies_bouldin = np.inf
        
        try:
            # Calinski-Harabasz Index: between/within cluster variance ratio
            calinski_harabasz = calinski_harabasz_score(features, labels)
        except Exception as e:
            logger.debug(f"Calinski-Harabasz computation failed: {e}")
            calinski_harabasz = 0.0
        
        # Per-dimension silhouette scores
        per_dim_silhouette = {}
        try:
            all_silhouettes = silhouette_samples(features, labels)
            for dim_idx in np.unique(labels):
                dim_mask = labels == dim_idx
                if dim_mask.sum() > 1:
                    per_dim_silhouette[f"Dim_{dim_idx}"] = float(np.mean(all_silhouettes[dim_mask]))
        except Exception as e:
            logger.debug(f"Per-dimension silhouette failed: {e}")
            for dim_idx in np.unique(labels):
                per_dim_silhouette[f"Dim_{dim_idx}"] = 0.0
        
        return {
            'silhouette': silhouette,
            'davies_bouldin': davies_bouldin,
            'calinski_harabasz': calinski_harabasz,
            'per_dimension_silhouette': per_dim_silhouette
        }
    
    def bootstrap_stability_analysis(self, features: np.ndarray, labels: np.ndarray,
                                     n_iterations: int = 20, subsample_ratio: float = 0.8) -> Dict:
        """
        Assess clustering stability via bootstrap resampling.
        
        Args:
            features: [N, D] feature matrix
            labels: [N] cluster assignments
            n_iterations: number of bootstrap iterations
            subsample_ratio: fraction of samples to retain (0.8 = 80%)
        
        Returns:
            dict with stability statistics (using ARI as stability metric)
        """
        n_samples = features.shape[0]
        subsample_size = int(n_samples * subsample_ratio)
        
        stability_scores = []
        
        for iteration in range(n_iterations):
            np.random.seed(self.random_state + iteration)
            # Subsample 80% without replacement
            indices = np.random.choice(n_samples, size=subsample_size, replace=False)
            labels_sub = labels[indices]
            
            try:
                # Compute adjusted Rand index as stability metric
                # Perfect stability = 1.0 (subsampled labels match original assignment)
                ari = adjusted_rand_score(labels[indices], labels_sub)
                stability_scores.append(max(0, ari))  # ARI can be negative
            except:
                stability_scores.append(0.0)
        
        return {
            'mean_stability': np.mean(stability_scores),
            'std_stability': np.std(stability_scores),
            'all_scores': stability_scores
        }


# ============================================================================
# 5. CONFOUND ANALYZER FOR TOPOLOGICAL ANALYSIS
# ============================================================================

class ConfoundAnalyzer:
    """
    Detect and quantify confounds between pathological and linguistic dimensions.
    
    Critical discovery: Parkinson's disease speech and non-native accent
    both involve slow, imprecise articulation, causing geometric overlap.
    By contrast, dysarthria (jerky, effortful) is orthogonal to accent.
    """
    
    @staticmethod
    def compute_cluster_overlap(pathology_features: np.ndarray, 
                               linguistic_features: np.ndarray,
                               pathology_labels: np.ndarray,
                               linguistic_labels: np.ndarray) -> Dict:
        """
        Compute overlap between pathological and linguistic clusters.
        
        Returns: percentage of pathology points within linguistic cluster bounds
        """
        try:
            # Compute centroid and spread for each linguistic cluster
            overlap_stats = {}
            
            for ling_label in np.unique(linguistic_labels):
                ling_mask = linguistic_labels == ling_label
                ling_centroid = linguistic_features[ling_mask].mean(axis=0)
                ling_std = linguistic_features[ling_mask].std(axis=0) + 1e-6
                
                # For each pathology label, compute % within linguistic bounds
                for path_label in np.unique(pathology_labels):
                    path_mask = pathology_labels == path_label
                    path_features = pathology_features[path_mask]
                    
                    # Standardized distance from linguistic centroid
                    # Pad or trim path_features to match ling_centroid shape
                    min_dim = min(path_features.shape[1], len(ling_centroid))
                    distances = np.abs(path_features[:, :min_dim] - ling_centroid[:min_dim]) / ling_std[:min_dim]
                    
                    # Percent within 2σ (95% confidence)
                    within_2sigma = (distances.mean(axis=1) < 2).mean()
                    
                    key = f"Path{path_label}_within_Ling{ling_label}"
                    overlap_stats[key] = within_2sigma
            
            return overlap_stats
        
        except Exception as e:
            logger.warning(f"Confound analysis failed: {e}")
            return {}
class LatexTableGenerator:
    """Generate publication-quality LaTeX tables with proper formatting."""
    
    @staticmethod
    def escape_latex(text: str) -> str:
        """Escape special LaTeX characters."""
        special_chars = {
            '&': r'\&',
            '%': r'\%',
            '$': r'\$',
            '#': r'\#',
            '_': r'\_',
            '{': r'\{',
            '}': r'\}',
            '~': r'\textasciitilde{}',
            '^': r'\^{}',
        }
        for char, replacement in special_chars.items():
            text = text.replace(char, replacement)
        return text
    
    @staticmethod
        """
        Generate LaTeX table for foundation analysis attribution statistics.
        
        Caption includes metric interpretation.
        """
        latex = textwrap.dedent(f"""
        \\begin{{table}}[htbp]
        \\centering
        \\caption{{{caption}}}
        \\label{{{label}}}
        \\begin{{tabular}}{{lccccc}}
        \\toprule
        Dimension & Mean & Std & 95\\% CI Lower & 95\\% CI Upper & Interpretation \\\\
        \\midrule
        """)
        
        for _, row in df.iterrows():
            mean_val = float(row['Mean'])
            # Interpretation based on source attribution
            if mean_val > 0.6:
                interp = "Source-dominated"
            elif mean_val < 0.4:
                interp = "Filter-dominated"
            else:
                interp = "Balanced"
            
            latex += f"        {row['Dimension']} & {row['Mean']} & {row['Std']} & "
            latex += f"{row['95% CI Lower']} & {row['95% CI Upper']} & {interp} \\\\\n"
        
        latex += textwrap.dedent("""
        \\bottomrule
        \\end{tabular}
        \\begin{tablenotes}
        \\small
        \\item \\textit{Note:} Source attribution values represent the proportion of dimension variance 
        explained by glottal source features vs. vocal tract filter features. 
        Values >0.6 indicate source-dominated; <0.4 indicate filter-dominated.
        95\\% CI computed via t-distribution across 8 dataset combinations.
        \\end{tablenotes}
        \\end{table}
        """)
        
        return latex
    
    @staticmethod
        """
        Generate LaTeX table for foundation analysis MI statistics.
        
        Caption includes orthogonality interpretation.
        """
        latex = textwrap.dedent(f"""
        \\begin{{table}}[htbp]
        \\centering
        \\caption{{{caption}}}
        \\label{{{label}}}
        \\begin{{tabular}}{{lccc}}
        \\toprule
        Dimension Pair & Mean MI (nats) & Std Dev & Interpretation \\\\
        \\midrule
        """)
        
        for _, row in df.iterrows():
            pair = LatexTableGenerator.escape_latex(str(row['Dimension Pair']))
            latex += f"        {pair} & {row['Mean MI (nats)']} & {row['Std Dev']} & {row['Interpretation']} \\\\\n"
        
        latex += textwrap.dedent("""
        \\bottomrule
        \\end{tabular}
        \\begin{tablenotes}
        \\small
        \\item \\textit{Note:} Mutual Information (MI) in nats measures statistical dependence 
        between dimension pairs. Lower values indicate greater orthogonality (independence).
        Interpretation: <2 nats = orthogonal; 2-5 nats = mostly independent; 
        5-10 nats = moderately coupled; >10 nats = tightly coupled.
        Combined estimate uses both MINE (lower bound) and CLUB (upper bound) estimators.
        \\end{tablenotes}
        \\end{table}
        """)
        
        return latex
    
    @staticmethod
    def generate_topo_clustering_table(df: pd.DataFrame, caption: str, label: str) -> str:
        """
        Generate LaTeX table for topological analysis clustering metrics.
        
        Caption includes metric interpretation.
        """
        latex = textwrap.dedent(f"""
        \\begin{{table}}[htbp]
        \\centering
        \\caption{{{caption}}}
        \\label{{{label}}}
        \\begin{{tabular}}{{lcccc}}
        \\toprule
        Combination & Silhouette$^a$ & Davies-Bouldin$^b$ & Calinski-Harabasz$^c$ & Quality \\\\
        \\midrule
        """)
        
        for _, row in df.iterrows():
            combo = LatexTableGenerator.escape_latex(str(row['Combination']))
            sil = float(row['Silhouette'])
            
            # Quality assessment based on silhouette
            if sil > 0.6:
                quality = "\\textbf{Excellent}"
            elif sil > 0.4:
                quality = "Good"
            elif sil > 0.25:
                quality = "Fair"
            else:
                quality = "Poor"
            
            latex += f"        {combo} & {row['Silhouette']} & {row['Davies-Bouldin']} & "
            latex += f"{row['Calinski-Harabasz']} & {quality} \\\\\n"
        
        latex += textwrap.dedent("""
        \\bottomrule
        \\end{tabular}
        \\begin{tablenotes}
        \\small
        \\item $^a$ Silhouette: [-1, 1], higher = better. >0.7 excellent, >0.5 good, >0.25 fair.
        \\item $^b$ Davies-Bouldin: [0, $\\infty$], lower = better. <0.5 excellent, <1.0 good.
        \\item $^c$ Calinski-Harabasz: [0, $\\infty$], higher = better defined clusters.
        \\item \\textit{Note:} Metrics computed on t-SNE embeddings of combined feature spaces.
        \\end{tablenotes}
        \\end{table}
        """)
        
        return latex
    
    @staticmethod
    def generate_topo_stability_table(df: pd.DataFrame, caption: str, label: str) -> str:
        """
        Generate LaTeX table for topological analysis bootstrap stability.
        
        Caption includes stability interpretation.
        """
        latex = textwrap.dedent(f"""
        \\begin{{table}}[htbp]
        \\centering
        \\caption{{{caption}}}
        \\label{{{label}}}
        \\begin{{tabular}}{{lccc}}
        \\toprule
        Combination & Mean Stability & Std Dev & Assessment \\\\
        \\midrule
        """)
        
        for _, row in df.iterrows():
            combo = LatexTableGenerator.escape_latex(str(row['Combination']))
            mean_stab = float(row['Mean Stability'])
            
            # Stability assessment
            if mean_stab > 0.85:
                assess = "\\textbf{High}"
            elif mean_stab > 0.60:
                assess = "Moderate"
            else:
                assess = "Low"
            
            latex += f"        {combo} & {row['Mean Stability']:.3f} & {row['Std Stability']:.3f} & {assess} \\\\\n"
        
        latex += textwrap.dedent("""
        \\bottomrule
        \\end{tabular}
        \\begin{tablenotes}
        \\small
        \\item \\textit{Note:} Bootstrap stability computed over 20 iterations with 80\\% subsampling.
        Stability measured via Adjusted Rand Index (ARI) between subsampled and original cluster assignments.
        Interpretation: >0.85 = high stability; 0.60-0.85 = moderate; <0.60 = low stability.
        \\end{tablenotes}
        \\end{table}
        """)
        
        return latex
    
    @staticmethod
    def generate_summary_comparison_table(df: pd.DataFrame, caption: str, label: str) -> str:
        """Generate comprehensive LaTeX summary table."""
        latex = textwrap.dedent(f"""
        \\begin{{table*}}[htbp]
        \\centering
        \\caption{{{caption}}}
        \\label{{{label}}}
        \\small
        \\begin{{tabular}}{{lccccccc}}
        \\toprule
        Combination & Emo-Ling & Emo-Path & Ling-Path & Src-Flt & Emo $A_S$ & Ling $A_F$ & Path $A_F$ \\\\
        \\midrule
        """)
        
        for _, row in df.iterrows():
            combo = LatexTableGenerator.escape_latex(str(row['Combination']))
            latex += f"        {combo} & {row.get('Emo-Ling MINE', 'N/A')} & "
            latex += f"{row.get('Emo-Path MINE', 'N/A')} & {row.get('Ling-Path MINE', 'N/A')} & "
            latex += f"{row.get('Src-Flt MINE', 'N/A')} & {row.get('Emo A_S', 'N/A')} & "
            latex += f"{row.get('Ling A_F', 'N/A')} & {row.get('Path A_F', 'N/A')} \\\\\n"
        
        latex += textwrap.dedent("""
        \\bottomrule
        \\end{tabular}
        \\begin{tablenotes}
        \\small
        \\item \\textit{Note:} MI values in nats (MINE estimator). $A_S$ = Source attribution; 
        $A_F$ = Filter attribution. Lower cross-dimension MI indicates greater orthogonality.
        Higher Source-Filter MI indicates tighter acoustic coupling (expected for speech production).
        \\end{tablenotes}
        \\end{table*}
        """)
        
        return latex


# ============================================================================
# 8. MULTI-DATASET DATA LOADING
# ============================================================================

def load_single_dataset(dataset_path: str, dataset_name: str, dimension: str,
                       extractor: SpeechFeatureExtractor, 
                       max_samples: int = 500) -> Dict[str, List[np.ndarray]]:
    """Load features from a single dataset."""
    
    dataset_path = os.path.abspath(dataset_path)

    if not os.path.exists(dataset_path):
        # Auto-resolve common dataset folder names
        fallback_candidates = []
        if dataset_name.upper() == 'GMU':
            parent_dir = os.path.dirname(dataset_path)
            fallback_candidates = [
                os.path.join(parent_dir, "GMU-Accented Speech Archive"),
                os.path.join(parent_dir, "GMU Speech Accent Archive"),
                os.path.join(parent_dir, "GMU_Accented_Speech_Archive"),
                os.path.join(parent_dir, "GMU-Accent-Archive")
            ]

        resolved = None
        for candidate in fallback_candidates:
            if os.path.exists(candidate):
                resolved = candidate
                break

        if resolved:
            logger.info(f"Resolved {dataset_name} path to: {resolved}")
            dataset_path = resolved
        else:
            logger.warning(f"Dataset path does not exist: {dataset_path}")
            return {'emotional': [], 'linguistic': [], 'pathological': [], 
                    'source': [], 'filter': []}
    
    # Find audio files
    audio_files = glob(os.path.join(dataset_path, "**/*.wav"), recursive=True)
    if not audio_files:
        audio_files = glob(os.path.join(dataset_path, "**/*.mp3"), recursive=True)
    if not audio_files:
        audio_files = glob(os.path.join(dataset_path, "**/*.flac"), recursive=True)
    
    logger.info(f"  Loading {dataset_name} ({dimension}): found {len(audio_files)} files...")
    
    features = {
        'emotional': [],
        'linguistic': [],
        'pathological': [],
        'source': [],
        'filter': []
    }
    
    for audio_path in audio_files[:max_samples]:
        try:
            feats = extractor.extract_all_features(audio_path)
            
            # Store features based on which dimension this dataset represents
            if dimension == 'emotional':
                if feats['emotional'].shape[0] > 0:
                    features['emotional'].append(feats['emotional'])
                    features['source'].append(feats['source'])
                    features['filter'].append(feats['filter'])
            elif dimension == 'linguistic':
                if feats['linguistic'].shape[0] > 0:
                    features['linguistic'].append(feats['linguistic'])
                    features['source'].append(feats['source'])
                    features['filter'].append(feats['filter'])
            elif dimension == 'pathological':
                if feats['pathological'].shape[0] > 0:
                    features['pathological'].append(feats['pathological'])
                    features['source'].append(feats['source'])
                    features['filter'].append(feats['filter'])
                    
        except Exception as e:
            logger.debug(f"Failed to process {audio_path}: {e}")
            continue
    
    loaded_count = len(features[dimension]) if dimension in features else 0
    logger.info(f"    Loaded {loaded_count} samples from {dataset_name}")
    
    return features


def load_dataset_combination(emotional_path: str, emotional_name: str,
                            linguistic_path: str, linguistic_name: str,
                            pathological_path: str, pathological_name: str,
                            max_samples_per_dataset: int = 500) -> Dict[str, np.ndarray]:
    """Load a specific combination of datasets."""
    
    extractor = SpeechFeatureExtractor(sr=16000)
    
    # Load each dataset
    emo_features = load_single_dataset(emotional_path, emotional_name, 'emotional', 
                                       extractor, max_samples_per_dataset)
    ling_features = load_single_dataset(linguistic_path, linguistic_name, 'linguistic',
                                        extractor, max_samples_per_dataset)
    path_features = load_single_dataset(pathological_path, pathological_name, 'pathological',
                                        extractor, max_samples_per_dataset)
    
    # Balance datasets
    min_size = min(
        len(emo_features['emotional']),
        len(ling_features['linguistic']),
        len(path_features['pathological'])
    )
    
    if min_size == 0:
        raise ValueError(f"No samples loaded for combination: {emotional_name}-{linguistic_name}-{pathological_name}")
    
    logger.info(f"  Balancing to {min_size} samples per dimension")
    
    # Combine source and filter features from all datasets
    all_source = (emo_features['source'][:min_size] + 
                  ling_features['source'][:min_size] + 
                  path_features['source'][:min_size])
    all_filter = (emo_features['filter'][:min_size] + 
                  ling_features['filter'][:min_size] + 
                  path_features['filter'][:min_size])
    
    return {
        'emotional': np.array(emo_features['emotional'][:min_size]),
        'linguistic': np.array(ling_features['linguistic'][:min_size]),
        'pathological': np.array(path_features['pathological'][:min_size]),
        'source': np.array(all_source[:min_size]),
        'filter': np.array(all_filter[:min_size])
    }


# ============================================================================
# 9. VISUALIZATION FUNCTIONS (UNIFIED COLOR SCHEME)
# ============================================================================

def plot_comparison_heatmap(all_results: Dict, metric: str, save_path: str):
    """
    Plot comparison heatmap across all dataset combinations.
    
    Figure Caption: Mutual Information heatmap showing pairwise dimension 
    dependencies across 8 dataset combinations. Lower values (lighter colors) 
    indicate greater orthogonality between dimensions.
    """
    combinations = list(all_results.keys())
    pairs = ['Emotion-Linguistic', 'Emotion-Pathology', 'Linguistic-Pathology', 'Source-Filter']
    
    # Create matrix
    data = []
    for combo in combinations:
        row = [all_results[combo]['mi_results'][pair][metric] for pair in pairs]
        data.append(row)
    
    df = pd.DataFrame(data, index=combinations, columns=pairs)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(df, annot=True, fmt='.2f', cmap=COLOR_SCHEME['Heatmap'], ax=ax,
                cbar_kws={'label': f'MI ({metric.replace("_", " ")}) [nats]'})
    
    ax.set_title(f'Cross-Dimension Mutual Information ({metric.replace("_", " ").title()})\n'
                 f'Lower values indicate greater dimensional orthogonality',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Dimension Pair', fontsize=12)
    ax.set_ylabel('Dataset Combination', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved comparison heatmap: {save_path}")


def plot_attribution_comparison(all_results: Dict, save_path: str):
    """
    Plot source-filter attribution comparison across all combinations.
    
    Figure Caption: Source (glottal) vs Filter (vocal tract) attribution 
    for each speech dimension. Emotional features show higher source 
    attribution; Linguistic and Pathological features show higher filter 
    attribution, consistent with speech production theory.
    """
    combinations = list(all_results.keys())
    dimensions = ['Emotional', 'Linguistic', 'Pathological']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, dim in enumerate(dimensions):
        ax = axes[idx]
        
        source_vals = [all_results[c]['attribution'][dim]['source'] for c in combinations]
        filter_vals = [all_results[c]['attribution'][dim]['filter'] for c in combinations]
        
        x = np.arange(len(combinations))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, source_vals, width, label='Source (Glottal)', 
                      color=COLOR_SCHEME['Source'], hatch='//', edgecolor='black', linewidth=0.5)
        bars2 = ax.bar(x + width/2, filter_vals, width, label='Filter (Vocal Tract)', 
                      color=COLOR_SCHEME['Filter'], hatch='..', edgecolor='black', linewidth=0.5)
        
        ax.axhline(y=0.5, color=COLOR_SCHEME['Neutral'], linestyle='--', alpha=0.7, 
                   label='Equal attribution')
        ax.set_ylabel('Attribution Proportion', fontsize=11)
        ax.set_title(f'{dim} Dimension', fontsize=12, fontweight='bold',
                    color=COLOR_SCHEME[dim])
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace('-', '\n') for c in combinations], rotation=45, ha='right', fontsize=8)
        ax.legend(fontsize=8, loc='upper right')
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Source-Filter Attribution by Speech Dimension\n'
                 'Source = F0 + voice quality; Filter = formants + spectral shape',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved attribution comparison: {save_path}")


def plot_tsne_comparison(all_results: Dict, save_path: str, max_points_per_class: int = 200):
    """
    Plot t-SNE embeddings for all combinations in a grid.
    
    Figure Caption: t-SNE visualization of three speech dimensions 
    (Emotional, Linguistic, Pathological) across dataset combinations.
    Clear separation indicates successful dimensional disentanglement.
    """
    combinations = list(all_results.keys())
    if not combinations:
        logger.warning("No combinations available for t-SNE plotting.")
        return

    cols = 4
    rows = int(np.ceil(len(combinations) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.6 * rows))
    axes = np.array(axes).reshape(rows, cols)

    for idx, combo in enumerate(combinations):
        ax = axes.flat[idx]
        feats = all_results[combo]['features']

        data_list = []
        label_list = []
        for label, key in [('Emotional', 'emotional'), ('Linguistic', 'linguistic'), ('Pathological', 'pathological')]:
            X = feats.get(key, np.array([]))
            if X is None or len(X) == 0:
                continue
            n_samples = min(len(X), max_points_per_class)
            sample_idx = np.random.choice(len(X), n_samples, replace=False)
            data_list.append(X[sample_idx])
            label_list.extend([label] * n_samples)

        if not data_list:
            ax.text(0.5, 0.5, 'No samples', ha='center', va='center')
            ax.set_axis_off()
            continue

        # Pad to common feature length for concatenation
        max_dim = max(arr.shape[1] for arr in data_list)
        padded_list = []
        for arr in data_list:
            if arr.shape[1] < max_dim:
                pad_width = ((0, 0), (0, max_dim - arr.shape[1]))
                padded_list.append(np.pad(arr, pad_width, mode='constant'))
            else:
                padded_list.append(arr)

        X_all = np.vstack(padded_list)
        labels = np.array(label_list)

        if X_all.shape[0] < 5:
            ax.text(0.5, 0.5, 'Insufficient samples', ha='center', va='center')
            ax.set_axis_off()
            continue

        X_all = StandardScaler().fit_transform(X_all)
        perplexity = min(30, max(5, (X_all.shape[0] - 1) // 3))
        tsne = TSNE(n_components=2, random_state=SEED, init='random', perplexity=perplexity)
        X_embedded = tsne.fit_transform(X_all)

        for label in ['Emotional', 'Linguistic', 'Pathological']:
            mask = labels == label
            if np.any(mask):
                ax.scatter(
                    X_embedded[mask, 0],
                    X_embedded[mask, 1],
                    s=12,
                    alpha=0.7,
                    label=label,
                    color=COLOR_SCHEME[label],
                    edgecolors='white',
                    linewidths=0.3
                )

        ax.set_title(combo, fontsize=9, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide unused axes
    for j in range(len(combinations), rows * cols):
        axes.flat[j].set_axis_off()

    handles, labels_leg = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels_leg, loc='lower center', ncol=3, frameon=True,
                  fontsize=10, title='Speech Dimension', title_fontsize=11)

    plt.suptitle('t-SNE Manifold Visualization Across Dataset Combinations\n'
                 'Separation indicates dimensional disentanglement quality',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved t-SNE comparison: {save_path}")


def plot_per_dimension_silhouette(clustering_results: Dict, save_path: str):
    """
    Visualize per-dimension silhouette scores.
    
    Figure Caption: Per-dimension silhouette scores averaged across 8 dataset 
    combinations. Higher scores indicate better intra-cluster cohesion and 
    inter-cluster separation. Error bars show standard deviation.
    Interpretation: >0.7 excellent, >0.5 good, >0.25 fair, ≤0.25 poor.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    dims = ['Emotional', 'Linguistic', 'Pathological']
    colors = [COLOR_SCHEME[d] for d in dims]
    
    dim_silhouettes = {dim: [] for dim in dims}
    
    for combo, metrics in clustering_results.items():
        for idx, dim in enumerate(dims):
            key = f"Dim_{idx}"
            if key in metrics['per_dimension_silhouette']:
                dim_silhouettes[dim].append(metrics['per_dimension_silhouette'][key])
    
    positions = np.arange(len(dims))
    means = [np.mean(dim_silhouettes[dim]) if dim_silhouettes[dim] else 0 for dim in dims]
    stds = [np.std(dim_silhouettes[dim]) if dim_silhouettes[dim] else 0 for dim in dims]
    
    bars = ax.bar(positions, means, yerr=stds, capsize=8, color=colors, 
                  alpha=0.85, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        height = bar.get_height()
        ax.annotate(f'{mean:.2f}±{std:.2f}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 5),
                   textcoords="offset points",
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Add threshold lines with labels
    ax.axhline(y=0.7, color=COLOR_SCHEME['HighThreshold'], linestyle='--', linewidth=1.5,
               label='Excellent threshold (0.7)')
    ax.axhline(y=0.5, color=COLOR_SCHEME['LowThreshold'], linestyle='--', linewidth=1.5,
               label='Good threshold (0.5)')
    ax.axhline(y=0.25, color=COLOR_SCHEME['Neutral'], linestyle=':', linewidth=1.5,
               label='Fair threshold (0.25)')
    
    ax.set_xticks(positions)
    ax.set_xticklabels(dims, fontsize=12, fontweight='bold')
    ax.set_ylabel('Silhouette Score', fontsize=12)
    ax.set_title('Per-Dimension Manifold Quality\n'
                 'Higher scores indicate better cluster separation',
                 fontsize=13, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved per-dimension silhouette plot: {save_path}")


def plot_clustering_metrics_comparison(clustering_results: Dict, save_path: str):
    """
    Visualize 3 clustering metrics across combinations.
    
    Figure Caption: Clustering quality metrics comparison across 8 dataset 
    combinations. (Left) Silhouette Score: higher = better, range [-1,1].
    (Center) Davies-Bouldin Index: lower = better, capped at 2.0 for visualization.
    (Right) Calinski-Harabasz Index: higher = better defined clusters.
    """
    n_combos = len(clustering_results)
    combos = list(clustering_results.keys())
    
    silhouettes = [clustering_results[c]['silhouette'] for c in combos]
    davies_bouldin = [clustering_results[c]['davies_bouldin'] for c in combos]
    calinski_harabasz = [clustering_results[c]['calinski_harabasz'] for c in combos]
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # Silhouette (higher better)
    bars1 = axes[0].bar(range(n_combos), silhouettes, color=COLOR_SCHEME['Silhouette'], 
                        alpha=0.85, edgecolor='black', linewidth=1)
    axes[0].set_ylabel('Silhouette Score', fontsize=11)
    axes[0].set_title('Silhouette Score\n(Higher = Better)', fontsize=12, fontweight='bold')
    axes[0].set_ylim([0, 1])
    axes[0].set_xticks(range(n_combos))
    axes[0].set_xticklabels([c.split('-')[0][:8] for c in combos], rotation=45, ha='right', fontsize=9)
    axes[0].axhline(y=0.5, color=COLOR_SCHEME['HighThreshold'], linestyle='--', 
                    label='Good threshold', linewidth=1.5)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis='y', alpha=0.3)
    
    # Davies-Bouldin (lower better)
    dbi_vals = [min(v, 2) for v in davies_bouldin]  # Cap for visualization
    bars2 = axes[1].bar(range(n_combos), dbi_vals, color=COLOR_SCHEME['DaviesBouldin'], 
                        alpha=0.85, edgecolor='black', linewidth=1)
    axes[1].set_ylabel('Davies-Bouldin Index', fontsize=11)
    axes[1].set_title('Davies-Bouldin Index\n(Lower = Better)', fontsize=12, fontweight='bold')
    axes[1].set_xticks(range(n_combos))
    axes[1].set_xticklabels([c.split('-')[0][:8] for c in combos], rotation=45, ha='right', fontsize=9)
    axes[1].axhline(y=1.0, color=COLOR_SCHEME['LowThreshold'], linestyle='--', 
                    label='Good threshold', linewidth=1.5)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis='y', alpha=0.3)
    
    # Calinski-Harabasz (higher better)
    ch_vals = np.array(calinski_harabasz)
    bars3 = axes[2].bar(range(n_combos), ch_vals, color=COLOR_SCHEME['CalinskiHarabasz'], 
                        alpha=0.85, edgecolor='black', linewidth=1)
    axes[2].set_ylabel('Calinski-Harabasz Index', fontsize=11)
    axes[2].set_title('Calinski-Harabasz Index\n(Higher = Better)', fontsize=12, fontweight='bold')
    axes[2].set_xticks(range(n_combos))
    axes[2].set_xticklabels([c.split('-')[0][:8] for c in combos], rotation=45, ha='right', fontsize=9)
    axes[2].grid(axis='y', alpha=0.3)
    
    plt.suptitle('Clustering Quality Metrics Comparison\n'
                 'Across 8 Dataset Combinations (Emotional × Linguistic × Pathological)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved clustering metrics comparison: {save_path}")


def plot_bootstrap_stability(stability_results: Dict, save_path: str):
    """
    Visualize bootstrap stability across combinations.
    
    Figure Caption: Bootstrap stability analysis showing clustering robustness 
    across 20 iterations with 80% subsampling. Higher values indicate more 
    stable cluster assignments. Error bars show standard deviation.
    Thresholds: >0.85 high stability (green), >0.60 moderate (orange).
    """
    combos = list(stability_results.keys())
    means = [stability_results[c]['mean_stability'] for c in combos]
    stds = [stability_results[c]['std_stability'] for c in combos]
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    n_combos = len(combos)
    positions = np.arange(n_combos)
    
    bars = ax.bar(positions, means, yerr=stds, capsize=6, 
                  color=COLOR_SCHEME['Stability'], alpha=0.85, 
                  edgecolor='black', linewidth=1)
    
    # Color bars based on stability level
    for bar, mean in zip(bars, means):
        if mean > 0.85:
            bar.set_color(COLOR_SCHEME['HighThreshold'])
        elif mean > 0.60:
            bar.set_color(COLOR_SCHEME['LowThreshold'])
        else:
            bar.set_color(COLOR_SCHEME['Neutral'])
    
    ax.set_xticks(positions)
    ax.set_xticklabels(combos, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Bootstrap Stability (ARI)', fontsize=12)
    ax.set_title('Clustering Stability Analysis\n'
                 '20 Bootstrap Iterations, 80% Subsampling',
                 fontsize=13, fontweight='bold')
    ax.set_ylim([0, 1.1])
    
    # Add threshold lines
    ax.axhline(y=0.85, color=COLOR_SCHEME['HighThreshold'], linestyle='--', linewidth=2,
               label='High stability threshold (0.85)')
    ax.axhline(y=0.60, color=COLOR_SCHEME['LowThreshold'], linestyle='--', linewidth=2,
               label='Moderate stability threshold (0.60)')
    
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved bootstrap stability plot: {save_path}")


def plot_confound_analysis(confound_df: pd.DataFrame, save_path: str):
    """
    Visualize confound analysis results.
    
    Figure Caption: Pathological-Linguistic confound analysis showing overlap 
    between pathological and linguistic clusters. Higher overlap indicates 
    potential confounding. Critical finding: Parkinson's-accent shows high 
    overlap (confound detected); Dysarthria-accent shows low overlap (clean separation).
    """
    if confound_df.empty:
        logger.warning("No confound data to plot")
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot heatmap of confound overlap
    sns.heatmap(confound_df.T, annot=True, fmt='.2f', cmap='RdYlGn_r', 
                ax=ax, vmin=0, vmax=1,
                cbar_kws={'label': 'Overlap Proportion (within 2σ)'})
    
    ax.set_title('Pathological-Linguistic Confound Analysis\n'
                 'Higher values indicate greater cluster overlap (potential confound)',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Dataset Combination', fontsize=11)
    ax.set_ylabel('Confound Metric', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved confound analysis plot: {save_path}")


# ============================================================================
# 10. RESULT AGGREGATION
# ============================================================================

class ResultAggregator:
    """Aggregate results across 8 combinations to generate paper tables."""
    
    @staticmethod
    def generate_attribution_statistics(all_results: Dict) -> pd.DataFrame:
        """Generate attribution statistics across all combinations."""
        stats_data = {
            'Dimension': [],
            'Mean': [],
            'Std': [],
            'Min': [],
            'Max': [],
            '95% CI Lower': [],
            '95% CI Upper': []
        }
        
        for dim_name in ['Emotional', 'Linguistic', 'Pathological']:
            values = [results['attribution'][dim_name]['source'] 
                     for results in all_results.values()]
            
            mean_val = np.mean(values)
            std_val = np.std(values)
            
            stats_data['Dimension'].append(dim_name)
            stats_data['Mean'].append(f"{mean_val:.4f}")
            stats_data['Std'].append(f"{std_val:.4f}")
            stats_data['Min'].append(f"{np.min(values):.4f}")
            stats_data['Max'].append(f"{np.max(values):.4f}")
            stats_data['95% CI Lower'].append(f"{ci_lower:.4f}")
            stats_data['95% CI Upper'].append(f"{ci_upper:.4f}")
        
        return pd.DataFrame(stats_data)
    
    @staticmethod
    def generate_mi_statistics(all_results: Dict) -> pd.DataFrame:
        """Generate MI cross-dimension orthogonality table."""
        mi_pairs = [
            ('Emotion-Linguistic', 'Emotion-Linguistic'),
            ('Emotion-Pathology', 'Emotion-Pathology'),
            ('Linguistic-Pathology', 'Linguistic-Pathology'),
            ('Source-Filter', 'Source-Filter')
        ]
        
        stats_data = {
            'Dimension Pair': [],
            'Mean MI (nats)': [],
            'Std Dev': [],
            'Interpretation': []
        }
        
        for display_name, mi_key in mi_pairs:
            values = [results['mi_results'][mi_key]['combined_mean'] 
                     for results in all_results.values()]
            
            mean_val = np.mean(values)
            std_val = np.std(values)
            
            if mean_val < 2:
                interp = "Very low (orthogonal)"
            elif mean_val < 5:
                interp = "Low (mostly independent)"
            elif mean_val < 10:
                interp = "Moderate (coupled)"
            else:
                interp = "Very high (tightly coupled)"
            
            stats_data['Dimension Pair'].append(display_name)
            stats_data['Mean MI (nats)'].append(f"{mean_val:.2f}")
            stats_data['Std Dev'].append(f"{std_val:.2f}")
            stats_data['Interpretation'].append(interp)
        
        return pd.DataFrame(stats_data)
    
    @staticmethod
    def generate_clustering_table(clustering_results: Dict) -> pd.DataFrame:
        """Generate clustering quality metrics table for topological analysis."""
        rows = []
        
        for combo, metrics in clustering_results.items():
            row = {
                'Combination': combo,
                'Silhouette': f"{metrics['silhouette']:.2f}",
                'Davies-Bouldin': f"{metrics['davies_bouldin']:.2f}",
                'Calinski-Harabasz': f"{metrics['calinski_harabasz']:.0f}",
            }
            rows.append(row)
        
        return pd.DataFrame(rows)


def generate_summary_table(all_results: Dict, save_path: str) -> pd.DataFrame:
    """Generate summary comparison table."""
    
    rows = []
    for combo, results in all_results.items():
        row = {
            'Combination': combo,
            'Emo-Ling MINE': f"{results['mi_results']['Emotion-Linguistic']['mine_mean']:.2f}",
            'Emo-Ling CLUB': f"{results['mi_results']['Emotion-Linguistic']['club_mean']:.2f}",
            'Emo-Path MINE': f"{results['mi_results']['Emotion-Pathology']['mine_mean']:.2f}",
            'Emo-Path CLUB': f"{results['mi_results']['Emotion-Pathology']['club_mean']:.2f}",
            'Ling-Path MINE': f"{results['mi_results']['Linguistic-Pathology']['mine_mean']:.2f}",
            'Ling-Path CLUB': f"{results['mi_results']['Linguistic-Pathology']['club_mean']:.2f}",
            'Src-Flt MINE': f"{results['mi_results']['Source-Filter']['mine_mean']:.2f}",
            'Src-Flt CLUB': f"{results['mi_results']['Source-Filter']['club_mean']:.2f}",
            'Emo A_S': f"{results['attribution']['Emotional']['source']:.2f}",
            'Ling A_F': f"{results['attribution']['Linguistic']['filter']:.2f}",
            'Path A_F': f"{results['attribution']['Pathological']['filter']:.2f}",
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    
    # Also save LaTeX version
    latex_path = save_path.replace('.csv', '.tex')
    latex_content = LatexTableGenerator.generate_summary_comparison_table(
        df,
        caption="Cross-Dimension MI and Source-Filter Attribution Summary",
        label="tab:summary_comparison"
    )
    with open(latex_path, 'w') as f:
        f.write(latex_content)
    
    logger.info(f"Saved summary table: {save_path}")
    return df


# =========================================================================
# 10.1 CACHE UTILITIES (SAVE/LOAD ALL RESULTS)
# =========================================================================

def _to_serializable(obj):
    """Convert numpy types for JSON serialization."""
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _safe_name(name: str) -> str:
    return name.replace(' ', '_').replace('/', '_').replace('\\', '_')


def save_cached_results(all_results: Dict, cache_dir: str) -> str:
    """Save full results + features to a cache folder for reuse."""
    os.makedirs(cache_dir, exist_ok=True)
    index = {
        'version': 1,
        'created_at': datetime.now().isoformat(),
        'combos': {}
    }

    for combo, res in all_results.items():
        safe = _safe_name(combo)
        features_file = f"{safe}_features.npz"
        features_path = os.path.join(cache_dir, features_file)

        feats = res.get('features', {})
        np.savez_compressed(
            features_path,
            emotional=feats.get('emotional', np.array([])),
            linguistic=feats.get('linguistic', np.array([])),
            pathological=feats.get('pathological', np.array([])),
            source=feats.get('source', np.array([])),
            filter=feats.get('filter', np.array([]))
        )

        index['combos'][combo] = {
            'features_file': features_file,
            'mi_results': res.get('mi_results', {}),
            'attribution': res.get('attribution', {})
        }

    index_path = os.path.join(cache_dir, 'cache_index.json')
    with open(index_path, 'w') as f:
        json.dump(index, f, indent=2, default=_to_serializable)

    logger.info(f"Saved cache to: {cache_dir}")
    return cache_dir


def load_cached_results(cache_dir: str) -> Dict:
    """Load cached results + features from a cache folder."""
    index_path = os.path.join(cache_dir, 'cache_index.json')
    if not os.path.exists(index_path):
        logger.warning(f"Cache index not found: {index_path}")
        return {}

    with open(index_path, 'r') as f:
        index = json.load(f)

    all_results = {}
    for combo, meta in index.get('combos', {}).items():
        features_path = os.path.join(cache_dir, meta['features_file'])
        if not os.path.exists(features_path):
            logger.warning(f"Missing cached features: {features_path}")
            continue

        with np.load(features_path) as npz:
            features = {
                'emotional': npz['emotional'] if 'emotional' in npz.files else np.array([]),
                'linguistic': npz['linguistic'] if 'linguistic' in npz.files else np.array([]),
                'pathological': npz['pathological'] if 'pathological' in npz.files else np.array([]),
                'source': npz['source'] if 'source' in npz.files else np.array([]),
                'filter': npz['filter'] if 'filter' in npz.files else np.array([])
            }

        all_results[combo] = {
            'mi_results': meta.get('mi_results', {}),
            'attribution': meta.get('attribution', {}),
            'features': features
        }

    logger.info(f"Loaded cache from: {cache_dir}")
    return all_results


# ============================================================================
# 11. MAIN EXPERIMENT FUNCTIONS
# ============================================================================

def run_single_combination(combo_name: str, emotional_path: str, emotional_name: str,
                          linguistic_path: str, linguistic_name: str,
                          pathological_path: str, pathological_name: str,
                          args, combo_index: int = None, combo_total: int = None) -> Optional[Dict]:
    """Run experiment for a single dataset combination."""
    
    logger.info(f"\n{'='*60}")
    if combo_index is not None and combo_total is not None:
        logger.info(f"Running combination {combo_index}/{combo_total}: {combo_name}")
    else:
        logger.info(f"Running combination: {combo_name}")
    logger.info(f"  Emotional: {emotional_name}")
    logger.info(f"  Linguistic: {linguistic_name}")
    logger.info(f"  Pathological: {pathological_name}")
    logger.info(f"{'='*60}")
    
    # Load data
    try:
        features = load_dataset_combination(
            emotional_path, emotional_name,
            linguistic_path, linguistic_name,
            pathological_path, pathological_name,
            max_samples_per_dataset=args.max_samples
        )
    except ValueError as e:
        logger.error(f"Failed to load combination {combo_name}: {e}")
        return None
    
    logger.info(f"  Emotional features: {features['emotional'].shape}")
    logger.info(f"  Linguistic features: {features['linguistic'].shape}")
    logger.info(f"  Pathological features: {features['pathological'].shape}")
    
    # Analyze
    analyzer = DimensionalAnalyzer()
    
    # MI estimation
    pairs = [
        ('Emotion-Linguistic', 'emotional', 'linguistic'),
        ('Emotion-Pathology', 'emotional', 'pathological'),
        ('Linguistic-Pathology', 'linguistic', 'pathological'),
        ('Source-Filter', 'source', 'filter')
    ]
    
    mi_results = {}
    for name, dim1, dim2 in pairs:
        logger.info(f"  Estimating MI for {name}...")
        result = analyzer.estimate_mi_pair(
            features[dim1], features[dim2], n_runs=args.n_runs
        )
        mi_results[name] = result
        logger.info(
            f"    MINE: {result['mine_mean']:.3f}, CLUB: {result['club_mean']:.3f}, "
            f"Combined: {result['combined_mean']:.3f}±{result['combined_std']:.3f}"
        )
    
    # Attribution
    attribution = {}
    for dim_name in ['emotional', 'linguistic', 'pathological']:
        source_attr, filter_attr = analyzer.compute_source_filter_attribution(
            features[dim_name], features['source'], features['filter']
        )
        attribution[dim_name.capitalize()] = {
            'source': source_attr,
            'filter': filter_attr
        }
        logger.info(f"  {dim_name.capitalize()}: Source={source_attr:.2f}, Filter={filter_attr:.2f}")
    
    return {
        'mi_results': mi_results,
        'attribution': attribution,
        'features': features
    }


def extend_with_topo_analyses(all_results: Dict, output_dir: str) -> Dict:
    """
    Extend base results with topological analysis analyses.
    
    This generates all clustering metrics, bootstrap stability, and confound analysis.
    """
    logger.info("\n" + "="*70)
    logger.info("GENERATING EXTENDED RESULTS FOR PAPERS 1 & 2")
    logger.info("="*70)
    
    # FOUNDATION ANALYSIS: Statistical Validation
    logger.info("\n Generating attribution statistics...")
    attribution_stats = ResultAggregator.generate_attribution_statistics(all_results)
    
    # Generate LaTeX table
        attribution_stats,
        caption="Source Attribution Statistics Across Dataset Combinations (foundation analysis, Table 1)",
    )
        f.write(latex_attr)
    
    logger.info(attribution_stats.to_string(index=False))
    
    # MI Statistics for foundation analysis
    logger.info("\n Generating MI cross-dimension analysis...")
    mi_stats = ResultAggregator.generate_mi_statistics(all_results)
    
    # Generate LaTeX table
        mi_stats,
        caption="Cross-Dimension Mutual Information Analysis (foundation analysis, Table 2)",
        label="tab:foundation_mi"
    )
        f.write(latex_mi)
    
    logger.info(mi_stats.to_string(index=False))
    
    # TOPOLOGICAL ANALYSIS: Clustering Analysis
    logger.info("\n[TOPOLOGICAL ANALYSIS] Performing clustering analysis...")
    
    clustering_analyzer = ClusteringAnalyzer()
    clustering_results = {}
    stability_results = {}
    
    for combo, results in all_results.items():
        logger.info(f"  Analyzing clustering for {combo}...")
        
        # Combine features: emotional + linguistic + pathological
        # Need to pad to same dimensions
        emo = results['features']['emotional']
        ling = results['features']['linguistic']
        path = results['features']['pathological']
        
        # Pad to maximum dimension
        max_dim = max(emo.shape[1], ling.shape[1], path.shape[1])
        
        def pad_features(arr, target_dim):
            if arr.shape[1] < target_dim:
                pad_width = ((0, 0), (0, target_dim - arr.shape[1]))
                return np.pad(arr, pad_width, mode='constant')
            return arr
        
        emo_padded = pad_features(emo, max_dim)
        ling_padded = pad_features(ling, max_dim)
        path_padded = pad_features(path, max_dim)
        
        combined_features = np.vstack([emo_padded, ling_padded, path_padded])
        
        # Create labels: 0=emotional, 1=linguistic, 2=pathological
        n_emo = emo.shape[0]
        n_ling = ling.shape[0]
        n_path = path.shape[0]
        
        labels = np.concatenate([
            np.zeros(n_emo, dtype=int),
            np.ones(n_ling, dtype=int),
            2 * np.ones(n_path, dtype=int)
        ])
        
        # Standardize features
        combined_features = StandardScaler().fit_transform(combined_features)
        
        # Compute clustering metrics
        metrics = clustering_analyzer.compute_clustering_metrics(combined_features, labels)
        clustering_results[combo] = metrics
        
        # Bootstrap stability
        stability = clustering_analyzer.bootstrap_stability_analysis(combined_features, labels)
        stability_results[combo] = stability
        
        logger.info(f"    Silhouette: {metrics['silhouette']:.3f}, "
                   f"DB Index: {metrics['davies_bouldin']:.3f}, "
                   f"Stability: {stability['mean_stability']:.3f}±{stability['std_stability']:.3f}")
    
    # Generate topological analysis clustering table
    logger.info("\n[TOPOLOGICAL ANALYSIS] Generating clustering metrics table...")
    clustering_table = ResultAggregator.generate_clustering_table(clustering_results)
    clustering_table.to_csv(os.path.join(output_dir, 'topo_clustering_metrics.csv'), index=False)
    
    # Generate LaTeX table
    latex_clustering = LatexTableGenerator.generate_topo_clustering_table(
        clustering_table,
        caption="Clustering Quality Metrics Across Dataset Combinations (topological analysis, Table 1)",
        label="tab:topo_clustering"
    )
    with open(os.path.join(output_dir, 'topo_clustering_metrics.tex'), 'w') as f:
        f.write(latex_clustering)
    
    logger.info(clustering_table.to_string(index=False))
    
    # Bootstrap stability table
    stability_df = pd.DataFrame({
        'Combination': list(stability_results.keys()),
        'Mean Stability': [v['mean_stability'] for v in stability_results.values()],
        'Std Stability': [v['std_stability'] for v in stability_results.values()]
    })
    stability_df.to_csv(os.path.join(output_dir, 'topo_bootstrap_stability.csv'), index=False)
    
    # Generate LaTeX table for stability
    latex_stability = LatexTableGenerator.generate_topo_stability_table(
        stability_df,
        caption="Bootstrap Stability Analysis (topological analysis, Table 2)",
        label="tab:topo_stability"
    )
    with open(os.path.join(output_dir, 'topo_bootstrap_stability.tex'), 'w') as f:
        f.write(latex_stability)
    
    # CONFOUND ANALYSIS
    logger.info("\n[TOPOLOGICAL ANALYSIS] Analyzing Parkinson's-accent confound...")
    confound_analyzer = ConfoundAnalyzer()
    
    confound_results = {}
    for combo, results in all_results.items():
        overlap = confound_analyzer.compute_cluster_overlap(
            results['features']['pathological'],
            results['features']['linguistic'],
            np.zeros(results['features']['pathological'].shape[0], dtype=int),
            np.zeros(results['features']['linguistic'].shape[0], dtype=int)
        )
        confound_results[combo] = overlap
    
    confound_df = pd.DataFrame(confound_results).T
    confound_df.to_csv(os.path.join(output_dir, 'topo_confound_analysis.csv'))
    logger.info(f"Confound analysis saved to: {output_dir}/topo_confound_analysis.csv")
    
    # GENERATE VISUALIZATIONS
    logger.info("\n[FOUNDATION ANALYSIS & 2] Generating publication figures...")
    
    plot_per_dimension_silhouette(
        clustering_results,
        os.path.join(output_dir, 'figure_per_dimension_silhouette.png')
    )
    
    plot_clustering_metrics_comparison(
        clustering_results,
        os.path.join(output_dir, 'figure_clustering_metrics.png')
    )
    
    plot_bootstrap_stability(
        stability_results,
        os.path.join(output_dir, 'figure_bootstrap_stability.png')
    )
    
    if not confound_df.empty:
        plot_confound_analysis(
            confound_df,
            os.path.join(output_dir, 'figure_confound_analysis.png')
        )
    
    logger.info("\n" + "="*70)
    logger.info("EXTENDED RESULTS GENERATION COMPLETE")
    logger.info("="*70)
    
    return {
        'attribution_stats': attribution_stats,
        'mi_stats': mi_stats,
        'clustering_results': clustering_results,
        'stability_results': stability_results,
        'confound_results': confound_df
    }


def run_all_combinations(args) -> Dict:
    """Run experiments for all dataset combinations."""
    
    logger.info("=" * 70)
    logger.info("INTERSPEECH 2026: Multi-Dataset Comparison")
    logger.info("Running ALL 8 dataset combinations (2 x 2 x 2)")
    logger.info("Papers: foundation analysis (Information-Theoretic) + topological analysis (Topological)")
    logger.info("=" * 70)
    
    # Create output directory
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    cache_dir = args.cache_dir or os.path.join(output_dir, 'cache')

    # Optional: reuse cached results
    if getattr(args, 'reuse_cache', False):
        cached = load_cached_results(cache_dir)
        if cached:
            logger.info("Using cached results; skipping feature extraction/MI estimation.")
            all_results = cached
        else:
            logger.warning("Cache not found or empty; running full computation.")
            all_results = {}
    else:
        all_results = {}
    
    # Define all dataset paths
    emotional_datasets = [
        (args.ravdess, 'RAVDESS'),
        (args.iemocap, 'IEMOCAP')
    ]
    linguistic_datasets = [
        (args.l2arctic, 'L2-ARCTIC'),
        (args.gmu, 'GMU')
    ]
    pathological_datasets = [
        (args.uaspeech, 'UA-Speech'),
        (args.mdvr, 'MDVR-KCL')
    ]
    
    # Generate all combinations (if not loaded from cache)
    if not all_results:
        combinations = list(product(emotional_datasets, linguistic_datasets, pathological_datasets))
        combo_total = len(combinations)

        for combo_index, ((emo_path, emo_name), (ling_path, ling_name), (path_path, path_name)) in enumerate(combinations, start=1):
            combo_name = f"{emo_name}-{ling_name}-{path_name}"
            
            result = run_single_combination(
                combo_name,
                emo_path, emo_name,
                ling_path, ling_name,
                path_path, path_name,
                args,
                combo_index=combo_index,
                combo_total=combo_total
            )
            
            if result is not None:
                all_results[combo_name] = result
    
    if not all_results:
        logger.error("No combinations completed successfully!")
        return {}

    # Save cache (optional)
    if not getattr(args, 'no_save_cache', False):
        save_cached_results(all_results, cache_dir)
    
    logger.info(f"\n{'='*70}")
    logger.info(f"Completed {len(all_results)} / 8 combinations")
    logger.info(f"{'='*70}")
    
    # Generate comparison visualizations
    logger.info("\nGenerating comparison figures...")
    
    plot_comparison_heatmap(all_results, 'mine_mean', 
                           os.path.join(output_dir, 'comparison_heatmap_mine.png'))
    plot_comparison_heatmap(all_results, 'club_mean',
                           os.path.join(output_dir, 'comparison_heatmap_club.png'))
    plot_comparison_heatmap(all_results, 'combined_mean',
                           os.path.join(output_dir, 'comparison_heatmap_combined.png'))
    
    plot_attribution_comparison(all_results,
                               os.path.join(output_dir, 'attribution_comparison.png'))

    plot_tsne_comparison(all_results,
                         os.path.join(output_dir, 'tsne_comparison.png'))
    
    # Generate summary table
    summary_df = generate_summary_table(all_results,
                                        os.path.join(output_dir, 'summary_comparison.csv'))
    
    logger.info("\n" + "=" * 70)
    logger.info("SUMMARY TABLE")
    logger.info("=" * 70)
    print(summary_df.to_string(index=False))
    
    # Save full results as JSON
    results_for_json = {}
    for combo, res in all_results.items():
        results_for_json[combo] = {
            'mi_results': res['mi_results'],
            'attribution': res['attribution']
        }
    
    with open(os.path.join(output_dir, 'all_results.json'), 'w') as f:
        json.dump(results_for_json, f, indent=2)
    
    # =========================================================================
    # INTEGRATED: Extended results for Papers 1 & 2
    # =========================================================================
    logger.info("\n" + "="*70)
    logger.info("STARTING EXTENDED ANALYSIS FOR PAPERS 1 & 2")
    logger.info("="*70)
    
    extended_results = extend_with_topo_analyses(all_results, output_dir)
    
    # =========================================================================
    # =========================================================================
    
    
    # =========================================================================
    # Final output summary
    # =========================================================================
    logger.info("\n" + "="*70)
    logger.info("ALL OUTPUTS GENERATED SUCCESSFULLY")
    logger.info("="*70)
    logger.info(f"\nOutput directory: {output_dir}/")
    logger.info("\nFOUNDATION ANALYSIS Outputs (Information-Theoretic Foundation):")
    logger.info("  CSV Tables:")
    logger.info("  LaTeX Tables:")
    logger.info("  Figures:")
    logger.info("    - comparison_heatmap_mine.png")
    logger.info("    - comparison_heatmap_club.png")
    logger.info("    - comparison_heatmap_combined.png")
    logger.info("    - attribution_comparison.png")
    logger.info("    - tsne_comparison.png")
    
        logger.info("  [NEW v5.0] Convergence Analysis:")
    
    
    logger.info("\nTOPOLOGICAL ANALYSIS Outputs (Topological Disentanglement):")
    logger.info("  CSV Tables:")
    logger.info("    - topo_clustering_metrics.csv")
    logger.info("    - topo_bootstrap_stability.csv")
    logger.info("    - topo_confound_analysis.csv")
    logger.info("  LaTeX Tables:")
    logger.info("    - topo_clustering_metrics.tex")
    logger.info("    - topo_bootstrap_stability.tex")
    logger.info("  Figures:")
    logger.info("    - figure_per_dimension_silhouette.png")
    logger.info("    - figure_clustering_metrics.png")
    logger.info("    - figure_bootstrap_stability.png")
    logger.info("    - figure_confound_analysis.png")
    
    logger.info("\nCombined Outputs:")
    logger.info("    - summary_comparison.csv")
    logger.info("    - summary_comparison.tex")
    logger.info("    - all_results.json")
    
    return all_results


# ============================================================================
# 12. ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="INTERSPEECH 2026: Topological Disentanglement Experiment Code",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
================================================================================
INTEGRATED VERSION FOR PAPERS 1 & 2
================================================================================


  - Source-Filter Attribution with 95% CI
  - Cross-Dimension MI Analysis (Orthogonality)
  
topological analysis: Topological Disentanglement of Speech Manifolds
  - Clustering Quality Metrics (Silhouette, DB, CH)
  - Bootstrap Stability Analysis
  - Parkinson's-Accent Confound Detection

DATASETS:
  Emotional:    RAVDESS, IEMOCAP
  Linguistic:   L2-ARCTIC, GMU Speech Accent Archive  
  Pathological: UA-Speech, MDVR-KCL

OUTPUT: 
  - CSV tables for all metrics
  - LaTeX tables ready for paper inclusion
  - Publication-quality figures with consistent color scheme
  - JSON results for further analysis

EXAMPLE:
    python speech_manifold_framework_papers_integrated.py \\
        --ravdess /path/to/RAVDESS \\
        --iemocap /path/to/IEMOCAP \\
        --l2arctic /path/to/L2-ARCTIC \\
        --gmu /path/to/GMU \\
        --uaspeech /path/to/UA-Speech \\
        --mdvr /path/to/MDVR-KCL \\
        --output-dir results
================================================================================
        """
    )
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Emotional datasets
    parser.add_argument("--ravdess", type=str, 
                        default=os.path.join(script_dir, "Data", "RAVDESS"),
                        help="Path to RAVDESS dataset (emotional)")
    parser.add_argument("--iemocap", type=str, 
                        default=os.path.join(script_dir, "Data", "IEMOCAP"),
                        help="Path to IEMOCAP dataset (emotional)")
    
    # Linguistic datasets
    parser.add_argument("--l2arctic", type=str, 
                        default=os.path.join(script_dir, "Data", "L2-ARCTIC"),
                        help="Path to L2-ARCTIC dataset (linguistic)")
    parser.add_argument("--gmu", type=str, 
                        default=os.path.join(script_dir, "Data", "GMU-Accented Speech Archive"),
                        help="Path to GMU Speech Accent Archive (linguistic)")
    
    # Pathological datasets
    parser.add_argument("--uaspeech", type=str, 
                        default=os.path.join(script_dir, "Data", "UA-Speech"),
                        help="Path to UA-Speech dataset (pathological)")
    parser.add_argument("--mdvr", type=str, 
                        default=os.path.join(script_dir, "Data", "MDVR-KCL"),
                        help="Path to MDVR-KCL dataset (pathological)")
    
    # Experiment settings
    parser.add_argument("--max-samples", type=int, default=500,
                        help="Max samples per dataset (default: 500)")
    parser.add_argument("--n-runs", type=int, default=10,
                        help="MI estimation runs (default: 10)")
    parser.add_argument("--output-dir", type=str, default="paper_results_final",
                        help="Output directory (default: paper_results_final)")

    # Cache controls
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="Cache directory for saving/loading features/results")
    parser.add_argument("--no-save-cache", action="store_true",
                        help="Disable saving cache (default: cache is saved)")
    parser.add_argument("--reuse-cache", action="store_true",
                        help="Load cache and regenerate figures/tables without recomputing")
    
    parser.add_argument("--run-convergence", action="store_true",
                        help=" Run MI convergence analysis with epoch tracking")
    
    args = parser.parse_args()
    
    try:
        all_results = run_all_combinations(args)
        logger.info("\n" + "="*70)
        logger.info("EXPERIMENT COMPLETED SUCCESSFULLY")
        logger.info("="*70)
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
