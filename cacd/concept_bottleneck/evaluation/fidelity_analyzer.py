"""
Fidelity Analyzer for Concept Bottleneck Model.

This module provides comprehensive fidelity analysis between the surrogate
decoder and the frozen LSTM model, including:
- Global fidelity (overall NSE)
- Local fidelity (per-basin NSE)
- Temporal fidelity (per-season/month NSE)
- Visualization and reporting

Author: Eli Levinkopf
Date: December 2025
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json

from ..training.training_utils import calculate_nse, calculate_rmse, calculate_climatology_nse

logger = logging.getLogger(__name__)


class FidelityAnalyzer:
    """
    Analyze fidelity between surrogate decoder and LSTM predictions.
    
    Fidelity measures how well the interpretable CBM surrogate approximates
    the original LSTM behavior. High fidelity means the concepts capture
    most of the LSTM's predictive power.
    
    Fidelity NSE = 1 - (sum(y_lstm - y_surrogate)^2) / (sum(y_lstm - mean(y_lstm))^2)
    
    Attributes:
        y_lstm: LSTM predictions (ground truth for fidelity)
        y_surrogate: Surrogate decoder predictions
        basin_ids: Basin identifiers for each sample
        dates: Dates for each sample (optional, for temporal analysis)
    """
    
    def __init__(
        self,
        y_lstm: np.ndarray,
        y_surrogate: np.ndarray,
        basin_ids: np.ndarray,
        basin_population_var: Optional[Dict[str, float]] = None,
        dates: Optional[np.ndarray] = None,
        min_samples_per_basin: int = 10
    ):
        """
        Initialize FidelityAnalyzer.
        
        Args:
            y_lstm: LSTM predictions (N,) - these are the "truth" for fidelity
            y_surrogate: Surrogate decoder predictions (N,)
            basin_ids: Basin identifiers (N,) - string or numeric
            basin_population_var: Pre-computed population variance per basin (basin_id -> variance).
                                  If provided, climatology NSE will be used for local fidelity.
            dates: Dates for each sample (N,) - for temporal analysis
            min_samples_per_basin: Minimum samples required for per-basin analysis
        """
        # Ensure 1D arrays
        self.y_lstm = np.asarray(y_lstm).flatten()
        self.y_surrogate = np.asarray(y_surrogate).flatten()
        self.basin_ids = np.asarray(basin_ids).flatten()
        self.basin_population_var = basin_population_var or {}
        self.dates = np.asarray(dates).flatten() if dates is not None else None
        self.min_samples_per_basin = min_samples_per_basin
        
        # Validate shapes
        n_samples = len(self.y_lstm)
        if len(self.y_surrogate) != n_samples:
            raise ValueError(
                f"y_lstm and y_surrogate must have same length. "
                f"Got {n_samples} and {len(self.y_surrogate)}"
            )
        if len(self.basin_ids) != n_samples:
            raise ValueError(
                f"basin_ids must have same length as predictions. "
                f"Got {len(self.basin_ids)} and {n_samples}"
            )
        
        # Cache for computed results
        self._global_metrics = None
        self._local_metrics = None
        self._temporal_metrics = None
        
        logger.info(f"FidelityAnalyzer initialized with {n_samples:,} samples")
        logger.info(f"  Unique basins: {len(np.unique(self.basin_ids))}")
    
    def calculate_global_fidelity(self) -> Dict[str, float]:
        """
        Calculate global (aggregate) fidelity metrics.
        
        Returns:
            Dictionary with global metrics:
                - fidelity_nse: Nash-Sutcliffe Efficiency
                - fidelity_rmse: Root Mean Squared Error
                - fidelity_mae: Mean Absolute Error
                - fidelity_r2: Coefficient of Determination
                - fidelity_bias: Mean bias (surrogate - lstm)
        """
        if self._global_metrics is not None:
            return self._global_metrics
        
        # Remove NaN values
        valid_mask = ~(np.isnan(self.y_lstm) | np.isnan(self.y_surrogate))
        y_lstm_valid = self.y_lstm[valid_mask]
        y_surr_valid = self.y_surrogate[valid_mask]
        
        n_valid = len(y_lstm_valid)
        n_total = len(self.y_lstm)
        
        if n_valid < n_total:
            logger.warning(f"Removed {n_total - n_valid} NaN samples for global fidelity")
        
        # Calculate metrics
        nse = calculate_nse(y_lstm_valid, y_surr_valid)
        rmse = calculate_rmse(y_lstm_valid, y_surr_valid)
        mae = np.mean(np.abs(y_lstm_valid - y_surr_valid))
        
        # R² (same as NSE for this formulation)
        ss_res = np.sum((y_lstm_valid - y_surr_valid) ** 2)
        ss_tot = np.sum((y_lstm_valid - np.mean(y_lstm_valid)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else float('-inf')
        
        # Bias
        bias = np.mean(y_surr_valid - y_lstm_valid)
        
        self._global_metrics = {
            'fidelity_nse': float(nse),
            'fidelity_rmse': float(rmse),
            'fidelity_mae': float(mae),
            'fidelity_r2': float(r2),
            'fidelity_bias': float(bias),
            'n_samples': int(n_valid),
            'n_samples_excluded': int(n_total - n_valid)
        }
        
        logger.info(f"Global Fidelity NSE: {nse:.4f}")
        
        return self._global_metrics
    
    def calculate_local_fidelity(self) -> Dict[str, Dict[str, float]]:
        """
        Calculate per-basin (local) fidelity metrics.
        
        Returns:
            Dictionary mapping basin_id -> metrics dict with:
                - nse: Nash-Sutcliffe Efficiency
                - rmse: Root Mean Squared Error
                - n_samples: Number of samples for this basin
        """
        if self._local_metrics is not None:
            return self._local_metrics
        
        unique_basins = np.unique(self.basin_ids)
        basin_metrics = {}
        skipped_basins = []
        
        for basin_id in unique_basins:
            # Convert basin_id to string for consistent keys
            basin_key = str(basin_id)
            
            # Get samples for this basin
            mask = self.basin_ids == basin_id
            y_lstm_basin = self.y_lstm[mask]
            y_surr_basin = self.y_surrogate[mask]
            
            # Remove NaN values
            valid_mask = ~(np.isnan(y_lstm_basin) | np.isnan(y_surr_basin))
            y_lstm_valid = y_lstm_basin[valid_mask]
            y_surr_valid = y_surr_basin[valid_mask]
            
            n_samples = len(y_lstm_valid)
            
            # Skip basins with too few samples
            if n_samples < self.min_samples_per_basin:
                skipped_basins.append((basin_key, n_samples))
                continue
            
            # Get population variance if available
            pop_var = self.basin_population_var.get(basin_key)
            
            # Calculate NSE using appropriate method
            if pop_var is not None and not np.isnan(pop_var):
                if pop_var == 0:
                    logger.warning(f"Basin {basin_key}: Population variance is zero, skipping NSE calculation")
                    nse = float('nan')
                else:
                    # Use climatology NSE with pre-computed population variance
                    nse = calculate_climatology_nse(y_lstm_valid, y_surr_valid, pop_var)
            else:
                nse = calculate_nse(y_lstm_valid, y_surr_valid)
                if pop_var is None:
                    logger.warning(f"Basin {basin_key}: No population variance available, using traditional NSE")
            
            # Calculate other metrics
            rmse = calculate_rmse(y_lstm_valid, y_surr_valid)
            mae = np.mean(np.abs(y_lstm_valid - y_surr_valid))
            bias = np.mean(y_surr_valid - y_lstm_valid)
            
            basin_metrics[basin_key] = {
                'nse': float(nse),  # Climatology NSE (main metric)
                'rmse': float(rmse),
                'mae': float(mae),
                'bias': float(bias),
                'var_lstm': float(pop_var),
                'n_samples': int(n_samples)
            }
        
        if skipped_basins:
            logger.warning(
                f"Skipped {len(skipped_basins)} basins with < {self.min_samples_per_basin} samples"
            )
        
        self._local_metrics = basin_metrics
        
        logger.info(f"Calculated local fidelity for {len(basin_metrics)} basins")
        
        return self._local_metrics
    
    def get_local_fidelity_summary(
        self, 
        log_var_threshold: Optional[float] = None
    ) -> Dict[str, Union[float, int]]:
        """
        Get summary statistics for local (per-basin) fidelity.
        
        Args:
            log_var_threshold: If provided, only include basins with 
                               log10(var_lstm) > threshold (e.g., -1 for high-variance basins)
        
        Returns:
            Dictionary with summary statistics:
                - median_nse: Median basin NSE
                - mean_nse: Mean basin NSE
                - std_nse: Standard deviation of basin NSE
                - min_nse: Minimum basin NSE
                - max_nse: Maximum basin NSE
                - n_basins: Number of basins analyzed
                - n_basins_negative_nse: Basins with NSE < 0
                - pct_basins_negative_nse: Percentage of basins with NSE < 0
                - n_basins_good_nse: Basins with NSE >= 0.7
                - pct_basins_good_nse: Percentage of basins with NSE >= 0.7
                - n_basins_excellent_nse: Basins with NSE >= 0.9
                - pct_basins_excellent_nse: Percentage of basins with NSE >= 0.9
        """
        local_metrics = self.calculate_local_fidelity()
        
        if not local_metrics:
            logger.warning("No basins have sufficient samples for local fidelity")
            return {}
        
        # Extract NSE and variance values
        nse_values = np.array([m['nse'] for m in local_metrics.values()])
        var_values = np.array([m['var_lstm'] for m in local_metrics.values()])
        log_var = np.log10(np.maximum(var_values, 1e-10))
        
        # Apply variance filter if specified
        if log_var_threshold is not None:
            mask = log_var > log_var_threshold
            nse_values = nse_values[mask]
            if len(nse_values) == 0:
                logger.warning(f"No basins with log10(var) > {log_var_threshold}")
                return {}
        
        n_basins = len(nse_values)
        
        # Calculate summary stats
        summary = {
            'median_nse': float(np.median(nse_values)),
            'mean_nse': float(np.mean(nse_values)),
            'std_nse': float(np.std(nse_values)),
            'min_nse': float(np.min(nse_values)),
            'max_nse': float(np.max(nse_values)),
            'q25_nse': float(np.percentile(nse_values, 25)),
            'q75_nse': float(np.percentile(nse_values, 75)),
            'n_basins': int(n_basins),
            
            # Negative NSE (poor fidelity)
            'n_basins_negative_nse': int(np.sum(nse_values < 0)),
            'pct_basins_negative_nse': float(np.mean(nse_values < 0) * 100),
            
            # Good fidelity (NSE >= 0.7)
            'n_basins_good_nse': int(np.sum(nse_values >= 0.7)),
            'pct_basins_good_nse': float(np.mean(nse_values >= 0.7) * 100),
            
            # Excellent fidelity (NSE >= 0.9)
            'n_basins_excellent_nse': int(np.sum(nse_values >= 0.9)),
            'pct_basins_excellent_nse': float(np.mean(nse_values >= 0.9) * 100),
        }
        
        # Add threshold info if used
        if log_var_threshold is not None:
            summary['log_var_threshold'] = float(log_var_threshold)
        
        return summary
    
    def plot_local_fidelity_histogram(
        self,
        save_path: Optional[Path] = None,
        figsize: Tuple[int, int] = (10, 6),
        bins: int = 50,
        nse_min: float = -1.0,
        nse_max: float = 1.0,
        log_var_threshold: Optional[float] = None,
        title_suffix: str = ""
    ) -> plt.Figure:
        """
        Plot histogram of per-basin NSE values.
        
        Args:
            save_path: Path to save figure (optional)
            figsize: Figure size (width, height)
            bins: Number of histogram bins (default: 50)
            nse_min: Minimum NSE to display (default: -1.0)
            nse_max: Maximum NSE to display (default: 1.0)
            log_var_threshold: If provided, only include basins with log10(var) > threshold
            title_suffix: Additional text for title
            
        Returns:
            Matplotlib figure
        """
        local_metrics = self.calculate_local_fidelity()
        summary = self.get_local_fidelity_summary(log_var_threshold=log_var_threshold)
        
        # Extract values
        nse_values_all = np.array([m['nse'] for m in local_metrics.values()])
        var_values_all = np.array([m['var_lstm'] for m in local_metrics.values()])
        log_var_all = np.log10(np.maximum(var_values_all, 1e-10))
        
        # Apply variance filter if specified
        if log_var_threshold is not None:
            var_mask = log_var_all > log_var_threshold
            nse_values_all = nse_values_all[var_mask]
        
        n_total = len(nse_values_all)
        
        # Clip to display range and count excluded
        nse_values = nse_values_all[(nse_values_all >= nse_min) & (nse_values_all <= nse_max)]
        n_excluded = n_total - len(nse_values)
        n_below = np.sum(nse_values_all < nse_min)
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot histogram with fixed range
        n, bins_edges, patches = ax.hist(
            nse_values, 
            bins=bins, 
            range=(nse_min, nse_max),
            edgecolor='black',
            alpha=0.7,
            color='steelblue'
        )
        
        # Color bars by NSE value
        for i, patch in enumerate(patches):
            bin_center = (bins_edges[i] + bins_edges[i+1]) / 2
            if bin_center < 0:
                patch.set_facecolor('indianred')
            elif bin_center >= 0.9:
                patch.set_facecolor('forestgreen')
            elif bin_center >= 0.7:
                patch.set_facecolor('lightgreen')
            else:
                patch.set_facecolor('steelblue')
        
        # Add vertical lines for key statistics (only if within range)
        median_nse = summary['median_nse']
        
        if nse_min <= median_nse <= nse_max:
            ax.axvline(
                median_nse, 
                color='darkred', 
                linestyle='--', 
                linewidth=2,
                label=f"Median: {median_nse:.3f}"
            )
        else:
            ax.plot([], [], color='darkred', linestyle='--', linewidth=2,
                    label=f"Median: {median_nse:.3f} (outside range)")
        
        ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        
        # Labels and title
        ax.set_xlabel('Basin NSE (Fidelity)', fontsize=12)
        ax.set_ylabel('Number of Basins', fontsize=12)
        
        # Build title with info
        if log_var_threshold is not None:
            title_lines = [f"Local Fidelity - High Variance Basins (Log(Var) > {log_var_threshold})"]
        else:
            title_lines = [f"Local Fidelity Distribution (NSE range: [{nse_min}, {nse_max}])"]
        
        if title_suffix:
            title_lines[0] += f" {title_suffix}"
            
        title_lines.append(
            f"{summary['pct_basins_negative_nse']:.1f}% with NSE < 0"
        )
        
        ax.set_title('\n'.join(title_lines), fontsize=11)
        
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Set fixed x-axis limits
        ax.set_xlim(nse_min - 0.05, nse_max + 0.05)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved histogram to {save_path}")
        
        return fig
    
    def plot_variance_vs_nse(
        self,
        save_path: Optional[Path] = None,
        figsize: Tuple[int, int] = (10, 6),
        nse_min: Optional[float] = None,
        nse_max: Optional[float] = None,
        title_suffix: str = ""
    ) -> plt.Figure:
        """
        Scatter plot of Log10(var_lstm) vs NSE per basin.
        
        Hypothesis: "Wedge" shape - high variance basins tend to have higher NSE.
        This makes hydrological sense: basins with low variance in extreme flows
        are harder to model well relative to the baseline.
        
        Args:
            save_path: Path to save figure (optional)
            figsize: Figure size (width, height)
            nse_min: Minimum NSE for y-axis (None = auto)
            nse_max: Maximum NSE for y-axis (None = auto)
            title_suffix: Additional text for title (e.g., "- Full Range" or "- Zoomed")
            
        Returns:
            Matplotlib figure
        """
        local_metrics = self.calculate_local_fidelity()
        
        # Extract values
        basin_ids = list(local_metrics.keys())
        nse_values = np.array([local_metrics[b]['nse'] for b in basin_ids])
        var_values = np.array([local_metrics[b]['var_lstm'] for b in basin_ids])
        
        # Log10 transformation (handle var=0 edge case)
        log_var = np.log10(np.maximum(var_values, 1e-10))
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Color points by NSE value
        colors = np.where(nse_values < 0, 'indianred',
                         np.where(nse_values >= 0.9, 'forestgreen',
                                 np.where(nse_values >= 0.7, 'lightgreen', 'steelblue')))
        
        ax.scatter(log_var, nse_values, c=colors, alpha=0.6, s=30, edgecolors='black', linewidths=0.3)
        
        # Add reference lines
        ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5, label='NSE = 0')
        ax.axhline(0.7, color='green', linestyle=':', linewidth=1, alpha=0.5, label='NSE = 0.7')
        ax.axhline(0.9, color='darkgreen', linestyle=':', linewidth=1, alpha=0.5, label='NSE = 0.9')
        
        # Set y-axis limits if specified
        if nse_min is not None or nse_max is not None:
            current_min, current_max = ax.get_ylim()
            new_min = nse_min if nse_min is not None else current_min
            new_max = nse_max if nse_max is not None else current_max
            ax.set_ylim(new_min, new_max)
            
            # Count excluded points
            n_below = np.sum(nse_values < new_min) if nse_min is not None else 0
            n_above = np.sum(nse_values > new_max) if nse_max is not None else 0
            n_excluded = n_below + n_above
        else:
            n_excluded = 0
            n_below = 0
        
        # Labels and title
        ax.set_xlabel('Log(Variance) [Var(y_LSTM)]', fontsize=12)
        ax.set_ylabel('Basin NSE (Fidelity)', fontsize=12)
        
        title = f'Fidelity vs LSTM Prediction Variance'
        if title_suffix:
            title += f' {title_suffix}'
        ax.set_title(title, fontsize=11)
        
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved variance vs NSE plot to {save_path}")
        
        return fig
    
    def plot_local_fidelity_boxplot(
        self,
        save_path: Optional[Path] = None,
        figsize: Tuple[int, int] = (8, 6)
    ) -> plt.Figure:
        """
        Plot boxplot of per-basin NSE values.
        
        Args:
            save_path: Path to save figure (optional)
            figsize: Figure size (width, height)
            
        Returns:
            Matplotlib figure
        """
        local_metrics = self.calculate_local_fidelity()
        nse_values = np.array([m['nse'] for m in local_metrics.values()])
        
        fig, ax = plt.subplots(figsize=figsize)
        
        bp = ax.boxplot(
            nse_values, 
            vert=True, 
            patch_artist=True,
            boxprops=dict(facecolor='steelblue', alpha=0.7),
            medianprops=dict(color='darkred', linewidth=2),
            flierprops=dict(marker='o', markerfacecolor='gray', markersize=4)
        )
        
        # Add horizontal lines for thresholds
        ax.axhline(0, color='black', linestyle='-', linewidth=1, alpha=0.5, label='NSE = 0')
        ax.axhline(0.7, color='green', linestyle='--', linewidth=1, alpha=0.7, label='NSE = 0.7 (Good)')
        ax.axhline(0.9, color='darkgreen', linestyle='--', linewidth=1, alpha=0.7, label='NSE = 0.9 (Excellent)')
        
        ax.set_ylabel('Basin NSE (Fidelity)', fontsize=12)
        ax.set_title(f'Local Fidelity Distribution ({len(nse_values)} basins)', fontsize=12)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Remove x-axis tick
        ax.set_xticklabels([])
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved boxplot to {save_path}")
        
        return fig
    
    def get_worst_basins(self, n: int = 10) -> List[Tuple[str, Dict[str, float]]]:
        """
        Get basins with lowest fidelity.
        
        Args:
            n: Number of worst basins to return
            
        Returns:
            List of (basin_id, metrics) tuples sorted by NSE ascending
        """
        local_metrics = self.calculate_local_fidelity()
        sorted_basins = sorted(
            local_metrics.items(),
            key=lambda x: x[1]['nse']
        )
        return sorted_basins[:n]
    
    def get_best_basins(self, n: int = 10) -> List[Tuple[str, Dict[str, float]]]:
        """
        Get basins with highest fidelity.
        
        Args:
            n: Number of best basins to return
            
        Returns:
            List of (basin_id, metrics) tuples sorted by NSE descending
        """
        local_metrics = self.calculate_local_fidelity()
        sorted_basins = sorted(
            local_metrics.items(),
            key=lambda x: x[1]['nse'],
            reverse=True
        )
        return sorted_basins[:n]
    
    def _calculate_variance_threshold_comparison(
        self,
        local_metrics: Dict[str, Dict[str, float]],
        log_var_threshold: float = -1.0
    ) -> Optional[Dict]:
        """
        Calculate statistics for Active vs Inactive basins based on variance threshold.
        
        Splits basins by LogVar threshold and computes NSE/RMSE statistics for each group.
        Also extracts basin ID lists for each group.
        
        Args:
            local_metrics: Per-basin metrics from calculate_local_fidelity()
            log_var_threshold: Threshold for Log10(var_lstm), default -1.0
            
        Returns:
            Dictionary with 'active_basins' and 'inactive_basins' stats and basin lists, 
            or None if insufficient data
        """
        if not local_metrics:
            return None
        
        # Extract values and compute log variance
        active_nse, active_rmse = [], []
        inactive_nse, inactive_rmse = [], []
        high_variance_basin_ids = []
        low_variance_basin_ids = []
        
        for basin_id, metrics in local_metrics.items():
            var_lstm = metrics.get('var_lstm', 0)
            if var_lstm is None or np.isnan(var_lstm):
                continue
                
            log_var = np.log10(max(var_lstm, 1e-10))
            nse = metrics['nse']
            rmse = metrics['rmse']
            
            if log_var > log_var_threshold:
                # Active (high variance) basins
                active_nse.append(nse)
                active_rmse.append(rmse)
                high_variance_basin_ids.append(basin_id)
            else:
                # Inactive (low variance) basins
                inactive_nse.append(nse)
                inactive_rmse.append(rmse)
                low_variance_basin_ids.append(basin_id)
        
        # Convert to numpy arrays
        active_nse = np.array(active_nse)
        active_rmse = np.array(active_rmse)
        inactive_nse = np.array(inactive_nse)
        inactive_rmse = np.array(inactive_rmse)
        
        # Need at least some basins in each group
        if len(active_nse) == 0 or len(inactive_nse) == 0:
            logger.warning("Not enough basins in one of the groups for variance comparison")
            return {
                'active_basins': {
                    'n_basins': len(active_nse),
                    'median_nse': float(np.median(active_nse)) if len(active_nse) > 0 else float('nan'),
                    'median_rmse': float(np.median(active_rmse)) if len(active_rmse) > 0 else float('nan'),
                    'mean_rmse': float(np.mean(active_rmse)) if len(active_rmse) > 0 else float('nan'),
                },
                'inactive_basins': {
                    'n_basins': len(inactive_nse),
                    'median_nse': float(np.median(inactive_nse)) if len(inactive_nse) > 0 else float('nan'),
                    'median_rmse': float(np.median(inactive_rmse)) if len(inactive_rmse) > 0 else float('nan'),
                    'mean_rmse': float(np.mean(inactive_rmse)) if len(inactive_rmse) > 0 else float('nan'),
                },
                'basin_lists': {
                    'high_variance_basins': high_variance_basin_ids,
                    'low_variance_basins': low_variance_basin_ids,
                },
                'log_var_threshold': log_var_threshold
            }
        
        result = {
            'active_basins': {
                'n_basins': int(len(active_nse)),
                'median_nse': float(np.median(active_nse)),
                'mean_nse': float(np.mean(active_nse)),
                'median_rmse': float(np.median(active_rmse)),
                'mean_rmse': float(np.mean(active_rmse)),
                'min_rmse': float(np.min(active_rmse)),
                'max_rmse': float(np.max(active_rmse)),
            },
            'inactive_basins': {
                'n_basins': int(len(inactive_nse)),
                'median_nse': float(np.median(inactive_nse)),
                'mean_nse': float(np.mean(inactive_nse)),
                'median_rmse': float(np.median(inactive_rmse)),
                'mean_rmse': float(np.mean(inactive_rmse)),
                'min_rmse': float(np.min(inactive_rmse)),
                'max_rmse': float(np.max(inactive_rmse)),
            },
            'basin_lists': {
                'high_variance_basins': high_variance_basin_ids,
                'low_variance_basins': low_variance_basin_ids,
            },
            'log_var_threshold': log_var_threshold
        }
        
        return result
    
    def generate_report(
        self,
        output_dir: Path,
        save_plots: bool = True
    ) -> Dict:
        """
        Generate comprehensive fidelity report.
        
        Args:
            output_dir: Directory to save report files
            save_plots: Whether to save plots
            
        Returns:
            Dictionary with all fidelity metrics and paths to generated files
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Generating fidelity report in {output_dir}")
        
        # Calculate all metrics
        global_metrics = self.calculate_global_fidelity()
        local_metrics = self.calculate_local_fidelity()
        local_summary = self.get_local_fidelity_summary()
        
        # Get best/worst basins
        worst_basins = self.get_worst_basins()
        best_basins = self.get_best_basins()
        
        # Calculate high-variance summary (Log10(Var) > -1)
        high_var_summary = self.get_local_fidelity_summary(log_var_threshold=-1.0)
        
        # === VARIANCE THRESHOLD COMPARISON ===
        # Split basins by LogVar threshold and compare RMSE
        variance_comparison = self._calculate_variance_threshold_comparison(local_metrics)
        
        # Create report
        # Create report
        report = {
            'generated_at': datetime.now().isoformat(),
            'global_fidelity': global_metrics,
            'local_fidelity_summary': local_summary,
            'high_variance_fidelity_summary': high_var_summary,
            'variance_threshold_comparison': variance_comparison,
            'worst_10_basins': {bid: metrics for bid, metrics in worst_basins},
            'best_10_basins': {bid: metrics for bid, metrics in best_basins},
            'all_basin_metrics': local_metrics
        }
        
        # Save JSON report
        report_path = output_dir / 'fidelity_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        logger.info(f"Saved report to {report_path}")
        
        # Save plots
        if save_plots:
            # All basins histogram
            hist_path = output_dir / 'local_fidelity_histogram.png'
            self.plot_local_fidelity_histogram(save_path=hist_path)
            
            # High-variance basins histogram
            hist_highvar_path = output_dir / 'local_fidelity_histogram_high_variance.png'
            self.plot_local_fidelity_histogram(
                save_path=hist_highvar_path,
                log_var_threshold=-1.0
            )
            
            box_path = output_dir / 'local_fidelity_boxplot.png'
            # self.plot_local_fidelity_boxplot(save_path=box_path)
            
            # Plot A: Full range (shows outliers/reality check)
            var_nse_full_path = output_dir / 'variance_vs_nse.png'
            self.plot_variance_vs_nse(save_path=var_nse_full_path, title_suffix="- Full Range")
            
            # Plot B: Zoomed to [-1, 1] (shows performance detail)
            var_nse_zoomed_path = output_dir / 'variance_vs_nse_zoomed.png'
            self.plot_variance_vs_nse(
                save_path=var_nse_zoomed_path, 
                nse_min=-1.0, 
                nse_max=1.0,
                title_suffix="- Zoomed [-1, 1]"
            )
            
            plt.close('all')
        
        # Print summary
        print("\n" + "="*60)
        print("FIDELITY ANALYSIS REPORT")
        print("="*60)
        print(f"\nGlobal Fidelity (all samples):")
        print(f"  NSE:  {global_metrics['fidelity_nse']:.4f}")
        print(f"  RMSE: {global_metrics['fidelity_rmse']:.4f}")
        print(f"  MAE:  {global_metrics['fidelity_mae']:.4f}")
        print(f"  Bias: {global_metrics['fidelity_bias']:.4f}")
        
        print(f"\nLocal Fidelity (per-basin):")
        print(f"  Number of basins: {local_summary['n_basins']}")
        print(f"  Median NSE: {local_summary['median_nse']:.4f}")
        print(f"  Mean NSE:   {local_summary['mean_nse']:.4f}")
        print(f"  Std NSE:    {local_summary['std_nse']:.4f}")
        print(f"  Range: [{local_summary['min_nse']:.4f}, {local_summary['max_nse']:.4f}]")
        
        print(f"\nBasin Quality Distribution:")
        print(f"  Basins with NSE < 0:    {local_summary['n_basins_negative_nse']} ({local_summary['pct_basins_negative_nse']:.1f}%)")
        print(f"  Basins with NSE >= 0.7: {local_summary['n_basins_good_nse']} ({local_summary['pct_basins_good_nse']:.1f}%)")
        print(f"  Basins with NSE >= 0.9: {local_summary['n_basins_excellent_nse']} ({local_summary['pct_basins_excellent_nse']:.1f}%)")
        
        print(f"\n*** HIGH-VARIANCE BASINS (Log(Var) > -1) ***")
        print(f"  Number of basins: {high_var_summary['n_basins']}")
        print(f"  Median NSE: {high_var_summary['median_nse']:.4f}")
        print(f"  Mean NSE:   {high_var_summary['mean_nse']:.4f}")
        print(f"  Basins with NSE >= 0.7: {high_var_summary['n_basins_good_nse']} ({high_var_summary['pct_basins_good_nse']:.1f}%)")
        print(f"  Basins with NSE >= 0.9: {high_var_summary['n_basins_excellent_nse']} ({high_var_summary['pct_basins_excellent_nse']:.1f}%)")
        
        print(f"\nWorst 5 basins:")
        for bid, metrics in worst_basins[:5]:
            print(f"  {bid}: NSE={metrics['nse']:.4f} (n={metrics['n_samples']})")
        
        print(f"\nBest 5 basins:")
        for bid, metrics in best_basins[:5]:
            print(f"  {bid}: NSE={metrics['nse']:.4f} (n={metrics['n_samples']})")
        
        # Print variance threshold comparison
        print(f"\n" + "="*60)
        print("VARIANCE THRESHOLD COMPARISON")
        print("="*60)
        
        if variance_comparison:
            active = variance_comparison['active_basins']
            inactive = variance_comparison['inactive_basins']
            basin_lists = variance_comparison.get('basin_lists', {})
            
            print(f"\n  High-Variance Basins (LogVar > -1): n = {active['n_basins']}")
            print(f"    Median NSE:  {active['median_nse']:.4f}")
            print(f"    Median RMSE: {active['median_rmse']:.4f}")
            print(f"    Mean RMSE:   {active['mean_rmse']:.4f}")
            
            print(f"\n  Low-Variance Basins (LogVar <= -1): n = {inactive['n_basins']}")
            print(f"    Median NSE:  {inactive['median_nse']:.4f}")
            print(f"    Median RMSE: {inactive['median_rmse']:.4f}")
            print(f"    Mean RMSE:   {inactive['mean_rmse']:.4f}")
            
            print(f"\n  >>> RMSE Comparison:")
            print(f"      High-Variance Median RMSE: {active['median_rmse']:.4f}")
            print(f"      Low-Variance Median RMSE:  {inactive['median_rmse']:.4f}")
            
            # Print basin list info
            if basin_lists:
                high_var_basins = basin_lists.get('high_variance_basins', [])
                low_var_basins = basin_lists.get('low_variance_basins', [])
                
                print(f"\n  Basin Lists:")
                print(f"    High-variance basin IDs saved: {len(high_var_basins)}")
                if len(high_var_basins) > 0:
                    print(f"      Examples: {', '.join(high_var_basins[:5])}")
                
                print(f"    Low-variance basin IDs saved: {len(low_var_basins)}")
                if len(low_var_basins) > 0:
                    print(f"      Examples: {', '.join(low_var_basins[:5])}")
        else:
            print(f"\n  Unable to calculate variance comparison (insufficient data)")
        
        print("="*60)
        
        return report
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert per-basin metrics to pandas DataFrame.
        
        Returns:
            DataFrame with columns: basin_id, nse, rmse, mae, bias, n_samples
        """
        local_metrics = self.calculate_local_fidelity()
        
        records = []
        for basin_id, metrics in local_metrics.items():
            records.append({
                'basin_id': basin_id,
                **metrics
            })
        
        df = pd.DataFrame(records)
        df = df.sort_values('nse', ascending=False).reset_index(drop=True)
        
        return df
