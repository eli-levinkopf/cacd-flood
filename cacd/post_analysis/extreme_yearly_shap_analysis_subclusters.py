import argparse
import logging
import os
import numpy as np
import pandas as pd
import torch
from torch import Tensor
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from tqdm import tqdm

from cacd.explainability.BasinPreprocessor import BasinPreprocessor
from cacd.explainability.ShapAnalysis import SHAPAnalysis

torch.backends.cudnn.enabled = False

BACKGROUND_SIZE = 10000
BATCH_SIZE = 256

# Windowing schemes and statistics from ExtremeMedianShapAnalysis.py
LOG_TEMPORAL_WINDOWS = [
    (0, 2),     # W0: 0-2 days
    (3, 7),     # W1: 3-7 days
    (8, 14),    # W2: 8-14 days
    (15, 30),   # W3: 15-30 days
    (31, 60),   # W4: 31-60 days
    (61, 180),  # W5: 61-180 days
    (181, 364)  # W6: 181-364 days
]

ADVANCED_STATISTICS = ['sum', 'magnitude', 'peak_lag', 'concentration']

class SubClusterAssigner:
    """
    Helper class to assign new samples to sub-clusters using nearest centroid approach.
    Handles two parent clusters with different PCA dimensions.
    """
    
    def __init__(self, run_dir: Path, epoch: int, period: str):
        self.run_dir = run_dir
        self.epoch = epoch
        self.period = period
        
        # Cluster 1: k=3, pca=2
        self.cluster1_k = 3
        self.cluster1_pca_dim = 2
        self.cluster1_scaler = None
        self.cluster1_pca = None
        self.cluster1_centroids = None
        
        # Cluster 2: k=3, pca=3
        self.cluster2_k = 3
        self.cluster2_pca_dim = 3
        self.cluster2_scaler = None
        self.cluster2_pca = None
        self.cluster2_centroids = None
        
        self.feature_names = None
        
    def _load_subcluster_data(self, cluster_id: int) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Load sub-cluster data and assignments for a specific parent cluster."""
        
        # Construct paths based on cluster ID
        if cluster_id == 1:
            k = self.cluster1_k
            pca_dim = self.cluster1_pca_dim
        else:  # cluster_id == 2
            k = self.cluster2_k
            pca_dim = self.cluster2_pca_dim
            
        # Sub-cluster assignment file
        run_dir_path = Path(self.run_dir) if not isinstance(self.run_dir, Path) else self.run_dir
        cluster_file = (run_dir_path / self.period / f"model_epoch{self.epoch:03d}" / "shap" / 
                       "sample_level_cluster_analysis" / "kmeans" / "extreme" / "sub_clusters" /
                       f"cluster_{cluster_id}" / "sample_level_cluster_analysis" / "kmeans" / 
                       "extreme" / f"sample_cluster_assignments_k{k}_pca{pca_dim}.csv")
        
        if not cluster_file.exists():
            raise FileNotFoundError(f"Sub-cluster assignment file not found: {cluster_file}")
        
        cluster_df = pd.read_csv(cluster_file)
        
        # Load SHAP data for this sub-cluster - note the nested "shap" directory and filename suffix
        shap_data_path = (run_dir_path / self.period / f"model_epoch{self.epoch:03d}" / "shap" /
                         "sample_level_cluster_analysis" / "kmeans" / "extreme" / "sub_clusters" /
                         f"cluster_{cluster_id}" / "shap" / f"aggregated_shap_per_sample_extreme_log_temporal_advanced.p")
        
        if not shap_data_path.exists():
            raise FileNotFoundError(f"SHAP data file not found: {shap_data_path}")
        
        with open(shap_data_path, 'rb') as f:
            shap_data = pickle.load(f)
        
        # Extract SHAP vectors for samples in this cluster
        sample_indices = cluster_df['sample_index'].values
        shap_vectors = []
        
        for idx in sample_indices:
            if idx in shap_data['sample_shap']:
                shap_vectors.append(shap_data['sample_shap'][idx]['signed'])
        
        shap_vectors = np.vstack(shap_vectors) if shap_vectors else np.empty((0, len(shap_data['feature_names'])))
        self.feature_names = shap_data['feature_names']
        
        # Get cluster labels (convert to 0-based indexing)
        cluster_labels = cluster_df['cluster_label'].values[:len(shap_vectors)] - 1
        
        return shap_vectors, cluster_labels, cluster_df
    
    def _fit_cluster_pipeline(self, cluster_id: int, shap_vectors: np.ndarray) -> np.ndarray:
        """Fit the StandardScaler and PCA for a specific cluster."""
        
        if cluster_id == 1:
            # Fit Cluster 1 pipeline
            self.cluster1_scaler = StandardScaler()
            shap_scaled = self.cluster1_scaler.fit_transform(shap_vectors)
            
            self.cluster1_pca = PCA(n_components=self.cluster1_pca_dim)
            shap_pca = self.cluster1_pca.fit_transform(shap_scaled)
            
        else:  # cluster_id == 2
            # Fit Cluster 2 pipeline
            self.cluster2_scaler = StandardScaler()
            shap_scaled = self.cluster2_scaler.fit_transform(shap_vectors)
            
            self.cluster2_pca = PCA(n_components=self.cluster2_pca_dim)
            shap_pca = self.cluster2_pca.fit_transform(shap_scaled)
        
        return shap_pca
    
    def _calculate_centroids(self, cluster_id: int, shap_pca: np.ndarray, cluster_labels: np.ndarray):
        """Calculate sub-cluster centroids in PCA space."""
        
        if cluster_id == 1:
            k = self.cluster1_k
            pca_dim = self.cluster1_pca_dim
            self.cluster1_centroids = np.zeros((k, pca_dim))
            
            for sub_cluster_id in range(k):
                mask = cluster_labels == sub_cluster_id
                if np.any(mask):
                    self.cluster1_centroids[sub_cluster_id] = np.mean(shap_pca[mask], axis=0)
                    
        else:  # cluster_id == 2
            k = self.cluster2_k
            pca_dim = self.cluster2_pca_dim
            self.cluster2_centroids = np.zeros((k, pca_dim))
            
            for sub_cluster_id in range(k):
                mask = cluster_labels == sub_cluster_id
                if np.any(mask):
                    self.cluster2_centroids[sub_cluster_id] = np.mean(shap_pca[mask], axis=0)
        
        logging.info(f"Calculated centroids for Cluster {cluster_id}: {k} sub-clusters in {pca_dim}D PCA space")
    
    def setup(self) -> Dict[Tuple[str, pd.Timestamp], str]:
        """
        Initialize both sub-cluster assigners and create mapping.
        Returns mapping from (basin_id, date) to cluster assignment.
        """
        logging.info("Setting up sub-cluster assigners...")
        
        cluster_mapping = {}
        
        # Process Cluster 1 sub-clusters
        try:
            shap_vectors1, cluster_labels1, cluster_df1 = self._load_subcluster_data(1)
            if len(shap_vectors1) > 0:
                shap_pca1 = self._fit_cluster_pipeline(1, shap_vectors1)
                self._calculate_centroids(1, shap_pca1, cluster_labels1)
                
                # Add to mapping
                for _, row in cluster_df1.iterrows():
                    sample_idx = row['sample_index']
                    sub_cluster = row['cluster_label']
                    # Get basin_id and date from somewhere - need to load the original data
                    # For now, we'll handle this in the main class
                    cluster_mapping[sample_idx] = f"C1-{sub_cluster}"
                    
            logging.info(f"Loaded Cluster 1: {len(shap_vectors1)} samples")
        except Exception as e:
            logging.warning(f"Failed to load Cluster 1 sub-clusters: {e}")
        
        # Process Cluster 2 sub-clusters
        try:
            shap_vectors2, cluster_labels2, cluster_df2 = self._load_subcluster_data(2)
            if len(shap_vectors2) > 0:
                shap_pca2 = self._fit_cluster_pipeline(2, shap_vectors2)
                self._calculate_centroids(2, shap_pca2, cluster_labels2)
                
                # Add to mapping
                for _, row in cluster_df2.iterrows():
                    sample_idx = row['sample_index']
                    sub_cluster = row['cluster_label']
                    cluster_mapping[sample_idx] = f"C2-{sub_cluster}"
                    
            logging.info(f"Loaded Cluster 2: {len(shap_vectors2)} samples")
        except Exception as e:
            logging.warning(f"Failed to load Cluster 2 sub-clusters: {e}")
        
        logging.info("Sub-cluster assigners setup complete")
        return cluster_mapping
    
    def assign_best_fit(self, new_shap_vector: np.ndarray) -> Tuple[str, float]:
        """
        Assign a new sample to the best-fitting sub-cluster across both parent clusters.
        
        Returns:
            Tuple of (cluster_assignment, min_distance)
        """
        best_assignment = "UNASSIGNED"
        min_distance = float('inf')
        
        # Try Cluster 1 sub-clusters
        if self.cluster1_scaler is not None and self.cluster1_pca is not None and self.cluster1_centroids is not None:
            try:
                # Transform through Cluster 1 pipeline
                scaled1 = self.cluster1_scaler.transform(new_shap_vector.reshape(1, -1))
                pca1 = self.cluster1_pca.transform(scaled1)
                
                # Calculate distances to Cluster 1 centroids
                for i, centroid in enumerate(self.cluster1_centroids):
                    dist = np.linalg.norm(pca1[0] - centroid)
                    if dist < min_distance:
                        min_distance = dist
                        best_assignment = f"C1-{i+1}"
            except Exception as e:
                logging.debug(f"Error assigning to Cluster 1: {e}")
        
        # Try Cluster 2 sub-clusters
        if self.cluster2_scaler is not None and self.cluster2_pca is not None and self.cluster2_centroids is not None:
            try:
                # Transform through Cluster 2 pipeline
                scaled2 = self.cluster2_scaler.transform(new_shap_vector.reshape(1, -1))
                pca2 = self.cluster2_pca.transform(scaled2)
                
                # Calculate distances to Cluster 2 centroids
                for i, centroid in enumerate(self.cluster2_centroids):
                    dist = np.linalg.norm(pca2[0] - centroid)
                    if dist < min_distance:
                        min_distance = dist
                        best_assignment = f"C2-{i+1}"
            except Exception as e:
                logging.debug(f"Error assigning to Cluster 2: {e}")
        
        return best_assignment, min_distance

class ExtremeYearlySubClusterAnalysis(SHAPAnalysis):
    """
    Analyzes samples with highest predicted values per basin per hydrological year.
    Calculates their SHAP values and assigns them to pre-calculated sub-clusters.
    Works with dual sub-cluster structure (Cluster 1 and Cluster 2 sub-clusters).
    """
    
    def __init__(self, run_dir: Path, epoch: int, period: str = "train"):
        run_dir_str = str(run_dir) # For parent class compatibility
        
        # Initialize the parent class with a dummy num_samples (we'll override the sampling)
        super().__init__(run_dir_str, epoch, num_samples=100000, period=period, use_embedding=False)
        
        self.run_dir = Path(run_dir)
        
        self.basin_preprocessor = BasinPreprocessor(
            run_dir=run_dir_str,
            period=period,
        )
        self.valid_basin_ids, self.basin_thresholds = self.basin_preprocessor.get_or_create_preprocessed_data()
        self.valid_basin_ids = set(self.valid_basin_ids)
        
        self.inputs = None
        self.extreme_samples_df = None  # Cache for extreme samples to avoid duplicate computation
        
        # Extract scaling parameters for denormalization
        self._extract_scaling_parameters()
    
    def _extract_scaling_parameters(self):
        """Extract scaling parameters for denormalization."""
        # Get target variable name
        self.target_vars = self.model_analyzer.cfg.target_variables
        if len(self.target_vars) != 1:
            raise ValueError(f"Expected single target variable, got {self.target_vars}")
        self.target_var = self.target_vars[0]
        
        # Extract streamflow scaling parameters
        self.streamflow_center = None
        self.streamflow_scale = None
        
        if 'xarray_feature_center' in self.model_analyzer.scaler and 'xarray_feature_scale' in self.model_analyzer.scaler:
            center_dataset = self.model_analyzer.scaler['xarray_feature_center']
            scale_dataset = self.model_analyzer.scaler['xarray_feature_scale']
            
            if (hasattr(center_dataset, 'data_vars') and 
                hasattr(scale_dataset, 'data_vars') and
                self.target_var in center_dataset.data_vars and 
                self.target_var in scale_dataset.data_vars):
                
                self.streamflow_center = float(center_dataset.data_vars[self.target_var].values)
                self.streamflow_scale = float(scale_dataset.data_vars[self.target_var].values)
                
                logging.info(f"Extracted streamflow scaling: center={self.streamflow_center}, scale={self.streamflow_scale}")
            else:
                logging.warning("Could not find target variable in scaling datasets")
        else:
            logging.warning("No scaling datasets found in model_analyzer.scaler")
    
    def _denormalize_streamflow(self, normalized_values: np.ndarray) -> np.ndarray:
        """Denormalize streamflow values."""
        if self.streamflow_center is not None and self.streamflow_scale is not None:
            return (normalized_values * self.streamflow_scale) + self.streamflow_center
        else:
            logging.warning("No streamflow scaling parameters - returning normalized values")
            return normalized_values
        
    def get_hydrological_year(self, date: pd.Timestamp) -> int:
        """
        Get hydrological year for a given date.
        Hydrological year starts on October 1 and ends on September 30.
        """
        if date.month >= 10:
            return date.year + 1
        else:
            return date.year
    
    def generate_predictions_batch(self, x_d: np.ndarray, x_s: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """
        Generate model predictions for all samples using batch processing.
        """
        logging.info(f"Generating predictions for {len(x_d)} samples with batch size {batch_size}")
        
        model = self.model_analyzer.model
        model.eval()
        
        predictions = []
        n_samples = len(x_d)
        
        with torch.no_grad():
            for i in tqdm(range(0, n_samples, batch_size), desc="Generating predictions", unit="batch"):
                end_idx = min(i + batch_size, n_samples)
                
                # Convert batch to tensors
                batch_x_d = torch.from_numpy(x_d[i:end_idx]).float().to(self.model_analyzer.cfg.device)
                batch_x_s = torch.from_numpy(x_s[i:end_idx]).float().to(self.model_analyzer.cfg.device)
                
                # Generate predictions - create batch dictionary as expected by the model
                batch = {"x_d": batch_x_d, "x_s": batch_x_s}
                model_output = model(batch)
                batch_pred = model_output["y_hat"][:, -1, :]  # Get the last timestep prediction
                predictions.append(batch_pred.cpu().numpy().squeeze())
        
        predictions = np.concatenate(predictions)
        logging.info(f"Generated {len(predictions)} predictions")
        
        return predictions

    def extract_extreme_samples(self) -> pd.DataFrame:
        """
        Extract samples with highest predicted values per basin per hydrological year.
        Uses cache to avoid regenerating predictions if already computed.
        """
        # Return cached result if available
        if self.extreme_samples_df is not None:
            logging.info("Using cached extreme samples DataFrame")
            return self.extreme_samples_df
            
        logging.info("Extracting all samples with targets, dates, and generating predictions...")
        
        # Get all inputs including targets and dates
        if self.inputs is None:
            logging.info("Loading all input data...")
            self.inputs = self.model_analyzer.get_inputs(fetch_target=True, fetch_dates=True)
        x_d = self.inputs["x_d"]
        x_s = self.inputs["x_s"]
        y = self.inputs["y"].squeeze()
        dates = self.inputs["dates"]
        
        # Generate predictions for all samples
        predictions = self.generate_predictions_batch(x_d, x_s)
        
        # Denormalize both target and predicted values
        y_denormalized = self._denormalize_streamflow(y.squeeze())
        predictions_denormalized = self._denormalize_streamflow(predictions)
        
        logging.info(f"Denormalized target range: {y_denormalized.min():.3f} to {y_denormalized.max():.3f}")
        logging.info(f"Denormalized prediction range: {predictions_denormalized.min():.3f} to {predictions_denormalized.max():.3f}")
        
        # Get basin IDs from dataset lookup table
        lookup_table = self.model_analyzer.dataset.lookup_table
        basin_ids = np.array([lookup_table[i][0] for i in range(len(lookup_table))])
        
        df = pd.DataFrame({
            'sample_idx': np.arange(len(y)),
            'basin_id': basin_ids,
            'date': pd.to_datetime(dates),
            'target_value': y_denormalized,
            'predicted_value': predictions_denormalized
        })
        
        # Filter valid basins and non-NaN targets/predictions
        df = df[df['basin_id'].isin(self.valid_basin_ids)]
        df = df[~df['target_value'].isna()]
        df = df[~df['predicted_value'].isna()]
        
        df['hydrological_year'] = df['date'].apply(self.get_hydrological_year)
        
        logging.info(f"Total valid samples: {len(df)}")
        
        # Select extreme samples based on PREDICTED values
        extreme_samples = df.loc[df.groupby(['basin_id', 'hydrological_year'])['predicted_value'].idxmax()]
        extreme_samples = extreme_samples.reset_index(drop=True)
        
        logging.info(f"Found {len(extreme_samples)} extreme samples across basins and years")
        logging.info(f"Prediction range: {extreme_samples['predicted_value'].min():.3f} to {extreme_samples['predicted_value'].max():.3f}")
        logging.info(f"Target range: {extreme_samples['target_value'].min():.3f} to {extreme_samples['target_value'].max():.3f}")
        
        # Cache the result
        self.extreme_samples_df = extreme_samples
        
        return extreme_samples
    
    def _get_random_background(self, combined_inputs_tensor: Tensor) -> Tensor:
        """
        Random sampling of BACKGROUND_SIZE rows from combined_inputs_tensor.
        """
        background_dir = self.run_dir / self.period / f"model_epoch{self.epoch:03d}" / "shap"
        background_dir.mkdir(parents=True, exist_ok=True)
        
        idx_file = background_dir / f"background_extreme_indices_{BACKGROUND_SIZE//1000}k.npz"

        if idx_file.exists():
            logging.info(f"Loading background indices from {idx_file}")
            saved = np.load(idx_file)
            background_indices = saved["indices"]
        else:
            logging.info(f"Generating random background indices (size={BACKGROUND_SIZE})")
            n = combined_inputs_tensor.shape[0]
            if BACKGROUND_SIZE > n:
                logging.warning(f"Requested background size {BACKGROUND_SIZE} > available {n}, using {n}.")
            k = min(BACKGROUND_SIZE, n)
            background_indices = np.random.choice(n, size=k, replace=False)
            np.savez(idx_file, indices=background_indices)
            logging.info(f"Saved random background indices to {idx_file}")

        return combined_inputs_tensor[background_indices].clone().detach().requires_grad_(True)
    
    def load_and_sample_inputs(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Override the parent class method to extract extreme samples instead of random sampling.
        """
        # Extract extreme samples
        extreme_samples_df = self.extract_extreme_samples()
        sample_indices = extreme_samples_df['sample_idx'].values
        
        # Get all inputs
        if self.inputs is None:
            logging.info("Loading all input data...")
            self.inputs = self.model_analyzer.get_inputs(fetch_target=False, fetch_dates=False)
        
        all_x_d = self.inputs["x_d"]
        all_x_s = self.inputs["x_s"]
        
        # Extract the extreme samples
        final_x_d = all_x_d[sample_indices]
        final_x_s = all_x_s[sample_indices]
        
        logging.info(f"Selected {len(sample_indices)} extreme samples for SHAP analysis")
        
        return final_x_d, final_x_s, sample_indices
    
    def _compute_statistics(self, window_data: np.ndarray, window_length: int,
                          statistics: List[str]) -> Dict[str, np.ndarray]:
        """
        Compute requested statistics for a window of data.
        
        Args:
            window_data: Shape [n_samples, window_length, n_features]
            window_length: Number of time steps in the window
            statistics: List of statistics to compute
            
        Returns:
            Dictionary mapping statistic name to computed values [n_samples, n_features]
        """
        results = {}
        
        for stat in statistics:
            if stat == 'sum':
                # Signed sum (net influence)
                results['sum'] = np.sum(window_data, axis=1)
                
            elif stat == 'magnitude':
                # Magnitude sum (gross influence)
                results['magnitude'] = np.sum(np.abs(window_data), axis=1)
                
            elif stat == 'peak_lag':
                # Soft peak lag (temporal center of mass)
                # Normalize time indices to [0, 1] within window
                time_indices = np.arange(window_length).reshape(1, -1, 1) / (window_length - 1)
                
                # Weight by squared absolute SHAP values (p=2)
                weights = np.abs(window_data) ** 2
                weight_sum = np.sum(weights, axis=1) + 1e-9  # Avoid division by zero
                
                # Weighted average of time indices
                weighted_time = np.sum(time_indices * weights, axis=1)
                results['peak_lag'] = weighted_time / weight_sum
                
            elif stat == 'concentration':
                # Rescaled concentration index (based on HHI)
                abs_values = np.abs(window_data)
                total_influence = np.sum(abs_values, axis=1, keepdims=True) + 1e-9
                
                # Proportional importance at each time step
                proportions = abs_values / total_influence
                
                # Concentration index (sum of squared proportions)
                concentration = np.sum(proportions ** 2, axis=1)
                
                # Rescale to [0, 1] range
                min_concentration = 1.0 / window_length
                rescaled = (concentration - min_concentration) / (1.0 - min_concentration)
                results['concentration'] = np.clip(rescaled, 0, 1)  # Ensure [0, 1] range
                
        return results

    def apply_windowing_transformation(self, shap_values: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """
        Apply log-temporal windowing transformation with advanced statistics to raw SHAP values.
        Uses the same windowing scheme as the sub-cluster training for proper cluster assignment.
        """
        # Handle case where SHAP values have extra dimension
        if shap_values.ndim == 3:
            logging.info(f"SHAP values have 3 dimensions {shap_values.shape}, squeezing last dimension")
            shap_values = shap_values.squeeze(-1)
            
        logging.info(f"Processing SHAP values with shape: {shap_values.shape}")
        
        seq = self.seq_length
        n_dyn = len(self.dynamic_features)
        n_samples = shap_values.shape[0]
        
        # Extract dynamic features and reshape to time series format
        dyn_flat = shap_values[:, :seq * n_dyn]
        dyn_ts = dyn_flat.reshape(n_samples, seq, n_dyn)
        
        all_window_features = []
        feature_names = []
        
        # Apply log-temporal windows with advanced statistics
        for start_day, end_day in LOG_TEMPORAL_WINDOWS:
            # Convert days to indices (most recent day is at index seq-1)
            # Day 0 = today = index seq-1, Day 1 = yesterday = index seq-2, etc.
            start_idx = max(0, seq - end_day - 1)
            end_idx = seq - start_day
            
            window_data = dyn_ts[:, start_idx:end_idx, :]
            window_length = end_idx - start_idx
            
            window_stats = self._compute_statistics(window_data, window_length, ADVANCED_STATISTICS)
            
            # Create feature names and collect features
            window_label = f"{start_day}to{end_day}"
            
            for stat_name in ADVANCED_STATISTICS:
                if stat_name in window_stats:
                    stat_features = window_stats[stat_name]  # [n_samples, n_features]
                    all_window_features.append(stat_features)
                    
                    for feat in self.dynamic_features:
                        feature_names.append(f"{feat}_{window_label}_{stat_name}")
        
        if all_window_features:
            dyn_agg_all = np.concatenate(all_window_features, axis=1)
        else:
            dyn_agg_all = np.zeros((n_samples, 0))
        
        # Add static features (unchanged)
        stat_all = shap_values[:, seq * n_dyn:]
        stat_all = stat_all.reshape(n_samples, -1)
        
        windowed_shap = np.hstack([dyn_agg_all, stat_all])
        feature_names.extend(self.static_features)
        
        logging.info(f"Dynamic aggregated shape: {dyn_agg_all.shape}")
        logging.info(f"Static features shape: {stat_all.shape}")
        logging.info(f"Final windowed SHAP shape: {windowed_shap.shape}")
        logging.info(f"Expected dynamic features: {len(LOG_TEMPORAL_WINDOWS)} windows × {len(ADVANCED_STATISTICS)} stats × {len(self.dynamic_features)} vars = {len(LOG_TEMPORAL_WINDOWS) * len(ADVANCED_STATISTICS) * len(self.dynamic_features)}")
        
        return windowed_shap, feature_names
    
    def _load_cluster_csv_assignments(self, cluster_id: int, k: int, pca_dim: int) -> Dict[Tuple[str, pd.Timestamp], str]:
        """
        Helper function to load cluster assignments from CSV file.
        
        Args:
            cluster_id: Cluster identifier (1 or 2)
            k: Number of sub-clusters
            pca_dim: PCA dimension used
            
        Returns:
            Dictionary mapping (basin_id, date) to cluster assignment string
        """
        cluster_csv = (self.run_dir / self.period / f"model_epoch{self.epoch:03d}" / "shap" / 
                      "sample_level_cluster_analysis" / "kmeans" / "extreme" / "sub_clusters" /
                      f"cluster_{cluster_id}" / "sample_level_cluster_analysis" / "kmeans" / 
                      "extreme" / f"sample_cluster_assignments_k{k}_pca{pca_dim}.csv")
        
        assignments = {}
        
        if cluster_csv.exists():
            try:
                cluster_df = pd.read_csv(cluster_csv)
                for _, row in cluster_df.iterrows():
                    basin_id = row['basin_id']
                    date = pd.to_datetime(row['date'])
                    sub_cluster = row['cluster_label']
                    assignments[(basin_id, date)] = f"C{cluster_id}-{sub_cluster}"
                logging.info(f"Loaded {len(cluster_df)} Cluster {cluster_id} assignments from CSV")
            except Exception as e:
                logging.warning(f"Failed to load Cluster {cluster_id} CSV assignments: {e}")
        else:
            logging.warning(f"Cluster {cluster_id} CSV file not found: {cluster_csv}")
        
        return assignments
    
    def load_subcluster_assignments(self, extreme_samples_df: pd.DataFrame, 
                                   windowed_shap: np.ndarray) -> pd.DataFrame:
        """
        Load sub-cluster assignments for the extreme samples.
        Uses direct lookup from CSV files first, then best-fit assignment for new samples.
        
        This refactored version directly reads from CSV files which already contain
        basin_id and date, eliminating the need to load the parent .p file.
        """
        # Initialize sub-cluster assigner
        sub_cluster_assigner = SubClusterAssigner(
            run_dir=self.run_dir,
            epoch=self.epoch,
            period=self.period
        )
        
        # Setup sub-cluster pipelines (loads scalers, PCA, centroids)
        sample_idx_to_cluster = sub_cluster_assigner.setup()
        
        # Create basin_date_to_cluster mapping directly from CSV files
        basin_date_to_cluster = {}
        
        # Process Cluster 1 assignments (k=3, pca=2)
        cluster1_assignments = self._load_cluster_csv_assignments(cluster_id=1, k=3, pca_dim=2)
        basin_date_to_cluster.update(cluster1_assignments)
        
        # Process Cluster 2 assignments (k=3, pca=3)
        cluster2_assignments = self._load_cluster_csv_assignments(cluster_id=2, k=3, pca_dim=3)
        basin_date_to_cluster.update(cluster2_assignments)
        
        logging.info(f"Total basin-date mappings from CSV files: {len(basin_date_to_cluster)}")
        
        # First pass: direct lookup using basin_id and date
        extreme_samples_df['cluster_id'] = extreme_samples_df.apply(
            lambda row: basin_date_to_cluster.get((row['basin_id'], row['date']), None),
            axis=1
        )
        
        n_direct_assigned = extreme_samples_df['cluster_id'].notna().sum()
        n_unassigned = extreme_samples_df['cluster_id'].isna().sum()
        
        logging.info(f"Direct assignment from CSV: {n_direct_assigned}/{len(extreme_samples_df)} samples")
        
        # Second pass: best-fit assignment for unassigned samples
        if n_unassigned > 0:
            logging.info(f"Using best-fit assignment for {n_unassigned} unassigned samples...")
            
            unassigned_mask = extreme_samples_df['cluster_id'].isna()
            unassigned_indices = extreme_samples_df[unassigned_mask].index
            
            for idx in unassigned_indices:
                shap_vector = windowed_shap[idx]
                best_cluster, min_dist = sub_cluster_assigner.assign_best_fit(shap_vector)
                extreme_samples_df.loc[idx, 'cluster_id'] = best_cluster
                
                if idx % 100 == 0:
                    logging.debug(f"Assigned sample {idx} to {best_cluster} (distance: {min_dist:.3f})")
            
            n_final_assigned = (extreme_samples_df['cluster_id'] != "UNASSIGNED").sum()
            logging.info(f"Best-fit assignment: {n_final_assigned - n_direct_assigned} additional samples assigned")
        
        # Fill any remaining NaN values with "UNASSIGNED"
        extreme_samples_df['cluster_id'] = extreme_samples_df['cluster_id'].fillna("UNASSIGNED")
        
        n_total_assigned = (extreme_samples_df['cluster_id'] != "UNASSIGNED").sum()
        logging.info(f"Total assigned: {n_total_assigned}/{len(extreme_samples_df)} samples")
        
        return extreme_samples_df
    
    def run(self):
        """Main execution method."""
        
        # run_shap() will call load_and_sample_inputs() which calls extract_extreme_samples()
        # This will populate self.extreme_samples_df cache
        shap_values, inputs = self.run_shap()
        
        # Use the cached extreme_samples_df instead of calling extract_extreme_samples() again
        if self.extreme_samples_df is None:
            # This should not happen, but just in case
            logging.warning("extreme_samples_df not cached, extracting now...")
            extreme_samples_df = self.extract_extreme_samples()
        else:
            extreme_samples_df = self.extreme_samples_df
        
        # Apply windowing transformation
        windowed_shap, feature_names = self.apply_windowing_transformation(shap_values)
        
        # Load sub-cluster assignments
        extreme_samples_df = self.load_subcluster_assignments(extreme_samples_df, windowed_shap)
        
        # Prepare final DataFrame
        result_df = extreme_samples_df[['basin_id', 'date', 'hydrological_year', 
                                       'target_value', 'predicted_value', 'cluster_id']].copy()
        shap_df = pd.DataFrame(windowed_shap, columns=feature_names)
        result_df = pd.concat([result_df, shap_df], axis=1)
        
        # Save to sub_clusters directory
        output_path = (self.run_dir / self.period / f"model_epoch{self.epoch:03d}" / "shap" /
                      "sample_level_cluster_analysis" / "kmeans" / "extreme" / "sub_clusters" /
                      "extreme_yearly_shap_analysis.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        result_df.to_csv(output_path, index=False)
        logging.info(f"Results saved to: {output_path}")

        # Print summary statistics
        logging.info("\nSummary Statistics:")
        logging.info(f"Total samples: {len(result_df)}")
        logging.info(f"Unique basins: {result_df['basin_id'].nunique()}")
        logging.info(f"Hydrological year range: {result_df['hydrological_year'].min()} - {result_df['hydrological_year'].max()}")
        logging.info(f"Target value range: {result_df['target_value'].min():.3f} to {result_df['target_value'].max():.3f}")
        logging.info(f"Predicted value range: {result_df['predicted_value'].min():.3f} to {result_df['predicted_value'].max():.3f}")
        logging.info(f"Correlation between target and predicted: {result_df['target_value'].corr(result_df['predicted_value']):.3f}")
        
        # Sub-cluster distribution
        logging.info(f"\nSub-cluster distribution:")
        cluster_counts = result_df['cluster_id'].value_counts().sort_index()
        for cluster_id, count in cluster_counts.items():
            logging.info(f"  {cluster_id}: {count} samples ({100*count/len(result_df):.1f}%)")
        
        return result_df

def parse_args():
    """Parse command-line arguments for extreme yearly sub-cluster SHAP analysis."""
    parser = argparse.ArgumentParser(
        description="Analyze samples with highest predicted values per basin per hydrological year using sub-clusters"
    )
    
    parser.add_argument("--run_dir", type=str, required=True, help="Path to the run directory")
    parser.add_argument("--epoch", type=int, required=True, help="Epoch number to load the model")
    parser.add_argument("--period", type=str, default="train", choices=["train", "validation", "test"],
                        help="Period to analyze (default: train)")
    parser.add_argument("--log_level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
                        help="Logging level (default: INFO)")
    
    return parser.parse_args()

def main():
    """Main entry point."""
    args = parse_args()
    
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    analysis = ExtremeYearlySubClusterAnalysis(
        run_dir=Path(args.run_dir),
        epoch=args.epoch,
        period=args.period
    )
    
    analysis.run()

if __name__ == "__main__":
    main()
