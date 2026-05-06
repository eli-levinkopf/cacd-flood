import argparse
import logging
import os
import numpy as np
import pandas as pd
import torch
from torch import Tensor
from pathlib import Path
from typing import List, Tuple
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from tqdm import tqdm

from cacd.explainability.BasinPreprocessor import BasinPreprocessor
from cacd.explainability.ShapAnalysis import SHAPAnalysis

torch.backends.cudnn.enabled = False

BACKGROUND_SIZE = 10000
BATCH_SIZE = 256

class ClusterAssigner:
    """
    Helper class to assign new samples to existing clusters using nearest centroid approach.
    Reconstructs the clustering pipeline from saved results.
    """
    
    def __init__(self, run_dir: str, epoch: int, period: str, 
                 extreme_n_clusters: int, extreme_n_dim: int):
        self.run_dir = Path(run_dir)
        self.epoch = epoch
        self.period = period
        self.extreme_n_clusters = extreme_n_clusters
        self.extreme_n_dim = extreme_n_dim
        
        self.scaler = None
        self.pca = None
        self.cluster_centroids = None
        self.feature_names = None
        
    def _load_original_data(self):
        """Load original clustered SHAP data and cluster assignments."""
        # Load cluster assignments
        cluster_file = Path(self.run_dir) / self.period / f"model_epoch{self.epoch:03d}" / "shap" / \
                      "sample_level_cluster_analysis" / "kmeans" / "extreme" / \
                      f"sample_cluster_assignments_k{self.extreme_n_clusters}_pca{self.extreme_n_dim}.csv"
        
        if not cluster_file.exists():
            raise FileNotFoundError(f"Cluster assignment file not found: {cluster_file}")
        
        cluster_df = pd.read_csv(cluster_file)
        
        # Load original SHAP data
        shap_data_path = Path(self.run_dir) / self.period / f"model_epoch{self.epoch:03d}" / "shap" / \
                        "aggregated_shap_per_sample_extreme.p"
        
        if not shap_data_path.exists():
            raise FileNotFoundError(f"Original SHAP data file not found: {shap_data_path}")
        
        with open(shap_data_path, 'rb') as f:
            shap_data = pickle.load(f)
        
        # Extract SHAP vectors and cluster labels
        sample_indices = sorted(shap_data['sample_shap'].keys())
        shap_vectors = np.vstack([shap_data['sample_shap'][idx]['signed'] for idx in sample_indices])
        self.feature_names = shap_data['feature_names']
        
        # Get corresponding cluster labels
        cluster_labels = cluster_df['cluster_label'].values - 1  # Convert to 0-based indexing
        
        return shap_vectors, cluster_labels
    
    def _fit_preprocessing_pipeline(self, shap_vectors):
        """Fit the StandardScaler and PCA on original data."""
        # Fit StandardScaler
        self.scaler = StandardScaler()
        shap_scaled = self.scaler.fit_transform(shap_vectors)
        
        # Fit PCA
        self.pca = PCA(n_components=self.extreme_n_dim)
        shap_pca = self.pca.fit_transform(shap_scaled)
        
        return shap_pca
    
    def _calculate_centroids(self, shap_pca, cluster_labels):
        """Calculate cluster centroids in PCA space."""
        self.cluster_centroids = np.zeros((self.extreme_n_clusters, self.extreme_n_dim))
        
        for cluster_id in range(self.extreme_n_clusters):
            cluster_mask = cluster_labels == cluster_id
            if np.any(cluster_mask):
                self.cluster_centroids[cluster_id] = np.mean(shap_pca[cluster_mask], axis=0)
        
        logging.info(f"Calculated centroids for {self.extreme_n_clusters} clusters in {self.extreme_n_dim}D PCA space")
    
    def setup(self):
        """Initialize the cluster assigner by loading data and fitting preprocessing pipeline."""
        logging.info("Setting up cluster assigner...")
        
        # Load original data
        shap_vectors, cluster_labels = self._load_original_data()
        
        # Fit preprocessing pipeline
        shap_pca = self._fit_preprocessing_pipeline(shap_vectors)
        
        # Calculate centroids
        self._calculate_centroids(shap_pca, cluster_labels)
        
        logging.info("Cluster assigner setup complete")
    
    def setup_with_data(self, shap_data: dict, cluster_df: pd.DataFrame):
        """Initialize the cluster assigner using pre-loaded data to avoid double loading."""
        logging.info("Setting up cluster assigner with pre-loaded data...")
        
        # Extract SHAP vectors and cluster labels from pre-loaded data
        sample_indices = sorted(shap_data['sample_shap'].keys())
        shap_vectors = np.vstack([shap_data['sample_shap'][idx]['signed'] for idx in sample_indices])
        self.feature_names = shap_data['feature_names']
        
        # Get corresponding cluster labels
        cluster_labels = cluster_df['cluster_label'].values - 1  # Convert to 0-based indexing
        
        # Fit preprocessing pipeline
        shap_pca = self._fit_preprocessing_pipeline(shap_vectors)
        
        # Calculate centroids
        self._calculate_centroids(shap_pca, cluster_labels)
        
        logging.info("Cluster assigner setup complete")
    
    def assign_clusters(self, new_shap_vectors: np.ndarray) -> np.ndarray:
        """
        Assign new samples to clusters using nearest centroid.
        
        Args:
            new_shap_vectors: Array of shape [n_samples, n_features] with windowed SHAP values
            
        Returns:
            Array of cluster assignments (1-based indexing to match original)
        """
        if self.scaler is None or self.pca is None or self.cluster_centroids is None:
            raise ValueError("ClusterAssigner not set up. Call setup() first.")
        
        # Transform new samples through the same pipeline
        new_scaled = self.scaler.transform(new_shap_vectors)
        new_pca = self.pca.transform(new_scaled)
        
        # Calculate distances to each centroid
        distances = np.zeros((len(new_pca), self.extreme_n_clusters))
        for i, centroid in enumerate(self.cluster_centroids):
            distances[:, i] = np.linalg.norm(new_pca - centroid, axis=1)
        
        # Assign to nearest cluster (convert back to 1-based indexing)
        cluster_assignments = np.argmin(distances, axis=1) + 1
        
        return cluster_assignments

class ExtremeYearlySHAPAnalysis(SHAPAnalysis):
    """
    Analyzes samples with highest predicted values per basin per hydrological year.
    Calculates their SHAP values and assigns them to pre-calculated clusters.
    Includes both target and predicted values in the output for comparison.
    """
    
    def __init__(self, run_dir: str, epoch: int, period: str = "train",
                 extreme_n_clusters: int = 5, extreme_n_dim: int = 48):
        self.extreme_n_clusters = extreme_n_clusters
        self.extreme_n_dim = extreme_n_dim
        
        # Initialize the parent class with a dummy num_samples (we'll override the sampling)
        super().__init__(run_dir, epoch, num_samples=100000, period=period, use_embedding=False)
        
        self.basin_preprocessor = BasinPreprocessor(
            run_dir=str(self.run_dir),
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
        
        Args:
            x_d: Dynamic features [n_samples, seq_length, n_dynamic]
            x_s: Static features [n_samples, n_static]
            batch_size: Batch size for processing
            
        Returns:
            Array of predictions [n_samples]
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
                batch_x_d = torch.from_numpy(x_d[i:end_idx]).float().to(self.model_analyzer.device)
                batch_x_s = torch.from_numpy(x_s[i:end_idx]).float().to(self.model_analyzer.device)
                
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
        
        Returns:
            DataFrame with columns: sample_idx, basin_id, date, hydrological_year, target_value, predicted_value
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
        x_d = self.inputs["x_d"]  # [n_samples, seq_length, n_dynamic]
        x_s = self.inputs["x_s"]  # [n_samples, n_static]
        y = self.inputs["y"].squeeze()      # [n_samples, 1]
        dates = self.inputs["dates"]  # [n_samples]
        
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
        
        # Select extreme samples based on PREDICTED values (not target values)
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
        If a .npz with saved indices exists, reuse it.

        Args:
            combined_inputs_tensor (Tensor): Combined input tensor of shape [n_samples, total_features]
        Returns:
            Tensor: A background tensor with gradients enabled
        """
        # Ensure the directory exists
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
                logging.warning(
                    f"Requested background size {BACKGROUND_SIZE} > available {n}, using {n}."
                )
            k = min(BACKGROUND_SIZE, n)
            background_indices = np.random.choice(n, size=k, replace=False)
            np.savez(idx_file, indices=background_indices)
            logging.info(f"Saved random background indices to {idx_file}")

        return combined_inputs_tensor[background_indices].clone().detach().requires_grad_(True)
    
    def load_and_sample_inputs(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Override the parent class method to extract extreme samples instead of random sampling.
        
        Returns:
            final_x_d: np.ndarray of shape [num_samples, seq_length, n_dynamic]
            final_x_s: np.ndarray of shape [num_samples, n_static]
            sample_indices: np.ndarray of shape [num_samples] containing the original indices of the selected samples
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
    
    def apply_windowing_transformation(self, shap_values: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """
        Apply windowing transformation to raw SHAP values.
        
        Args:
            shap_values: Raw SHAP values of shape [n_samples, total_features] or [n_samples, total_features, 1]
            
        Returns:
            Tuple of (windowed_shap, feature_names)
        """
        # Handle case where SHAP values have extra dimension (n_samples, features, 1)
        if shap_values.ndim == 3:
            logging.info(f"SHAP values have 3 dimensions {shap_values.shape}, squeezing last dimension")
            shap_values = shap_values.squeeze(-1)  # Remove the last dimension
            
        logging.info(f"Processing SHAP values with shape: {shap_values.shape}")
        
        seq = self.seq_length
        n_dyn = len(self.dynamic_features)
        
        # Apply windowing logic for dynamic features
        dyn_flat = shap_values[:, :seq * n_dyn]
        dyn_ts = dyn_flat.reshape(-1, seq, n_dyn)
        
        # Vectorized window sums
        w0 = dyn_ts[:, seq-7:seq, :].sum(axis=1)      # days 0-6
        w1 = dyn_ts[:, seq-31:seq-7, :].sum(axis=1)   # days 7-30
        w2 = dyn_ts[:, :seq-31, :].sum(axis=1)        # days 31+
        dyn_agg_all = np.concatenate([w0, w1, w2], axis=1)
        
        # Static features - handle potential shape issues
        stat_all = shap_values[:, seq * n_dyn:]
        if stat_all.ndim > 2:
            stat_all = stat_all.squeeze()
        # Ensure stat_all is 2D
        if stat_all.ndim == 1:
            stat_all = stat_all.reshape(-1, 1)
        
        logging.info(f"Dynamic aggregated shape: {dyn_agg_all.shape}")
        logging.info(f"Static features shape: {stat_all.shape}")
        
        # Combine
        windowed_shap = np.hstack([dyn_agg_all, stat_all])
        
        logging.info(f"Final windowed SHAP shape: {windowed_shap.shape}")
        
        # Generate feature names
        labels = ["0to6", "7to30", "31to364"]
        dyn_names = [f"{feat}_{lbl}" for lbl in labels for feat in self.dynamic_features]
        feature_names = dyn_names + self.static_features
        
        return windowed_shap, feature_names
    
    def load_cluster_assignments(self, extreme_samples_df: pd.DataFrame, windowed_shap: np.ndarray) -> pd.DataFrame:
        """
        Load cluster assignments for the extreme samples.
        Uses direct lookup first, then nearest centroid assignment for new samples.
        
        Args:
            extreme_samples_df: DataFrame with extreme samples
            windowed_shap: Windowed SHAP values for the extreme samples
            
        Returns:
            DataFrame with cluster assignments added
        """
        # Path to cluster assignments
        cluster_file = self.run_dir / self.period / f"model_epoch{self.epoch:03d}" / "shap" / \
                      "sample_level_cluster_analysis" / "kmeans" / "extreme" / \
                      f"sample_cluster_assignments_k{self.extreme_n_clusters}_pca{self.extreme_n_dim}.csv"
        
        if not cluster_file.exists():
            logging.warning(f"Cluster assignment file not found: {cluster_file}")
            extreme_samples_df['cluster_id'] = -1
            return extreme_samples_df
        
        # Load cluster assignments
        cluster_df = pd.read_csv(cluster_file)
        
        # Load the original extreme SHAP data to match samples (load once and reuse)
        shap_data_path = self.run_dir / self.period / f"model_epoch{self.epoch:03d}" / "shap" / \
                        "aggregated_shap_per_sample_extreme.p"
        
        if not shap_data_path.exists():
            logging.warning(f"Original SHAP data file not found: {shap_data_path}")
            extreme_samples_df['cluster_id'] = -1
            return extreme_samples_df
        
        logging.info("Loading original SHAP data for cluster assignment...")
        with open(shap_data_path, 'rb') as f:
            shap_data = pickle.load(f)
        
        # Create mapping from (basin_id, date) to cluster_id
        cluster_mapping = {}
        for idx, row in cluster_df.iterrows():
            sample_idx = row['sample_index']
            if sample_idx in shap_data['sample_shap']:
                basin_id = shap_data['sample_shap'][sample_idx]['basin_id']
                date = pd.to_datetime(shap_data['sample_shap'][sample_idx]['date'])
                cluster_mapping[(basin_id, date)] = row['cluster_label']
        
        # First pass: direct lookup
        extreme_samples_df['cluster_id'] = extreme_samples_df.apply(
            lambda row: cluster_mapping.get((row['basin_id'], row['date']), -1),
            axis=1
        )
        
        n_direct_assigned = (extreme_samples_df['cluster_id'] != -1).sum()
        n_unassigned = (extreme_samples_df['cluster_id'] == -1).sum()
        
        logging.info(f"Direct assignment: {n_direct_assigned}/{len(extreme_samples_df)} samples")
        
        # Second pass: nearest centroid assignment for unassigned samples
        if n_unassigned > 0:
            logging.info(f"Using nearest centroid assignment for {n_unassigned} unassigned samples...")
            
            try:
                # Set up cluster assigner with pre-loaded data (avoid loading again)
                cluster_assigner = ClusterAssigner(
                    run_dir=str(self.run_dir),
                    epoch=self.epoch,
                    period=self.period,
                    extreme_n_clusters=self.extreme_n_clusters,
                    extreme_n_dim=self.extreme_n_dim
                )
                
                # Use pre-loaded data directly - extract SHAP vectors and cluster labels
                sample_indices = sorted(shap_data['sample_shap'].keys())
                shap_vectors = np.vstack([shap_data['sample_shap'][idx]['signed'] for idx in sample_indices])
                cluster_labels = cluster_df['cluster_label'].values - 1  # Convert to 0-based indexing
                
                # Set up the preprocessing pipeline directly
                cluster_assigner.scaler = StandardScaler()
                shap_scaled = cluster_assigner.scaler.fit_transform(shap_vectors)
                
                cluster_assigner.pca = PCA(n_components=self.extreme_n_dim)
                shap_pca = cluster_assigner.pca.fit_transform(shap_scaled)
                
                # Calculate centroids directly
                cluster_assigner.cluster_centroids = np.zeros((self.extreme_n_clusters, self.extreme_n_dim))
                for cluster_id in range(self.extreme_n_clusters):
                    cluster_mask = cluster_labels == cluster_id
                    if np.any(cluster_mask):
                        cluster_assigner.cluster_centroids[cluster_id] = np.mean(shap_pca[cluster_mask], axis=0)
                
                logging.info(f"Set up cluster assigner with pre-loaded data - {self.extreme_n_clusters} clusters in {self.extreme_n_dim}D PCA space")
                
                # Get unassigned samples
                unassigned_mask = extreme_samples_df['cluster_id'] == -1
                unassigned_shap = windowed_shap[unassigned_mask]
                
                # Assign to nearest clusters
                new_assignments = cluster_assigner.assign_clusters(unassigned_shap)
                
                # Update DataFrame
                extreme_samples_df.loc[unassigned_mask, 'cluster_id'] = new_assignments
                
                n_final_assigned = (extreme_samples_df['cluster_id'] != -1).sum()
                logging.info(f"Nearest centroid assignment: {n_final_assigned - n_direct_assigned} additional samples assigned")
                
            except Exception as e:
                logging.warning(f"Nearest centroid assignment failed: {e}")
                logging.warning("Samples without direct matches will have cluster_id = -1")
        
        n_total_assigned = (extreme_samples_df['cluster_id'] != -1).sum()
        logging.info(f"Total assigned: {n_total_assigned}/{len(extreme_samples_df)} samples")
        
        return extreme_samples_df
    
    def load_cluster_assignments_with_data(self, extreme_samples_df: pd.DataFrame, windowed_shap: np.ndarray,
                                          cluster_df: pd.DataFrame, shap_data: dict, cluster_data_loaded: bool) -> pd.DataFrame:
        """
        Load cluster assignments using pre-loaded data to avoid double loading.
        
        Args:
            extreme_samples_df: DataFrame with extreme samples
            windowed_shap: Windowed SHAP values for the extreme samples
            cluster_df: Pre-loaded cluster assignments DataFrame
            shap_data: Pre-loaded SHAP data dictionary
            cluster_data_loaded: Whether cluster data was successfully loaded
            
        Returns:
            DataFrame with cluster assignments added
        """
        if not cluster_data_loaded:
            logging.warning("Cluster data not loaded - all samples will have cluster_id = -1")
            extreme_samples_df['cluster_id'] = -1
            return extreme_samples_df
        
        # Create mapping from (basin_id, date) to cluster_id using pre-loaded data
        cluster_mapping = {}
        for idx, row in cluster_df.iterrows():
            sample_idx = row['sample_index']
            if sample_idx in shap_data['sample_shap']:
                basin_id = shap_data['sample_shap'][sample_idx]['basin_id']
                date = pd.to_datetime(shap_data['sample_shap'][sample_idx]['date'])
                cluster_mapping[(basin_id, date)] = row['cluster_label']
        
        # First pass: direct lookup
        extreme_samples_df['cluster_id'] = extreme_samples_df.apply(
            lambda row: cluster_mapping.get((row['basin_id'], row['date']), -1),
            axis=1
        )
        
        n_direct_assigned = (extreme_samples_df['cluster_id'] != -1).sum()
        n_unassigned = (extreme_samples_df['cluster_id'] == -1).sum()
        
        logging.info(f"Direct assignment: {n_direct_assigned}/{len(extreme_samples_df)} samples")
        
        # Second pass: nearest centroid assignment for unassigned samples
        if n_unassigned > 0:
            logging.info(f"Using nearest centroid assignment for {n_unassigned} unassigned samples...")
            
            try:
                # Set up cluster assigner with pre-loaded data (no additional loading)
                cluster_assigner = ClusterAssigner(
                    run_dir=str(self.run_dir),
                    epoch=self.epoch,
                    period=self.period,
                    extreme_n_clusters=self.extreme_n_clusters,
                    extreme_n_dim=self.extreme_n_dim
                )
                
                # Use pre-loaded data directly - extract SHAP vectors and cluster labels
                sample_indices = sorted(shap_data['sample_shap'].keys())
                shap_vectors = np.vstack([shap_data['sample_shap'][idx]['signed'] for idx in sample_indices])
                cluster_labels = cluster_df['cluster_label'].values - 1  # Convert to 0-based indexing
                
                # Set up the preprocessing pipeline directly
                cluster_assigner.scaler = StandardScaler()
                shap_scaled = cluster_assigner.scaler.fit_transform(shap_vectors)
                
                cluster_assigner.pca = PCA(n_components=self.extreme_n_dim)
                shap_pca = cluster_assigner.pca.fit_transform(shap_scaled)
                
                # Calculate centroids directly
                cluster_assigner.cluster_centroids = np.zeros((self.extreme_n_clusters, self.extreme_n_dim))
                for cluster_id in range(self.extreme_n_clusters):
                    cluster_mask = cluster_labels == cluster_id
                    if np.any(cluster_mask):
                        cluster_assigner.cluster_centroids[cluster_id] = np.mean(shap_pca[cluster_mask], axis=0)
                
                logging.info(f"Set up cluster assigner using pre-loaded data - {self.extreme_n_clusters} clusters in {self.extreme_n_dim}D PCA space")
                
                # Get unassigned samples
                unassigned_mask = extreme_samples_df['cluster_id'] == -1
                unassigned_shap = windowed_shap[unassigned_mask]
                
                # Assign to nearest clusters
                new_assignments = cluster_assigner.assign_clusters(unassigned_shap)
                
                # Update DataFrame
                extreme_samples_df.loc[unassigned_mask, 'cluster_id'] = new_assignments
                
                n_final_assigned = (extreme_samples_df['cluster_id'] != -1).sum()
                logging.info(f"Nearest centroid assignment: {n_final_assigned - n_direct_assigned} additional samples assigned")
                
            except Exception as e:
                logging.warning(f"Nearest centroid assignment failed: {e}")
                logging.warning("Samples without direct matches will have cluster_id = -1")
        
        n_total_assigned = (extreme_samples_df['cluster_id'] != -1).sum()
        logging.info(f"Total assigned: {n_total_assigned}/{len(extreme_samples_df)} samples")
        
        return extreme_samples_df
    
    def run(self):
        """Main execution method."""
        cluster_file = Path(self.run_dir) / self.period / f"model_epoch{self.epoch:03d}" / "shap" / \
                      "sample_level_cluster_analysis" / "kmeans" / "extreme" / \
                      f"sample_cluster_assignments_k{self.extreme_n_clusters}_pca{self.extreme_n_dim}.csv"
        
        shap_data_path = Path(self.run_dir) / self.period / f"model_epoch{self.epoch:03d}" / "shap" / \
                        "aggregated_shap_per_sample_extreme.p"
        
        cluster_data_loaded = False
        cluster_df = None
        shap_data = None
        
        if cluster_file.exists() and shap_data_path.exists():
            logging.info("Pre-loading cluster data for reuse...")
            cluster_df = pd.read_csv(cluster_file)
            with open(shap_data_path, 'rb') as f:
                shap_data = pickle.load(f)
            cluster_data_loaded = True
        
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
        windowed_shap, feature_names = self.apply_windowing_transformation(shap_values)
        extreme_samples_df = self.load_cluster_assignments_with_data(
            extreme_samples_df, windowed_shap, cluster_df, shap_data, cluster_data_loaded
        )
        
        result_df = extreme_samples_df[['basin_id', 'date', 'hydrological_year', 'target_value', 'predicted_value', 'cluster_id']].copy()
        shap_df = pd.DataFrame(windowed_shap, columns=feature_names)
        result_df = pd.concat([result_df, shap_df], axis=1)
        
        output_path = Path(self.run_dir) / self.period / f"model_epoch{self.epoch:03d}" / "shap" / \
                     "sample_level_cluster_analysis" / "kmeans" / "extreme_yearly_shap_analysis.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        result_df.to_csv(output_path, index=False)
        logging.info(f"Results saved to: {output_path}")

        logging.info("\nSummary Statistics:")
        logging.info(f"Total samples: {len(result_df)}")
        logging.info(f"Unique basins: {result_df['basin_id'].nunique()}")
        logging.info(f"Hydrological year range: {result_df['hydrological_year'].min()} - {result_df['hydrological_year'].max()}")
        logging.info(f"Target value range: {result_df['target_value'].min():.3f} to {result_df['target_value'].max():.3f}")
        logging.info(f"Predicted value range: {result_df['predicted_value'].min():.3f} to {result_df['predicted_value'].max():.3f}")
        logging.info(f"Correlation between target and predicted: {result_df['target_value'].corr(result_df['predicted_value']):.3f}")
        logging.info(f"Cluster distribution:\n{result_df['cluster_id'].value_counts().sort_index()}")
        
        return result_df


def parse_args():
    """Parse command-line arguments for extreme yearly SHAP analysis."""
    parser = argparse.ArgumentParser(
        description="Analyze samples with highest predicted values per basin per hydrological year"
    )
    
    parser.add_argument("--run_dir", type=str, required=True, help="Path to the run directory")
    parser.add_argument("--epoch", type=int, required=True, help="Epoch number to load the model")
    parser.add_argument("--period", type=str, default="train", choices=["train", "validation", "test"],
                        help="Period to analyze (default: train)")
    parser.add_argument("--extreme_n_clusters", type=int, default=5,
                        help="Number of clusters used in extreme condition clustering (default: 5)")
    parser.add_argument("--extreme_n_dim", type=int, default=48,
                        help="Number of PCA dimensions used in extreme condition clustering (default: 48)")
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
    
    analysis = ExtremeYearlySHAPAnalysis(
        run_dir=args.run_dir,
        epoch=args.epoch,
        period=args.period,
        extreme_n_clusters=args.extreme_n_clusters,
        extreme_n_dim=args.extreme_n_dim
    )
    
    analysis.run()

if __name__ == "__main__":
    main()
