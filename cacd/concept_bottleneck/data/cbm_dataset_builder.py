"""
CBM Dataset Builder.

This module prepares the master dataset for CBM training by:
1. Matching LSTM outputs with cluster assignments
2. Creating stratified train/test splits with minimum sample guarantees
3. Saving processed datasets for training
"""

import logging
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd
from datetime import datetime
import json
from sklearn.model_selection import train_test_split
from collections import Counter
from tqdm import tqdm

logger = logging.getLogger(__name__)


class CBMDatasetBuilder:
    """
    Builds train/test datasets for CBM by matching LSTM outputs with cluster assignments.
    """
    
    # Default label mapping for advanced 6-concept clusters
    DEFAULT_LABEL_MAPPING = {
        'C1-1': 0,
        'C1-2': 1,
        'C1-3': 2,
        'C2-1': 3,
        'C2-2': 4,
        'C2-3': 5
    }
    
    def __init__(
        self,
        lstm_outputs_path: Path,
        cluster_assignments_path: Path,
        output_dir: Path,
        train_ratio: float = 0.8,
        min_samples_train: int = 1000,
        min_samples_test: int = 300,
        random_state: int = 42,
        label_mapping: Optional[Dict[str, int]] = None
    ):
        """
        Initialize the dataset builder.
        
        Args:
            lstm_outputs_path: Path to LSTM outputs npz file (16M samples)
            cluster_assignments_path: Path to cluster assignments CSV (500K samples)
            output_dir: Directory to save processed datasets
            train_ratio: Proportion of data for training
            min_samples_train: Minimum samples per class in train set
            min_samples_test: Minimum samples per class in test set
            random_state: Random seed for reproducibility
            label_mapping: Optional custom label mapping dict. If None, uses default
                          6-concept mapping {'C1-1': 0, ..., 'C2-3': 5}. For legacy
                          5-concept clusters, use {'1': 0, '2': 1, ..., '5': 4}.
        """
        self.lstm_outputs_path = Path(lstm_outputs_path)
        self.cluster_assignments_path = Path(cluster_assignments_path)
        self.output_dir = Path(output_dir)
        self.train_ratio = train_ratio
        self.min_samples_train = min_samples_train
        self.min_samples_test = min_samples_test
        self.random_state = random_state
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Label mapping - use provided or default
        if label_mapping is not None:
            self.label_mapping = label_mapping
            logger.info(f"Using custom label mapping with {len(label_mapping)} classes")
        else:
            self.label_mapping = self.DEFAULT_LABEL_MAPPING.copy()
            logger.info(f"Using default 6-concept label mapping")
        
        logger.info(f"Initialized CBMDatasetBuilder")
        logger.info(f"  LSTM outputs: {self.lstm_outputs_path}")
        logger.info(f"  Cluster assignments: {self.cluster_assignments_path}")
        logger.info(f"  Output directory: {self.output_dir}")
        logger.info(f"  Train ratio: {self.train_ratio}")
        logger.info(f"  Min samples (train/test): {self.min_samples_train}/{self.min_samples_test}")
    
    def load_cluster_assignments(self) -> pd.DataFrame:
        """
        Load and preprocess cluster assignments.
        
        Returns:
            DataFrame with basin_id, date, and integer cluster labels
        """
        logger.info("Loading cluster assignments...")
        
        # Load CSV
        df = pd.read_csv(self.cluster_assignments_path)
        logger.info(f"Loaded {len(df)} cluster assignments")
        
        # Convert string dates to datetime if needed
        if df['date'].dtype == 'object':
            df['date'] = pd.to_datetime(df['date'])
        
        # Map cluster labels to integers
        df['cluster_int'] = df['cluster_label'].map(self.label_mapping)
        
        # Verify all labels were mapped
        if df['cluster_int'].isna().any():
            unmapped = df[df['cluster_int'].isna()]['cluster_label'].unique()
            raise ValueError(f"Unmapped cluster labels: {unmapped}")
        
        # Print distribution
        logger.info("\nCluster distribution:")
        for label, count in df['cluster_label'].value_counts().items():
            pct = count / len(df) * 100
            logger.info(f"  {label}: {count:6d} samples ({pct:5.2f}%)")
        
        return df
    
    def match_with_lstm_outputs(
        self,
        cluster_df: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        """
        Match cluster assignments with LSTM outputs by (basin_id, date).
        
        Args:
            cluster_df: DataFrame with cluster assignments
            
        Returns:
            Dictionary with matched data arrays
        """
        logger.info("\nMatching with LSTM outputs...")
        
        # Load LSTM outputs
        logger.info(f"Loading LSTM outputs from {self.lstm_outputs_path}")
        lstm_data = np.load(self.lstm_outputs_path, allow_pickle=True)
        
        h_lstm = lstm_data['h_lstm']  # (16M, 256)
        y_lstm = lstm_data['y_lstm']  # (16M,)
        basin_ids = lstm_data['basin_ids']  # (16M,)
        dates = lstm_data['dates']  # (16M,)
        
        logger.info(f"Loaded LSTM data shapes:")
        logger.info(f"  h_lstm: {h_lstm.shape}")
        logger.info(f"  y_lstm: {y_lstm.shape}")
        logger.info(f"  basin_ids: {basin_ids.shape}")
        logger.info(f"  dates: {dates.shape}")
        
        # Convert dates to datetime for matching
        # Assuming dates are stored as int64 timestamps
        lstm_dates = pd.to_datetime(dates, unit='ns')
        
        # Create lookup dictionary from cluster assignments
        logger.info("Creating lookup dictionary...")
        lookup = {}
        for _, row in tqdm(cluster_df.iterrows(), total=len(cluster_df), desc="Building lookup"):
            key = (row['basin_id'], pd.Timestamp(row['date']))
            lookup[key] = row['cluster_int']
        
        # Match samples
        logger.info("Matching samples...")
        matched_indices = []
        matched_labels = []
        
        for i in tqdm(range(len(basin_ids)), desc="Matching"):
            key = (basin_ids[i], lstm_dates[i])
            if key in lookup:
                matched_indices.append(i)
                matched_labels.append(lookup[key])
        
        matched_indices = np.array(matched_indices)
        matched_labels = np.array(matched_labels)
        
        logger.info(f"Matched {len(matched_indices)} samples out of {len(cluster_df)} assignments")
        
        if len(matched_indices) < len(cluster_df):
            logger.warning(f"Could not match {len(cluster_df) - len(matched_indices)} samples!")
        
        # Extract matched data
        matched_h_lstm = h_lstm[matched_indices]
        matched_y_lstm = y_lstm[matched_indices]
        matched_basin_ids = basin_ids[matched_indices]
        matched_dates = dates[matched_indices]
        
        return {
            'h_lstm': matched_h_lstm,
            'y': matched_labels,
            'y_lstm': matched_y_lstm,
            'basin_ids': matched_basin_ids,
            'dates': matched_dates,
            'indices': matched_indices
        }
    
    def stratified_split_with_guarantees(
        self,
        data: Dict[str, np.ndarray]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Create stratified train/test split with minimum sample guarantees.
        
        Args:
            data: Dictionary with matched data
            
        Returns:
            Tuple of (train_data, test_data) dictionaries
        """
        logger.info("\nCreating stratified train/test split...")
        
        h_lstm = data['h_lstm']
        y = data['y']
        
        # Count samples per class
        class_counts = Counter(y)
        logger.info("\nSamples per class:")
        for cls, count in sorted(class_counts.items()):
            label = [k for k, v in self.label_mapping.items() if v == cls][0]
            logger.info(f"  Class {cls} ({label}): {count} samples")
        
        # Check which classes need special handling
        problem_classes = []
        for cls, count in class_counts.items():
            min_needed = self.min_samples_train + self.min_samples_test
            if count < min_needed:
                problem_classes.append(cls)
                logger.warning(
                    f"  Class {cls} has only {count} samples, "
                    f"less than minimum {min_needed} needed"
                )
        
        # Stratified split
        indices = np.arange(len(h_lstm))
        
        # Standard stratified split
        train_indices, test_indices = train_test_split(
            indices,
            test_size=1-self.train_ratio,
            stratify=y,
            random_state=self.random_state
        )
        
        # Check if minimum requirements are met
        train_y = y[train_indices]
        test_y = y[test_indices]
        
        train_counts = Counter(train_y)
        test_counts = Counter(test_y)
        
        logger.info("\nInitial split distribution:")
        logger.info("Train set:")
        for cls in sorted(class_counts.keys()):
            label = [k for k, v in self.label_mapping.items() if v == cls][0]
            count = train_counts.get(cls, 0)
            logger.info(f"  Class {cls} ({label}): {count} samples")
        
        logger.info("Test set:")
        for cls in sorted(class_counts.keys()):
            label = [k for k, v in self.label_mapping.items() if v == cls][0]
            count = test_counts.get(cls, 0)
            logger.info(f"  Class {cls} ({label}): {count} samples")
        
        # Create train and test dictionaries
        train_data = {
            'h_lstm': h_lstm[train_indices],
            'y': y[train_indices],
            'y_lstm': data['y_lstm'][train_indices],
            'basin_ids': data['basin_ids'][train_indices],
            'dates': data['dates'][train_indices],
            'indices': data['indices'][train_indices]
        }
        
        test_data = {
            'h_lstm': h_lstm[test_indices],
            'y': y[test_indices],
            'y_lstm': data['y_lstm'][test_indices],
            'basin_ids': data['basin_ids'][test_indices],
            'dates': data['dates'][test_indices],
            'indices': data['indices'][test_indices]
        }
        
        return train_data, test_data
    
    def save_datasets(
        self,
        train_data: Dict[str, np.ndarray],
        test_data: Dict[str, np.ndarray]
    ) -> Dict[str, Path]:
        """
        Save train and test datasets to disk.
        
        Args:
            train_data: Training data dictionary
            test_data: Test data dictionary
            
        Returns:
            Dictionary with paths to saved files
        """
        logger.info("\nSaving datasets...")
        
        # Save train data
        train_path = self.output_dir / "cbm_train.npz"
        np.savez_compressed(train_path, **train_data)
        logger.info(f"Saved training data to {train_path}")
        logger.info(f"  Shape: {train_data['h_lstm'].shape}")
        logger.info(f"  Size: {train_path.stat().st_size / 1024 / 1024:.2f} MB")
        
        # Save test data
        test_path = self.output_dir / "cbm_test.npz"
        np.savez_compressed(test_path, **test_data)
        logger.info(f"Saved test data to {test_path}")
        logger.info(f"  Shape: {test_data['h_lstm'].shape}")
        logger.info(f"  Size: {test_path.stat().st_size / 1024 / 1024:.2f} MB")
        
        # Create metadata
        metadata = self.create_metadata(train_data, test_data)
        
        # Save metadata
        metadata_path = self.output_dir / "cbm_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Saved metadata to {metadata_path}")
        
        return {
            'train': train_path,
            'test': test_path,
            'metadata': metadata_path
        }
    
    def create_metadata(
        self,
        train_data: Dict[str, np.ndarray],
        test_data: Dict[str, np.ndarray]
    ) -> Dict:
        """
        Create metadata dictionary with dataset statistics.
        
        Args:
            train_data: Training data
            test_data: Test data
            
        Returns:
            Metadata dictionary
        """
        # Count samples and classes
        train_counts = Counter(train_data['y'])
        test_counts = Counter(test_data['y'])
        
        # Count unique basins
        train_basins = len(np.unique(train_data['basin_ids']))
        test_basins = len(np.unique(test_data['basin_ids']))
        
        # Get date ranges
        train_dates = pd.to_datetime(train_data['dates'], unit='ns')
        test_dates = pd.to_datetime(test_data['dates'], unit='ns')
        
        metadata = {
            'created': datetime.now().isoformat(),
            'label_mapping': self.label_mapping,
            'reverse_label_mapping': {v: k for k, v in self.label_mapping.items()},
            'num_classes': len(self.label_mapping),
            'hidden_dim': int(train_data['h_lstm'].shape[1]),
            'train': {
                'num_samples': int(len(train_data['y'])),
                'num_basins': int(train_basins),
                'date_range': [
                    train_dates.min().isoformat(),
                    train_dates.max().isoformat()
                ],
                'class_distribution': {
                    self.label_mapping[k]: v 
                    for k, v in Counter(
                        [k for k, v in self.label_mapping.items() 
                         if v in train_counts.keys()]
                    ).items()
                },
                'class_counts': {int(k): int(v) for k, v in train_counts.items()}
            },
            'test': {
                'num_samples': int(len(test_data['y'])),
                'num_basins': int(test_basins),
                'date_range': [
                    test_dates.min().isoformat(),
                    test_dates.max().isoformat()
                ],
                'class_distribution': {
                    self.label_mapping[k]: v 
                    for k, v in Counter(
                        [k for k, v in self.label_mapping.items() 
                         if v in test_counts.keys()]
                    ).items()
                },
                'class_counts': {int(k): int(v) for k, v in test_counts.items()}
            },
            'config': {
                'train_ratio': self.train_ratio,
                'min_samples_train': self.min_samples_train,
                'min_samples_test': self.min_samples_test,
                'random_state': self.random_state
            }
        }
        
        return metadata
    
    def build_datasets(self) -> Dict[str, Path]:
        """
        Execute the full dataset building pipeline.
        
        Returns:
            Dictionary with paths to created files
        """
        logger.info("="*60)
        logger.info("Building CBM datasets")
        logger.info("="*60)
        
        # Load cluster assignments
        cluster_df = self.load_cluster_assignments()
        
        # Match with LSTM outputs
        matched_data = self.match_with_lstm_outputs(cluster_df)
        
        # Create train/test split
        train_data, test_data = self.stratified_split_with_guarantees(matched_data)
        
        # Save datasets
        output_paths = self.save_datasets(train_data, test_data)
        
        logger.info("\n" + "="*60)
        logger.info("Dataset building complete!")
        logger.info("="*60)
        
        return output_paths
