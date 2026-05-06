#!/usr/bin/env python
"""
CBM Phase 1 - Step 2: Prepare master dataset.

This script supports two modes:

ENCODER MODE (default):
1. Loads LSTM outputs and cluster assignments (500K samples)
2. Matches them by (basin_id, date) pairs
3. Creates stratified 80/20 train/test split
4. Saves datasets for encoder training (needs cluster labels)

DECODER MODE:
1. Loads ALL LSTM outputs (millions of samples)
2. Filters for extreme flows (≥90th percentile per basin)
3. Creates CHRONOLOGICAL train/val/test split (prevents data leakage)
   - Train: 2001-2012 (12 years)
   - Val: 2013-2016 (4 years)  
   - Test: 2017-2020 (4 years)
4. Excludes basins with insufficient test samples (<10 extreme events)
5. Saves datasets for decoder training (no cluster labels needed)

Usage:
    # Encoder mode (default)
    python cbm_02_prepare_data.py --run_dir /path/to/lstm/run --epoch 25
    
    # Decoder mode (for expanded training dataset)
    python cbm_02_prepare_data.py --run_dir /path/to/lstm/run --epoch 25 --mode decoder

Author: Eli Levinkopf
Date: October 2025
"""

import argparse
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import json
import yaml
from datetime import datetime

from cacd.concept_bottleneck.data.cbm_dataset_builder import CBMDatasetBuilder

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Prepare CBM datasets (encoder or decoder mode)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Encoder mode (with cluster assignments)
    python cbm_02_prepare_data.py --run_dir /path/to/run --epoch 25
    
    # Decoder mode (extreme filtering, no clusters)
    python cbm_02_prepare_data.py --run_dir /path/to/run --epoch 25 --mode decoder
    
    # Using config file (for legacy ablation)
    python cbm_02_prepare_data.py --config config/cbm_prepare_legacy.yml
        """
    )
    
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config file. If provided, overrides CLI arguments."
    )
    
    parser.add_argument(
        "--run_dir",
        type=Path,
        default=None,
        help="Path to LSTM run directory (required if no config)"
    )
    
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="Model epoch number (required if no config)"
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        default="encoder",
        choices=["encoder", "decoder"],
        help="Dataset mode: 'encoder' (with clusters) or 'decoder' (extreme filtering)"
    )
    
    parser.add_argument(
        "--period",
        type=str,
        default="train",
        choices=["train", "test"],
        help="Period where cluster assignments are located (default: train, encoder mode only)"
    )
    
    # Dataset configuration (encoder mode)
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Proportion of data for training in encoder mode (default: 0.8)"
    )
    
    parser.add_argument(
        "--min-samples-train",
        type=int,
        default=1000,
        help="Minimum samples per class in train set (default: 1000)"
    )
    
    parser.add_argument(
        "--min-samples-test",
        type=int,
        default=300,
        help="Minimum samples per class in test set (default: 300)"
    )
    
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    
    # Decoder mode specific arguments
    parser.add_argument(
        "--extreme-percentile",
        type=float,
        default=90.0,
        help="Percentile threshold for extreme flows in decoder mode (default: 90)"
    )
    
    parser.add_argument(
        "--split-type",
        type=str,
        default="chronological",
        choices=["chronological", "random"],
        help="Split type: 'chronological' (recommended, prevents data leakage) or 'random' (default: chronological)"
    )
    
    parser.add_argument(
        "--train-years",
        type=str,
        default="2001-2012",
        help="Training years range (inclusive) for chronological split (default: 2001-2012)"
    )
    
    parser.add_argument(
        "--val-years",
        type=str,
        default="2013-2016",
        help="Validation years range (inclusive) for chronological split (default: 2013-2016)"
    )
    
    parser.add_argument(
        "--test-years",
        type=str,
        default="2017-2020",
        help="Test years range (inclusive) for chronological split (default: 2017-2020)"
    )
    
    parser.add_argument(
        "--min-test-samples-per-basin",
        type=int,
        default=10,
        help="Minimum test samples required per basin (basins with fewer are excluded) (default: 10)"
    )
    
    # Legacy random split arguments (used when --split-type=random)
    parser.add_argument(
        "--decoder-train-ratio",
        type=float,
        default=0.7,
        help="Proportion for training in decoder mode with random split (default: 0.7)"
    )
    
    parser.add_argument(
        "--decoder-val-ratio",
        type=float,
        default=0.15,
        help="Proportion for validation in decoder mode with random split (default: 0.15)"
    )
    
    parser.add_argument(
        "--decoder-test-ratio",
        type=float,
        default=0.15,
        help="Proportion for testing in decoder mode with random split (default: 0.15)"
    )
    
    parser.add_argument(
        "--min-extreme-samples",
        type=int,
        default=100,
        help="Minimum extreme samples required per basin in decoder mode (default: 100)"
    )
    
    # Parse args
    args = parser.parse_args()
    
    # If config is provided, load it and override args
    if args.config is not None:
        args = load_config_and_merge(args)
    
    # Validate required args
    if args.run_dir is None:
        parser.error("--run_dir is required (or provide via --config)")
    if args.epoch is None:
        parser.error("--epoch is required (or provide via --config)")
    
    return args

def load_config_and_merge(args):
    """
    Load YAML config file and merge with command-line arguments.
    
    Config values take precedence over defaults, but explicit CLI args
    still override config values.
    
    Args:
        args: Parsed command-line arguments
        
    Returns:
        Updated args namespace with config values
    """
    logger.info(f"Loading config from {args.config}")
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Map config keys to args
    config_mapping = {
        'run_dir': 'run_dir',
        'epoch': 'epoch',
        'mode': 'mode',
        'period': 'period',
        'train_ratio': 'train_ratio',
        'min_samples_train': 'min_samples_train',
        'min_samples_test': 'min_samples_test',
        'random_state': 'random_state',
        'extreme_percentile': 'extreme_percentile',
        'decoder_train_ratio': 'decoder_train_ratio',
        'decoder_val_ratio': 'decoder_val_ratio',
        'decoder_test_ratio': 'decoder_test_ratio',
        'min_extreme_samples': 'min_extreme_samples',
        # New config-only options
        'cluster_assignments_path': 'cluster_assignments_path',
        'output_dir': 'output_dir',
        'label_mapping': 'label_mapping',
        # Chronological split options
        'split_type': 'split_type',
        'min_test_samples_per_basin': 'min_test_samples_per_basin',
    }
    
    for config_key, arg_key in config_mapping.items():
        if config_key in config:
            value = config[config_key]
            # Convert to Path if needed
            if config_key in ['run_dir', 'cluster_assignments_path', 'output_dir']:
                value = Path(value) if value else None
            setattr(args, arg_key, value)
    
    # Handle year ranges from config (list format [start, end] -> string "start-end")
    if 'train_years' in config:
        years = config['train_years']
        if isinstance(years, list) and len(years) == 2:
            args.train_years = f"{years[0]}-{years[1]}"
        else:
            args.train_years = str(years)
    
    if 'val_years' in config:
        years = config['val_years']
        if isinstance(years, list) and len(years) == 2:
            args.val_years = f"{years[0]}-{years[1]}"
        else:
            args.val_years = str(years)
    
    if 'test_years' in config:
        years = config['test_years']
        if isinstance(years, list) and len(years) == 2:
            args.test_years = f"{years[0]}-{years[1]}"
        else:
            args.test_years = str(years)
    
    return args


def infer_paths(run_dir: Path, epoch: int, period: str = "train") -> dict:
    """
    Infer standard paths from run directory structure.
    
    Args:
        run_dir: Path to LSTM run directory
        epoch: Model epoch number
        period: Period where cluster assignments are located ('train' or 'test')
        
    Returns:
        Dictionary with inferred paths
    """
    paths = {}
    
    paths['lstm_outputs'] = (
        run_dir / period / f"model_epoch{epoch:03d}" / "cbm" / "lstm_outputs.npz"
    )
    
    paths['cluster_assignments'] = (
        run_dir / period / f"model_epoch{epoch:03d}" / "shap" / 
        "sample_level_cluster_analysis" / "kmeans" / "extreme" / 
        "sub_clusters" / "merged_cluster_assignments.csv"
    )
    
    paths['output_dir'] = (
        run_dir / period / f"model_epoch{epoch:03d}" / "cbm"
    )
    
    return paths


def validate_args(args):
    """Validate and process arguments."""
    
    # Infer paths from run directory
    inferred = infer_paths(args.run_dir, args.epoch, args.period)
    
    # Use inferred paths unless overridden by config
    args.lstm_outputs = inferred['lstm_outputs']
    
    # Output dir can be overridden by config
    if not hasattr(args, 'output_dir') or args.output_dir is None:
        args.output_dir = inferred['output_dir']
    else:
        # If config provided relative path, make it relative to run_dir
        if not args.output_dir.is_absolute():
            args.output_dir = args.run_dir / args.output_dir
    
    # Validate LSTM outputs exist
    if not args.lstm_outputs.exists():
        raise FileNotFoundError(f"LSTM outputs not found: {args.lstm_outputs}")
    
    # For encoder mode, also need cluster assignments
    if args.mode == "encoder":
        # Cluster assignments can be overridden by config
        if not hasattr(args, 'cluster_assignments_path') or args.cluster_assignments_path is None:
            args.cluster_assignments = inferred['cluster_assignments']
        else:
            # If config provided relative path, make it relative to run_dir
            if not args.cluster_assignments_path.is_absolute():
                args.cluster_assignments = args.run_dir / args.cluster_assignments_path
            else:
                args.cluster_assignments = args.cluster_assignments_path
        
        if not args.cluster_assignments.exists():
            raise FileNotFoundError(f"Cluster assignments not found: {args.cluster_assignments}")
        
        # Ensure label_mapping is set (None means use default)
        if not hasattr(args, 'label_mapping'):
            args.label_mapping = None
    
    # Validate decoder mode ratios
    if args.mode == "decoder":
        total_ratio = args.decoder_train_ratio + args.decoder_val_ratio + args.decoder_test_ratio
        if not np.isclose(total_ratio, 1.0):
            raise ValueError(
                f"Decoder ratios must sum to 1.0, got {total_ratio:.3f}"
            )
    
    return args


def parse_year_range(year_str: str) -> tuple:
    """
    Parse year range string (e.g., "2001-2012") into (start, end) tuple.
    
    Args:
        year_str: Year range string in format "YYYY-YYYY"
        
    Returns:
        Tuple of (start_year, end_year) as integers
    """
    parts = year_str.split('-')
    if len(parts) != 2:
        raise ValueError(f"Invalid year range format: {year_str}. Expected 'YYYY-YYYY'")
    return int(parts[0]), int(parts[1])


def build_decoder_dataset(args):
    """
    Build decoder dataset with extreme flow filtering.
    
    Supports two split strategies:
    - chronological: Time-based split (recommended, prevents data leakage)
    - random: Random stratified split (legacy, has data leakage issues)
    
    Args:
        args: Parsed command line arguments
        
    Returns:
        Dictionary with paths to created files
    """
    logger.info("="*70)
    logger.info("Building Decoder Dataset (Extreme Filtering)")
    logger.info("="*70)
    
    # Log split type
    split_type = getattr(args, 'split_type', 'chronological')
    logger.info(f"\nSplit strategy: {split_type.upper()}")
    if split_type == 'chronological':
        train_years = parse_year_range(args.train_years)
        val_years = parse_year_range(args.val_years)
        test_years = parse_year_range(args.test_years)
        logger.info(f"  Train years: {train_years[0]}-{train_years[1]} ({train_years[1] - train_years[0] + 1} years)")
        logger.info(f"  Val years:   {val_years[0]}-{val_years[1]} ({val_years[1] - val_years[0] + 1} years)")
        logger.info(f"  Test years:  {test_years[0]}-{test_years[1]} ({test_years[1] - test_years[0] + 1} years)")
        logger.info(f"  Min test samples per basin: {args.min_test_samples_per_basin}")
    else:
        logger.warning("  WARNING: Random split has data leakage due to overlapping LSTM input windows!")
        logger.info(f"  Train/Val/Test ratios: {args.decoder_train_ratio}/{args.decoder_val_ratio}/{args.decoder_test_ratio}")
    
    # Load all LSTM outputs
    logger.info(f"\nLoading LSTM outputs from {args.lstm_outputs}")
    lstm_data = np.load(args.lstm_outputs, allow_pickle=True)
    
    h_lstm = lstm_data['h_lstm']
    y_lstm = lstm_data['y_lstm']
    basin_ids = lstm_data['basin_ids']
    dates = lstm_data['dates']
    
    # Check if static features are available
    x_s = lstm_data.get('x_s', None)
    
    logger.info(f"Loaded {len(y_lstm):,} total samples")
    logger.info(f"  h_lstm shape: {h_lstm.shape}")
    if x_s is not None:
        logger.info(f"  x_s shape: {x_s.shape} (static features)")
    else:
        logger.info("  x_s: NOT FOUND (static features)")
    logger.info(f"  Unique basins: {len(np.unique(basin_ids))}")
    
    # Calculate extreme thresholds per basin
    logger.info(f"\nCalculating {args.extreme_percentile}th percentile per basin...")
    
    unique_basins = np.unique(basin_ids)
    basin_thresholds = {}
    basin_extreme_counts = {}
    excluded_basins = []
    excluded_basins_reasons = {}  # Track reasons for exclusion
    
    for basin_id in tqdm(unique_basins, desc="Computing thresholds"):
        basin_mask = (basin_ids == basin_id)
        basin_y = y_lstm[basin_mask]
        
        # Skip basins with all NaN
        if np.all(np.isnan(basin_y)):
            excluded_basins.append((basin_id, "all NaN values"))
            excluded_basins_reasons[basin_id] = "all NaN values"
            continue
        
        # Calculate threshold
        non_nan_y = basin_y[~np.isnan(basin_y)]
        if len(non_nan_y) == 0:
            excluded_basins.append((basin_id, "no non-NaN values"))
            excluded_basins_reasons[basin_id] = "no non-NaN values"
            continue
        
        threshold = np.percentile(non_nan_y, args.extreme_percentile)
        basin_thresholds[basin_id] = threshold
        
        # Count extreme samples
        n_extreme = np.sum(basin_y >= threshold)
        basin_extreme_counts[basin_id] = n_extreme
        
        # Check minimum requirement
        if n_extreme < args.min_extreme_samples:
            excluded_basins.append((basin_id, f"only {n_extreme} extreme samples (min: {args.min_extreme_samples})"))
            excluded_basins_reasons[basin_id] = f"only {n_extreme} extreme samples"
            del basin_thresholds[basin_id]
    
    logger.info(f"Computed thresholds for {len(basin_thresholds)} basins")
    if excluded_basins:
        logger.info(f"Excluded {len(excluded_basins)} basins (initial filtering):")
        for basin_id, reason in excluded_basins[:10]:  # Show first 10
            logger.info(f"  {basin_id}: {reason}")
        if len(excluded_basins) > 10:
            logger.info(f"  ... and {len(excluded_basins) - 10} more")
    
    # Save 90th percentile thresholds per basin (always overwrite for consistency)
    thresholds_path = args.output_dir / "basin_90th_percentile_thresholds.json"
    thresholds_json = {str(k): float(v) for k, v in basin_thresholds.items()}
    with open(thresholds_path, 'w') as f:
        json.dump(thresholds_json, f, indent=2)
    logger.info(f"Saved basin thresholds to {thresholds_path}")
    
    # Filter for extreme samples
    logger.info("\nFiltering for extreme samples...")
    extreme_mask = np.zeros(len(y_lstm), dtype=bool)
    
    for basin_id, threshold in tqdm(basin_thresholds.items(), desc="Filtering"):
        basin_mask = (basin_ids == basin_id)
        basin_extreme_mask = (y_lstm >= threshold) & ~np.isnan(y_lstm)
        extreme_mask |= (basin_mask & basin_extreme_mask)
    
    # Extract extreme samples
    extreme_h_lstm = h_lstm[extreme_mask]
    extreme_y_lstm = y_lstm[extreme_mask]
    extreme_basin_ids = basin_ids[extreme_mask]
    extreme_dates = dates[extreme_mask]
    if x_s is not None:
        extreme_x_s = x_s[extreme_mask]
    
    n_extreme = len(extreme_y_lstm)
    logger.info(f"Filtered to {n_extreme:,} extreme samples ({n_extreme/len(y_lstm)*100:.2f}% of total)")
    
    # Convert dates to datetime for year-based splitting
    extreme_dates_dt = pd.to_datetime(extreme_dates, unit='ns')
    extreme_years = extreme_dates_dt.year.values
    
    # Create splits based on split_type
    if split_type == 'chronological':
        logger.info("\nCreating CHRONOLOGICAL train/val/test splits...")
        
        # Parse year ranges
        train_years = parse_year_range(args.train_years)
        val_years = parse_year_range(args.val_years)
        test_years = parse_year_range(args.test_years)
        
        # Create year masks
        train_year_mask = (extreme_years >= train_years[0]) & (extreme_years <= train_years[1])
        val_year_mask = (extreme_years >= val_years[0]) & (extreme_years <= val_years[1])
        test_year_mask = (extreme_years >= test_years[0]) & (extreme_years <= test_years[1])
        
        # Check for basins with insufficient test samples
        logger.info(f"\nChecking for basins with insufficient test samples (min: {args.min_test_samples_per_basin})...")
        basins_insufficient_test = []
        valid_basin_mask = np.ones(len(extreme_y_lstm), dtype=bool)
        
        for basin_id in tqdm(np.unique(extreme_basin_ids), desc="Checking basins"):
            basin_mask = (extreme_basin_ids == basin_id)
            basin_test_mask = basin_mask & test_year_mask
            n_test_samples = np.sum(basin_test_mask)
            
            if n_test_samples < args.min_test_samples_per_basin:
                basins_insufficient_test.append((basin_id, n_test_samples))
                valid_basin_mask &= ~basin_mask  # Remove all samples from this basin
                excluded_basins_reasons[basin_id] = f"only {n_test_samples} test samples (min: {args.min_test_samples_per_basin})"
        
        if basins_insufficient_test:
            logger.warning(f"Excluding {len(basins_insufficient_test)} basins with insufficient test samples:")
            for basin_id, n_samples in basins_insufficient_test[:10]:
                logger.warning(f"  {basin_id}: only {n_samples} test samples")
            if len(basins_insufficient_test) > 10:
                logger.warning(f"  ... and {len(basins_insufficient_test) - 10} more")
            
            # Update excluded_basins list
            for basin_id, n_samples in basins_insufficient_test:
                excluded_basins.append((basin_id, f"only {n_samples} test samples (min: {args.min_test_samples_per_basin})"))
        
        # Apply valid basin mask to all data
        extreme_h_lstm = extreme_h_lstm[valid_basin_mask]
        extreme_y_lstm = extreme_y_lstm[valid_basin_mask]
        extreme_basin_ids = extreme_basin_ids[valid_basin_mask]
        extreme_dates = extreme_dates[valid_basin_mask]
        extreme_years = extreme_years[valid_basin_mask]
        if x_s is not None:
            extreme_x_s = extreme_x_s[valid_basin_mask]
        
        # Recalculate masks after filtering
        train_year_mask = (extreme_years >= train_years[0]) & (extreme_years <= train_years[1])
        val_year_mask = (extreme_years >= val_years[0]) & (extreme_years <= val_years[1])
        test_year_mask = (extreme_years >= test_years[0]) & (extreme_years <= test_years[1])
        
        # Get indices for each split
        train_indices = np.where(train_year_mask)[0]
        val_indices = np.where(val_year_mask)[0]
        test_indices = np.where(test_year_mask)[0]
        
        n_extreme = len(extreme_y_lstm)  # Update after filtering
        
    else:
        # RANDOM SPLIT (legacy)
        logger.info("\nCreating RANDOM stratified train/val/test splits...")
        logger.warning("WARNING: Random split has data leakage due to overlapping LSTM input windows!")
        
        indices = np.arange(n_extreme)
        
        # First split: train vs (val+test)
        train_indices, temp_indices = train_test_split(
            indices,
            test_size=(args.decoder_val_ratio + args.decoder_test_ratio),
            stratify=extreme_basin_ids,
            random_state=args.random_state
        )
        
        # Second split: val vs test
        val_ratio_adjusted = args.decoder_val_ratio / (args.decoder_val_ratio + args.decoder_test_ratio)
        val_indices, test_indices = train_test_split(
            temp_indices,
            test_size=(1 - val_ratio_adjusted),
            stratify=extreme_basin_ids[temp_indices],
            random_state=args.random_state
        )
    
    # Create split datasets
    splits = {
        'train': train_indices,
        'val': val_indices,
        'test': test_indices
    }
    
    logger.info(f"\nSplit sizes:")
    logger.info(f"  Train: {len(train_indices):,} samples ({len(train_indices)/n_extreme*100:.1f}%)")
    logger.info(f"  Val:   {len(val_indices):,} samples ({len(val_indices)/n_extreme*100:.1f}%)")
    logger.info(f"  Test:  {len(test_indices):,} samples ({len(test_indices)/n_extreme*100:.1f}%)")
    
    # Log per-split year ranges for chronological split
    if split_type == 'chronological':
        for split_name, split_idx in splits.items():
            if len(split_idx) > 0:
                split_years = extreme_years[split_idx]
                logger.info(f"  {split_name.capitalize()} year range: {split_years.min()}-{split_years.max()}")
    
    # Log per-split basin counts
    logger.info("\nBasins per split:")
    for split_name, split_idx in splits.items():
        n_basins = len(np.unique(extreme_basin_ids[split_idx]))
        logger.info(f"  {split_name.capitalize()}: {n_basins} basins")
    
    # Save datasets
    logger.info("\nSaving decoder datasets...")
    output_paths = {}
    
    for split_name, split_indices in splits.items():
        data = {
            'h_lstm': extreme_h_lstm[split_indices],
            'y_lstm': extreme_y_lstm[split_indices],
            'basin_ids': extreme_basin_ids[split_indices],
            'dates': extreme_dates[split_indices]
        }
        
        # Include static features if available
        if x_s is not None:
            data['x_s'] = extreme_x_s[split_indices]
        
        output_path = args.output_dir / f"cbm_decoder_{split_name}.npz"
        np.savez_compressed(output_path, **data)
        output_paths[split_name] = output_path
        
        size_mb = output_path.stat().st_size / 1024 / 1024
        logger.info(f"  Saved {split_name}: {output_path} ({size_mb:.2f} MB)")
    
    # Build metadata based on split type
    if split_type == 'chronological':
        split_config = {
            'split_type': 'chronological',
            'train_years': list(parse_year_range(args.train_years)),
            'val_years': list(parse_year_range(args.val_years)),
            'test_years': list(parse_year_range(args.test_years)),
            'min_test_samples_per_basin': args.min_test_samples_per_basin,
            'extreme_percentile': args.extreme_percentile,
            'min_extreme_samples': args.min_extreme_samples,
        }
    else:
        split_config = {
            'split_type': 'random',
            'train_ratio': args.decoder_train_ratio,
            'val_ratio': args.decoder_val_ratio,
            'test_ratio': args.decoder_test_ratio,
            'extreme_percentile': args.extreme_percentile,
            'min_extreme_samples': args.min_extreme_samples,
            'random_state': args.random_state
        }
    
    # Save metadata
    metadata = {
        'created': datetime.now().isoformat(),
        'mode': 'decoder',
        'split_type': split_type,
        'extreme_percentile': args.extreme_percentile,
        'total_samples': int(n_extreme),
        'total_basins': int(len(np.unique(extreme_basin_ids))),
        'excluded_basins_count': len(excluded_basins),
        'excluded_basins_reasons': {str(k): v for k, v in excluded_basins_reasons.items()},
        'hidden_dim': int(h_lstm.shape[1]),
        'static_dim': int(x_s.shape[1]) if x_s is not None else 0,
        'has_static_features': x_s is not None,
        'splits': {
            'train': {
                'num_samples': int(len(train_indices)),
                'num_basins': int(len(np.unique(extreme_basin_ids[train_indices]))),
                'year_range': [int(extreme_years[train_indices].min()), int(extreme_years[train_indices].max())] if len(train_indices) > 0 else None
            },
            'val': {
                'num_samples': int(len(val_indices)),
                'num_basins': int(len(np.unique(extreme_basin_ids[val_indices]))),
                'year_range': [int(extreme_years[val_indices].min()), int(extreme_years[val_indices].max())] if len(val_indices) > 0 else None
            },
            'test': {
                'num_samples': int(len(test_indices)),
                'num_basins': int(len(np.unique(extreme_basin_ids[test_indices]))),
                'year_range': [int(extreme_years[test_indices].min()), int(extreme_years[test_indices].max())] if len(test_indices) > 0 else None
            }
        },
        'config': split_config
    }
    
    metadata_path = args.output_dir / "cbm_decoder_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    output_paths['metadata'] = metadata_path
    
    logger.info(f"  Saved metadata: {metadata_path}")
    
    # Save list of excluded basins for reference
    if excluded_basins:
        excluded_basins_path = args.output_dir / "excluded_basins.json"
        excluded_basins_data = {
            'total_excluded': len(excluded_basins),
            'basins': {str(basin_id): reason for basin_id, reason in excluded_basins}
        }
        with open(excluded_basins_path, 'w') as f:
            json.dump(excluded_basins_data, f, indent=2)
        output_paths['excluded_basins'] = excluded_basins_path
        logger.info(f"  Saved excluded basins list: {excluded_basins_path}")
    
    return output_paths


def compute_basin_population_variance(
    train_data: dict,
    val_data: dict,
    test_data: dict,
    output_path: Path
) -> dict:
    """
    Compute population variance of y_lstm for each basin across all splits.
    
    This is used as the denominator in the climatology NSE calculation,
    providing a stable baseline that doesn't depend on test set size.
    
    The population variance represents the true variability of LSTM predictions
    for each basin across the entire filtered dataset (train + val + test).
    
    Args:
        train_data: Training data dictionary with 'y_lstm' and 'basin_ids'
        val_data: Validation data dictionary with 'y_lstm' and 'basin_ids'
        test_data: Test data dictionary with 'y_lstm' and 'basin_ids'
        output_path: Path to save basin variance JSON file
        
    Returns:
        Dictionary mapping basin_id -> population_variance
    """
    logger.info("Computing basin population variance across all splits...")
    
    # Concatenate all splits
    y_lstm_all = np.concatenate([
        train_data['y_lstm'],
        val_data['y_lstm'],
        test_data['y_lstm']
    ])
    basin_ids_all = np.concatenate([
        train_data['basin_ids'],
        val_data['basin_ids'],
        test_data['basin_ids']
    ])
    
    logger.info(f"Total samples across all splits: {len(y_lstm_all):,}")
    
    # Compute per-basin population variance
    basin_var = {}
    unique_basins = np.unique(basin_ids_all)
    
    for basin_id in tqdm(unique_basins, desc="Computing variance"):
        basin_key = str(basin_id)
        mask = basin_ids_all == basin_id
        y_basin = y_lstm_all[mask]
        
        # Remove NaN values
        y_basin_valid = y_basin[~np.isnan(y_basin)]
        
        if len(y_basin_valid) == 0:
            logger.warning(f"Basin {basin_key}: All NaN values, skipping")
            continue
        
        # Population variance (ddof=0)
        variance = float(np.var(y_basin_valid, ddof=0))
        basin_var[basin_key] = variance
    
    logger.info(f"Computed variance for {len(basin_var)} basins")
    
    # Save to JSON
    with open(output_path, 'w') as f:
        json.dump(basin_var, f, indent=2)
    
    logger.info(f"Saved basin population variance to {output_path}")
    
    # Log statistics
    variances = list(basin_var.values())
    logger.info(f"Variance statistics:")
    logger.info(f"  Min:    {np.min(variances):.6f}")
    logger.info(f"  Median: {np.median(variances):.6f}")
    logger.info(f"  Mean:   {np.mean(variances):.6f}")
    logger.info(f"  Max:    {np.max(variances):.6f}")
    
    return basin_var

def main():
    """Main execution function."""
    
    # Parse arguments
    args = parse_args()
    
    # Log header
    logger.info("="*70)
    logger.info(f"CBM Phase 1 - Step 2: Prepare Dataset ({args.mode.upper()} MODE)")
    logger.info("="*70)
    
    try:
        # Validate arguments
        args = validate_args(args)
        logger.info("Argument validation passed")
        
        if args.mode == "encoder":
            # ENCODER MODE - use existing builder
            logger.info("\nConfiguration:")
            logger.info(f"  LSTM outputs: {args.lstm_outputs}")
            logger.info(f"  Cluster assignments: {args.cluster_assignments}")
            logger.info(f"  Output directory: {args.output_dir}")
            logger.info(f"  Train ratio: {args.train_ratio}")
            logger.info(f"  Min samples (train/test): {args.min_samples_train}/{args.min_samples_test}")
            logger.info(f"  Random state: {args.random_state}")
            if args.label_mapping is not None:
                logger.info(f"  Label mapping: {args.label_mapping} (custom)")
            else:
                logger.info(f"  Label mapping: default (6-concept)")
            
            # Create dataset builder
            builder = CBMDatasetBuilder(
                lstm_outputs_path=args.lstm_outputs,
                cluster_assignments_path=args.cluster_assignments,
                output_dir=args.output_dir,
                train_ratio=args.train_ratio,
                min_samples_train=args.min_samples_train,
                min_samples_test=args.min_samples_test,
                random_state=args.random_state,
                label_mapping=args.label_mapping
            )
            
            # Build datasets
            output_paths = builder.build_datasets()
            
        else:
            # DECODER MODE - extreme filtering
            logger.info("\nConfiguration:")
            logger.info(f"  LSTM outputs: {args.lstm_outputs}")
            logger.info(f"  Output directory: {args.output_dir}")
            logger.info(f"  Extreme percentile: {args.extreme_percentile}")
            logger.info(f"  Split ratios (train/val/test): {args.decoder_train_ratio}/{args.decoder_val_ratio}/{args.decoder_test_ratio}")
            logger.info(f"  Min extreme samples per basin: {args.min_extreme_samples}")
            logger.info(f"  Random state: {args.random_state}")
            
            # Build decoder dataset
            output_paths = build_decoder_dataset(args)
            
            # Compute basin population variance for decoder mode
            logger.info("="*70)
            logger.info("Computing Basin Population Variance")
            logger.info("="*70)
            
            # Load the created datasets
            train_data = np.load(output_paths['train'], allow_pickle=True)
            val_data = np.load(output_paths['val'], allow_pickle=True)
            test_data = np.load(output_paths['test'], allow_pickle=True)
            
            # Convert to dicts
            train_data = {key: train_data[key] for key in train_data.files}
            val_data = {key: val_data[key] for key in val_data.files}
            test_data = {key: test_data[key] for key in test_data.files}
            
            # Compute and save basin variance
            basin_var_path = args.output_dir / 'basin_population_variance.json'
            compute_basin_population_variance(
                train_data, val_data, test_data, basin_var_path
            )
            output_paths['basin_variance'] = basin_var_path
        
        # Log success
        logger.info("\n" + "="*70)
        logger.info(f"{args.mode.upper()} datasets created successfully")
        logger.info("="*70)
        logger.info("\nOutput files created:")
        
        for name, path in output_paths.items():
            size_mb = path.stat().st_size / 1024 / 1024
            logger.info(f"  {name:12s}: {path} ({size_mb:.2f} MB)")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error: {str(e)}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
