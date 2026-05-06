import numpy as np
import torch
from typing import Dict


def robust_extreme_filter_fn(y, basin_ids, basin_thresholds: Dict[str, Dict[str, float]]):
    """
    Select sequences where the target streamflow (from y) is above the extreme threshold
    for each basin. Uses preprocessed thresholds based on full historical records.

    Args:
        y: Array or tensor of shape [n_sequences, 1]
        basin_ids: Array of shape [n_sequences] with basin IDs
        basin_thresholds: Dict mapping basin_id to {'extreme_thr': X, 'median_lower_thr': Y, 'median_upper_thr': Z}
        
    Returns:
        A boolean mask of shape [n_sequences]
    """
    targets = y.squeeze(1) if y.ndim > 1 else y
    targets_np = targets.cpu().numpy() if torch.is_tensor(targets) else targets
    
    mask = np.zeros_like(targets_np, dtype=bool)
    
    for i, (basin_id, target) in enumerate(zip(basin_ids, targets_np)):
        if basin_id in basin_thresholds and not np.isnan(target):
            threshold = basin_thresholds[basin_id]['extreme_thr']
            mask[i] = target >= threshold
    
    return mask


def robust_median_filter_fn(y, basin_ids, basin_thresholds: Dict[str, Dict[str, float]]):
    """
    Select sequences where the target streamflow (from y) is between the lower and upper
    median thresholds for each basin. Uses preprocessed thresholds based on full historical records.

    Args:
        y: Array or tensor of shape [n_sequences, 1]
        basin_ids: Array of shape [n_sequences] with basin IDs
        basin_thresholds: Dict mapping basin_id to {'extreme_thr': X, 'median_lower_thr': Y, 'median_upper_thr': Z}
        
    Returns:
        A boolean mask of shape [n_sequences]
    """
    targets = y.squeeze(1) if y.ndim > 1 else y
    targets_np = targets.cpu().numpy() if torch.is_tensor(targets) else targets
    
    mask = np.zeros_like(targets_np, dtype=bool)
    
    for i, (basin_id, target) in enumerate(zip(basin_ids, targets_np)):
        if basin_id in basin_thresholds and not np.isnan(target):
            lower_threshold = basin_thresholds[basin_id]['median_lower_thr']
            upper_threshold = basin_thresholds[basin_id]['median_upper_thr']
            mask[i] = (lower_threshold <= target <= upper_threshold)
    
    return mask


def get_robust_filter_fn(filter_type: str, basin_thresholds: Dict[str, Dict[str, float]]):
    """
    Get a filter function for the specified filter type.
    
    Args:
        filter_type (str): Either "extreme" or "median"
        basin_thresholds: Dict mapping basin_id to {'extreme_thr': X, 'median_lower_thr': Y, 'median_upper_thr': Z}
        
    Returns:
        A filter function that takes (y, basin_ids) and returns a boolean mask
    """
    if filter_type.lower() == "extreme":
        return lambda y, basin_ids: robust_extreme_filter_fn(y, basin_ids, basin_thresholds)
    elif filter_type.lower() == "median":
        return lambda y, basin_ids: robust_median_filter_fn(y, basin_ids, basin_thresholds)
    else:
        raise ValueError(f"Invalid filter_type: {filter_type}. Choose 'extreme' or 'median'") 