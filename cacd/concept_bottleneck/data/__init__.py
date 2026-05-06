"""
Data processing utilities for Concept Bottleneck Model.

This module provides tools for:
- Extracting LSTM hidden states and outputs
- Building train/test datasets with cluster labels
- Handling data loading and preprocessing
"""

from .lstm_output_extractor import LSTMOutputExtractor
from .cbm_dataset_builder import CBMDatasetBuilder

__all__ = [
    "LSTMOutputExtractor",
    "CBMDatasetBuilder",
]
