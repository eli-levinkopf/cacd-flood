"""
Concept Bottleneck Model (CBM) Implementation.

This package implements a Concept Bottleneck Model for hydrological LSTM interpretability.
The CBM learns to predict human-interpretable cluster concepts from LSTM hidden states,
then uses these concepts to predict streamflow.

Modules:
    data: Data extraction and preprocessing utilities
    models: CBM architecture implementations
    training: Training scripts and utilities
    evaluation: Model evaluation and analysis tools
"""

__version__ = "0.1.0"
__author__ = "Eli Levinkopf"

from .data.lstm_output_extractor import LSTMOutputExtractor
from .data.cbm_dataset_builder import CBMDatasetBuilder

__all__ = [
    "LSTMOutputExtractor",
    "CBMDatasetBuilder",
]
