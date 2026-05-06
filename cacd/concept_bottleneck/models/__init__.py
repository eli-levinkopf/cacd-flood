"""
Concept Bottleneck Model components.

This package contains the neural network models for the Concept Bottleneck architecture:
- ConceptEncoder: Maps LSTM hidden states to concept probabilities
- SurrogateDecoder: Maps concept probabilities to streamflow predictions
"""

from .concept_encoder import ConceptEncoder
from .encoder_utils import create_encoder_from_config
from .surrogate_decoder import SurrogateDecoder, create_decoder_from_config

__all__ = [
    'ConceptEncoder',
    'create_encoder_from_config',
    'SurrogateDecoder',
    'create_decoder_from_config'
]
