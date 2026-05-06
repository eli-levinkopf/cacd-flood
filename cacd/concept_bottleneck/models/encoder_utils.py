"""
Utility functions for Concept Encoder.

This module provides helper functions for creating and configuring
ConceptEncoder instances.
"""

import logging
from typing import Dict, Any
from .concept_encoder import ConceptEncoder

logger = logging.getLogger(__name__)


def create_encoder_from_config(config: Dict[str, Any]) -> ConceptEncoder:
    """
    Create a ConceptEncoder instance from a configuration dictionary.
    
    This factory function simplifies the creation of ConceptEncoder instances
    by accepting a configuration dictionary and handling default values.
    
    Args:
        config: Dictionary with keys:
            - hidden_dim: int, dimension of LSTM hidden states (default: 256)
            - n_concepts: int, number of concept clusters (default: 6)
            - intermediate_dims: List[int], hidden layer dimensions (default: [64, 32])
            - dropout_rate: float, dropout probability (default: 0.2)
            - activation: str, activation function name (default: 'relu')
    
    Returns:
        Configured ConceptEncoder instance
    
    Example:
        >>> config = {
        ...     'hidden_dim': 256,
        ...     'n_concepts': 6,
        ...     'intermediate_dims': [128, 64, 32],
        ...     'dropout_rate': 0.3
        ... }
        >>> encoder = create_encoder_from_config(config)
    """
    # Extract configuration with defaults
    hidden_dim = config.get('hidden_dim', 256)
    n_concepts = config.get('n_concepts', 6)
    intermediate_dims = config.get('intermediate_dims', [64, 32])
    dropout_rate = config.get('dropout_rate', 0.2)
    activation = config.get('activation', 'relu')
    
    # Log configuration
    logger.info("Creating ConceptEncoder with configuration:")
    logger.info(f"  hidden_dim: {hidden_dim}")
    logger.info(f"  n_concepts: {n_concepts}")
    logger.info(f"  intermediate_dims: {intermediate_dims}")
    logger.info(f"  dropout_rate: {dropout_rate}")
    logger.info(f"  activation: {activation}")
    
    # Create and return encoder
    encoder = ConceptEncoder(
        hidden_dim=hidden_dim,
        n_concepts=n_concepts,
        intermediate_dims=intermediate_dims,
        dropout_rate=dropout_rate,
        activation=activation
    )
    
    # Log model statistics
    total_params = encoder.count_parameters()
    logger.info(f"Created encoder with {total_params:,} parameters")
    
    return encoder
