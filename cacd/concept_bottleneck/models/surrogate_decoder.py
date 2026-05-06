"""
Surrogate Decoder for Concept Bottleneck Model.

This module implements the decoder that maps concept probabilities to streamflow predictions.
The decoder learns to predict what the LSTM would predict, given only concept representations.
"""

import torch
import torch.nn as nn
from typing import List, Optional


class SurrogateDecoder(nn.Module):
    """
    Decoder network that predicts streamflow from concept probabilities.
    
    Architecture:
        - Phase 1 (Concept-Only): concept_probs → hidden layers → streamflow
        - Phase 2 (With Static): [concept_probs || static_features] → hidden layers → streamflow
    
    Args:
        n_concepts: Number of concept clusters
        hidden_dims: List of hidden layer dimensions (default: [16])
        dropout_rate: Dropout probability for regularization (default: 0.1)
        use_static: Whether to include static features (default: False)
        static_dim: Dimension of static features (default: 0)
        activation: Activation function name (default: "relu")
    
    Example:
        >>> decoder = SurrogateDecoder(n_concepts=6, hidden_dims=[16])
        >>> concept_probs = torch.rand(32, 6)  # batch_size=32
        >>> predictions = decoder(concept_probs)
        >>> predictions.shape
        torch.Size([32, 1])
    """
    
    def __init__(
        self,
        n_concepts: int,
        hidden_dims: List[int] = [16],
        dropout_rate: float = 0.1,
        use_static: bool = False,
        static_dim: int = 0,
        activation: str = "relu"
    ):
        super(SurrogateDecoder, self).__init__()
        
        self.n_concepts = n_concepts
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        self.use_static = use_static
        self.static_dim = static_dim
        self.activation = activation
        
        # Validate inputs
        if use_static and static_dim <= 0:
            raise ValueError("static_dim must be > 0 when use_static=True")
        
        # Get activation function
        if activation.lower() == "relu":
            self.act_fn = nn.ReLU()
        elif activation.lower() == "leakyrelu":
            self.act_fn = nn.LeakyReLU(0.1)
        elif activation.lower() == "elu":
            self.act_fn = nn.ELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Build network
        self.layers = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        
        # Input dimension
        input_dim = n_concepts + (static_dim if use_static else 0)
        
        # Hidden layers
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            self.layers.append(nn.Linear(prev_dim, hidden_dim))
            self.dropouts.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer (no activation for regression)
        self.output_layer = nn.Linear(prev_dim, 1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights using Xavier initialization."""
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        
        nn.init.xavier_uniform_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)
    
    def forward(
        self,
        concept_probs: torch.Tensor,
        static_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through the decoder.
        
        Args:
            concept_probs: Concept probability distribution
                          Shape: (batch_size, n_concepts)
            static_features: Optional static features
                           Shape: (batch_size, static_dim)
        
        Returns:
            Streamflow predictions
            Shape: (batch_size, 1)
        
        Raises:
            ValueError: If static_features is required but not provided, or vice versa
        """
        # Validate inputs
        if self.use_static:
            if static_features is None:
                raise ValueError("static_features required when use_static=True")
            if static_features.shape[1] != self.static_dim:
                raise ValueError(
                    f"Expected static_features with dim {self.static_dim}, "
                    f"got {static_features.shape[1]}"
                )
            # Concatenate concept probs with static features
            x = torch.cat([concept_probs, static_features], dim=-1)
        else:
            if static_features is not None:
                raise ValueError("static_features provided but use_static=False")
            x = concept_probs
        
        # Forward through hidden layers
        for layer, dropout in zip(self.layers, self.dropouts):
            x = layer(x)
            x = self.act_fn(x)
            x = dropout(x)
        
        # Output layer (no activation)
        prediction = self.output_layer(x)
        
        return prediction
    
    def predict(
        self,
        concept_probs: torch.Tensor,
        static_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Inference wrapper (same as forward but explicit name).
        
        Args:
            concept_probs: Concept probabilities (batch_size, n_concepts)
            static_features: Optional static features (batch_size, static_dim)
        
        Returns:
            Streamflow predictions (batch_size, 1)
        """
        return self.forward(concept_probs, static_features)
    
    def get_config(self) -> dict:
        """
        Get model configuration.
        
        Returns:
            Dictionary containing model configuration
        """
        return {
            'n_concepts': self.n_concepts,
            'hidden_dims': self.hidden_dims,
            'dropout_rate': self.dropout_rate,
            'use_static': self.use_static,
            'static_dim': self.static_dim,
            'activation': self.activation
        }
    
    def count_parameters(self) -> int:
        """
        Count total trainable parameters.
        
        Returns:
            Number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_decoder_from_config(config: dict) -> SurrogateDecoder:
    """
    Create a SurrogateDecoder from a configuration dictionary.
    
    Args:
        config: Dictionary with decoder configuration
    
    Returns:
        Initialized SurrogateDecoder
    
    Example:
        >>> config = {
        ...     'n_concepts': 6,
        ...     'hidden_dims': [16],
        ...     'dropout_rate': 0.1
        ... }
        >>> decoder = create_decoder_from_config(config)
    """
    return SurrogateDecoder(**config)
