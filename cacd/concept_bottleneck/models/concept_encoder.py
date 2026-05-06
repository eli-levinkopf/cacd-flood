"""
Concept Encoder for Concept Bottleneck Model.

This module implements the encoder component that maps LSTM hidden states
to concept probabilities (cluster assignments).
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Union
import numpy as np

logger = logging.getLogger(__name__)

class ConceptEncoder(nn.Module):
    """
    Neural network encoder that maps LSTM hidden states to concept probabilities.
    
    The encoder learns to predict which concept cluster a sample belongs to
    based on the LSTM's internal representation (hidden state).
    
    Architecture:
        Input (h_lstm) → Linear → ReLU → Dropout → Linear → ReLU → Dropout → Linear → Output
        
    Args:
        hidden_dim: Dimension of LSTM hidden states (input dimension)
        n_concepts: Number of concept clusters (output dimension)
        intermediate_dims: List of hidden layer dimensions, default [64, 32]
        dropout_rate: Dropout probability for regularization, default 0.2
        activation: Activation function name ('relu', 'leaky_relu', 'elu'), default 'relu'
    """
    
    def __init__(
        self,
        hidden_dim: int = 256,
        n_concepts: int = 6,
        intermediate_dims: Optional[List[int]] = None,
        dropout_rate: float = 0.2,
        activation: str = 'relu'
    ):
        """Initialize the Concept Encoder."""
        super(ConceptEncoder, self).__init__()
        
        # Set default intermediate dimensions if not provided
        if intermediate_dims is None:
            intermediate_dims = [64, 32]
        
        # Store configuration
        self.hidden_dim = hidden_dim
        self.n_concepts = n_concepts
        self.intermediate_dims = intermediate_dims
        self.dropout_rate = dropout_rate
        self.activation_name = activation
        
        # Choose activation function
        activation_functions = {
            'relu': nn.ReLU(),
            'leaky_relu': nn.LeakyReLU(0.01),
            'elu': nn.ELU()
        }
        
        if activation not in activation_functions:
            raise ValueError(f"Unsupported activation: {activation}. Choose from {list(activation_functions.keys())}")
        
        self.activation = activation_functions[activation]
        
        # Build the network layers
        layers = []
        input_dim = hidden_dim
        
        # Add intermediate layers
        for i, output_dim in enumerate(intermediate_dims):
            # Linear layer
            layers.append(nn.Linear(input_dim, output_dim))
            # Activation
            layers.append(self.activation)
            # Dropout (for regularization)
            layers.append(nn.Dropout(dropout_rate))
            
            input_dim = output_dim
        
        # Create the feature extraction network
        self.feature_extractor = nn.Sequential(*layers)
        
        # Output layer (no activation - returns logits for CrossEntropyLoss)
        self.output_layer = nn.Linear(input_dim, n_concepts)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self, 
        h_lstm: torch.Tensor, 
        return_probs: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through the encoder.
        
        Args:
            h_lstm: LSTM hidden states, shape (batch_size, hidden_dim)
            return_probs: If True, return softmax probabilities; 
                         if False, return raw logits (for training with CrossEntropyLoss)
        
        Returns:
            Tensor of shape (batch_size, n_concepts)
            - If return_probs=False: raw logits for each concept
            - If return_probs=True: probability distribution over concepts
        """
        # Validate input shape
        if h_lstm.dim() != 2:
            raise ValueError(f"Expected 2D input (batch_size, hidden_dim), got shape {h_lstm.shape}")
        
        if h_lstm.shape[1] != self.hidden_dim:
            raise ValueError(f"Input dimension {h_lstm.shape[1]} doesn't match hidden_dim {self.hidden_dim}")
        
        # Pass through feature extractor
        features = self.feature_extractor(h_lstm)
        
        # Get output logits
        logits = self.output_layer(features)
        
        # Return probabilities or logits
        if return_probs:
            return F.softmax(logits, dim=-1)
        else:
            return logits
    
    def predict_concept(self, h_lstm: torch.Tensor) -> torch.Tensor:
        """
        Predict the dominant concept for each sample.
        
        Args:
            h_lstm: LSTM hidden states, shape (batch_size, hidden_dim)
        
        Returns:
            Tensor of shape (batch_size,) containing concept indices
        """
        with torch.no_grad():
            # Get probability distribution
            probs = self.forward(h_lstm, return_probs=True)
            
            # Return index of maximum probability
            return torch.argmax(probs, dim=-1)
    
    def get_concept_distribution(self, h_lstm: torch.Tensor) -> torch.Tensor:
        """
        Get the full probability distribution over concepts.
        
        Args:
            h_lstm: LSTM hidden states, shape (batch_size, hidden_dim)
        
        Returns:
            Tensor of shape (batch_size, n_concepts) with probability distributions
        """
        with torch.no_grad():
            return self.forward(h_lstm, return_probs=True)
    
    def get_top_k_concepts(
        self, 
        h_lstm: torch.Tensor, 
        k: int = 3
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get the top-k most likely concepts and their probabilities.
        
        Args:
            h_lstm: LSTM hidden states, shape (batch_size, hidden_dim)
            k: Number of top concepts to return
        
        Returns:
            Tuple of:
            - indices: Tensor of shape (batch_size, k) with concept indices
            - probs: Tensor of shape (batch_size, k) with corresponding probabilities
        """
        with torch.no_grad():
            probs = self.forward(h_lstm, return_probs=True)
            
            # Get top-k values and indices
            top_probs, top_indices = torch.topk(probs, k=min(k, self.n_concepts), dim=-1)
            
            return top_indices, top_probs
    
    def get_entropy(self, h_lstm: torch.Tensor) -> torch.Tensor:
        """
        Calculate the entropy of the concept distribution.
        
        Higher entropy indicates more uncertainty in the concept assignment.
        
        Args:
            h_lstm: LSTM hidden states, shape (batch_size, hidden_dim)
        
        Returns:
            Tensor of shape (batch_size,) with entropy values
        """
        with torch.no_grad():
            probs = self.forward(h_lstm, return_probs=True)
            
            # Calculate entropy: -sum(p * log(p))
            # Add small epsilon to avoid log(0)
            log_probs = torch.log(probs + 1e-8)
            entropy = -torch.sum(probs * log_probs, dim=-1)
            
            return entropy
    
    def get_confidence(self, h_lstm: torch.Tensor) -> torch.Tensor:
        """
        Get the confidence (maximum probability) for each prediction.
        
        Args:
            h_lstm: LSTM hidden states, shape (batch_size, hidden_dim)
        
        Returns:
            Tensor of shape (batch_size,) with confidence scores [0, 1]
        """
        with torch.no_grad():
            probs = self.forward(h_lstm, return_probs=True)
            confidence, _ = torch.max(probs, dim=-1)
            return confidence
    
    def count_parameters(self) -> int:
        """
        Count the total number of trainable parameters.
        
        Returns:
            Total number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_layer_info(self) -> dict:
        """
        Get information about the network architecture.
        
        Returns:
            Dictionary with layer information
        """
        info = {
            'input_dim': self.hidden_dim,
            'output_dim': self.n_concepts,
            'intermediate_dims': self.intermediate_dims,
            'dropout_rate': self.dropout_rate,
            'activation': self.activation_name,
            'total_parameters': self.count_parameters(),
            'layers': []
        }
        
        # Add detailed layer information
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                info['layers'].append({
                    'name': name,
                    'type': 'Linear',
                    'input_features': module.in_features,
                    'output_features': module.out_features,
                    'parameters': module.weight.numel() + (module.bias.numel() if module.bias is not None else 0)
                })
        
        return info
