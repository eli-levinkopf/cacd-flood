"""
Context-Aware Linear Decoder for CBM.

This module implements a context-aware linear decoder that conditions
the linear transformation on static basin features (x_s), enabling
basin-specific decoding while maintaining interpretability.

Architecture:
1. Static features (x_s) generate basin-specific parameters
2. These parameters modulate the concept-to-output transformation
3. Maintains linearity in concepts while adapting to basin context

Author: Eli Levinkopf
Date: November 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class ContextAwareDecoder(nn.Module):
    """
    Context-aware decoder that uses static features to condition linear decoding.
    
    This decoder maintains interpretability by keeping the concept-to-output
    relationship linear, while using static features to generate basin-specific
    parameters that modulate this transformation.
    
    Architecture:
    - Input: concepts c (N, n_concepts) and static features x_s (N, n_static)
    - Static network: x_s -> (weights, bias) for modulating the linear layer
    - Output: y = (W_base + W_mod(x_s)) * c + (b_base + b_mod(x_s))
    
    This allows basin-specific linear transformations while maintaining
    interpretability of concept contributions.
    """
    
    def __init__(
        self,
        n_concepts: int,
        n_static: int,
        n_outputs: int = 1,
        static_hidden_dim: int = 64,
        use_weight_modulation: bool = True,
        use_bias_modulation: bool = True,
        dropout_rate: float = 0.1
    ):
        """
        Initialize context-aware linear decoder.
        
        Args:
            n_concepts: Number of input concepts
            n_static: Number of static features
            n_outputs: Number of outputs (default: 1 for streamflow)
            static_hidden_dim: Hidden dimension for static feature processing
            use_weight_modulation: Whether to modulate weights based on static features
            use_bias_modulation: Whether to modulate bias based on static features
            dropout_rate: Dropout rate for regularization
        """
        super().__init__()
        
        self.n_concepts = n_concepts
        self.n_static = n_static
        self.n_outputs = n_outputs
        self.use_weight_modulation = use_weight_modulation
        self.use_bias_modulation = use_bias_modulation
        
        # Base linear transformation (concept -> output)
        self.base_linear = nn.Linear(n_concepts, n_outputs)
        
        # Static feature processing network
        if use_weight_modulation or use_bias_modulation:
            # Network to process static features
            self.static_processor = nn.Sequential(
                nn.Linear(n_static, static_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(static_hidden_dim, static_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            )
            
            # Generate weight modulation parameters
            if use_weight_modulation:
                self.weight_modulator = nn.Linear(
                    static_hidden_dim, 
                    n_concepts * n_outputs
                )
                # Initialize near zero for stability
                nn.init.zeros_(self.weight_modulator.weight)
                nn.init.zeros_(self.weight_modulator.bias)
            
            # Generate bias modulation parameters
            if use_bias_modulation:
                self.bias_modulator = nn.Linear(static_hidden_dim, n_outputs)
                # Initialize near zero for stability
                nn.init.zeros_(self.bias_modulator.weight)
                nn.init.zeros_(self.bias_modulator.bias)
        
        # Scaling factors for modulation (learnable)
        if use_weight_modulation:
            self.weight_scale = nn.Parameter(torch.ones(1) * 0.1)
        if use_bias_modulation:
            self.bias_scale = nn.Parameter(torch.ones(1) * 0.1)
        
        logger.info(f"Initialized ContextAwareDecoder:")
        logger.info(f"  Concepts: {n_concepts}")
        logger.info(f"  Static features: {n_static}")
        logger.info(f"  Outputs: {n_outputs}")
        logger.info(f"  Weight modulation: {use_weight_modulation}")
        logger.info(f"  Bias modulation: {use_bias_modulation}")
    
    def forward(
        self, 
        concepts: torch.Tensor,
        static_features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with context-aware linear transformation.
        
        Args:
            concepts: Concept values (N, n_concepts)
            static_features: Static basin features (N, n_static)
        
        Returns:
            Dictionary containing:
                - y_hat: Predictions (N, n_outputs)
                - effective_weights: Basin-specific weights (N, n_outputs, n_concepts)
                - effective_bias: Basin-specific bias (N, n_outputs)
        """
        batch_size = concepts.shape[0]
        
        # Start with base linear transformation
        y_hat = self.base_linear(concepts)
        
        # Store effective parameters for interpretability
        effective_weights = self.base_linear.weight.unsqueeze(0).expand(
            batch_size, -1, -1
        )  # (N, n_outputs, n_concepts)
        effective_bias = self.base_linear.bias.unsqueeze(0).expand(
            batch_size, -1
        )  # (N, n_outputs)
        
        # Apply context-aware modulation if enabled
        if self.use_weight_modulation or self.use_bias_modulation:
            # Process static features
            static_hidden = self.static_processor(static_features)  # (N, hidden_dim)
            
            # Modulate weights
            if self.use_weight_modulation:
                weight_mod = self.weight_modulator(static_hidden)  # (N, n_concepts * n_outputs)
                weight_mod = weight_mod.view(batch_size, self.n_outputs, self.n_concepts)
                weight_mod = weight_mod * self.weight_scale
                
                # Apply weight modulation
                effective_weights = effective_weights + weight_mod
                
                # Recompute output with modulated weights
                # y = sum_i (w_i * c_i) for each output
                y_hat = torch.bmm(
                    effective_weights,  # (N, n_outputs, n_concepts)
                    concepts.unsqueeze(-1)  # (N, n_concepts, 1)
                ).squeeze(-1)  # (N, n_outputs)
                
                # Add base bias
                y_hat = y_hat + self.base_linear.bias
            
            # Modulate bias
            if self.use_bias_modulation:
                bias_mod = self.bias_modulator(static_hidden)  # (N, n_outputs)
                bias_mod = bias_mod * self.bias_scale
                
                # Apply bias modulation
                effective_bias = effective_bias + bias_mod
                y_hat = y_hat + bias_mod
        
        # Squeeze output if single target
        if self.n_outputs == 1:
            y_hat = y_hat.squeeze(-1)
        
        return {
            'y_hat': y_hat,
            'effective_weights': effective_weights,
            'effective_bias': effective_bias
        }
    
    def get_concept_importance(
        self,
        static_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Get basin-specific concept importance scores.
        
        Args:
            static_features: Static features for basins (N, n_static)
        
        Returns:
            Importance scores for each concept (N, n_concepts)
        """
        with torch.no_grad():
            batch_size = static_features.shape[0]
            
            # Start with base weights
            importance = self.base_linear.weight.abs().unsqueeze(0).expand(
                batch_size, -1, -1
            )  # (N, n_outputs, n_concepts)
            
            # Add modulation if enabled
            if self.use_weight_modulation:
                static_hidden = self.static_processor(static_features)
                weight_mod = self.weight_modulator(static_hidden)
                weight_mod = weight_mod.view(batch_size, self.n_outputs, self.n_concepts)
                weight_mod = weight_mod * self.weight_scale
                
                # Effective weights
                importance = (importance + weight_mod).abs()
            
            # Average across outputs if multiple
            if self.n_outputs > 1:
                importance = importance.mean(dim=1)
            else:
                importance = importance.squeeze(1)
            
            return importance


class SimplifiedContextLinearDecoder(nn.Module):
    """
    Simplified version that generates a separate linear layer per basin group.
    
    This approach clusters basins by static features and learns a separate
    linear decoder for each cluster, providing a balance between flexibility
    and parameter efficiency.
    """
    
    def __init__(
        self,
        n_concepts: int,
        n_static: int,
        n_outputs: int = 1,
        n_clusters: int = 20,
        temperature: float = 1.0
    ):
        """
        Initialize simplified context-aware decoder.
        
        Args:
            n_concepts: Number of input concepts
            n_static: Number of static features
            n_outputs: Number of outputs
            n_clusters: Number of basin clusters
            temperature: Temperature for soft cluster assignment
        """
        super().__init__()
        
        self.n_concepts = n_concepts
        self.n_static = n_static
        self.n_outputs = n_outputs
        self.n_clusters = n_clusters
        self.temperature = temperature
        
        # Cluster assignment network
        self.cluster_net = nn.Sequential(
            nn.Linear(n_static, 32),
            nn.ReLU(),
            nn.Linear(32, n_clusters)
        )
        
        # Linear decoders for each cluster
        self.cluster_decoders = nn.ModuleList([
            nn.Linear(n_concepts, n_outputs)
            for _ in range(n_clusters)
        ])
        
        logger.info(f"Initialized SimplifiedContextLinearDecoder:")
        logger.info(f"  Concepts: {n_concepts}")
        logger.info(f"  Static features: {n_static}")
        logger.info(f"  Clusters: {n_clusters}")
    
    def forward(
        self,
        concepts: torch.Tensor,
        static_features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with cluster-based linear decoding.
        
        Args:
            concepts: Concept values (N, n_concepts)
            static_features: Static basin features (N, n_static)
        
        Returns:
            Dictionary with predictions and cluster assignments
        """
        # Get soft cluster assignments
        cluster_logits = self.cluster_net(static_features)  # (N, n_clusters)
        cluster_probs = F.softmax(cluster_logits / self.temperature, dim=-1)
        
        # Apply each cluster's decoder
        outputs = []
        for i, decoder in enumerate(self.cluster_decoders):
            cluster_output = decoder(concepts)  # (N, n_outputs)
            if self.n_outputs == 1:
                cluster_output = cluster_output.squeeze(-1)
            outputs.append(cluster_output)
        
        outputs = torch.stack(outputs, dim=1)  # (N, n_clusters) or (N, n_clusters, n_outputs)
        
        # Weighted combination based on cluster probabilities
        if self.n_outputs == 1:
            y_hat = (outputs * cluster_probs).sum(dim=1)
        else:
            y_hat = torch.bmm(
                cluster_probs.unsqueeze(1),  # (N, 1, n_clusters)
                outputs  # (N, n_clusters, n_outputs)
            ).squeeze(1)
        
        return {
            'y_hat': y_hat,
            'cluster_probs': cluster_probs,
            'cluster_outputs': outputs
        }
