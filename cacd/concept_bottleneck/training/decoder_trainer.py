"""
Decoder Trainer for Concept Bottleneck Model.

This module provides training utilities for the SurrogateDecoder that learns
to predict streamflow from concept probabilities.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import json

from ..models.surrogate_decoder import SurrogateDecoder
from ..models.context_aware_decoder import (
    ContextAwareDecoder,
    SimplifiedContextLinearDecoder
)
from .training_utils import (
    EarlyStopping,
    plot_training_history,
    calculate_nse,
    calculate_rmse
)

logger = logging.getLogger(__name__)

def save_checkpoint(model, optimizer, epoch, metric, path):
    """Save model checkpoint."""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metric': metric
    }, path)

def load_checkpoint(model, optimizer, path):
    """Load model checkpoint."""
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint.get('epoch', 0), checkpoint.get('metric', 0)

class DecoderTrainer:
    """
    Trainer for decoder models (SurrogateDecoder or Context-Aware decoders).
    
    Handles training loop, validation, checkpointing, and evaluation
    for decoders that predict streamflow from concept probabilities.
    Supports both standard and context-aware (using static features) decoders.
    """
    
    def __init__(
        self,
        decoder: Union[SurrogateDecoder, ContextAwareDecoder, SimplifiedContextLinearDecoder],
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        output_dir: Optional[Path] = None
    ):
        """
        Initialize decoder trainer.
        
        Args:
            decoder: Decoder model (SurrogateDecoder or context-aware variants)
            device: Device for training ('cuda' or 'cpu')
            output_dir: Directory to save outputs
        """
        self.decoder = decoder.to(device)
        self.device = device
        self.output_dir = Path(output_dir) if output_dir else Path('.')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Check if decoder is context-aware (needs static features)
        self.is_context_aware = isinstance(decoder, (ContextAwareDecoder, SimplifiedContextLinearDecoder))
        
        # Training components (initialized in setup_training)
        self.optimizer = None
        self.criterion = None
        self.scheduler = None
        self.early_stopping = None
        
        # Data loaders (initialized in prepare_data)
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_nse': [],
            'val_rmse': [],
            'learning_rate': []
        }
        
        logger.info(f"Initialized DecoderTrainer on device: {device}")
        logger.info(f"Output directory: {self.output_dir}")
    
    def prepare_data(
        self,
        train_concept_probs: np.ndarray,
        train_y_streamflow: np.ndarray,
        val_concept_probs: np.ndarray,
        val_y_streamflow: np.ndarray,
        test_concept_probs: np.ndarray,
        test_y_streamflow: np.ndarray,
        batch_size: int = 256,
        train_static_features: Optional[np.ndarray] = None,
        val_static_features: Optional[np.ndarray] = None,
        test_static_features: Optional[np.ndarray] = None
    ):
        """
        Prepare data loaders from pre-computed concept probabilities.
        
        Args:
            train_concept_probs: Training concept probabilities (N_train, n_concepts)
            train_y_streamflow: Training targets (N_train,)
            val_concept_probs: Validation concept probabilities (N_val, n_concepts)
            val_y_streamflow: Validation targets (N_val,)
            test_concept_probs: Test concept probabilities (N_test, n_concepts)
            test_y_streamflow: Test targets (N_test,)
            batch_size: Batch size for data loaders
            train_static_features: Training static features (N_train, n_static) for context-aware decoders
            val_static_features: Validation static features (N_val, n_static)
            test_static_features: Test static features (N_test, n_static)
        """
        logger.info("Preparing data loaders...")
        
        # Check if static features are required
        if self.is_context_aware:
            if train_static_features is None or val_static_features is None or test_static_features is None:
                raise ValueError("Context-aware decoder requires static features (x_s)")
            logger.info(f"Using static features: shape {train_static_features.shape[1]}")
        
        # Convert to tensors
        train_cp = torch.FloatTensor(train_concept_probs)
        train_y = torch.FloatTensor(train_y_streamflow).unsqueeze(1)
        val_cp = torch.FloatTensor(val_concept_probs)
        val_y = torch.FloatTensor(val_y_streamflow).unsqueeze(1)
        test_cp = torch.FloatTensor(test_concept_probs)
        test_y = torch.FloatTensor(test_y_streamflow).unsqueeze(1)
        
        # Create datasets based on decoder type
        if self.is_context_aware:
            train_xs = torch.FloatTensor(train_static_features)
            val_xs = torch.FloatTensor(val_static_features)
            test_xs = torch.FloatTensor(test_static_features)
            
            train_dataset = TensorDataset(train_cp, train_xs, train_y)
            val_dataset = TensorDataset(val_cp, val_xs, val_y)
            test_dataset = TensorDataset(test_cp, test_xs, test_y)
        else:
            train_dataset = TensorDataset(train_cp, train_y)
            val_dataset = TensorDataset(val_cp, val_y)
            test_dataset = TensorDataset(test_cp, test_y)
        
        # Create data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True if self.device == 'cuda' else False
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True if self.device == 'cuda' else False
        )
        
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True if self.device == 'cuda' else False
        )
        
        logger.info(f"Data loaders created:")
        logger.info(f"  Train: {len(train_dataset)} samples, {len(self.train_loader)} batches")
        logger.info(f"  Val:   {len(val_dataset)} samples, {len(self.val_loader)} batches")
        logger.info(f"  Test:  {len(test_dataset)} samples, {len(self.test_loader)} batches")
        logger.info(f"  Batch size: {batch_size}")
    
    def setup_training(
        self,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        optimizer_type: str = 'adam',
        scheduler_type: str = 'cosine',
        early_stopping_patience: int = 10,
        **scheduler_kwargs
    ):
        """
        Set up training components.
        
        Args:
            learning_rate: Initial learning rate
            weight_decay: Weight decay for regularization
            optimizer_type: Optimizer type ('adam' or 'sgd')
            scheduler_type: Scheduler type ('none', 'step', 'cosine', 'plateau')
            early_stopping_patience: Patience for early stopping
            **scheduler_kwargs: Additional scheduler arguments
        """
        logger.info("Setting up training components...")
        
        # Loss function (MSE for regression)
        self.criterion = nn.MSELoss()
        
        # Optimizer
        if optimizer_type.lower() == 'adam':
            self.optimizer = torch.optim.Adam(
                self.decoder.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_type.lower() == 'sgd':
            self.optimizer = torch.optim.SGD(
                self.decoder.parameters(),
                lr=learning_rate,
                momentum=0.9,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
        
        # Learning rate scheduler
        if scheduler_type == 'none':
            self.scheduler = None
        elif scheduler_type == 'step':
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                **scheduler_kwargs
            )
        elif scheduler_type == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                **scheduler_kwargs
            )
        elif scheduler_type == 'plateau':
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',  # Maximize NSE
                **scheduler_kwargs
            )
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_type}")
        
        # Early stopping (based on NSE - higher is better)
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            mode='max',  # Maximize NSE
            min_delta=1e-4
        )
        
        logger.info(f"Training setup:")
        logger.info(f"  Optimizer: {optimizer_type}")
        logger.info(f"  Learning rate: {learning_rate}")
        logger.info(f"  Weight decay: {weight_decay}")
        logger.info(f"  Scheduler: {scheduler_type}")
        logger.info(f"  Early stopping patience: {early_stopping_patience}")
    
    def train_epoch(self) -> float:
        """
        Train for one epoch.
        
        Returns:
            Average training loss for the epoch
        """
        self.decoder.train()
        total_loss = 0.0
        n_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc="Training", leave=False)
        for batch in progress_bar:
            if self.is_context_aware:
                concept_probs, static_features, y_streamflow = batch
                static_features = static_features.to(self.device)
            else:
                concept_probs, y_streamflow = batch
                
            # Move to device
            concept_probs = concept_probs.to(self.device)
            y_streamflow = y_streamflow.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            if self.is_context_aware:
                output = self.decoder(concept_probs, static_features)
                predictions = output['y_hat'].unsqueeze(1) if len(output['y_hat'].shape) == 1 else output['y_hat']
            else:
                predictions = self.decoder(concept_probs)
                
            loss = self.criterion(predictions, y_streamflow)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Track loss
            total_loss += loss.item()
            n_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / n_batches
        return avg_loss
    
    def validate(self) -> Dict[str, float]:
        """
        Validate the model.
        
        Returns:
            Dictionary with validation metrics (loss, NSE, RMSE)
        """
        self.decoder.eval()
        total_loss = 0.0
        n_batches = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in self.val_loader:
                if self.is_context_aware:
                    concept_probs, static_features, y_streamflow = batch
                    static_features = static_features.to(self.device)
                else:
                    concept_probs, y_streamflow = batch
                    
                # Move to device
                concept_probs = concept_probs.to(self.device)
                y_streamflow = y_streamflow.to(self.device)
                
                # Forward pass
                if self.is_context_aware:
                    output = self.decoder(concept_probs, static_features)
                    predictions = output['y_hat'].unsqueeze(1) if len(output['y_hat'].shape) == 1 else output['y_hat']
                else:
                    predictions = self.decoder(concept_probs)
                    
                loss = self.criterion(predictions, y_streamflow)
                
                # Track metrics
                total_loss += loss.item()
                n_batches += 1
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(y_streamflow.cpu().numpy())
        
        # Concatenate all predictions and targets
        all_predictions = np.concatenate(all_predictions, axis=0).flatten()
        all_targets = np.concatenate(all_targets, axis=0).flatten()
        
        # Calculate metrics
        avg_loss = total_loss / n_batches
        nse = calculate_nse(all_targets, all_predictions)
        rmse = calculate_rmse(all_targets, all_predictions)
        
        return {
            'loss': avg_loss,
            'nse': nse,
            'rmse': rmse
        }
    
    def fit(
        self,
        n_epochs: int = 50,
        checkpoint_interval: int = 10,
        verbose: bool = True
    ):
        """
        Train the decoder.
        
        Args:
            n_epochs: Maximum number of epochs
            checkpoint_interval: Save checkpoint every N epochs
            verbose: Print training progress
        """
        logger.info(f"Starting training for {n_epochs} epochs...")
        
        best_nse = -np.inf
        
        for epoch in range(1, n_epochs + 1):
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            val_loss = val_metrics['loss']
            val_nse = val_metrics['nse']
            val_rmse = val_metrics['rmse']
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_nse'].append(val_nse)
            self.history['val_rmse'].append(val_rmse)
            self.history['learning_rate'].append(current_lr)
            
            # Log progress
            if verbose:
                logger.info(
                    f"Epoch {epoch}/{n_epochs} - "
                    f"Train Loss: {train_loss:.4f}, "
                    f"Val Loss: {val_loss:.4f}, "
                    f"Val NSE: {val_nse:.4f}, "
                    f"Val RMSE: {val_rmse:.4f}, "
                    f"LR: {current_lr:.6f}"
                )
            
            # Update learning rate
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_nse)
                else:
                    self.scheduler.step()
            
            # Save best model
            if val_nse > best_nse:
                best_nse = val_nse
                save_checkpoint(
                    self.decoder,
                    self.optimizer,
                    epoch,
                    val_nse,
                    self.output_dir / 'best_model.pt'
                )
                logger.info(f"  → Saved best model (NSE: {val_nse:.4f})")
            
            # Periodic checkpoint
            if epoch % checkpoint_interval == 0:
                save_checkpoint(
                    self.decoder,
                    self.optimizer,
                    epoch,
                    val_nse,
                    self.output_dir / f'checkpoint_epoch_{epoch}.pt'
                )
            
            # Early stopping
            self.early_stopping(val_nse)
            if self.early_stopping.early_stop:
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break
        
        # Save final model
        save_checkpoint(
            self.decoder,
            self.optimizer,
            epoch,
            val_nse,
            self.output_dir / 'final_model.pt'
        )
        
        # Save training history
        history_path = self.output_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        logger.info(f"Saved training history to {history_path}")
        
        # Plot training curves
        try:
            plot_training_history(
                self.history,
                self.output_dir / 'training_curves.png',
                metric_name='NSE'
            )
            logger.info("Saved training curves plot")
        except Exception as e:
            logger.warning(f"Failed to plot training curves: {e}")
        
        logger.info(f"Training complete! Best validation NSE: {best_nse:.4f}")
        
        # Return history
        return self.history
    
    def evaluate(self, load_best: bool = True) -> Dict[str, float]:
        """
        Evaluate the decoder on the test set.
        
        Args:
            load_best: Load best model before evaluation
            
        Returns:
            Dictionary with fidelity metrics (decoder vs LSTM predictions)
        """
        if load_best:
            best_model_path = self.output_dir / 'best_model.pt'
            if best_model_path.exists():
                logger.info("Loading best model for evaluation...")
                load_checkpoint(self.decoder, self.optimizer, best_model_path)
            else:
                logger.warning("Best model not found, using current model")
        
        logger.info("Evaluating on test set...")
        self.decoder.eval()
        
        all_predictions = []
        all_targets = []  # These are LSTM predictions (y_lstm)
        total_loss = 0.0
        n_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Evaluating"):
                if self.is_context_aware:
                    concept_probs, static_features, y_lstm = batch
                    static_features = static_features.to(self.device)
                else:
                    concept_probs, y_lstm = batch
                    
                # Move to device
                concept_probs = concept_probs.to(self.device)
                y_lstm = y_lstm.to(self.device)
                
                # Forward pass
                if self.is_context_aware:
                    output = self.decoder(concept_probs, static_features)
                    predictions = output['y_hat'].unsqueeze(1) if len(output['y_hat'].shape) == 1 else output['y_hat']
                else:
                    predictions = self.decoder(concept_probs)
                    
                loss = self.criterion(predictions, y_lstm)
                
                # Track metrics
                total_loss += loss.item()
                n_batches += 1
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(y_lstm.cpu().numpy())
        
        # Concatenate all predictions and targets
        all_predictions = np.concatenate(all_predictions, axis=0).flatten()
        all_targets = np.concatenate(all_targets, axis=0).flatten()
        
        # Calculate fidelity metrics (decoder vs LSTM)
        avg_loss = total_loss / n_batches
        fidelity_nse = calculate_nse(all_targets, all_predictions)
        fidelity_rmse = calculate_rmse(all_targets, all_predictions)
        fidelity_mae = np.mean(np.abs(all_targets - all_predictions))
        fidelity_r2 = 1 - np.sum((all_targets - all_predictions)**2) / np.sum((all_targets - np.mean(all_targets))**2)
        fidelity_bias = np.mean(all_predictions - all_targets)
        
        results = {
            # Fidelity metrics (main CBM metrics)
            'fidelity_nse': fidelity_nse,
            'fidelity_rmse': fidelity_rmse,
            'fidelity_mae': fidelity_mae,
            'fidelity_r2': fidelity_r2,
            'fidelity_bias': fidelity_bias,
            
            # Test metrics (backward compatibility)
            'test_loss': avg_loss,
            'test_nse': fidelity_nse,
            'test_rmse': fidelity_rmse,
            'test_mae': fidelity_mae,
            'test_r2': fidelity_r2,
            'test_bias': fidelity_bias
        }
        
        return results
