"""
Training utilities for Concept Bottleneck Models.

This module provides common utilities for training including metrics,
early stopping, checkpointing, and learning rate scheduling.
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import _LRScheduler
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)


class EarlyStopping:
    """
    Early stopping to stop training when validation metric stops improving.
    
    Args:
        patience: Number of epochs to wait after last improvement
        min_delta: Minimum change to qualify as an improvement
        mode: 'min' for loss, 'max' for accuracy/metrics
        verbose: If True, prints messages about early stopping
    """
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        mode: str = 'min',
        verbose: bool = True
    ):
        """Initialize early stopping."""
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        # Set comparison function based on mode
        if mode == 'min':
            self.is_better = lambda new, best: new < best - min_delta
            self.best_score_init = float('inf')
        else:  # mode == 'max'
            self.is_better = lambda new, best: new > best + min_delta
            self.best_score_init = float('-inf')
    
    def __call__(self, score: float, model: nn.Module = None) -> bool:
        """
        Check if we should stop training.
        
        Args:
            score: Current validation score
            model: Model to save if this is the best score
        
        Returns:
            True if training should stop, False otherwise
        """
        if self.best_score is None:
            self.best_score = score
            if self.verbose:
                logger.info(f"Initial score: {score:.6f}")
            return False
        
        if self.is_better(score, self.best_score):
            if self.verbose:
                logger.info(
                    f"Score improved from {self.best_score:.6f} to {score:.6f}"
                )
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.verbose:
                logger.info(
                    f"No improvement. Counter: {self.counter}/{self.patience}"
                )
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    logger.info("Early stopping triggered!")
                return True
            
            return False
    
    def reset(self):
        """Reset early stopping state."""
        self.counter = 0
        self.best_score = None
        self.early_stop = False


class MetricTracker:
    """
    Track and store training metrics over epochs.
    
    Tracks loss, accuracy, per-class accuracy, and other metrics
    for both training and validation sets.
    """
    
    def __init__(self, n_classes: int = 6):
        """Initialize metric tracker."""
        self.n_classes = n_classes
        self.reset()
    
    def reset(self):
        """Reset all metrics."""
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'train_class_acc': [],
            'val_class_acc': [],
            'learning_rates': []
        }
        
        # Current epoch metrics
        self.current_epoch = {
            'train_loss': 0,
            'train_acc': 0,
            'val_loss': 0,
            'val_acc': 0,
            'train_class_acc': np.zeros(self.n_classes),
            'val_class_acc': np.zeros(self.n_classes)
        }
    
    def update(self, phase: str, loss: float, acc: float, 
               class_acc: Optional[np.ndarray] = None):
        """
        Update metrics for current epoch.
        
        Args:
            phase: 'train' or 'val'
            loss: Average loss for the epoch
            acc: Overall accuracy
            class_acc: Per-class accuracy array
        """
        self.current_epoch[f'{phase}_loss'] = loss
        self.current_epoch[f'{phase}_acc'] = acc
        
        if class_acc is not None:
            self.current_epoch[f'{phase}_class_acc'] = class_acc
    
    def epoch_end(self, lr: Optional[float] = None):
        """
        Called at end of epoch to store metrics in history.
        
        Args:
            lr: Current learning rate
        """
        self.history['train_loss'].append(self.current_epoch['train_loss'])
        self.history['train_acc'].append(self.current_epoch['train_acc'])
        self.history['val_loss'].append(self.current_epoch['val_loss'])
        self.history['val_acc'].append(self.current_epoch['val_acc'])
        self.history['train_class_acc'].append(
            self.current_epoch['train_class_acc'].copy()
        )
        self.history['val_class_acc'].append(
            self.current_epoch['val_class_acc'].copy()
        )
        
        if lr is not None:
            self.history['learning_rates'].append(lr)
    
    def get_best_epoch(self, metric: str = 'val_acc', mode: str = 'max') -> int:
        """
        Get epoch with best metric value.
        
        Args:
            metric: Metric to evaluate
            mode: 'max' for accuracy, 'min' for loss
        
        Returns:
            Best epoch index (0-based)
        """
        values = self.history[metric]
        if not values:
            return 0
        
        if mode == 'max':
            return int(np.argmax(values))
        else:
            return int(np.argmin(values))
    
    def plot_history(self, save_path: Optional[Path] = None):
        """
        Plot training history.
        
        Args:
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # Plot loss
        axes[0, 0].plot(epochs, self.history['train_loss'], label='Train')
        axes[0, 0].plot(epochs, self.history['val_loss'], label='Validation')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot accuracy
        axes[0, 1].plot(epochs, self.history['train_acc'], label='Train')
        axes[0, 1].plot(epochs, self.history['val_acc'], label='Validation')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot per-class accuracy (validation)
        val_class_acc = np.array(self.history['val_class_acc'])
        for i in range(self.n_classes):
            axes[1, 0].plot(epochs, val_class_acc[:, i], label=f'Class {i}')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_title('Validation Per-Class Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Plot learning rate
        if self.history['learning_rates']:
            axes[1, 1].plot(epochs, self.history['learning_rates'])
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_title('Learning Rate Schedule')
            axes[1, 1].grid(True)
            axes[1, 1].set_yscale('log')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            logger.info(f"Training history plot saved to {save_path}")
        
        plt.show()
    
    def save_history(self, path: Path):
        """
        Save training history to JSON file.
        
        Args:
            path: Path to save history
        """
        # Convert numpy arrays to lists for JSON serialization
        history_serializable = {}
        for key, value in self.history.items():
            if isinstance(value, list) and len(value) > 0:
                if isinstance(value[0], np.ndarray):
                    history_serializable[key] = [v.tolist() for v in value]
                else:
                    history_serializable[key] = value
            else:
                history_serializable[key] = value
        
        with open(path, 'w') as f:
            json.dump(history_serializable, f, indent=2)
        
        logger.info(f"Training history saved to {path}")


def calculate_class_weights(labels: np.ndarray) -> torch.Tensor:
    """
    Calculate class weights for imbalanced datasets.
    
    Uses inverse frequency weighting.
    
    Args:
        labels: Array of class labels
    
    Returns:
        Tensor of class weights
    """
    unique, counts = np.unique(labels, return_counts=True)
    n_classes = len(unique)
    n_samples = len(labels)
    
    # Calculate inverse frequency weights
    weights = n_samples / (n_classes * counts)
    
    # Normalize so mean weight is 1.0
    weights = weights / weights.mean()
    
    logger.info(f"Class distribution: {dict(zip(unique, counts))}")
    logger.info(f"Class weights: {dict(zip(unique, weights))}")
    
    return torch.FloatTensor(weights)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int = 6
) -> Dict[str, Any]:
    """
    Compute classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        n_classes: Number of classes
    
    Returns:
        Dictionary with metrics
    """
    # Overall accuracy
    acc = (y_true == y_pred).mean()
    
    # Per-class accuracy
    class_acc = np.zeros(n_classes)
    for i in range(n_classes):
        mask = y_true == i
        if mask.sum() > 0:
            class_acc[i] = (y_true[mask] == y_pred[mask]).mean()
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    
    # Classification report
    report = classification_report(
        y_true, y_pred, 
        labels=range(n_classes),
        output_dict=True
    )
    
    return {
        'accuracy': acc,
        'class_accuracy': class_acc,
        'confusion_matrix': cm,
        'classification_report': report,
        'mean_class_accuracy': class_acc.mean()
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[Path] = None,
    normalize: bool = True
):
    """
    Plot confusion matrix.
    
    Args:
        cm: Confusion matrix
        class_names: Names for each class
        save_path: Path to save figure
        normalize: If True, normalize by true labels
    """
    n_classes = cm.shape[0]
    
    if class_names is None:
        class_names = [f"Class {i}" for i in range(n_classes)]
    
    if normalize:
        # Normalize by row (true labels)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        # Handle division by zero
        cm_normalized = np.nan_to_num(cm_normalized)
    else:
        cm_normalized = cm
    
    plt.figure(figsize=(8, 6))
    
    # Plot normalized matrix as heatmap
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f' if normalize else 'd',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Proportion' if normalize else 'Count'}
    )
    
    plt.title('Confusion Matrix' + (' (Normalized)' if normalize else ''))
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Add counts as text if normalized
    if normalize:
        # Add actual counts in corners
        for i in range(n_classes):
            for j in range(n_classes):
                plt.text(
                    j + 0.5, i + 0.7,
                    f'n={cm[i, j]}',
                    ha='center', va='center',
                    fontsize=8, color='gray'
                )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {save_path}")
    
    plt.show()


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, Any],
    path: Path,
    scheduler: Optional[_LRScheduler] = None
):
    """
    Save training checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        epoch: Current epoch
        metrics: Current metrics
        path: Path to save checkpoint
        scheduler: Optional learning rate scheduler
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    torch.save(checkpoint, path)
    logger.info(f"Checkpoint saved to {path}")


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[_LRScheduler] = None
) -> Dict[str, Any]:
    """
    Load training checkpoint.
    
    Args:
        path: Path to checkpoint
        model: Model to load state into
        optimizer: Optional optimizer to load state into
        scheduler: Optional scheduler to load state into
    
    Returns:
        Dictionary with epoch and metrics
    """
    checkpoint = torch.load(path)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    logger.info(f"Checkpoint loaded from {path}")
    logger.info(f"Resuming from epoch {checkpoint['epoch']}")
    
    return {
        'epoch': checkpoint['epoch'],
        'metrics': checkpoint.get('metrics', {})
    }


def create_learning_rate_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str = 'step',
    **kwargs
) -> Optional[_LRScheduler]:
    """
    Create learning rate scheduler.
    
    Args:
        optimizer: Optimizer to schedule
        scheduler_type: Type of scheduler ('step', 'cosine', 'plateau')
        **kwargs: Scheduler-specific arguments
    
    Returns:
        Learning rate scheduler or None
    """
    if scheduler_type == 'none':
        return None
    
    elif scheduler_type == 'step':
        step_size = kwargs.get('step_size', 30)
        gamma = kwargs.get('gamma', 0.1)
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=step_size, gamma=gamma
        )
    
    elif scheduler_type == 'cosine':
        T_max = kwargs.get('T_max', 100)
        eta_min = kwargs.get('eta_min', 1e-6)
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=T_max, eta_min=eta_min
        )
    
    elif scheduler_type == 'plateau':
        factor = kwargs.get('factor', 0.5)
        patience = kwargs.get('patience', 10)
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=factor, patience=patience
        )
    
    else:
        logger.warning(f"Unknown scheduler type: {scheduler_type}")
        return None

def calculate_nse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Nash-Sutcliffe Efficiency (NSE).
    
    NSE = 1 - (sum of squared errors) / (sum of squared deviations from mean)
    
    Perfect model: NSE = 1
    Model as good as mean: NSE = 0
    Poor model: NSE < 0
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        NSE value
    """
    numerator = np.sum((y_true - y_pred) ** 2)
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    
    if denominator == 0:
        logger.warning("NSE denominator is zero, returning -inf")
        return float('-inf')
    
    nse = 1 - (numerator / denominator)
    return float(nse)

def calculate_climatology_nse(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    population_var: float
) -> float:
    """
    Calculate NSE using pre-computed population variance as denominator.
    
    This is more stable than using test set variance, especially for
    basins with few test samples. The population variance is computed
    from the full dataset (train + val + test) and represents the true
    variability of the target variable for a given basin.
    
    NSE_climatology = 1 - MSE / population_var
                    = 1 - mean((y_true - y_pred)^2) / var(y_full_dataset)
    
    This formulation:
    - Uses MSE (mean squared error) in numerator
    - Uses population variance from full dataset in denominator
    - Provides stable NSE even with small test sets
    
    Args:
        y_true: True values (e.g., LSTM predictions on test set)
        y_pred: Predicted values (e.g., surrogate predictions on test set)
        population_var: Pre-computed variance from full dataset (ddof=0) for a given basin
        
    Returns:
        Climatology NSE value
        
    Note:
        Traditional NSE uses sum of squared errors / sum of squared deviations.
        Climatology NSE uses mean squared error / population variance.
        Both measure the same concept but climatology NSE is more stable.
    """
    mse = np.mean((y_true - y_pred) ** 2)
    
    if population_var < 1e-10:
        logger.warning(
            f"Population variance too small ({population_var:.2e}), "
            "returning NSE = -inf"
        )
        return float('-inf')
    
    nse_clim = 1.0 - (mse / population_var)
    
    return float(nse_clim)

def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Error (RMSE).
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        RMSE value
    """
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    return float(rmse)

def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Path,
    metric_name: str = 'NSE'
):
    """
    Plot training history for regression models.
    
    Args:
        history: Dictionary with training history
        save_path: Path to save figure
        metric_name: Name of primary metric (e.g., 'NSE', 'Accuracy')
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Plot loss
    axes[0, 0].plot(epochs, history['train_loss'], label='Train', marker='o', markersize=3)
    axes[0, 0].plot(epochs, history['val_loss'], label='Validation', marker='s', markersize=3)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot primary metric (NSE, RMSE, etc.)
    if 'val_nse' in history:
        axes[0, 1].plot(epochs, history['val_nse'], label='Val NSE', marker='s', markersize=3, color='green')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('NSE')
        axes[0, 1].set_title('Validation NSE')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # Plot RMSE
    if 'val_rmse' in history:
        axes[1, 0].plot(epochs, history['val_rmse'], label='Val RMSE', marker='s', markersize=3, color='orange')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('RMSE')
        axes[1, 0].set_title('Validation RMSE')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # Plot learning rate
    if 'learning_rate' in history and history['learning_rate']:
        axes[1, 1].plot(epochs, history['learning_rate'], marker='o', markersize=3)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    logger.info(f"Training history plot saved to {save_path}")
    plt.close()
