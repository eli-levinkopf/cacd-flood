"""
Trainer class for ConceptEncoder.

This module provides a comprehensive trainer for the ConceptEncoder model,
handling training loops, validation, checkpointing, and evaluation.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from tqdm import tqdm

from ..models.concept_encoder import ConceptEncoder
from ..models.encoder_utils import create_encoder_from_config
from .training_utils import (
    EarlyStopping,
    MetricTracker,
    calculate_class_weights,
    compute_metrics,
    plot_confusion_matrix,
    save_checkpoint,
    load_checkpoint,
    create_learning_rate_scheduler
)

logger = logging.getLogger(__name__)

class ConceptEncoderTrainer:
    """
    Trainer for ConceptEncoder model.
    
    Handles the complete training pipeline including:
    - Data loading and splitting
    - Training and validation loops
    - Metric tracking and visualization
    - Checkpointing and early stopping
    - Final model evaluation
    """
    
    def __init__(
        self,
        encoder: ConceptEncoder,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        output_dir: Optional[Path] = None
    ):
        """
        Initialize trainer.
        
        Args:
            encoder: ConceptEncoder model to train
            device: Device to use for training
            output_dir: Directory for saving outputs
        """
        self.encoder = encoder.to(device)
        self.device = device
        
        # Set output directory
        if output_dir is None:
            output_dir = Path('outputs/concept_encoder')
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        self.metric_tracker = MetricTracker(n_classes=encoder.n_concepts)
        self.early_stopping = None
        
        # Data loaders
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        
        logger.info(f"ConceptEncoderTrainer initialized")
        logger.info(f"Using device: {device}")
        logger.info(f"Output directory: {self.output_dir}")
    
    def prepare_data(
        self,
        h_lstm: np.ndarray,
        cluster_assignments: np.ndarray,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        batch_size: int = 32,
        use_class_weights: bool = True
    ):
        """
        Prepare data loaders for training.
        
        Args:
            h_lstm: LSTM hidden states (N, hidden_dim)
            cluster_assignments: Cluster labels (N,)
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            test_ratio: Proportion for testing
            batch_size: Batch size for data loaders
            use_class_weights: Whether to use class weighting for imbalanced data
        """
        # Convert to tensors
        X = torch.FloatTensor(h_lstm)
        y = torch.LongTensor(cluster_assignments)
        
        # Create dataset
        dataset = TensorDataset(X, y)
        
        # Calculate split sizes
        n_samples = len(dataset)
        train_size = int(train_ratio * n_samples)
        val_size = int(val_ratio * n_samples)
        test_size = n_samples - train_size - val_size
        
        # Split dataset
        train_dataset, val_dataset, test_dataset = random_split(
            dataset, [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # Create data loaders
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True if self.device == 'cuda' else False
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True if self.device == 'cuda' else False
        )
        
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True if self.device == 'cuda' else False
        )
        
        # Calculate class weights if requested
        if use_class_weights:
            # Get training labels
            train_labels = []
            for _, labels in self.train_loader:
                train_labels.extend(labels.numpy())
            train_labels = np.array(train_labels)
            
            # Calculate weights
            class_weights = calculate_class_weights(train_labels)
            class_weights = class_weights.to(self.device)
            
            # Set up weighted loss
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.criterion = nn.CrossEntropyLoss()
        
        logger.info(f"Data prepared:")
        logger.info(f"  Training samples: {train_size}")
        logger.info(f"  Validation samples: {val_size}")
        logger.info(f"  Test samples: {test_size}")
        logger.info(f"  Batch size: {batch_size}")
        logger.info(f"  Using class weights: {use_class_weights}")
    
    def prepare_data_explicit(
        self,
        train_h_lstm: np.ndarray,
        train_clusters: np.ndarray,
        val_h_lstm: np.ndarray,
        val_clusters: np.ndarray,
        test_h_lstm: np.ndarray,
        test_clusters: np.ndarray,
        batch_size: int = 32,
        use_class_weights: bool = True
    ):
        """
        Prepare data loaders from explicitly split data.
        
        Args:
            train_h_lstm: Training LSTM hidden states (N_train, hidden_dim)
            train_clusters: Training cluster labels (N_train,)
            val_h_lstm: Validation LSTM hidden states (N_val, hidden_dim)
            val_clusters: Validation cluster labels (N_val,)
            test_h_lstm: Test LSTM hidden states (N_test, hidden_dim)
            test_clusters: Test cluster labels (N_test,)
            batch_size: Batch size for data loaders
            use_class_weights: Whether to use class weighting for imbalanced data
        """
        # Convert to tensors
        train_X = torch.FloatTensor(train_h_lstm)
        train_y = torch.LongTensor(train_clusters)
        val_X = torch.FloatTensor(val_h_lstm)
        val_y = torch.LongTensor(val_clusters)
        test_X = torch.FloatTensor(test_h_lstm)
        test_y = torch.LongTensor(test_clusters)
        
        # Create datasets
        train_dataset = TensorDataset(train_X, train_y)
        val_dataset = TensorDataset(val_X, val_y)
        test_dataset = TensorDataset(test_X, test_y)
        
        # Create data loaders
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True if self.device == 'cuda' else False
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True if self.device == 'cuda' else False
        )
        
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True if self.device == 'cuda' else False
        )
        
        # Calculate class weights if requested
        if use_class_weights:
            # Calculate weights from training labels
            class_weights = calculate_class_weights(train_clusters)
            class_weights = class_weights.to(self.device)
            
            # Set up weighted loss
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.criterion = nn.CrossEntropyLoss()
        
        logger.info(f"Data prepared with explicit splits:")
        logger.info(f"  Training samples: {len(train_dataset)}")
        logger.info(f"  Validation samples: {len(val_dataset)}")
        logger.info(f"  Test samples: {len(test_dataset)}")
        logger.info(f"  Batch size: {batch_size}")
        logger.info(f"  Using class weights: {use_class_weights}")
        
        # Log class distribution
        train_unique, train_counts = np.unique(train_clusters, return_counts=True)
        logger.info(f"  Training class distribution: {dict(zip(train_unique, train_counts))}")
    
    def setup_training(
        self,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        optimizer_type: str = 'adam',
        scheduler_type: str = 'cosine',
        early_stopping_patience: int = 15,
        **scheduler_kwargs
    ):
        """
        Set up training components.
        
        Args:
            learning_rate: Initial learning rate
            weight_decay: Weight decay for regularization
            optimizer_type: Type of optimizer ('adam', 'sgd')
            scheduler_type: Type of LR scheduler
            early_stopping_patience: Patience for early stopping
            **scheduler_kwargs: Additional arguments for scheduler
        """
        # Set up optimizer
        if optimizer_type.lower() == 'adam':
            self.optimizer = torch.optim.Adam(
                self.encoder.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_type.lower() == 'sgd':
            self.optimizer = torch.optim.SGD(
                self.encoder.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
                momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer type: {optimizer_type}")
        
        # Set up learning rate scheduler
        self.scheduler = create_learning_rate_scheduler(
            self.optimizer, scheduler_type, **scheduler_kwargs
        )
        
        # Set up early stopping
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            mode='max',  # Monitoring validation accuracy
            verbose=True
        )
        
        logger.info(f"Training setup complete:")
        logger.info(f"  Optimizer: {optimizer_type}")
        logger.info(f"  Learning rate: {learning_rate}")
        logger.info(f"  Weight decay: {weight_decay}")
        logger.info(f"  LR scheduler: {scheduler_type}")
        logger.info(f"  Early stopping patience: {early_stopping_patience}")
    
    def train_epoch(self) -> Tuple[float, float, np.ndarray]:
        """
        Train for one epoch.
        
        Returns:
            Tuple of (average loss, accuracy, per-class accuracy)
        """
        self.encoder.train()
        
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        # Training loop
        with tqdm(total=len(self.train_loader), desc="Training") as pbar:
            for batch_idx, (inputs, labels) in enumerate(self.train_loader):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                outputs = self.encoder(inputs, return_probs=False)
                loss = self.criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                
                # Track metrics
                running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                # Update progress bar
                pbar.update(1)
                pbar.set_postfix({'loss': loss.item()})
        
        # Calculate epoch metrics
        avg_loss = running_loss / len(self.train_loader)
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        metrics = compute_metrics(all_labels, all_preds, n_classes=self.encoder.n_concepts)
        
        return avg_loss, metrics['accuracy'], metrics['class_accuracy']
    
    def validate_epoch(self, data_loader: Optional[DataLoader] = None) -> Tuple[float, float, np.ndarray, Dict]:
        """
        Validate model on given data loader.
        
        Args:
            data_loader: DataLoader to use (defaults to self.val_loader)
        
        Returns:
            Tuple of (average loss, accuracy, per-class accuracy, full metrics)
        """
        if data_loader is None:
            data_loader = self.val_loader
        
        self.encoder.eval()
        
        running_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            with tqdm(total=len(data_loader), desc="Validation") as pbar:
                for batch_idx, (inputs, labels) in enumerate(data_loader):
                    inputs = inputs.to(self.device)
                    labels = labels.to(self.device)
                    
                    # Forward pass
                    outputs = self.encoder(inputs, return_probs=False)
                    loss = self.criterion(outputs, labels)
                    
                    # Get predictions and probabilities
                    probs = torch.softmax(outputs, dim=1)
                    _, predicted = torch.max(outputs, 1)
                    
                    # Track metrics
                    running_loss += loss.item()
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())
                    
                    # Update progress bar
                    pbar.update(1)
                    pbar.set_postfix({'loss': loss.item()})
        
        # Calculate epoch metrics
        avg_loss = running_loss / len(data_loader)
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        metrics = compute_metrics(all_labels, all_preds, n_classes=self.encoder.n_concepts)
        metrics['probabilities'] = all_probs
        
        return avg_loss, metrics['accuracy'], metrics['class_accuracy'], metrics
    
    def fit(
        self,
        n_epochs: int = 100,
        checkpoint_interval: int = 10,
        verbose: bool = True
    ):
        """
        Train the model for multiple epochs.
        
        Args:
            n_epochs: Number of epochs to train
            checkpoint_interval: Save checkpoint every N epochs
            verbose: Whether to print training progress
        """
        logger.info(f"Starting training for {n_epochs} epochs")
        
        best_val_acc = 0.0
        best_epoch = 0
        
        for epoch in range(1, n_epochs + 1):
            if verbose:
                logger.info(f"\nEpoch {epoch}/{n_epochs}")
                logger.info("-" * 60)
            
            # Training phase
            train_loss, train_acc, train_class_acc = self.train_epoch()
            
            # Validation phase
            val_loss, val_acc, val_class_acc, _ = self.validate_epoch()
            
            # Update metric tracker
            self.metric_tracker.update('train', train_loss, train_acc, train_class_acc)
            self.metric_tracker.update('val', val_loss, val_acc, val_class_acc)
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            self.metric_tracker.epoch_end(lr=current_lr)
            
            # Log metrics
            if verbose:
                logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
                logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
                logger.info(f"Train Class Acc: {train_class_acc}")
                logger.info(f"Val Class Acc: {val_class_acc}")
                logger.info(f"Learning Rate: {current_lr:.6f}")
            
            # Check for best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                
                # Save best model
                best_path = self.output_dir / 'best_model.pt'
                save_checkpoint(
                    self.encoder,
                    self.optimizer,
                    epoch,
                    {'val_acc': val_acc, 'val_loss': val_loss},
                    best_path,
                    self.scheduler
                )
                
                if verbose:
                    logger.info(f"New best model! Val Acc: {val_acc:.4f}")
            
            # Regular checkpoint
            if epoch % checkpoint_interval == 0:
                checkpoint_path = self.output_dir / f'checkpoint_epoch_{epoch}.pt'
                save_checkpoint(
                    self.encoder,
                    self.optimizer,
                    epoch,
                    {'val_acc': val_acc, 'val_loss': val_loss},
                    checkpoint_path,
                    self.scheduler
                )
            
            # Learning rate scheduling
            if self.scheduler is not None:
                if hasattr(self.scheduler, 'step'):
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_loss)
                    else:
                        self.scheduler.step()
            
            # Early stopping
            if self.early_stopping(val_acc, self.encoder):
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break
        
        # Training complete
        logger.info("\n" + "="*60)
        logger.info("Training Complete!")
        logger.info(f"Best epoch: {best_epoch} with Val Acc: {best_val_acc:.4f}")
        logger.info("="*60)
        
        # Save final model
        final_path = self.output_dir / 'final_model.pt'
        save_checkpoint(
            self.encoder,
            self.optimizer,
            epoch,
            {'val_acc': val_acc, 'val_loss': val_loss},
            final_path,
            self.scheduler
        )
        
        # Save training history
        history_path = self.output_dir / 'training_history.json'
        self.metric_tracker.save_history(history_path)
        
        # Plot training history
        plot_path = self.output_dir / 'training_curves.png'
        self.metric_tracker.plot_history(save_path=plot_path)
    
    def evaluate(
        self,
        data_loader: Optional[DataLoader] = None,
        load_best: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate model on test set.
        
        Args:
            data_loader: DataLoader to evaluate on (defaults to test_loader)
            load_best: Whether to load best model before evaluation
        
        Returns:
            Dictionary with evaluation metrics
        """
        if data_loader is None:
            data_loader = self.test_loader
        
        # Load best model if requested
        if load_best:
            best_path = self.output_dir / 'best_model.pt'
            if best_path.exists():
                load_checkpoint(best_path, self.encoder)
                logger.info("Loaded best model for evaluation")
            else:
                logger.warning("Best model not found, using current weights")
        
        # Evaluate
        logger.info("Evaluating model...")
        test_loss, test_acc, test_class_acc, metrics = self.validate_epoch(data_loader)
        
        # Log results
        logger.info("\n" + "="*60)
        logger.info("Evaluation Results:")
        logger.info(f"Test Loss: {test_loss:.4f}")
        logger.info(f"Test Accuracy: {test_acc:.4f}")
        logger.info(f"Test Class Accuracy: {test_class_acc}")
        logger.info(f"Mean Class Accuracy: {metrics['mean_class_accuracy']:.4f}")
        
        # Print classification report
        logger.info("\nClassification Report:")
        report = metrics['classification_report']
        for i in range(self.encoder.n_concepts):
            class_key = str(i)
            if class_key in report:
                logger.info(f"  Class {i}:")
                logger.info(f"    Precision: {report[class_key]['precision']:.3f}")
                logger.info(f"    Recall: {report[class_key]['recall']:.3f}")
                logger.info(f"    F1-Score: {report[class_key]['f1-score']:.3f}")
                logger.info(f"    Support: {report[class_key]['support']}")
        
        # Plot confusion matrix
        cm_path = self.output_dir / 'confusion_matrix.png'
        plot_confusion_matrix(
            metrics['confusion_matrix'],
            class_names=[f"Cluster {i}" for i in range(self.encoder.n_concepts)],
            save_path=cm_path,
            normalize=True
        )
        
        # Save evaluation results
        eval_results = {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_acc),
            'test_class_accuracy': test_class_acc.tolist(),
            'mean_class_accuracy': float(metrics['mean_class_accuracy']),
            'confusion_matrix': metrics['confusion_matrix'].tolist(),
            'classification_report': metrics['classification_report']
        }
        
        import json
        eval_path = self.output_dir / 'evaluation_results.json'
        with open(eval_path, 'w') as f:
            json.dump(eval_results, f, indent=2)
        
        logger.info(f"\nEvaluation results saved to {eval_path}")
        logger.info("="*60)
        
        return metrics
    
    def predict(self, h_lstm: torch.Tensor) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            h_lstm: LSTM hidden states tensor
        
        Returns:
            Predicted cluster assignments
        """
        self.encoder.eval()
        
        with torch.no_grad():
            h_lstm = h_lstm.to(self.device)
            predictions = self.encoder.predict_concept(h_lstm)
        
        return predictions.cpu().numpy()
    
    def get_concept_probabilities(self, h_lstm: torch.Tensor) -> np.ndarray:
        """
        Get concept probabilities for new data.
        
        Args:
            h_lstm: LSTM hidden states tensor
        
        Returns:
            Concept probability distributions
        """
        self.encoder.eval()
        
        with torch.no_grad():
            h_lstm = h_lstm.to(self.device)
            probs = self.encoder.get_concept_distribution(h_lstm)
        
        return probs.cpu().numpy()
