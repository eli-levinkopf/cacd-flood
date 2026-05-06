#!/usr/bin/env python
"""
Script to train the ConceptEncoder model.

This script:
1. Loads the prepared CBM dataset from npz files
2. Creates and configures the ConceptEncoder
3. Trains the encoder to predict concepts from LSTM hidden states
4. Evaluates the trained model
5. Saves the trained encoder for use in the full CBM

Usage:
    python cbm_03_train_encoder.py \
        --run_dir /path/to/train_lstm_rs_22_1503_194719/train/model_epoch025/cbm \
        --n_epochs 100
"""

import argparse
import logging
from pathlib import Path
import json
import numpy as np
import torch
import yaml
from typing import Dict, Tuple

from cacd.concept_bottleneck.models.concept_encoder import ConceptEncoder
from cacd.concept_bottleneck.models.encoder_utils import create_encoder_from_config
from cacd.concept_bottleneck.training.encoder_trainer import ConceptEncoderTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_training_data(run_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Load prepared training data from npz files.
    
    Args:
        run_dir: CBM directory containing the npz files
    
    Returns:
        Tuple of (train_h_lstm, train_clusters, test_h_lstm, test_clusters, metadata)
    """
    logger.info(f"Loading data from {run_dir}")
    
    # Load training data
    train_path = run_dir / 'cbm_train.npz'
    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found at {train_path}")
    
    train_data = np.load(train_path)
    train_h_lstm = train_data['h_lstm']
    train_clusters = train_data['y']  # Cluster labels are saved as 'y'
    logger.info(f"Loaded training data: h_lstm={train_h_lstm.shape}, clusters={train_clusters.shape}")
    
    # Load test data
    test_path = run_dir / 'cbm_test.npz'
    if not test_path.exists():
        raise FileNotFoundError(f"Test data not found at {test_path}")
    
    test_data = np.load(test_path)
    test_h_lstm = test_data['h_lstm']
    test_clusters = test_data['y']  # Cluster labels are saved as 'y'
    logger.info(f"Loaded test data: h_lstm={test_h_lstm.shape}, clusters={test_clusters.shape}")
    
    # Load metadata
    metadata_path = run_dir / 'cbm_metadata.json'
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        # Use 'num_classes' from the metadata (created by cbm_dataset_builder)
        n_clusters = metadata.get('num_classes', len(np.unique(np.concatenate([train_clusters, test_clusters]))))
        metadata['n_clusters'] = n_clusters  # Add for compatibility
        logger.info(f"Loaded metadata: {n_clusters} clusters")
    else:
        # Infer metadata if not available
        n_clusters = len(np.unique(np.concatenate([train_clusters, test_clusters])))
        metadata = {
            'n_clusters': n_clusters,
            'num_classes': n_clusters,  # Add both keys for compatibility
            'n_train_samples': len(train_h_lstm),
            'n_test_samples': len(test_h_lstm),
            'hidden_dim': train_h_lstm.shape[1]
        }
        logger.warning(f"Metadata file not found, inferred: {n_clusters} clusters")
    
    return train_h_lstm, train_clusters, test_h_lstm, test_clusters, metadata

def create_encoder_config(
    input_dim: int,
    n_concepts: int,
    architecture: str = 'mlp',
    hidden_dims: list = None
) -> dict:
    """
    Create encoder configuration.
    
    Args:
        input_dim: Input dimension (LSTM hidden size)
        n_concepts: Number of concepts
        architecture: Encoder architecture type
        hidden_dims: Hidden layer dimensions
    
    Returns:
        Configuration dictionary
    """
    if hidden_dims is None:
        # Default architecture based on input size
        if input_dim <= 128:
            hidden_dims = [256, 128]
        elif input_dim <= 256:
            hidden_dims = [512, 256]
        else:
            hidden_dims = [1024, 512, 256]
    
    config = {
        'architecture': architecture,
        'input_dim': input_dim,
        'n_concepts': n_concepts,
        'hidden_dims': hidden_dims,
        'dropout_rate': 0.2,
        'use_batch_norm': True,
        'activation': 'relu',
        'final_activation': None  # Logits for CrossEntropyLoss
    }
    
    return config

def load_config(config_path: Path) -> dict:
    """
    Load configuration from YAML or JSON file.
    
    Args:
        config_path: Path to config file
    
    Returns:
        Configuration dictionary
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        if config_path.suffix in ['.yaml', '.yml']:
            config = yaml.safe_load(f)
        elif config_path.suffix == '.json':
            config = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")
    
    # Convert string paths to Path objects
    if 'run_dir' in config and isinstance(config['run_dir'], str):
        config['run_dir'] = Path(config['run_dir'])
    
    return config

def main():
    parser = argparse.ArgumentParser(
        description="Train ConceptEncoder for CBM. Can use config file or command-line arguments."
    )
    
    # Config file argument (highest priority if provided)
    parser.add_argument(
        '--config',
        type=Path,
        default=None,
        help='Path to YAML or JSON config file. If provided, loads all parameters from file. CLI args override config values.'
    )
    
    # Data arguments
    parser.add_argument(
        '--run_dir',
        type=Path,
        default=None,
        help='CBM run directory (e.g., /path/to/train/model_epoch025/cbm)'
    )
    
    # Model arguments
    parser.add_argument(
        '--architecture',
        type=str,
        default='mlp',
        choices=['mlp', 'residual', 'transformer'],
        help='Encoder architecture type'
    )
    parser.add_argument(
        '--hidden_dims',
        type=int,
        nargs='+',
        default=None,
        help='Hidden layer dimensions (e.g., 512 256 128)'
    )
    parser.add_argument(
        '--dropout_rate',
        type=float,
        default=0.2,
        help='Dropout rate for regularization'
    )
    
    # Training arguments
    parser.add_argument(
        '--n_epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for training'
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=1e-3,
        help='Initial learning rate'
    )
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=1e-4,
        help='Weight decay for regularization'
    )
    parser.add_argument(
        '--optimizer',
        type=str,
        default='adam',
        choices=['adam', 'sgd'],
        help='Optimizer type'
    )
    parser.add_argument(
        '--scheduler',
        type=str,
        default='cosine',
        choices=['none', 'step', 'cosine', 'plateau'],
        help='Learning rate scheduler type'
    )
    parser.add_argument(
        '--early_stopping_patience',
        type=int,
        default=15,
        help='Patience for early stopping'
    )
    
    # Data split arguments
    parser.add_argument(
        '--val_split',
        type=float,
        default=0.2,
        help='Proportion of training data to use for validation'
    )
    parser.add_argument(
        '--use_class_weights',
        action='store_true',
        help='Use class weights for imbalanced data'
    )
    parser.add_argument(
        '--checkpoint_interval',
        type=int,
        default=10,
        help='Save checkpoint every N epochs'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device for training (cuda/cpu)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    # Load config file if provided
    if args.config is not None:
        logger.info(f"Loading configuration from {args.config}")
        config = load_config(args.config)
        
        # Get command-line args that were explicitly set (not defaults)
        cli_args = {}
        for key, value in vars(args).items():
            if key == 'config':
                continue
            # Check if this arg was explicitly provided on command line
            default_value = parser.get_default(key)
            if value != default_value:
                cli_args[key] = value
        
        # Update args with config values (config file provides defaults)
        for key, value in config.items():
            if key not in cli_args:  # CLI args override config
                setattr(args, key, value)
        
        logger.info("Configuration loaded and merged with CLI arguments")
        if cli_args:
            logger.info(f"CLI overrides: {list(cli_args.keys())}")
    
    # Validate required arguments
    if args.run_dir is None:
        parser.error("--run_dir is required (either via --run_dir or --config)")
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Create output directory under run_dir
    output_dir = args.run_dir / 'concept_encoder'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save configuration (convert Path objects to strings for serialization)
    config_to_save = vars(args).copy()
    config_to_save['run_dir'] = str(config_to_save['run_dir'])
    if config_to_save.get('config') is not None:
        config_to_save['config'] = str(config_to_save['config'])
    
    config_path = output_dir / 'training_config.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(config_to_save, f, default_flow_style=False)
    
    logger.info("="*60)
    logger.info("ConceptEncoder Training")
    logger.info("="*60)
    
    # Load data
    train_h_lstm, train_clusters, test_h_lstm, test_clusters, metadata = load_training_data(args.run_dir)
    
    # Combine all data (we'll split for validation later)
    all_h_lstm = np.concatenate([train_h_lstm, test_h_lstm], axis=0)
    all_clusters = np.concatenate([train_clusters, test_clusters], axis=0)
    
    # Get dimensions
    n_samples, hidden_dim = all_h_lstm.shape
    n_concepts = metadata['n_clusters']
    
    logger.info(f"Total dataset shape: {all_h_lstm.shape}")
    logger.info(f"Number of concepts: {n_concepts}")
    logger.info(f"Hidden dimension: {hidden_dim}")
    logger.info(f"Train samples: {len(train_h_lstm)}, Test samples: {len(test_h_lstm)}")
    
    # Create encoder configuration
    encoder_config = create_encoder_config(
        input_dim=hidden_dim,
        n_concepts=n_concepts,
        architecture=args.architecture,
        hidden_dims=args.hidden_dims
    )
    
    # Override with command-line arguments
    encoder_config['dropout_rate'] = args.dropout_rate
    
    # Save encoder configuration
    encoder_config_path = output_dir / 'encoder_config.json'
    with open(encoder_config_path, 'w') as f:
        json.dump(encoder_config, f, indent=2)
    
    logger.info("\nEncoder Configuration:")
    for key, value in encoder_config.items():
        logger.info(f"  {key}: {value}")
    
    # Create encoder
    logger.info("\nCreating ConceptEncoder...")
    encoder = create_encoder_from_config(encoder_config)
    
    # Count parameters
    n_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    logger.info(f"Total trainable parameters: {n_params:,}")
    
    # Create trainer
    trainer = ConceptEncoderTrainer(
        encoder=encoder,
        device=args.device,
        output_dir=output_dir
    )
    
    # Prepare data with pre-split train/test
    logger.info("\nPreparing data loaders...")
    
    # Split training data for validation
    n_train = len(train_h_lstm)
    n_val = int(n_train * args.val_split)
    n_train_final = n_train - n_val
    
    # Random shuffle for train/val split
    train_indices = np.random.permutation(n_train)
    train_idx = train_indices[:n_train_final]
    val_idx = train_indices[n_train_final:]
    
    # Create final splits
    final_train_h = train_h_lstm[train_idx]
    final_train_c = train_clusters[train_idx]
    final_val_h = train_h_lstm[val_idx]
    final_val_c = train_clusters[val_idx]
    
    # Use the original test set as is
    final_test_h = test_h_lstm
    final_test_c = test_clusters
    
    # Prepare data with explicit splits
    trainer.prepare_data_explicit(
        train_h_lstm=final_train_h,
        train_clusters=final_train_c,
        val_h_lstm=final_val_h,
        val_clusters=final_val_c,
        test_h_lstm=final_test_h,
        test_clusters=final_test_c,
        batch_size=args.batch_size,
        use_class_weights=args.use_class_weights
    )
    
    # Set up training
    logger.info("\nSetting up training...")
    scheduler_kwargs = {}
    if args.scheduler == 'cosine':
        scheduler_kwargs = {'T_max': args.n_epochs, 'eta_min': 1e-6}
    elif args.scheduler == 'step':
        scheduler_kwargs = {'step_size': 30, 'gamma': 0.1}
    elif args.scheduler == 'plateau':
        scheduler_kwargs = {'factor': 0.5, 'patience': 10}
    
    trainer.setup_training(
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        optimizer_type=args.optimizer,
        scheduler_type=args.scheduler,
        early_stopping_patience=args.early_stopping_patience,
        **scheduler_kwargs
    )
    
    # Train model
    logger.info("\n" + "="*60)
    logger.info("Starting Training")
    logger.info("="*60)
    
    trainer.fit(
        n_epochs=args.n_epochs,
        checkpoint_interval=args.checkpoint_interval,
        verbose=True
    )
    
    # Evaluate on test set
    logger.info("\n" + "="*60)
    logger.info("Final Evaluation")
    logger.info("="*60)
    
    test_metrics = trainer.evaluate(load_best=True)
    
    # Save final results
    # Convert Path objects to strings for JSON serialization
    training_args = vars(args).copy()
    training_args['run_dir'] = str(training_args['run_dir'])
    if training_args.get('config') is not None:
        training_args['config'] = str(training_args['config'])
    
    results = {
        'run_dir': str(args.run_dir),
        'training_args': training_args,
        'encoder_config': encoder_config,
        'metadata': metadata,
        'test_accuracy': float(test_metrics['accuracy']),
        'test_mean_class_accuracy': float(test_metrics['mean_class_accuracy']),
        'test_class_accuracy': test_metrics['class_accuracy'].tolist(),
        'confusion_matrix': test_metrics['confusion_matrix'].tolist()
    }
    
    results_path = output_dir / 'final_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nFinal results saved to {results_path}")
    
    # Print summary
    logger.info("\n" + "="*60)
    logger.info("Training Summary")
    logger.info("="*60)
    logger.info(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    logger.info(f"Mean Class Accuracy: {test_metrics['mean_class_accuracy']:.4f}")
    logger.info("\nPer-Class Accuracy:")
    for i, acc in enumerate(test_metrics['class_accuracy']):
        logger.info(f"  Cluster {i}: {acc:.4f}")
    
    # Save model info for next steps
    model_info = {
        'run_dir': str(args.run_dir),
        'encoder_path': str(output_dir / 'best_model.pt'),
        'encoder_config': encoder_config,
        'n_concepts': n_concepts,
        'hidden_dim': hidden_dim,
        'test_accuracy': float(test_metrics['accuracy'])
    }
    
    model_info_path = output_dir / 'model_info.json'
    with open(model_info_path, 'w') as f:
        json.dump(model_info, f, indent=2)
    
    logger.info(f"\nModel info saved to {model_info_path}")
    logger.info("\n" + "="*60)
    logger.info("ConceptEncoder training complete!")
    logger.info("Next step: Build and train ConceptPredictor")
    logger.info("="*60)

if __name__ == "__main__":
    main()
