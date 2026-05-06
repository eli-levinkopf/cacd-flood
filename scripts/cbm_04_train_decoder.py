#!/usr/bin/env python3
"""
Train SurrogateDecoder for Concept Bottleneck Model.

This script:
1. Loads trained ConceptEncoder (frozen)
2. Loads CBM datasets (train/val/test)
3. Generates concept probabilities for all samples
4. Trains SurrogateDecoder to reconstruct LSTM predictions
5. Evaluates fidelity (NSE_decoder / NSE_lstm)

Usage:
    python cbm_04_train_decoder.py --config config/cbm_decoder.yml
"""

import argparse
import yaml
import logging
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime
import json

from cacd.concept_bottleneck.models.concept_encoder import ConceptEncoder
from cacd.concept_bottleneck.models.surrogate_decoder import SurrogateDecoder
from cacd.concept_bottleneck.models.context_aware_decoder import (
    ContextAwareDecoder,
    SimplifiedContextLinearDecoder
)
from cacd.concept_bottleneck.training.decoder_trainer import DecoderTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Set random seed to {seed}")


def load_encoder(config: dict, device: torch.device, run_dir: Path) -> ConceptEncoder:
    """
    Load trained ConceptEncoder from checkpoint.
    
    Args:
        config: Configuration dictionary
        device: PyTorch device
        run_dir: Run directory for all paths
        
    Returns:
        Frozen ConceptEncoder model
    """
    logger.info("="*60)
    logger.info("Loading ConceptEncoder")
    logger.info("="*60)
    
    # Load encoder config
    encoder_config_path = run_dir / config['data']['encoder_config']
    logger.info(f"Loading encoder config from {encoder_config_path}")
    
    # Handle both JSON and YAML formats
    if encoder_config_path.suffix == '.json':
        with open(encoder_config_path, 'r') as f:
            encoder_config = json.load(f)
    else:
        with open(encoder_config_path, 'r') as f:
            encoder_config = yaml.safe_load(f)
    
    # Handle both nested and flat config structures
    if 'model' in encoder_config:
        # Nested structure
        model_config = encoder_config['model']
    else:
        # Flat structure (actual encoder output from training script)
        model_config = encoder_config
    
    # Extract parameters
    # ConceptEncoder uses 'hidden_dim' for LSTM hidden state dimension (input)
    # and 'intermediate_dims' for the encoder's internal layers
    lstm_hidden_dim = model_config.get('input_dim')  # LSTM hidden state size
    n_concepts = model_config.get('n_concepts')
    
    # Get intermediate dimensions for encoder layers
    if 'intermediate_dims' in model_config:
        intermediate_dims = model_config['intermediate_dims']
    elif 'hidden_dims' in model_config:
        intermediate_dims = model_config['hidden_dims']
    else:
        intermediate_dims = [64, 32]  # Default from ConceptEncoder
    
    # Handle dropout_rate vs dropout
    dropout_rate = model_config.get('dropout_rate', model_config.get('dropout', 0.2))
    
    # Get activation function
    activation = model_config.get('activation', 'relu')
    
    logger.info(f"Encoder config: lstm_hidden_dim={lstm_hidden_dim}, n_concepts={n_concepts}, "
                f"intermediate_dims={intermediate_dims}, dropout_rate={dropout_rate}, activation={activation}")
    
    # Create encoder with correct parameter names
    # ConceptEncoder.__init__(hidden_dim, n_concepts, intermediate_dims, dropout_rate, activation)
    encoder = ConceptEncoder(
        hidden_dim=lstm_hidden_dim,  # LSTM hidden state dimension
        n_concepts=n_concepts,
        intermediate_dims=intermediate_dims,
        dropout_rate=dropout_rate,
        activation=activation
    ).to(device)
    
    # Load checkpoint first to get actual architecture
    checkpoint_path = run_dir / config['data']['encoder_checkpoint']
    logger.info(f"Loading checkpoint from {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Infer actual intermediate_dims from checkpoint state dict
    # The checkpoint stores the actual model architecture
    state_dict = checkpoint['model_state_dict']
    
    # Find the actual intermediate dimensions from the weight shapes
    actual_intermediate_dims = []
    layer_idx = 0
    while f'feature_extractor.{layer_idx}.weight' in state_dict:
        # Linear layers are at indices 0, 3, 6, ...
        weight_shape = state_dict[f'feature_extractor.{layer_idx}.weight'].shape
        actual_intermediate_dims.append(weight_shape[0])  # Output dimension
        layer_idx += 3  # Skip activation and dropout layers
    
    logger.info(f"Inferred actual intermediate_dims from checkpoint: {actual_intermediate_dims}")
    
    # Recreate encoder with correct architecture
    encoder = ConceptEncoder(
        hidden_dim=lstm_hidden_dim,
        n_concepts=n_concepts,
        intermediate_dims=actual_intermediate_dims,
        dropout_rate=dropout_rate,
        activation=activation
    ).to(device)
    
    # Now load the state dict
    encoder.load_state_dict(state_dict)
    
    # Freeze encoder
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad = False
    
    logger.info(f"Loaded encoder from epoch {checkpoint['epoch']}")
    logger.info(f"  Best validation accuracy: {checkpoint.get('best_val_acc', checkpoint.get('metric', 'N/A'))}")
    
    return encoder


def load_data(config: dict, run_dir: Path, decoder_type: str = 'mlp') -> tuple:
    """
    Load CBM decoder datasets.
    
    Args:
        config: Configuration dictionary
        run_dir: Run directory for all paths
        decoder_type: Type of decoder ('linear', 'mlp', or 'context_aware')
        
    Returns:
        Tuple of (train_data, val_data, test_data) dictionaries
    """
    logger.info("="*60)
    logger.info("Loading CBM Decoder datasets")
    logger.info("="*60)
    
    # Decoder always uses the expanded extreme flow dataset
    train_path = run_dir / config['data']['train_data']
    val_path = run_dir / config['data']['val_data']
    test_path = run_dir / config['data']['test_data']
    
    # Validate files exist
    if not train_path.exists():
        data_prep_msg = (
            f"Decoder training data not found: {train_path}\n\n"
            f"Please run data preparation first:\n"
        )
        if decoder_type == 'context_aware':
            data_prep_msg += (
                f"  python src/scripts/cbm_02_prepare_data.py --mode decoder\n"
                f"  (This will include static features needed for context-aware decoder)"
            )
        else:
            data_prep_msg += (
                f"  python src/scripts/cbm_02_prepare_data.py --mode decoder"
            )
        raise FileNotFoundError(data_prep_msg)
    
    # Load train data
    logger.info(f"Loading training data from {train_path}")
    train_data = np.load(train_path, allow_pickle=True)
    logger.info(f"  Train samples: {len(train_data['h_lstm'])}")
    
    # Load validation data
    logger.info(f"Loading validation data from {val_path}")
    val_data = np.load(val_path, allow_pickle=True)
    logger.info(f"  Validation samples: {len(val_data['h_lstm'])}")
    
    # Load test data
    logger.info(f"Loading test data from {test_path}")
    test_data = np.load(test_path, allow_pickle=True)
    logger.info(f"  Test samples: {len(test_data['h_lstm'])}")
    
    # Check for static features if context-aware decoder
    if decoder_type == 'context_aware':
        if 'x_s' not in train_data.files:
            raise ValueError(
                "Static features (x_s) not found in data files!\n"
                "Context-aware decoder requires static features.\n"
                "Please re-run data preparation:\n"
                "  python src/scripts/cbm_02_prepare_data.py --mode decoder"
            )
        logger.info(f"  Static features found: {train_data['x_s'].shape[1]} features")
    
    return train_data, val_data, test_data


def generate_concept_probabilities(
    encoder: ConceptEncoder,
    data: dict,
    device: torch.device,
    batch_size: int = 1024,
    desc: str = "Generating"
) -> np.ndarray:
    """
    Generate concept probabilities for all samples using frozen encoder.
    
    Args:
        encoder: Frozen ConceptEncoder
        data: Data dictionary with h_lstm
        device: PyTorch device
        batch_size: Batch size for inference
        desc: Description for progress bar
        
    Returns:
        Concept probabilities array (N, n_concepts)
    """
    from tqdm import tqdm
    
    h_lstm = data['h_lstm']
    n_samples = len(h_lstm)
    n_batches = (n_samples + batch_size - 1) // batch_size
    
    all_probs = []
    
    encoder.eval()
    with torch.no_grad():
        for i in tqdm(range(0, n_samples, batch_size), 
                      total=n_batches, 
                      desc=desc):
            batch = h_lstm[i:i+batch_size]
            batch_tensor = torch.FloatTensor(batch).to(device)
            
            # Get concept probabilities
            probs = encoder(batch_tensor, return_probs=True)
            all_probs.append(probs.cpu().numpy())
    
    concept_probs = np.vstack(all_probs)
    logger.info(f"  Generated probabilities shape: {concept_probs.shape}")
    
    return concept_probs


def load_or_generate_concept_probabilities(
    encoder: ConceptEncoder,
    data: dict,
    device: torch.device,
    probs_path: Path,
    regenerate: bool = False,
    desc: str = "Generating"
) -> np.ndarray:
    """
    Load cached concept probabilities or generate new ones.
    
    Args:
        encoder: Frozen ConceptEncoder
        data: Data dictionary with h_lstm
        device: PyTorch device
        probs_path: Path to save/load concept probabilities
        regenerate: Force regeneration even if cache exists
        desc: Description for progress bar
        
    Returns:
        Concept probabilities array (N, n_concepts)
    """
    if not regenerate and probs_path.exists():
        logger.info(f"Loading cached concept probabilities from {probs_path}")
        concept_probs = np.load(probs_path)
        logger.info(f"  Loaded probabilities shape: {concept_probs.shape}")
        return concept_probs
    else:
        logger.info(f"Generating concept probabilities for {desc}...")
        concept_probs = generate_concept_probabilities(
            encoder, data, device, desc=desc
        )
        # Save for future use
        probs_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(probs_path, concept_probs)
        logger.info(f"  Saved concept probabilities to {probs_path}")
        return concept_probs

def save_concept_probabilities(
    train_probs: np.ndarray,
    val_probs: np.ndarray,
    test_probs: np.ndarray,
    output_dir: Path
):
    """
    Save pre-computed concept probabilities for future use.
    
    Args:
        train_probs: Training concept probabilities
        val_probs: Validation concept probabilities
        test_probs: Test concept probabilities
        output_dir: Directory to save files
    """
    probs_dir = output_dir / "concept_probs"
    probs_dir.mkdir(parents=True, exist_ok=True)
    
    # Save each split
    np.save(probs_dir / "train_concept_probs.npy", train_probs)
    np.save(probs_dir / "val_concept_probs.npy", val_probs)
    np.save(probs_dir / "test_concept_probs.npy", test_probs)
    
    logger.info(f"Saved concept probabilities to {probs_dir}")


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(
        description="Train Decoder for Concept Bottleneck Model",
        epilog="""
Decoder type is specified in the config file. Use appropriate config:
  - config/cbm_decoder_linear.yml: Simple linear decoder
  - config/cbm_decoder_mlp.yml: MLP decoder (high fidelity)
  - config/cbm_decoder_context_aware.yml: Context-aware decoder (recommended)

Before running, ensure you've created the decoder dataset:
  python cbm_02_prepare_data.py --mode decoder
        """
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to decoder configuration file"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in debug mode (small subset)"
    )
    parser.add_argument(
        "--regenerate_probs",
        action="store_true",
        help="Force regeneration of concept probabilities (ignore cache)"
    )
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Get decoder type from config
    decoder_type = config['model'].get('decoder_type')
    if decoder_type is None:
        raise ValueError(
            "decoder_type must be specified in config file under 'model' section.\n"
            "Valid values: 'linear', 'mlp', 'context_aware'"
        )
    
    if decoder_type not in ['linear', 'mlp', 'context_aware']:
        raise ValueError(f"Unknown decoder_type: {decoder_type}")
    
    logger.info(f"Decoder type from config: {decoder_type}")
    
    # Set device
    device = torch.device(config['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = torch.device('cpu')
    logger.info(f"Using device: {device}")
    
    # Set random seed
    set_seed(config['seed'])
    
    # Setup run directory
    run_dir = Path(config['data']['run_dir'])
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    
    # Create output directory
    output_dir = run_dir / config['data']['output_dir']
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")
    
    # Save config
    config_save_path = output_dir / "config.yaml"
    with open(config_save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    # Also save a separate training config for consistency with encoder
    training_config_save_path = output_dir / "training_config.yaml"
    with open(training_config_save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    # Load encoder
    encoder = load_encoder(config, device, run_dir)
    
    # Load data
    train_data_raw, val_data_raw, test_data_raw = load_data(config, run_dir, decoder_type)
    
    # Extract arrays and optionally subset for debug mode
    if args.debug:
        logger.warning("Running in DEBUG mode - using subset of data")
        n_debug = 1000
        train_data = {
            'h_lstm': train_data_raw['h_lstm'][:n_debug],
            'y_lstm': train_data_raw['y_lstm'][:n_debug],
            'y': train_data_raw['y'][:n_debug] if 'y' in train_data_raw else None
        }
        val_data = {
            'h_lstm': val_data_raw['h_lstm'][:n_debug//4],
            'y_lstm': val_data_raw['y_lstm'][:n_debug//4],
            'y': val_data_raw['y'][:n_debug//4] if 'y' in val_data_raw else None
        }
        test_data = {
            'h_lstm': test_data_raw['h_lstm'][:n_debug//4],
            'y_lstm': test_data_raw['y_lstm'][:n_debug//4],
            'y': test_data_raw['y'][:n_debug//4] if 'y' in test_data_raw else None
        }
    else:
        # Use full data - extract arrays from NpzFile
        train_data = {key: train_data_raw[key] for key in train_data_raw.files}
        val_data = {key: val_data_raw[key] for key in val_data_raw.files}
        test_data = {key: test_data_raw[key] for key in test_data_raw.files}
    
    # Load or generate concept probabilities with caching
    logger.info("="*60)
    logger.info("Loading/Generating concept probabilities")
    logger.info("="*60)
    
    # Use concept probability cache
    probs_dir = output_dir / "concept_probs"
    probs_dir.mkdir(parents=True, exist_ok=True)
    
    train_concept_probs = load_or_generate_concept_probabilities(
        encoder, train_data, device,
        probs_dir / "train_concept_probs.npy",
        regenerate=args.regenerate_probs,
        desc="Train batches"
    )
    val_concept_probs = load_or_generate_concept_probabilities(
        encoder, val_data, device,
        probs_dir / "val_concept_probs.npy",
        regenerate=args.regenerate_probs,
        desc="Val batches"
    )
    test_concept_probs = load_or_generate_concept_probabilities(
        encoder, test_data, device,
        probs_dir / "test_concept_probs.npy",
        regenerate=args.regenerate_probs,
        desc="Test batches"
    )
    
    # Extract y_lstm (streamflow predictions) 
    train_y_streamflow = train_data['y_lstm']
    val_y_streamflow = val_data['y_lstm']
    test_y_streamflow = test_data['y_lstm']
    
    # Extract static features if needed
    train_x_s = None
    val_x_s = None
    test_x_s = None
    if decoder_type == 'context_aware':
        train_x_s = train_data['x_s']
        val_x_s = val_data['x_s']
        test_x_s = test_data['x_s']
        n_static = train_x_s.shape[1]
        logger.info(f"Static features: {n_static} dimensions")
    
    # Create decoder based on type
    logger.info("="*60)
    logger.info(f"Creating {decoder_type.upper()} Decoder")
    logger.info("="*60)
    
    model_config = config['model']
    n_concepts = model_config['n_concepts']
    
    if decoder_type == 'linear':
        # Simple linear decoder: c -> y
        decoder = SurrogateDecoder(
            n_concepts=n_concepts,
            hidden_dims=[],  # Empty list = linear decoder
            dropout_rate=0.0,
            activation='relu'
        ).to(device)
        logger.info("Linear decoder: direct mapping from concepts to streamflow")
        
    elif decoder_type == 'mlp':
        # MLP decoder
        decoder = SurrogateDecoder(
            n_concepts=n_concepts,
            hidden_dims=model_config['hidden_dims'],
            dropout_rate=model_config['dropout'],
            activation=model_config['activation']
        ).to(device)
        logger.info(f"MLP decoder with hidden dims: {model_config['hidden_dims']}")
        
    elif decoder_type == 'context_aware':
        # Context-aware linear decoder using static features
        decoder = ContextAwareDecoder(
            n_concepts=n_concepts,
            n_static=n_static,
            n_outputs=model_config.get('n_outputs', 1),
            static_hidden_dim=model_config['static_hidden_dim'],
            use_weight_modulation=model_config['use_weight_modulation'],
            use_bias_modulation=model_config['use_bias_modulation'],
            dropout_rate=model_config['dropout_rate']
        ).to(device)
        logger.info(f"Context-aware linear decoder:")
        logger.info(f"  Static hidden dim: {model_config['static_hidden_dim']}")
        logger.info(f"  Weight modulation: {model_config['use_weight_modulation']}")
        logger.info(f"  Bias modulation: {model_config['use_bias_modulation']}")
    
    logger.info(f"Decoder architecture:\n{decoder}")
    n_params = sum(p.numel() for p in decoder.parameters())
    logger.info(f"Total parameters: {n_params:,}")
    
    # Create trainer
    trainer = DecoderTrainer(
        decoder=decoder,
        device=device,
        output_dir=output_dir
    )
    
    # Prepare data
    logger.info("="*60)
    logger.info("Preparing data loaders")
    logger.info("="*60)
    
    trainer.prepare_data(
        train_concept_probs=train_concept_probs,
        train_y_streamflow=train_y_streamflow,
        val_concept_probs=val_concept_probs,
        val_y_streamflow=val_y_streamflow,
        test_concept_probs=test_concept_probs,
        test_y_streamflow=test_y_streamflow,
        batch_size=config['training']['batch_size'],
        train_static_features=train_x_s,
        val_static_features=val_x_s,
        test_static_features=test_x_s
    )
    
    # Setup training
    logger.info("="*60)
    logger.info("Setting up training")
    logger.info("="*60)
    
    # Prepare scheduler kwargs
    scheduler_kwargs = {}
    scheduler_config = config['scheduler']
    if scheduler_config['type'] == 'cosine':
        scheduler_kwargs = {
            'T_max': scheduler_config['T_max'],
            'eta_min': scheduler_config['eta_min']
        }
    elif scheduler_config['type'] == 'step':
        scheduler_kwargs = {
            'step_size': scheduler_config['step_size'],
            'gamma': scheduler_config['gamma']
        }
    elif scheduler_config['type'] == 'plateau':
        scheduler_kwargs = {
            'factor': scheduler_config['factor'],
            'patience': scheduler_config['patience']
        }
    
    trainer.setup_training(
        learning_rate=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
        optimizer_type=config['training']['optimizer'],
        scheduler_type=config['scheduler']['type'],
        early_stopping_patience=config['early_stopping']['patience'],
        **scheduler_kwargs
    )
    
    # Train model
    logger.info("="*60)
    logger.info("Starting training")
    logger.info("="*60)
    
    n_epochs = config['training']['n_epochs']
    if args.debug:
        n_epochs = min(5, n_epochs)
        logger.warning(f"DEBUG mode: Training for {n_epochs} epochs only")
    
    history = trainer.fit(
        n_epochs=n_epochs,
        checkpoint_interval=config['training']['checkpoint_interval'],
        verbose=config['training']['verbose']
    )
    
    # Evaluate on test set - focus on fidelity metrics only
    logger.info("="*60)
    logger.info("Evaluating on test set")
    logger.info("="*60)
    
    test_results = trainer.evaluate(load_best=True)
    
    # Report CBM fidelity metrics
    logger.info("="*60)
    logger.info("CBM Fidelity Assessment")
    logger.info("="*60)
    
    fidelity_nse = test_results['fidelity_nse']
    logger.info(f"Fidelity NSE (Decoder vs LSTM): {fidelity_nse:.4f}")
    logger.info(f"Fidelity RMSE: {test_results['fidelity_rmse']:.4f}")
    logger.info(f"Fidelity MAE: {test_results['fidelity_mae']:.4f}")
    logger.info(f"Fidelity R²: {test_results['fidelity_r2']:.4f}")
    
    logger.info("")
    if fidelity_nse >= 0.9:
        logger.info("✓ CBM Fidelity Target Achieved (NSE ≥ 0.9)")
        logger.info("  The concept bottleneck preserves ≥90% of LSTM behavior")
    else:
        logger.warning(f"✗ Fidelity below target (NSE = {fidelity_nse:.4f} < 0.9)")
        logger.warning("  Consider: larger decoder, more training, or tuning hyperparameters")
    
    # Save final results
    results = {
        # Fidelity metrics (main CBM metrics)
        'fidelity_nse': float(test_results['fidelity_nse']),
        'fidelity_rmse': float(test_results['fidelity_rmse']),
        'fidelity_mae': float(test_results['fidelity_mae']),
        'fidelity_r2': float(test_results['fidelity_r2']),
        'fidelity_bias': float(test_results['fidelity_bias']),
        
        # Test metrics (backward compatibility)
        'test_loss': float(test_results['test_loss']),
        'test_nse': float(test_results['test_nse']),
        'test_rmse': float(test_results['test_rmse']),
        'test_mae': float(test_results['test_mae']),
        'test_r2': float(test_results['test_r2']),
        'test_bias': float(test_results['test_bias']),
        
        # Training info
        'final_epoch': len(history['train_loss']),
        'best_val_nse': max(history['val_nse']),
        'timestamp': datetime.now().isoformat()
    }
    
    results_path = output_dir / "final_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved final results to {results_path}")
    
    # Also save evaluation results for consistency
    eval_results_path = output_dir / "evaluation_results.json"
    with open(eval_results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save model info
    model_info = {
        'decoder_type': decoder_type,
        'architecture': decoder.__class__.__name__,
        'n_concepts': n_concepts,
        'n_parameters': sum(p.numel() for p in decoder.parameters())
    }
    
    # Add type-specific info
    if decoder_type == 'mlp':
        model_info.update({
            'hidden_dims': model_config['hidden_dims'],
            'dropout': model_config['dropout'],
            'activation': model_config['activation']
        })
    elif decoder_type == 'context_aware':
        model_info.update({
            'n_static': n_static,
            'static_hidden_dim': model_config['static_hidden_dim'],
            'use_weight_modulation': model_config['use_weight_modulation'],
            'use_bias_modulation': model_config['use_bias_modulation'],
            'dropout_rate': model_config['dropout_rate']
        })
    model_info_path = output_dir / "model_info.json"
    with open(model_info_path, 'w') as f:
        json.dump(model_info, f, indent=2)
    
    # Save training history
    if config['logging']['save_history']:
        # Save as NPZ
        history_path = output_dir / "training_history.npz"
        np.savez(history_path, **history)
        logger.info(f"Saved training history to {history_path}")
        
        # Also save as JSON for easy inspection
        history_json = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in history.items()}
        history_json_path = output_dir / "training_history.json"
        with open(history_json_path, 'w') as f:
            json.dump(history_json, f, indent=2)
    
    # Plots are already generated in trainer.fit()
    # No need to generate again
    
    logger.info("="*60)
    logger.info("Decoder training complete!")
    logger.info(f"Results saved to {output_dir}")
    logger.info("="*60)


if __name__ == "__main__":
    main()
