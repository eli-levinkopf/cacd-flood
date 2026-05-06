#!/usr/bin/env python3
"""
Analyze CBM Fidelity - Global and Local (per-basin).

This script loads trained decoder predictions and calculates:
1. Global fidelity (overall NSE between surrogate and LSTM)
2. Local fidelity (per-basin NSE)
3. Summary statistics and visualizations

Usage:
    python cbm_05_analyze_fidelity.py --config config/cbm_decoder_context_aware.yml
    
    # Or specify paths directly:
    python cbm_05_analyze_fidelity.py \
        --test_data /path/to/cbm_decoder_test.npz \
        --encoder_checkpoint /path/to/encoder/best_model.pt \
        --decoder_checkpoint /path/to/decoder/best_model.pt \
        --output_dir /path/to/output

Author: Eli Levinkopf
Date: December 2025
"""

import argparse
import yaml
import json
import logging
from pathlib import Path
import numpy as np
import torch

from cacd.concept_bottleneck.models.concept_encoder import ConceptEncoder
from cacd.concept_bottleneck.models.surrogate_decoder import SurrogateDecoder
from cacd.concept_bottleneck.models.context_aware_decoder import (
    ContextAwareDecoder,
    SimplifiedContextLinearDecoder
)
from cacd.concept_bottleneck.evaluation.fidelity_analyzer import FidelityAnalyzer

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


def load_encoder(encoder_config_path: Path, encoder_checkpoint_path: Path, device: torch.device) -> ConceptEncoder:
    """
    Load trained ConceptEncoder from checkpoint.
    
    Args:
        encoder_config_path: Path to encoder config
        encoder_checkpoint_path: Path to encoder checkpoint
        device: PyTorch device
        
    Returns:
        Frozen ConceptEncoder model
    """
    import json
    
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
        model_config = encoder_config['model']
    else:
        model_config = encoder_config
    
    # Extract parameters
    lstm_hidden_dim = model_config.get('input_dim')
    n_concepts = model_config.get('n_concepts')
    
    # Get intermediate dimensions
    if 'intermediate_dims' in model_config:
        intermediate_dims = model_config['intermediate_dims']
    elif 'hidden_dims' in model_config:
        intermediate_dims = model_config['hidden_dims']
    else:
        intermediate_dims = [64, 32]
    
    dropout_rate = model_config.get('dropout_rate', model_config.get('dropout', 0.2))
    activation = model_config.get('activation', 'relu')
    
    # Load checkpoint to infer architecture
    checkpoint = torch.load(encoder_checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict']
    
    # Infer actual intermediate_dims from checkpoint
    actual_intermediate_dims = []
    layer_idx = 0
    while f'feature_extractor.{layer_idx}.weight' in state_dict:
        weight_shape = state_dict[f'feature_extractor.{layer_idx}.weight'].shape
        actual_intermediate_dims.append(weight_shape[0])
        layer_idx += 3
    
    # Create encoder with correct architecture
    encoder = ConceptEncoder(
        hidden_dim=lstm_hidden_dim,
        n_concepts=n_concepts,
        intermediate_dims=actual_intermediate_dims,
        dropout_rate=dropout_rate,
        activation=activation
    ).to(device)
    
    # Load state dict
    encoder.load_state_dict(state_dict)
    
    # Freeze encoder
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad = False
    
    logger.info(f"Loaded encoder from {encoder_checkpoint_path}")
    return encoder


def load_decoder(decoder_checkpoint_path: Path, decoder_config: dict, device: torch.device):
    """
    Load trained decoder from checkpoint.
    
    Args:
        decoder_checkpoint_path: Path to decoder checkpoint
        decoder_config: Decoder configuration dictionary
        device: PyTorch device
        
    Returns:
        Decoder model (SurrogateDecoder or ContextAwareDecoder)
    """
    decoder_type = decoder_config.get('decoder_type', 'context_aware')
    n_concepts = decoder_config['n_concepts']
    
    if decoder_type == 'linear':
        decoder = SurrogateDecoder(
            n_concepts=n_concepts,
            hidden_dims=[],
            dropout_rate=0.0,
            activation='relu'
        )
    elif decoder_type == 'mlp':
        decoder = SurrogateDecoder(
            n_concepts=n_concepts,
            hidden_dims=decoder_config['hidden_dims'],
            dropout_rate=decoder_config['dropout'],
            activation=decoder_config['activation']
        )
    elif decoder_type == 'context_aware':
        decoder = ContextAwareDecoder(
            n_concepts=n_concepts,
            n_static=decoder_config['n_static'],
            n_outputs=decoder_config.get('n_outputs', 1),
            static_hidden_dim=decoder_config['static_hidden_dim'],
            use_weight_modulation=decoder_config['use_weight_modulation'],
            use_bias_modulation=decoder_config['use_bias_modulation'],
            dropout_rate=decoder_config['dropout_rate']
        )
    else:
        raise ValueError(f"Unknown decoder type: {decoder_type}")
    
    decoder = decoder.to(device)
    
    # Load checkpoint
    checkpoint = torch.load(decoder_checkpoint_path, map_location=device, weights_only=False)
    decoder.load_state_dict(checkpoint['model_state_dict'])
    
    decoder.eval()
    
    logger.info(f"Loaded {decoder_type} decoder from {decoder_checkpoint_path}")
    return decoder


def generate_predictions(
    encoder: ConceptEncoder,
    decoder,
    test_data: dict,
    device: torch.device,
    batch_size: int = 1024
) -> np.ndarray:
    """
    Generate surrogate predictions for test data.
    
    Args:
        encoder: Frozen ConceptEncoder
        decoder: Trained decoder
        test_data: Dictionary with test data
        device: PyTorch device
        batch_size: Batch size for inference
        
    Returns:
        Surrogate predictions array
    """
    from tqdm import tqdm
    
    h_lstm = test_data['h_lstm']
    x_s = test_data.get('x_s', None)
    
    n_samples = len(h_lstm)
    is_context_aware = isinstance(decoder, (ContextAwareDecoder, SimplifiedContextLinearDecoder))
    
    all_predictions = []
    
    encoder.eval()
    decoder.eval()
    
    with torch.no_grad():
        for i in tqdm(range(0, n_samples, batch_size), desc="Generating predictions"):
            # Get batch
            h_batch = torch.FloatTensor(h_lstm[i:i+batch_size]).to(device)
            
            # Get concept probabilities
            concept_probs = encoder(h_batch, return_probs=True)
            
            # Get decoder predictions
            if is_context_aware:
                x_s_batch = torch.FloatTensor(x_s[i:i+batch_size]).to(device)
                output = decoder(concept_probs, x_s_batch)
                predictions = output['y_hat']
            else:
                predictions = decoder(concept_probs)
            
            all_predictions.append(predictions.cpu().numpy())
    
    return np.concatenate(all_predictions, axis=0).flatten()


def main():
    parser = argparse.ArgumentParser(
        description="Analyze CBM Fidelity (Global and Local)",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--config",
        type=str,
        help="Path to decoder configuration file (will infer paths from run_dir)"
    )
    
    parser.add_argument(
        "--test_data",
        type=str,
        help="Path to test data file (cbm_decoder_test.npz)"
    )
    
    parser.add_argument(
        "--encoder_config",
        type=str,
        help="Path to encoder config file"
    )
    
    parser.add_argument(
        "--encoder_checkpoint",
        type=str,
        help="Path to encoder checkpoint"
    )
    
    parser.add_argument(
        "--decoder_checkpoint",
        type=str,
        help="Path to decoder checkpoint"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        help="Output directory for fidelity report"
    )
    
    parser.add_argument(
        "--min_samples",
        type=int,
        default=10,
        help="Minimum samples per basin for local fidelity (default: 10)"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help="Device for inference"
    )
    
    args = parser.parse_args()
    
    # Determine paths either from config or direct arguments
    if args.config:
        config = load_config(args.config)
        run_dir = Path(config['data']['run_dir'])
        
        # Infer paths from config
        test_data_path = run_dir / config['data']['test_data']
        encoder_config_path = run_dir / config['data']['encoder_config']
        encoder_checkpoint_path = run_dir / config['data']['encoder_checkpoint']
        decoder_output_dir = run_dir / config['data']['output_dir']
        decoder_checkpoint_path = decoder_output_dir / 'best_model.pt'
        output_dir = decoder_output_dir / 'fidelity_analysis'
        
        decoder_config = config['model']
    else:
        # Use direct arguments
        if not all([args.test_data, args.encoder_config, args.encoder_checkpoint, 
                    args.decoder_checkpoint, args.output_dir]):
            parser.error(
                "Either --config or all of (--test_data, --encoder_config, "
                "--encoder_checkpoint, --decoder_checkpoint, --output_dir) required"
            )
        
        test_data_path = Path(args.test_data)
        encoder_config_path = Path(args.encoder_config)
        encoder_checkpoint_path = Path(args.encoder_checkpoint)
        decoder_checkpoint_path = Path(args.decoder_checkpoint)
        output_dir = Path(args.output_dir)
        
        # Try to load decoder config from same directory
        decoder_config_path = decoder_checkpoint_path.parent / 'config.yaml'
        if decoder_config_path.exists():
            decoder_config = load_config(str(decoder_config_path))['model']
        else:
            parser.error("Could not find decoder config. Please provide --config")
    
    device = torch.device(args.device)
    logger.info(f"Using device: {device}")
    
    # Validate paths
    if not test_data_path.exists():
        raise FileNotFoundError(f"Test data not found: {test_data_path}")
    if not encoder_checkpoint_path.exists():
        raise FileNotFoundError(f"Encoder checkpoint not found: {encoder_checkpoint_path}")
    if not decoder_checkpoint_path.exists():
        raise FileNotFoundError(f"Decoder checkpoint not found: {decoder_checkpoint_path}")
    
    # Load test data
    logger.info("="*60)
    logger.info("Loading test data")
    logger.info("="*60)
    
    test_data = np.load(test_data_path, allow_pickle=True)
    test_data = {key: test_data[key] for key in test_data.files}
    
    y_lstm = test_data['y_lstm']
    basin_ids = test_data['basin_ids']
    dates = test_data.get('dates', None)
    
    logger.info(f"Test samples: {len(y_lstm):,}")
    logger.info(f"Unique basins: {len(np.unique(basin_ids))}")
    
    # Load basin population variance if available
    basin_var_path = test_data_path.parent / 'basin_population_variance.json'
    basin_population_var = None
    if basin_var_path.exists():
        with open(basin_var_path, 'r') as f:
            basin_population_var = json.load(f)
        logger.info(f"Loaded basin population variance for {len(basin_population_var)} basins")
        logger.info("  Will use climatology NSE for local fidelity")
    else:
        logger.warning(f"Basin population variance not found at {basin_var_path}")
        logger.warning("  Will use traditional NSE for local fidelity")
    
    # Check if we have static features for context-aware decoder
    if decoder_config.get('decoder_type') == 'context_aware' and 'x_s' not in test_data:
        raise ValueError("Context-aware decoder requires x_s in test data")
    
    # Update decoder config with n_static from data
    if 'x_s' in test_data:
        decoder_config['n_static'] = test_data['x_s'].shape[1]
    
    # Load models
    logger.info("="*60)
    logger.info("Loading models")
    logger.info("="*60)
    
    encoder = load_encoder(encoder_config_path, encoder_checkpoint_path, device)
    decoder = load_decoder(decoder_checkpoint_path, decoder_config, device)
    
    # Generate predictions
    logger.info("="*60)
    logger.info("Generating surrogate predictions")
    logger.info("="*60)
    
    y_surrogate = generate_predictions(encoder, decoder, test_data, device)
    
    logger.info(f"Generated {len(y_surrogate):,} predictions")
    
    # Create fidelity analyzer
    logger.info("="*60)
    logger.info("Analyzing fidelity")
    logger.info("="*60)
    
    analyzer = FidelityAnalyzer(
        y_lstm=y_lstm,
        y_surrogate=y_surrogate,
        basin_ids=basin_ids,
        basin_population_var=basin_population_var,
        dates=dates,
        min_samples_per_basin=args.min_samples
    )
    
    # Generate comprehensive report
    report = analyzer.generate_report(output_dir, save_plots=True)
    
    # Also save the raw predictions for later analysis
    predictions_path = output_dir / 'test_predictions.npz'
    np.savez_compressed(
        predictions_path,
        y_lstm=y_lstm,
        y_surrogate=y_surrogate,
        basin_ids=basin_ids,
        dates=dates if dates is not None else np.array([])
    )
    logger.info(f"Saved predictions to {predictions_path}")
    
    # Save per-basin metrics as CSV
    df = analyzer.to_dataframe()
    csv_path = output_dir / 'basin_fidelity_metrics.csv'
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved basin metrics to {csv_path}")
    
    logger.info("="*60)
    logger.info(f"Fidelity analysis complete! Results saved to {output_dir}")
    logger.info("="*60)


if __name__ == "__main__":
    main()
