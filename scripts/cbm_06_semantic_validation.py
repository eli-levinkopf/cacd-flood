#!/usr/bin/env python
"""
CBM Phase 1 - Step 6: Semantic Validation of Context-Aware Decoder.

This script analyzes the relationship between learned basin weights and static 
basin features to validate that the Context-Aware Decoder learned physically
meaningful patterns.

Process:
1. Load trained ContextAwareDecoder
2. Extract per-basin weight modulations from the gating network
3. Compute Pearson correlations between weights (6 concepts) and static features (51)
4. Generate heatmap visualization and save results

Author: Eli Levinkopf
Date: December 2025
"""

import argparse
import json
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from tqdm import tqdm
import yaml

# Visualization imports
import matplotlib.pyplot as plt
import seaborn as sns

from cacd.concept_bottleneck.models.context_aware_decoder import ContextAwareDecoder
from cacd.concept_bottleneck.models.concept_encoder import ConceptEncoder

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Semantic validation of Context-Aware Decoder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python cbm_06_semantic_validation.py --config config/cbm_decoder_context_aware.yml
        """
    )
    
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/cbm_decoder_context_aware.yml"),
        help="Path to config file (default: config/cbm_decoder_context_aware.yml)"
    )
    
    return parser.parse_args()


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_decoder_model(config: dict, device: torch.device) -> ContextAwareDecoder:
    """
    Load trained ContextAwareDecoder model.
    
    Args:
        config: Configuration dictionary
        device: Torch device
        
    Returns:
        Loaded ContextAwareDecoder model
    """
    run_dir = Path(config['data']['run_dir'])
    decoder_checkpoint = run_dir / config['data']['decoder_checkpoint']
    
    # Get model architecture from config
    n_concepts = config['model']['n_concepts']
    n_static = len(config['data']['static_attributes'])
    n_outputs = config['model']['n_outputs']
    static_hidden_dim = config['model']['static_hidden_dim']
    use_weight_modulation = config['model']['use_weight_modulation']
    use_bias_modulation = config['model']['use_bias_modulation']
    dropout_rate = config['model']['dropout_rate']
    
    # Initialize model
    model = ContextAwareDecoder(
        n_concepts=n_concepts,
        n_static=n_static,
        n_outputs=n_outputs,
        static_hidden_dim=static_hidden_dim,
        use_weight_modulation=use_weight_modulation,
        use_bias_modulation=use_bias_modulation,
        dropout_rate=dropout_rate
    )
    
    # Load weights
    logger.info(f"Loading decoder checkpoint from {decoder_checkpoint}")
    checkpoint = torch.load(decoder_checkpoint, map_location=device)
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    logger.info("Decoder model loaded successfully")
    return model


def extract_basin_weights(
    model: ContextAwareDecoder,
    x_s_unique: np.ndarray,
    basin_ids: np.ndarray,
    device: torch.device
) -> pd.DataFrame:
    """
    Extract weight modulations for each unique basin.
    
    Args:
        model: Trained ContextAwareDecoder
        x_s_unique: Unique static features per basin (n_basins, n_static)
        basin_ids: Basin IDs corresponding to each row
        device: Torch device
        
    Returns:
        DataFrame with basin_id index and weight modulations for each concept
    """
    logger.info(f"Extracting weight modulations for {len(basin_ids)} basins...")
    
    n_concepts = model.n_concepts
    n_basins = len(basin_ids)
    
    # Prepare output arrays
    weight_mods = np.zeros((n_basins, n_concepts))
    
    # Process in batches
    batch_size = 256
    with torch.no_grad():
        for start_idx in range(0, n_basins, batch_size):
            end_idx = min(start_idx + batch_size, n_basins)
            
            # Get batch of static features
            x_s_batch = torch.tensor(
                x_s_unique[start_idx:end_idx], 
                dtype=torch.float32,
                device=device
            )
            
            # Pass through static processor
            static_hidden = model.static_processor(x_s_batch)  # (batch, hidden_dim)
            
            # Get weight modulations
            weight_mod_batch = model.weight_modulator(static_hidden)  # (batch, n_concepts * n_outputs)
            
            # Reshape to (batch, n_outputs, n_concepts) and squeeze if n_outputs=1
            weight_mod_batch = weight_mod_batch.view(-1, model.n_outputs, n_concepts)
            if model.n_outputs == 1:
                weight_mod_batch = weight_mod_batch.squeeze(1)  # (batch, n_concepts)
            
            # Apply scale factor
            weight_mod_batch = weight_mod_batch * model.weight_scale
            
            # Store
            weight_mods[start_idx:end_idx] = weight_mod_batch.cpu().numpy()
    
    # Create DataFrame
    concept_names = [f'C{i+1}' for i in range(n_concepts)]
    df = pd.DataFrame(weight_mods, columns=concept_names, index=basin_ids)
    df.index.name = 'basin_id'
    
    logger.info(f"Extracted weights shape: {df.shape}")
    return df


def get_unique_basin_static_features(
    test_data: dict
) -> tuple:
    """
    Extract unique static features per basin from test data.
    
    Args:
        test_data: Dictionary with 'x_s' and 'basin_ids'
        
    Returns:
        Tuple of (x_s_unique, basin_ids_unique)
    """
    x_s = test_data['x_s']
    basin_ids = test_data['basin_ids']
    
    # Get unique basins
    unique_basins, unique_indices = np.unique(basin_ids, return_index=True)
    x_s_unique = x_s[unique_indices]
    
    logger.info(f"Found {len(unique_basins)} unique basins")
    return x_s_unique, unique_basins


def compute_correlation_matrix(
    weight_df: pd.DataFrame,
    x_s_unique: np.ndarray,
    static_feature_names: list
) -> tuple:
    """
    Compute Pearson correlation between weight modulations and static features.
    
    Args:
        weight_df: DataFrame of weight modulations (n_basins, n_concepts)
        x_s_unique: Static features (n_basins, n_static)
        static_feature_names: Names of static features
        
    Returns:
        Tuple of (correlation_matrix, p_value_matrix) as DataFrames
    """
    n_concepts = weight_df.shape[1]
    n_static = len(static_feature_names)
    
    logger.info(f"Computing {n_concepts} × {n_static} correlation matrix...")
    
    # Initialize matrices
    corr_matrix = np.zeros((n_concepts, n_static))
    pval_matrix = np.zeros((n_concepts, n_static))
    
    # Compute correlations
    concept_names = weight_df.columns.tolist()
    
    for c_idx, concept in enumerate(concept_names):
        weights = weight_df[concept].values
        
        for f_idx in range(n_static):
            features = x_s_unique[:, f_idx]
            
            # Handle NaN values
            valid_mask = ~(np.isnan(weights) | np.isnan(features))
            if valid_mask.sum() < 3:  # Need at least 3 points for correlation
                corr_matrix[c_idx, f_idx] = np.nan
                pval_matrix[c_idx, f_idx] = np.nan
                continue
            
            r, p = pearsonr(weights[valid_mask], features[valid_mask])
            corr_matrix[c_idx, f_idx] = r
            pval_matrix[c_idx, f_idx] = p
    
    # Convert to DataFrames
    corr_df = pd.DataFrame(
        corr_matrix,
        index=concept_names,
        columns=static_feature_names
    )
    
    pval_df = pd.DataFrame(
        pval_matrix,
        index=concept_names,
        columns=static_feature_names
    )
    
    logger.info("Correlation matrix computed")
    return corr_df, pval_df


def generate_heatmap(
    corr_df: pd.DataFrame,
    output_path: Path,
    title: str = "Correlation: Learned Basin Weights vs Static Features"
):
    """
    Generate and save correlation heatmap.
    
    Args:
        corr_df: Correlation matrix DataFrame
        output_path: Path to save the figure
        title: Plot title
    """
    logger.info(f"Generating heatmap: {output_path}")
    
    # Set figure size based on matrix dimensions
    n_concepts, n_static = corr_df.shape
    fig_width = max(16, n_static * 0.4)
    fig_height = max(4, n_concepts * 0.8)
    
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    # Create heatmap
    sns.heatmap(
        corr_df,
        cmap='coolwarm',
        center=0,
        vmin=-1,
        vmax=1,
        annot=False,
        fmt='.2f',
        linewidths=0.5,
        linecolor='white',
        cbar_kws={'label': 'Pearson Correlation', 'shrink': 0.8},
        ax=ax
    )
    
    # Customize
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Static Features', fontsize=12)
    ax.set_ylabel('Learned Concept Weights', fontsize=12)
    
    # Rotate x-axis labels
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Heatmap saved to {output_path}")


def find_significant_correlations(
    corr_df: pd.DataFrame,
    pval_df: pd.DataFrame,
    alpha: float = 0.05,
    min_abs_corr: float = 0.3
) -> pd.DataFrame:
    """
    Find statistically significant correlations.
    
    Args:
        corr_df: Correlation matrix
        pval_df: P-value matrix
        alpha: Significance level
        min_abs_corr: Minimum absolute correlation to report
        
    Returns:
        DataFrame of significant correlations
    """
    significant = []
    
    for concept in corr_df.index:
        for feature in corr_df.columns:
            r = corr_df.loc[concept, feature]
            p = pval_df.loc[concept, feature]
            
            if pd.notna(r) and p < alpha and abs(r) >= min_abs_corr:
                significant.append({
                    'concept': concept,
                    'feature': feature,
                    'correlation': r,
                    'p_value': p,
                    'direction': 'positive' if r > 0 else 'negative'
                })
    
    # Sort by absolute correlation
    df = pd.DataFrame(significant)
    if len(df) > 0:
        df = df.sort_values('correlation', key=abs, ascending=False)
    
    return df


def main():
    """Main execution function."""
    args = parse_args()
    
    logger.info("="*70)
    logger.info("CBM Phase 1 - Step 6: Semantic Validation")
    logger.info("="*70)
    
    # Load config
    logger.info(f"\nLoading config from {args.config}")
    config = load_config(args.config)
    
    # Setup paths
    run_dir = Path(config['data']['run_dir'])
    output_dir = run_dir / config['data']['output_dir'] / 'semantic_validation'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup device
    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Get static feature names from config
    static_feature_names = config['data']['static_attributes']
    logger.info(f"Static features: {len(static_feature_names)} features")
    
    try:
        # Load test data
        test_data_path = run_dir / config['data']['test_data']
        logger.info(f"\nLoading test data from {test_data_path}")
        test_data = np.load(test_data_path, allow_pickle=True)
        test_data = {key: test_data[key] for key in test_data.files}
        
        logger.info(f"  Total samples: {len(test_data['y_lstm']):,}")
        logger.info(f"  x_s shape: {test_data['x_s'].shape}")
        
        # Get unique basin static features
        x_s_unique, basin_ids_unique = get_unique_basin_static_features(test_data)
        logger.info(f"  Unique basins: {len(basin_ids_unique)}")
        
        # Load decoder model
        logger.info("\nLoading Context-Aware Decoder...")
        model = load_decoder_model(config, device)
        
        # Extract basin weight modulations
        logger.info("\nExtracting basin weight modulations...")
        weight_df = extract_basin_weights(model, x_s_unique, basin_ids_unique, device)
        
        # Compute correlation matrix
        logger.info("\nComputing correlation matrix...")
        corr_df, pval_df = compute_correlation_matrix(
            weight_df, x_s_unique, static_feature_names
        )
        
        # Find significant correlations
        significant_df = find_significant_correlations(corr_df, pval_df)
        logger.info(f"\nFound {len(significant_df)} significant correlations (p<0.05, |r|>=0.3)")
        
        if len(significant_df) > 0:
            logger.info("\nTop significant correlations:")
            for _, row in significant_df.head(10).iterrows():
                logger.info(f"  {row['concept']} ↔ {row['feature']}: r={row['correlation']:.3f} (p={row['p_value']:.4f})")
        
        # Save results
        logger.info("\n" + "="*70)
        logger.info("Saving Results")
        logger.info("="*70)
        
        # 1. Save correlation matrix
        corr_path = output_dir / 'correlation_matrix.csv'
        corr_df.to_csv(corr_path)
        logger.info(f"  Correlation matrix: {corr_path}")
        
        # 2. Save p-values
        pval_path = output_dir / 'pvalue_matrix.csv'
        pval_df.to_csv(pval_path)
        logger.info(f"  P-value matrix: {pval_path}")
        
        # 3. Save significant correlations
        sig_path = output_dir / 'significant_correlations.csv'
        significant_df.to_csv(sig_path, index=False)
        logger.info(f"  Significant correlations: {sig_path}")
        
        # 4. Save basin weights
        weights_path = output_dir / 'basin_weight_modulations.csv'
        weight_df.to_csv(weights_path)
        logger.info(f"  Basin weights: {weights_path}")
        
        # 5. Generate heatmap
        heatmap_path = output_dir / 'correlation_heatmap.png'
        generate_heatmap(corr_df, heatmap_path)
        
        # 6. Save summary
        summary = {
            'created': datetime.now().isoformat(),
            'config_path': str(args.config),
            'n_basins': int(len(basin_ids_unique)),
            'n_concepts': int(weight_df.shape[1]),
            'n_static_features': int(len(static_feature_names)),
            'significant_correlations': {
                'count': int(len(significant_df)),
                'alpha': 0.05,
                'min_abs_corr': 0.3
            },
            'top_correlations': significant_df.head(10).to_dict('records') if len(significant_df) > 0 else [],
            'output_files': {
                'correlation_matrix': str(corr_path),
                'pvalue_matrix': str(pval_path),
                'significant_correlations': str(sig_path),
                'basin_weights': str(weights_path),
                'heatmap': str(heatmap_path)
            }
        }
        
        summary_path = output_dir / 'semantic_validation_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        logger.info(f"  Summary: {summary_path}")
        
        logger.info("\n" + "="*70)
        logger.info("Semantic Validation Complete!")
        logger.info("="*70)
        
        return 0
        
    except Exception as e:
        logger.error(f"Error: {str(e)}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
