#!/usr/bin/env python3
"""
CBM Phase 1 - Step 1: Extract LSTM Outputs

This script extracts hidden states (h_lstm) and predictions (y_lstm) from a 
pre-trained LSTM model for use in Concept Bottleneck Model training.

Usage:
    python src/scripts/cbm_01_extract_lstm.py \
        --run_dir /path/to/lstm_run \
        --epoch 30 \
        --output_dir /path/to/cbm_data \
        --periods train validation test

Output:
    Creates .npz files containing:
    - h_lstm: Hidden states (N, hidden_dim)
    - y_lstm: LSTM predictions (N,)
    - basin_ids: Basin identifiers (N,)
    - dates: Timestamps (N,)
    - sample_indices: Sample indices (N,)
"""

import argparse
import logging
from pathlib import Path

from cacd.concept_bottleneck.data.lstm_output_extractor import extract_lstm_outputs_for_periods

def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Extract LSTM hidden states and predictions for CBM',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract outputs to default locations (run_dir/{period}/model_epoch{epoch}/cbm/)
  python src/scripts/cbm_01_extract_lstm.py \\
      --run_dir /path/to/lstm_run \\
      --epoch 30

  # Extract to custom directory
  python src/scripts/cbm_01_extract_lstm.py \\
      --run_dir /path/to/lstm_run \\
      --epoch 30 \\
      --output_dir /path/to/custom_location

  # Extract only specific periods
  python src/scripts/cbm_01_extract_lstm.py \\
      --run_dir /path/to/lstm_run \\
      --epoch 30 \\
      --periods train validation

  # Extract without basin IDs or dates (minimal output)
  python src/scripts/cbm_01_extract_lstm.py \\
      --run_dir /path/to/lstm_run \\
      --epoch 30 \\
      --no-basin-ids \\
      --no-dates
        """
    )
    
    # Required arguments
    parser.add_argument(
        '--run_dir',
        type=Path,
        required=True,
        help='Path to the LSTM run directory containing model checkpoints'
    )
    parser.add_argument(
        '--epoch',
        type=int,
        required=True,
        help='Model epoch number to use for extraction'
    )
    
    # Optional arguments
    parser.add_argument(
        '--output_dir',
        type=Path,
        default=None,
        help='Directory where extracted outputs will be saved. If not provided, saves to run_dir/{period}/model_epoch{epoch:03d}/cbm/'
    )

    parser.add_argument(
        '--periods',
        nargs='+',
        default=['train'],
        choices=['train', 'validation', 'test'],
        help='Data periods to extract (default: only train)'
    )
    parser.add_argument(
        '--no-basin-ids',
        action='store_true',
        help='Do not save basin IDs (reduces file size)'
    )
    parser.add_argument(
        '--no-dates',
        action='store_true',
        help='Do not save dates (reduces file size)'
    )
    parser.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    return parser.parse_args()

def validate_args(args):
    """Validate command-line arguments."""
    if not args.run_dir.exists():
        raise FileNotFoundError(f"LSTM run directory not found: {args.run_dir}")
    
    config_file = args.run_dir / "config.yml"
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    
    model_file = args.run_dir / f"model_epoch{args.epoch:03d}.pt"
    if not model_file.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_file}")
    
    if args.epoch < 1:
        raise ValueError(f"Epoch must be >= 1, got {args.epoch}")
    
    logging.info("Argument validation passed")

def main():
    """Main execution function."""
    args = parse_args()
    setup_logging(args.verbose)
    
    logger = logging.getLogger(__name__)
    
    logger.info("="*70)
    logger.info("CBM Phase 1 - Step 1: Extract LSTM Outputs")
    logger.info("="*70)
    logger.info(f"LSTM run directory: {args.run_dir}")
    logger.info(f"Model epoch: {args.epoch}")
    if args.output_dir:
        logger.info(f"Output directory: {args.output_dir}")
    else:
        logger.info(f"Output location: run_dir/{{period}}/model_epoch{args.epoch:03d}/cbm/")
    logger.info(f"Periods to extract: {', '.join(args.periods)}")
    logger.info(f"Save basin IDs: {not args.no_basin_ids}")
    logger.info(f"Save dates: {not args.no_dates}")
    logger.info("="*70)
    
    try:
        # Validate arguments
        validate_args(args)
        
        # Extract outputs
        output_files = extract_lstm_outputs_for_periods(
            run_dir=args.run_dir,
            epoch=args.epoch,
            output_dir=args.output_dir,
            periods=args.periods,
            save_basin_ids=not args.no_basin_ids,
            save_dates=not args.no_dates
        )
        
        logger.info("\n" + "="*70)
        logger.info("LSTM outputs extracted successfully")
        logger.info("="*70)
        logger.info("\nOutput files created:")
        for period, path in output_files.items():
            file_size_mb = path.stat().st_size / 1024 / 1024
            logger.info(f"  {period:>12s}: {path} ({file_size_mb:.2f} MB)")
        
        return 0
        
    except Exception as e:
        logger.error(f"\n{'='*70}")
        logger.error(f"ERROR: {str(e)}")
        logger.error(f"{'='*70}")
        if args.verbose:
            logger.exception("Full traceback:")
        return 1

if __name__ == "__main__":
    sys.exit(main())
