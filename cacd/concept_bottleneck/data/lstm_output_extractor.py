"""
LSTM Output Extractor for CBM.

This module extracts hidden states and predictions from a pre-trained LSTM model,
reusing existing infrastructure from ModelAnalyzer.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
from tqdm import tqdm

from cacd.model.model_analyzer import ModelAnalyzer

logger = logging.getLogger(__name__)


class LSTMOutputExtractor:
    """
    Extracts hidden states (h_lstm) and predictions (y_lstm) from a pre-trained LSTM.
    
    This class wraps the existing ModelAnalyzer to efficiently extract the required
    data for CBM training.
    """
    
    def __init__(self, run_dir: Path, epoch: int, period: str = "test"):
        """
        Initialize the LSTM output extractor.
        
        Args:
            run_dir: Path to the LSTM run directory
            epoch: Epoch number for the model checkpoint
            period: Data period to extract from ('train', 'validation', or 'test')
        """
        self.run_dir = run_dir
        self.epoch = epoch
        self.period = period.lower()
        
        self.analyzer = ModelAnalyzer(
            run_dir=self.run_dir,
            epoch=self.epoch,
            period=self.period
        )
        
        logger.info(f"Initialized LSTMOutputExtractor for {self.run_dir}, epoch {self.epoch}, period {self.period}")
    
    def extract_outputs(self, save_basin_ids: bool = True, save_dates: bool = True, save_static: bool = True) -> Dict[str, np.ndarray]:
        """
        Extract LSTM hidden states and predictions for all samples.
        
        This method extracts:
        - h_lstm: Final hidden states from the LSTM
        - y_lstm: Model predictions
        - basin_ids: Basin identifiers (optional)
        - dates: Timestamps (optional)
        - x_s: Static features (optional)
        - sample_indices: Sample indices for alignment
        
        Args:
            save_basin_ids: Whether to extract basin IDs
            save_dates: Whether to extract dates
            save_static: Whether to extract static features
        
        Returns:
            Dictionary containing:
                - h_lstm: (N, hidden_dim) - Hidden states
                - y_lstm: (N,) - Predictions (last timestep, first output dim)
                - basin_ids: (N,) - Basin identifiers (if save_basin_ids=True)
                - dates: (N,) - Timestamps (if save_dates=True)
                - x_s: (N, n_static_features) - Static features (if save_static=True)
                - sample_indices: (N,) - Sample indices
        """
        logger.info("Extracting LSTM outputs...")
        
        dataset, dataloader = self.analyzer.get_dataset()
        
        num_samples = len(dataset)
        logger.info(f"Total samples in {self.period} set: {num_samples}")
        
        first_batch = next(iter(dataloader))
        
        # Determine hidden dimension from model output
        with torch.no_grad():
            first_batch_gpu = {
                k: v.to(self.analyzer.cfg.device)
                for k, v in first_batch.items()
                if torch.is_tensor(v)
            }
            first_output = self.analyzer.model(first_batch_gpu)
            hidden_dim = first_output["h_n"].shape[-1]
        
        logger.info(f"Hidden state dimension: {hidden_dim}")
        
        h_lstm_all = np.empty((num_samples, hidden_dim), dtype=np.float32)
        y_lstm_all = np.empty((num_samples,), dtype=np.float32)
        sample_indices = np.arange(num_samples)
        
        if save_basin_ids:
            basin_ids_all = np.empty((num_samples,), dtype=object)
        
        if save_dates:
            first_dates = first_batch['date'][:, -1]
            dates_all = np.empty((num_samples,), dtype=first_dates.dtype)
        
        if save_static:
            # Get static feature dimension from first batch
            static_dim = first_batch['x_s'].shape[1]
            x_s_all = np.empty((num_samples, static_dim), dtype=np.float32)
            logger.info(f"Static features dimension: {static_dim}")
        
        start_idx = 0
        with torch.no_grad():
            for batch_data in tqdm(dataloader, desc=f"Extracting {self.period} outputs"):
                batch_size = batch_data['x_d'].shape[0]
                
                batch_gpu = {
                    k: v.to(self.analyzer.cfg.device)
                    for k, v in batch_data.items()
                    if torch.is_tensor(v)
                }
                
                output = self.analyzer.model(batch_gpu)
                
                # Extract hidden states - handle different possible shapes
                # h_n can be [1, batch, hidden_dim] or [batch, 1, hidden_dim] or [num_layers, batch, hidden_dim]
                h_n_raw = output["h_n"].cpu().numpy()
                
                # Squeeze out singleton dimensions and ensure shape is [batch, hidden_dim]
                h_n = np.squeeze(h_n_raw)
                if h_n.ndim == 1:
                    # Single sample case - add batch dimension back
                    h_n = h_n.reshape(1, -1)
                elif h_n.ndim == 3:
                    # Multiple layers - take the last layer
                    h_n = h_n[-1, :, :]
                
                # Extract predictions from last timestep, first output dimension
                # y_hat is shape [batch, seq_len, output_dim]
                y_hat = output["y_hat"][:, -1, 0].cpu().numpy()  # [batch]
                
                # Store in pre-allocated arrays
                h_lstm_all[start_idx:start_idx + batch_size] = h_n
                y_lstm_all[start_idx:start_idx + batch_size] = y_hat
                
                if save_basin_ids:
                    for i in range(batch_size):
                        global_idx = start_idx + i
                        basin_id = dataset.lookup_table[global_idx][0]
                        basin_ids_all[global_idx] = basin_id
                
                if save_dates:
                    batch_dates = batch_data['date'][:, -1]  # [batch]
                    dates_all[start_idx:start_idx + batch_size] = batch_dates
                
                if save_static:
                    batch_x_s = batch_data['x_s'].cpu().numpy()  # [batch, n_static]
                    x_s_all[start_idx:start_idx + batch_size] = batch_x_s
                
                start_idx += batch_size
        
        # Prepare output dictionary
        outputs = {
            'h_lstm': h_lstm_all,
            'y_lstm': y_lstm_all,
            'sample_indices': sample_indices
        }
        
        if save_basin_ids:
            outputs['basin_ids'] = basin_ids_all
        
        if save_dates:
            outputs['dates'] = dates_all
        
        if save_static:
            outputs['x_s'] = x_s_all
        
        logger.info(f"Extraction complete. Shapes:")
        logger.info(f"  h_lstm: {h_lstm_all.shape}")
        logger.info(f"  y_lstm: {y_lstm_all.shape}")
        if save_basin_ids:
            logger.info(f"  basin_ids: {basin_ids_all.shape}")
        if save_dates:
            logger.info(f"  dates: {dates_all.shape}")
        if save_static:
            logger.info(f"  x_s: {x_s_all.shape}")
        
        return outputs
    
    def save_outputs(self, output_path: Optional[Path] = None, **kwargs) -> Path:
        """
        Extract and save LSTM outputs to a compressed .npz file.
        
        If output_path is not provided, automatically saves to:
        run_dir/{period}/model_epoch{epoch:03d}/cbm/lstm_outputs.npz
        
        Args:
            output_path: Path where to save the .npz file. If None, uses default location.
            **kwargs: Additional arguments passed to extract_outputs()
            
        Returns:
            Path to the saved file
        """
        if output_path is None:
            # Default location: run_dir/{period}/model_epoch{epoch:03d}/cbm/lstm_outputs.npz
            output_path = self.run_dir / self.period / f"model_epoch{self.epoch:03d}" / "cbm" / "lstm_outputs.npz"
        else:
            output_path = Path(output_path)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Extract outputs
        outputs = self.extract_outputs(**kwargs)
        
        # Save to compressed .npz file
        np.savez_compressed(output_path, **outputs)
        
        logger.info(f"Saved LSTM outputs to {output_path}")
        logger.info(f"File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")
        
        return output_path


def extract_lstm_outputs_for_periods(
    run_dir: Path,
    epoch: int,
    output_dir: Optional[Path] = None,
    periods: List[str] = ['train', 'validation', 'test'],
    save_basin_ids: bool = True,
    save_dates: bool = True,
    save_static: bool = True
) -> Dict[str, Path]:
    """
    Extract LSTM outputs for multiple periods and save them.
    
    If output_dir is not provided, saves to default locations:
    run_dir/{period}/model_epoch{epoch:03d}/cbm/lstm_outputs.npz
    
    Args:
        run_dir: Path to LSTM run directory
        epoch: Model epoch to use
        output_dir: Optional directory where to save all outputs. If None, uses default per-period locations.
        periods: List of periods to extract
        save_basin_ids: Whether to save basin IDs
        save_dates: Whether to save dates
        save_static: Whether to save static features
        
    Returns:
        Dictionary mapping period names to output file paths
    """
    output_files = {}
    
    for period in periods:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing period: {period}")
        logger.info(f"{'='*60}")
        
        extractor = LSTMOutputExtractor(
            run_dir=run_dir,
            epoch=epoch,
            period=period
        )
        
        # Determine output path
        if output_dir is not None:
            # User-specified output directory
            output_path = Path(output_dir) / f"lstm_outputs_{period}.npz"
        else:
            # Use default location (None triggers auto-path in save_outputs)
            output_path = None
        
        saved_path = extractor.save_outputs(
            output_path=output_path,
            save_basin_ids=save_basin_ids,
            save_dates=save_dates,
            save_static=save_static
        )
        
        output_files[period] = saved_path
    
    logger.info(f"\n{'='*60}")
    logger.info("All periods processed successfully!")
    logger.info(f"{'='*60}")
    
    for period, path in output_files.items():
        logger.info(f"{period}: {path}")
    
    return output_files
