import logging
import pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import yaml

from neuralhydrology.datasetzoo import get_dataset
from neuralhydrology.utils.config import Config
from neuralhydrology.datautils.utils import load_scaler


class BasinPreprocessor:
    """
    Preprocesses basin data for SHAP analysis by loading the full historical record
    and calculating thresholds for extreme and median flow events.
    
    This class:
    1. Loads the full historical data (y-values and dates) for all basins
    2. Filters basins based on valid years and non-identical values
    3. Calculates thresholds for extreme and median flow based on full historical data
    4. Saves and loads preprocessed data
    """
    
    def __init__(self, 
                 run_dir: str, 
                 period: str = "train",
                 min_total_valid_years: int = 10,
                 min_period_valid_years: int = 2,
                 valid_year_threshold: float = 0.75,
                 extreme_percentile: float = 90,
                 median_lower_percentile: float = 45,
                 median_upper_percentile: float = 55,
                 min_threshold_difference: float = 0.01):
        """
        Initialize BasinPreprocessor.
        
        Args:
            run_dir (str): Path to the run directory containing the model
            period (str): The period for analysis (train, validation, or test)
            min_total_valid_years (int): Minimum number of valid years required in full record
            min_period_valid_years (int): Minimum number of valid years required in the specified period
            valid_year_threshold (float): Fraction of non-NaN values required to consider a year valid
            extreme_percentile (float): Percentile threshold for extreme flow events
            median_lower_percentile (float): Lower percentile threshold for median flow events
            median_upper_percentile (float): Upper percentile threshold for median flow events
            min_threshold_difference (float): Minimum difference between thresholds
        """
        self.run_dir = Path(run_dir)
        self.results_folder = self.run_dir / "preprocessed_data" / f"{period}"
        self.results_folder.mkdir(parents=True, exist_ok=True)
        self.period = period
        self.min_total_valid_years = min_total_valid_years
        self.min_period_valid_years = min_period_valid_years
        self.valid_year_threshold = valid_year_threshold
        self.extreme_percentile = extreme_percentile
        self.median_lower_percentile = median_lower_percentile
        self.median_upper_percentile = median_upper_percentile
        self.min_threshold_difference = min_threshold_difference

        self.valid_basins_file = self.results_folder / f"valid_basin_ids_{self.period}.pkl"
        self.basin_thresholds_file = self.results_folder / f"basin_thresholds_{self.period}.pkl"        
        self.cfg = Config(self.run_dir / "config.yml")
        
        # Get the period's start and end dates dynamically
        self.period_start_date = pd.to_datetime(getattr(self.cfg, f"{self.period}_start_date"))
        self.period_end_date = pd.to_datetime(getattr(self.cfg, f"{self.period}_end_date"))
    
    def _create_full_history_config(self) -> object:
        """
        Create a modified config that spans the entire data history.
        
        Returns:
            object: Modified config object
        """
        # Get the earliest start date and latest end date from all periods
        start_dates = []
        end_dates = []
        
        if hasattr(self.cfg, 'train_start_date') and hasattr(self.cfg, 'train_end_date'):
            start_dates.append(pd.to_datetime(self.cfg.train_start_date))
            end_dates.append(pd.to_datetime(self.cfg.train_end_date))
        
        if hasattr(self.cfg, 'validation_start_date') and hasattr(self.cfg, 'validation_end_date'):
            start_dates.append(pd.to_datetime(self.cfg.validation_start_date))
            end_dates.append(pd.to_datetime(self.cfg.validation_end_date))
        
        if hasattr(self.cfg, 'test_start_date') and hasattr(self.cfg, 'test_end_date'):
            start_dates.append(pd.to_datetime(self.cfg.test_start_date))
            end_dates.append(pd.to_datetime(self.cfg.test_end_date))
            
        # Calculate the full date range
        full_start_date = min(start_dates).strftime('%d/%m/%Y')
        full_end_date = max(end_dates).strftime('%d/%m/%Y')
        
        config_file = self.run_dir / "config.yml"        
        # Load the content from the config file
        with open(config_file, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Update the dictionary with our modified parameters
        config_dict.update({
            f'{self.period}_start_date': full_start_date,
            f'{self.period}_end_date': full_end_date,
        })
        
        modified_cfg = Config(config_dict)
        return modified_cfg
    
    def _load_full_historical_data(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Load the full historical y-values and dates for all basins.
        
        Returns:
            Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]: 
                (basin_y_values, basin_dates) where each is a dictionary mapping basin_id to arrays
        """
        modified_cfg = self._create_full_history_config()
        
        # Load the scaler from the run directory
        scaler = load_scaler(self.run_dir)
        
        # Load the full dataset
        full_dataset = get_dataset(
            modified_cfg,
            is_train=False,
            period=self.period,
            scaler=scaler
        )
        
        basin_y_values: Dict[str, np.ndarray] = {}
        basin_dates: Dict[str, pd.DatetimeIndex] = {}
        
        basin_to_indices_map = defaultdict(list)
        for sample_idx, lookup_item in full_dataset.lookup_table.items():
            lookup_basin_id = lookup_item[0]
            basin_to_indices_map[lookup_basin_id].append(sample_idx)
        
        # Process each basin to extract complete timeseries
        for basin_id, basin_indices in tqdm(basin_to_indices_map.items(), desc="Extracting y-series per basin"):
            if not basin_indices:
                logging.warning(f"No sample indices were mapped for basin {basin_id}. Skipping.")
                continue
                        
            date_y_map_for_basin: Dict[pd.Timestamp, float] = {} 
            
            for sample_idx in basin_indices:
                sample = full_dataset[sample_idx]
                
                # sample['y'] is torch.Size([365, 1]), sample['date'] is shape (365,)
                # The target y-value for this specific sample (sequence) corresponds to the LAST day of this sequence.
                # So, we need the last y-value from sample['y'] and the last date from sample['date'].
                
                y = sample['y'].numpy()[-1, 0]
                date = pd.Timestamp(sample['date'][-1])                
                date_y_map_for_basin[date] = float(y)

            if not date_y_map_for_basin:
                logging.warning(f"No y-values collected for basin {basin_id} after processing all its samples.")
                continue

            sorted_dates_pd = sorted(date_y_map_for_basin.keys())
            sorted_y_values_np = np.array([date_y_map_for_basin[date_pd] for date_pd in sorted_dates_pd]) 
            
            basin_y_values[basin_id] = sorted_y_values_np
            basin_dates[basin_id] = pd.DatetimeIndex(sorted_dates_pd)
        
        logging.info(f"Loaded historical data for {len(basin_y_values)} basins")
        return basin_y_values, basin_dates
    
    def _count_valid_years(self, 
                          y_values: np.ndarray, 
                          dates: pd.DatetimeIndex,
                          period_start: Optional[pd.Timestamp] = None,
                          period_end: Optional[pd.Timestamp] = None) -> int:
        """
        Count the number of valid years in a period using pandas for efficiency.
        
        Args:
            y_values (np.ndarray): Array of y-values
            dates (pd.DatetimeIndex): DatetimeIndex of dates corresponding to y_values
            period_start (pd.Timestamp, optional): Start date of period. If None, use all data.
            period_end (pd.Timestamp, optional): End date of period. If None, use all data.
            
        Returns:
            int: Number of valid years
        """
        df = pd.DataFrame({'date': dates, 'y': y_values})

        # Filter by period if provided
        if period_start is not None and period_end is not None:
            df = df[(df['date'] >= period_start) & (df['date'] <= period_end)]
            
        if df.empty:
            return 0

        df['year'] = df['date'].dt.year
        yearly_stats = df.groupby('year')['y'].agg(
            total_count='size',
            non_nan_count=lambda x: (~np.isnan(x)).sum()
        )
        
        yearly_stats['non_nan_fraction'] = yearly_stats.apply(
            lambda row: row['non_nan_count'] / row['total_count'] if row['total_count'] > 0 else 0,
            axis=1
        )

        valid_years = yearly_stats[yearly_stats['non_nan_fraction'] >= self.valid_year_threshold].shape[0]
        
        return valid_years
    
    def _filter_basins(self, 
                      basin_y_values: Dict[str, np.ndarray], 
                      basin_dates: Dict[str, np.ndarray]) -> List[str]:
        """
        Filter basins based on valid years and non-identical values.
        
        Args:
            basin_y_values (Dict[str, np.ndarray]): Dictionary mapping basin_id to y-values
            basin_dates (Dict[str, np.ndarray]): Dictionary mapping basin_id to dates
            
        Returns:
            List[str]: List of valid basin IDs
        """
        valid_basin_ids = []
        excluded_basins_log = []
        
        for basin_id, y_values in basin_y_values.items():
            dates = basin_dates[basin_id]
            
            if np.all(np.isnan(y_values)):
                excluded_basins_log.append({
                    'basin_id': basin_id,
                    'reason': 'all NaN values'
                })
                continue
            
            non_nan_mask = ~np.isnan(y_values)
            non_nan_y = y_values[non_nan_mask]
            
            # Filter out basins with all identical values
            if len(non_nan_y) == 0 or np.all(non_nan_y == non_nan_y[0]):
                excluded_basins_log.append({
                    'basin_id': basin_id,
                    'reason': 'all identical values'
                })
                continue
            
            # Count valid years in full record
            total_valid_years = self._count_valid_years(y_values, dates)
            
            # Count valid years in the specified period
            period_valid_years = self._count_valid_years(
                y_values, dates, 
                self.period_start_date, 
                self.period_end_date
            )
            
            # Check if basin meets criteria
            if (total_valid_years >= self.min_total_valid_years and 
                period_valid_years >= self.min_period_valid_years):
                valid_basin_ids.append(basin_id)
            else:
                excluded_basins_log.append({
                    'basin_id': basin_id,
                    'reason': f"insufficient valid years: total={total_valid_years} (min_req: {self.min_total_valid_years}), {self.period}={period_valid_years} (min_req: {self.min_period_valid_years})"
                })
        
        if excluded_basins_log:
            excluded_df = pd.DataFrame(excluded_basins_log)
            csv_path = self.results_folder / f"filtered_out_basins_log_{self.period}.csv"
            excluded_df.to_csv(csv_path, index=False)
            logging.info(f"Saved log of {len(excluded_basins_log)} excluded basins to {csv_path}")
        
        return valid_basin_ids
    
    def _calculate_basin_thresholds(self, 
                                   basin_y_values: Dict[str, np.ndarray], 
                                   valid_basin_ids: List[str]) -> Dict[str, Dict[str, float]]:
        """
        Calculate thresholds for extreme and median flow based on full historical data.
        
        Args:
            basin_y_values (Dict[str, np.ndarray]): Dictionary mapping basin_id to y-values
            valid_basin_ids (List[str]): List of valid basin IDs
            
        Returns:
            Dict[str, Dict[str, float]]: Dictionary mapping basin_id to thresholds
        """
        basin_thresholds = {}
        
        for basin_id in valid_basin_ids:
            y_values = basin_y_values[basin_id]
            
            # Remove NaN values
            non_nan_mask = ~np.isnan(y_values)
            non_nan_y = y_values[non_nan_mask]
            
            # Calculate percentiles
            extreme_thr = np.percentile(non_nan_y, self.extreme_percentile)
            median_lower_thr = np.percentile(non_nan_y, self.median_lower_percentile)
            median_upper_thr = np.percentile(non_nan_y, self.median_upper_percentile)
            
            # Adjust thresholds if needed
            if extreme_thr <= median_upper_thr:
                extreme_thr = median_upper_thr + self.min_threshold_difference
            
            if median_upper_thr <= median_lower_thr:
                median_lower_thr = median_upper_thr - self.min_threshold_difference
            
            basin_thresholds[basin_id] = {
                'extreme_thr': float(extreme_thr),
                'median_lower_thr': float(median_lower_thr),
                'median_upper_thr': float(median_upper_thr)
            }
        
        return basin_thresholds
    
    def get_or_create_preprocessed_data(self) -> Tuple[List[str], Dict[str, Dict[str, float]]]:
        """
        Get the preprocessed data, loading from disk if available or creating it if not.
        
        Returns:
            Tuple[List[str], Dict[str, Dict[str, float]]]: (valid_basin_ids, basin_thresholds)
        """
        if self.valid_basins_file.exists() and self.basin_thresholds_file.exists():
            logging.info("Loading preprocessed data from disk...")
            with open(self.valid_basins_file, 'rb') as f:
                valid_basin_ids = pickle.load(f)
            with open(self.basin_thresholds_file, 'rb') as f:
                basin_thresholds = pickle.load(f)
            logging.info(f"Loaded {len(valid_basin_ids)} valid basins and their thresholds")
            return valid_basin_ids, basin_thresholds
        
        logging.info("Creating preprocessed data...")
        
        basin_y_values, basin_dates = self._load_full_historical_data()
        valid_basin_ids = self._filter_basins(basin_y_values, basin_dates)
        basin_thresholds = self._calculate_basin_thresholds(basin_y_values, valid_basin_ids)
        
        with open(self.valid_basins_file, 'wb') as f:
            pickle.dump(valid_basin_ids, f)
        with open(self.basin_thresholds_file, 'wb') as f:
            pickle.dump(basin_thresholds, f)
        
        return valid_basin_ids, basin_thresholds
