import ast
import json
import os
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor
from transformers import AutoTokenizer
from utils.timefeatures import time_features
from torchvision.transforms import ToTensor
warnings.filterwarnings('ignore')


@lru_cache(maxsize=1)
def _load_tokenizer(model_path):
    tokenizer_path = os.path.join(model_path, "qwen")
    return AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)


def _find_cycle_peak(residuals, signal_energy):
    max_lag = residuals.size // 3
    residual_energy = np.dot(residuals, residuals)
    if max_lag < 2 or residual_energy <= np.finfo(residuals.dtype).eps * signal_energy:
        return None

    zero_lag = residuals.size - 1
    autocorrelation = np.correlate(residuals, residuals, mode="full")
    autocorrelation = autocorrelation[zero_lag:zero_lag + max_lag + 2] / residual_energy
    candidates = autocorrelation[2:-1]
    peaks = np.flatnonzero(
        (candidates > autocorrelation[1:-2])
        & (candidates >= autocorrelation[3:])
        & (candidates >= 0.5)
    ) + 2
    if peaks.size == 0:
        return None

    lag = peaks[np.argmax(autocorrelation[peaks])]
    return lag, autocorrelation[lag]


def _build_endogenous_text(seq_x, *, scaled):
    window = np.asarray(seq_x, dtype=np.float64).reshape(-1)
    valid = np.isfinite(window)
    observed = window[valid]
    if observed.size == 0:
        return "The series exhibits insufficient valid observations for a statistical summary."

    units = "standardized units" if scaled else "original units"
    if observed.size == 1:
        return f"The series exhibits a single valid observation of {observed[0]:.3g} in {units}."

    mean = observed.mean()
    centered_values = observed - mean
    signal_energy = np.dot(centered_values, centered_values)
    std = np.sqrt(signal_energy / observed.size)
    steps = np.flatnonzero(valid).astype(np.float64)
    centered_steps = steps - steps.mean()
    slope = np.dot(centered_steps, centered_values) / np.dot(centered_steps, centered_steps)
    fitted_change = slope * (steps[-1] - steps[0])
    if abs(fitted_change) <= 0.1 * std:
        trend = "a near-flat fitted trend"
    elif fitted_change > 0:
        trend = "an upward fitted trend"
    else:
        trend = "a downward fitted trend"

    summary = (
        f"The series exhibits {trend}, with a slope of {slope:+.3g} per time step. "
        f"Across {observed.size} valid observations, the mean is {mean:.3g}, "
        f"the standard deviation is {std:.3g}, the range is {observed.min():.3g} "
        f"to {observed.max():.3g}, and the last observed value is {observed[-1]:.3g}. "
        f"Values are reported in {units}."
    )
    if valid.all():
        cycle = _find_cycle_peak(centered_values - slope * centered_steps, signal_energy)
        if cycle is not None:
            lag, correlation = cycle
            summary += (
                f" A detrended autocorrelation peak of {correlation:.2f} at lag {lag} "
                f"suggests a possible {lag}-step cycle."
            )
    return summary


class Dataset_TimeMMD(Dataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h'):
        # size [seq_len, label_len, pred_len]
        self.args = args
        self.tokenizer = _load_tokenizer(args.model_path)
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val', 'fewshot']
        type_map = {'train': 0, 'val': 1, 'test': 2, 'fewshot': 3}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1
        self.max_length = 500
        self.dataname = self.args.data

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('date')
        text_name = 'fact'
        df_raw = df_raw[['date'] + cols + [self.target] + ['prior_history_avg'] + ['start_date'] + ['end_date']]
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]

        if self.set_type != 3:
            border1 = border1s[self.set_type]
            border2 = border2s[self.set_type]
            self.border1 = border1
            self.border2 = border2
        else:
            border1 = int((1 - self.args.few_shot_ratio) * num_train) - self.seq_len
            border2 = num_train
            self.border1 = border1
            self.border2 = border2


            print(border1)
            print(border2)

        # border1 = border1s[self.set_type]
        # border2 = border2s[self.set_type]
        # self.border1 = border1
        # self.border2 = border2

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]
            df_data_prior = df_raw[['prior_history_avg']]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
            data_prior = self.scaler.transform(df_data_prior.values[:, -1].reshape(-1, 1))
        else:
            data = df_data.values
            data_prior = df_data_prior.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(columns=['date']).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_prior = data_prior[border1:border2]

        self.data_stamp = data_stamp
        self.date = df_raw[['date']][border1:border2].values
        self.start_date = df_raw[['start_date']][border1:border2].values
        self.end_date = df_raw[['end_date']][border1:border2].values
        self.text = df_raw[[text_name]][border1:border2].values
        for i in range(len(self.text)):
            if pd.isnull(self.text[i][0]):
                self.text[i][0] = 'No information available'

        self.interval = 40


    def get_prior_y(self, indices):
        if isinstance(indices, torch.Tensor):
            indices = indices.numpy()

        s_begins = indices % self.tot_len
        s_ends = s_begins + self.seq_len
        r_begins = s_ends
        r_ends = r_begins + self.pred_len
        prior_y = np.array([self.data_prior[r_beg:r_end] for r_beg, r_end in zip(r_begins, r_ends)])
        return prior_y

    def get_prior_y_for_imputation(self, indices):
        if isinstance(indices, torch.Tensor):
            indices = indices.numpy()

        s_begins = indices % self.tot_len
        s_ends = s_begins + self.seq_len
        # r_begins = s_ends
        # r_ends = r_begins + self.pred_len
        prior_y = np.array([self.data_prior[s_beg:s_end] for s_beg, s_end in zip(s_begins, s_ends)])
        return prior_y


    def get_date(self, indices):
        if isinstance(indices, torch.Tensor):
            indices = indices.numpy()

        s_begins = indices % self.tot_len
        s_ends = s_begins + self.seq_len
        r_begins = s_ends - self.label_len
        r_ends = r_begins + self.label_len + self.pred_len

        x_start_dates = np.array([self.start_date[s_beg:s_end] for s_beg, s_end in zip(s_begins, s_ends)])
        x_end_dates = np.array([self.end_date[s_beg:s_end] for s_beg, s_end in zip(s_begins, s_ends)])

        return x_start_dates, x_end_dates

    def _tokenize(self, texts):
        return self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
        seq_y = self.data_y[r_begin:r_end, feat_id:feat_id + 1]

        external_text = self.text[s_begin, 0]
        endogenous_text = _build_endogenous_text(seq_x, scaled=self.scale)
        tokenized_text = self._tokenize(f"External context: {external_text}\nEndogenous context: {endogenous_text}")
        text_input_ids = tokenized_text['input_ids'].squeeze(0)
        # text_attention_mask = tokenized_text['attention_mask'].squeeze(0)
        # text_token_type_ids = tokenized_text.get('token_type_ids', torch.zeros_like(text_input_ids)).squeeze(0)

        image_id = (index // self.interval) * self.interval
        image_file = os.path.join(self.root_path +"/" + self.dataname+ '/image', f'{image_id}-{image_id + 40}.png')
        pixel_values = ToTensor()(Image.open(image_file).convert('RGB'))  # 确保为RGB格式

        return seq_x, seq_y, text_input_ids, pixel_values

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ChatTime(Dataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='traffic_data.csv',
                 target='traffic_flow', scale=True, timeenc=0,
                 freq='h', seasonal_patterns=None):
        """
        Dataset class for traffic flow data with historical and prediction sequences

        Args:
            args: Arguments object containing configuration
            root_path: Root directory path for data
            flag: 'train', 'val', or 'test'
            size: [seq_len, label_len, pred_len]
            features: Feature selection mode ('S' for single, 'M' for multivariate)
            data_path: Path to CSV file
            target: Target column name
            scale: Whether to apply scaling
            timeenc: Time encoding type (0 or 1)
            freq: Frequency of time series
            llm_model: Language model for text embeddings
            tokenizer: Tokenizer for text processing
        """
        self.args = args
        self.tokenizer = _load_tokenizer(args.model_path)

        # Set sequence lengths
        if size is None:
            self.seq_len = 120  # Default based on your data (120 hours of history)
            self.label_len = 24  # Overlap between input and output
            self.pred_len = 24  # 24 hours prediction
        else:
            self.seq_len = size[0]
            self.label_len = self.seq_len // 2
            self.pred_len = size[2]

        # Initialize attributes
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.max_length = 500

        self.__read_data__()
        self.tot_len = len(self.data_x)

    def __read_data__(self):
        """Read and preprocess the traffic flow data"""
        self.scaler = StandardScaler()

        # Read CSV file
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        # Parse the Hist and Pred columns from string to lists
        df_raw['Hist'] = df_raw['Hist'].apply(lambda x: ast.literal_eval(x) if pd.notna(x) else [])
        df_raw['Pred'] = df_raw['Pred'].apply(lambda x: ast.literal_eval(x) if pd.notna(x) else [])

        # Convert date column to datetime
        df_raw['Date'] = pd.to_datetime(df_raw['Date'])

        # Sort by date to ensure chronological order
        df_raw = df_raw.sort_values('Date').reset_index(drop=True)

        # Split data into train/val/test based on number of samples (rows)
        num_samples = len(df_raw)
        num_train = int(num_samples * 0.7)
        num_test = int(num_samples * 0.2)
        num_val = num_samples - num_train - num_test

        # Define borders for train/val/test split
        if self.set_type == 0:  # train
            start_idx = 0
            end_idx = num_train
        elif self.set_type == 1:  # val
            start_idx = num_train
            end_idx = num_train + num_val
        else:  # test
            start_idx = num_train + num_val
            end_idx = num_samples

        # Get the subset for current split
        df_subset = df_raw.iloc[start_idx:end_idx].reset_index(drop=True)

        # Extract sequences for each sample
        hist_sequences = []
        pred_sequences = []
        texts = []
        dates = []

        for idx, row in df_subset.iterrows():
            hist_data = row['Hist']
            pred_data = row['Pred']

            # Extract input sequence (x) from the end of Hist
            if len(hist_data) >= self.seq_len:
                x_seq = hist_data[-self.seq_len:]
            else:
                # Pad with zeros if hist_data is shorter than seq_len
                x_seq = [0.0] * (self.seq_len - len(hist_data)) + hist_data

            # Extract target sequence (y) from the beginning of Pred
            if len(pred_data) >= self.pred_len:
                y_seq = pred_data[:self.pred_len]
            else:
                # Pad with zeros if pred_data is shorter than pred_len
                y_seq = pred_data + [0.0] * (self.pred_len - len(pred_data))

            hist_sequences.append(x_seq)
            pred_sequences.append(y_seq)
            texts.append(row['Text'] if pd.notna(row['Text']) else 'No information available')
            dates.append(row['Date'])

        # Convert to numpy arrays
        hist_sequences = np.array(hist_sequences)  # Shape: (num_samples, seq_len)
        pred_sequences = np.array(pred_sequences)  # Shape: (num_samples, pred_len)

        # Apply scaling - Fit scaler on all training data first
        if self.scale:
            # Always fit scaler on the entire training portion of the dataset
            # to ensure consistency across train/val/test
            train_df = df_raw.iloc[0:num_train]
            all_train_hist = []
            all_train_pred = []

            for _, row in train_df.iterrows():
                hist_data = row['Hist']
                pred_data = row['Pred']

                if len(hist_data) >= self.seq_len:
                    x_seq = hist_data[-self.seq_len:]
                else:
                    x_seq = [0.0] * (self.seq_len - len(hist_data)) + hist_data

                if len(pred_data) >= self.pred_len:
                    y_seq = pred_data[:self.pred_len]
                else:
                    y_seq = pred_data + [0.0] * (self.pred_len - len(pred_data))

                all_train_hist.extend(x_seq)
                all_train_pred.extend(y_seq)

            all_train_data = np.array(all_train_hist + all_train_pred)
            self.scaler.fit(all_train_data.reshape(-1, 1))

            # Transform current sequences
            hist_sequences_scaled = []
            pred_sequences_scaled = []

            for i in range(len(hist_sequences)):
                hist_scaled = self.scaler.transform(hist_sequences[i].reshape(-1, 1)).flatten()
                pred_scaled = self.scaler.transform(pred_sequences[i].reshape(-1, 1)).flatten()
                hist_sequences_scaled.append(hist_scaled)
                pred_sequences_scaled.append(pred_scaled)

            hist_sequences = np.array(hist_sequences_scaled)
            pred_sequences = np.array(pred_sequences_scaled)

        # Create time stamps (dummy implementation - you may want to customize this)
        if self.timeenc == 0:
            # Manual time features based on dates
            time_stamps = []
            for date in dates:
                time_stamp = [date.month, date.day, date.weekday(), date.hour]
                time_stamps.append([time_stamp] * self.seq_len)  # Repeat for seq_len
            data_stamp = np.array(time_stamps)
        elif self.timeenc == 1:
            # Automatic time features (placeholder - implement based on your needs)
            data_stamp = np.zeros((len(dates), self.seq_len, 4))  # 4 time features

        # Store data
        self.data_x = hist_sequences.reshape(len(hist_sequences), self.seq_len, 1)  # Add feature dimension
        self.data_y = pred_sequences.reshape(len(pred_sequences), self.pred_len, 1)  # Add feature dimension
        self.data_stamp = data_stamp
        self.text = np.array([[text] for text in texts])  # Shape: (num_samples, 1)
        self.date = np.array([[date] for date in dates])  # Shape: (num_samples, 1)

        # Update tot_len to be number of samples
        self.tot_len = len(self.data_x)

        # Initialize prior data (can be customized based on requirements)
        self.data_prior = np.zeros_like(self.data_y)

    def _tokenize(self, texts):
        return self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
    def __getitem__(self, index):
        """Get a single sample"""
        # Now index directly corresponds to sample index
        seq_x = self.data_x[index]  # Shape: (seq_len, 1)
        seq_y = self.data_y[index]  # Shape: (pred_len, 1)

        # For compatibility with original format, create seq_y with label_len + pred_len
        # by padding the beginning with the last label_len values from seq_x
        if hasattr(self, 'label_len') and self.label_len > 0:
            label_part = seq_x[-self.label_len:]  # Last label_len values from input
            seq_y_full = np.concatenate([label_part, seq_y], axis=0)  # Shape: (label_len + pred_len, 1)
        else:
            seq_y_full = seq_y

        seq_x_mark = self.data_stamp[index]  # Shape: (seq_len, num_time_features)

        # Create time marks for y (extend or truncate as needed)
        if hasattr(self, 'label_len') and self.label_len > 0:
            seq_y_mark = self.data_stamp[index][-self.label_len - self.pred_len:] if len(
                self.data_stamp[index]) >= self.label_len + self.pred_len else self.data_stamp[index]
        else:
            seq_y_mark = self.data_stamp[index][:self.pred_len] if len(self.data_stamp[index]) >= self.pred_len else \
                self.data_stamp[index]

        text = self.text[index].reshape(-1).tolist()[0]
        tokenized_text = self._tokenize(text)
        text_input_ids = tokenized_text['input_ids'].squeeze(0)
        text_attention_mask = tokenized_text['attention_mask'].squeeze(0)
        text_token_type_ids = tokenized_text.get('token_type_ids', torch.zeros_like(text_input_ids)).squeeze(0)

        return seq_x, seq_y, text_input_ids, text_attention_mask, text_token_type_ids

    def __len__(self):
        """Get dataset length"""
        return self.tot_len

    def inverse_transform(self, data):
        """Inverse transform scaled data"""
        return self.scaler.inverse_transform(data)

    def get_prior_y(self, indices):
        """Get prior y values for given indices (return all zeros)"""
        if isinstance(indices, torch.Tensor):
            indices = indices.numpy()

        # 创建全零数组，形状为 [batch_size, pred_len]，类型为 float32
        prior_y = np.zeros(self.pred_len, dtype=np.float32)

        return prior_y

    def get_date(self, indices):
        """Get date information for given indices"""
        if isinstance(indices, torch.Tensor):
            indices = indices.numpy()

        # Return dates for each sample
        dates = [self.date[idx][0] for idx in indices]
        return np.array(dates), np.array(dates)  # Return same date as start and end
