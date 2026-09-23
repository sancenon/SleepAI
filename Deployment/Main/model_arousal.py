"""Predicts arousal events.

This module contains a model class that generates arousal event predictions.
It will be used in the app.py file to predict arousal events based on display.edf.

**Prerequisites:**
- Ensure this module is located in the 'Main' directory.
- The parent directory should contain the 'models' directory, which contains
arousal/arousal_model_v1.keras.

Classes:
    ArousalModel: Generates arousal event predictions for one patient.

Example:
    from model_arousal import ArousalModel

    # Create an instance of ArousalModel
    model = ArousalModel(case_id) # case_id is a unique identifier for the patient generated in app.py.
    predictions = model.prediction(input_path)
"""
# Standard library imports
import logging

# Related third-party imports
import numpy as np
import pandas as pd
import keras
from mne import io
from sklearn.preprocessing import StandardScaler

# Local application imports
from errors import FileError


# Constants
_EPOCH_SEC_SIZE = 1
CHANNELS = ['F3-M2', 'F4-M1', 'C3-M2', 'C4-M1', 'Chin Emg 1-Chin']
PREDICTION_THRESHOLD = 0.262

# Logging
log = logging.getLogger(__name__)


class ArousalModel():
    """Contains the prediction pipeline for arousal event detection in a single patient.

    This class contains the methods necessary to check the validity of the input file, preprocessing 
    the data for model prediction, postprocessing the predictions generated and reformatting model 
    output for XML generation.

    Attributes:
        case_id (str): Unique identifier for the patient.
        arousal_model (Model): Stores the model necessary to predict arousal (binary classification of arousal/non-arousal)
    """

    def __init__(self, case_id: str):
        self.case_id = case_id
        self.arousal_model = self.load_model(
            "../models/arousal/arousal_model_v1.keras")
        
    def load_model(self, model_path: str) -> keras.models.Model:
        """Loads the model from the path provided."""
        model = keras.models.load_model(model_path)
        return model

    def check_columns(self, edf_data, channels):
        '''check if all the cols needed are present and reorder the dataframe
        Args: 
            edf_data (pd.DataFrame): dataframe of the edf file
            channels (list): list of channels
        Returns:
            edf_data (pd.DataFrame): reordered dataframe

        Raises:
            FileError: if the channels necessary for prediction are not present
        '''
        new_order = ['time'] + channels
        # check to see if all the cols are present
        if set(edf_data.columns) != set(new_order):
            missing = sorted(set(new_order) - set(edf_data.columns))
            detail = (f'does not contain the {", ".join(missing)} channels needed '
                      f'for prediction') if missing else 'contains unexpected channels'
            log.error('%s %s', self.case_id, detail)
            raise FileError(f'{self.case_id} {detail}')
        # reorder the cols 
        edf_data = edf_data.reindex(columns=new_order)
        return edf_data

    def process_edf_file(self, path_to_edf, EPOCH_SEC_SIZE):
        '''read in the edf file, convert it to a dataframe and add in the necessary cols
        
        Args:
            path_to_edf (str): path to the edf file
            EPOCH_SEC_SIZE (int): size of each epoch in seconds
        Returns:    
            edf_data (pd.DataFrame): dataframe of the edf file
            start_date (str): start date of the recording
        '''
        # more channels incl here bcs some of the files the channels are named differently
        raw = io.read_raw_edf(path_to_edf, verbose = "error", include=CHANNELS)
        sampling_rate = int(raw.info['sfreq'])
        edf_data = raw.to_data_frame().reset_index(drop = True)
        edf_data = self.check_columns(edf_data, CHANNELS) # check to see if all cols present
        # add in epoch col
        n_epochs = np.ceil(edf_data.shape[0]/(sampling_rate*EPOCH_SEC_SIZE))
        epoch = np.repeat(np.arange(1, n_epochs + 1), sampling_rate * EPOCH_SEC_SIZE, 0).astype(np.int32)
        epoch = epoch[0:edf_data.shape[0]]
        edf_data.insert(column = 'epoch', loc = 1, value = epoch)
        # adding in the timestamp col
        start_timestamp = str(pd.to_datetime(raw.info['meas_date'])).split("+00:00")[0]
        start_date = start_timestamp.split()[0]
        start = pd.to_datetime(start_timestamp)
        log.debug("Start: %s", start)
        edf_data = edf_data.assign(start = start,
                                time = lambda x: pd.to_timedelta(x.time, unit = 's'))\
        .assign(actual_time = lambda x: x.start + x.time)\
        .drop(columns = ['start'])
        log.debug("End: %s", edf_data.iloc[-1]["time"])

        del raw
        return edf_data, start_date
    
    def crop_sequence(self, x: np.ndarray) -> np.ndarray:
        '''alters length of array to (2^23, 5) to be passed into model for prediction
        Either crops sequence to 2^23 if the original sequence is too long, 
        Or pads sequence tp 2^23 equally on both ends to match the input length. 
        Args:
            x (np.ndarray): nd array of (x, 5)
        Returns:
            x (np.ndarray): nd array of (2^23, 5) 
        '''
        #log.debug("In crop_sequence: cropping or padding sequence to 2^23 samples.")
        x_max_len = 8388608 #2^15 * 256 (sampling frequency) = 2^23 --> corresponds to about ~9h
        log.debug("Original shape of input data: %s", x.shape[0])
        orig_shape= x.shape
        if x.shape[0] > x_max_len:
            #log.debug("Input data is too long, cropping to %s samples.", x_max_len)
            excess_x = x.shape[0] - x_max_len
            x_start = excess_x // 2
            x_end = x_start + x_max_len

            x = x[x_start:x_end, :]

        elif x.shape[0] < x_max_len:
            x_pad_left = (x_max_len - x.shape[0]) // 2
            x_pad_right = (x_max_len - x.shape[0]) - x_pad_left
            x = np.pad(x, ((x_pad_left, x_pad_right), (0, 0)), mode='constant')
        return x, orig_shape
    
    def preprocess_input_data(self, input_path):
        ''' Combines all the preprocessing steps
            1. Extract required channels
            2. Apply Standard Scaling
            3. Truncate/Crop sequence to match model input

        Args:
            input_path(str): path to display edf
        Returns:
            scaled_data(np.ndarray): scaled data input for arousal model  
            start_date(str): string representation of start date
            orig_shape(tuple): tuple representing the shape of the original data length

        '''
        # Extract data from edf file
        edf_data, start_date = self.process_edf_file(input_path, _EPOCH_SEC_SIZE)
        values = edf_data[CHANNELS].to_numpy()
        # Apply standard scaling
        scaler = StandardScaler()
        scaled_values = scaler.fit_transform(values)
        # Crop sequence to match input
        scaled_values, orig_shape = self.crop_sequence(scaled_values)
        if scaled_values.shape != (8388608, 5):
            raise ValueError(
                f"Preprocessed arousal input has shape {scaled_values.shape}, "
                f"expected (8388608, 5)")
        return scaled_values, start_date, orig_shape
    
    def adjust_output_to_original(self, y_pred:np.ndarray, original_shape:tuple) ->np.ndarray:
        '''Adjust the model output to match the effective downsampled size of the original signal.
        - If the original sequence was padded (short), we crop the extra predictions.
        - If the original sequence was cropped (long), we pad the missing predictions.
        - If the original sequence was exactly 2^23, we return y_pred as is.

        Args:
            y_pred (np.ndarray): Model output of shape (32768,)
            orig_len (tuple): Shape tuple of original input signal before padding/cropping

        Returns:
            np.ndarray: Adjusted output of shape (orig_len // 256,)
        '''

        orig_len = original_shape[0]
        x_max_len = 8388608  # 2^23
        downsample_factor = 256
        y_max_len = x_max_len // downsample_factor  # 32768
        orig_y_len = orig_len // downsample_factor

        if orig_len > x_max_len:
            # Need to pad y_pred symmetrically to reach longer original signal
            total_pad = orig_y_len - y_max_len
            pad_left = total_pad // 2
            pad_right = total_pad - pad_left
            y_pred = np.pad(y_pred, (pad_left, pad_right), mode='constant')
            return y_pred

        elif orig_len < x_max_len:
            # Need to crop from both sides
            total_crop = y_max_len - orig_y_len
            crop_left = total_crop // 2
            crop_right = total_crop - crop_left
            return y_pred[crop_left: y_max_len - crop_right]

        else:
            return y_pred
        
    def merge_binary_events(self, y_pred: np.ndarray, gap_threshold_sec: int = 2) -> np.ndarray:
        """
        Merges binary events (label=1) in y_pred that are separated by less than `gap_threshold_sec`.

        Args:
            y_pred (np.ndarray): Binary prediction array (e.g., shape [T,]), where 1 = event, 0 = non-event.
            gap_threshold_sec (int): Gaps shorter than this are merged across, in
                samples. The array is at 1 Hz at this stage, so one sample is one
                second. Default is 2.

        Returns:
            np.ndarray: Updated y_pred with close events merged.
        """
        pattern = np.r_[[0], y_pred == 1, [0]]  # Pad with zeros to detect edges
        diff = np.diff(pattern.astype(int))

        start_idx = np.where(diff == 1)[0]      # event starts
        end_idx = np.where(diff == -1)[0] - 1   # event ends

        # Compute gaps between consecutive events. end_prev is the last sample of
        # an event and start_next the first sample of the next, so the number of
        # zero samples between them is the difference minus one.
        start_next = start_idx[1:]
        end_prev = end_idx[:-1]
        gap_lengths = start_next - end_prev - 1

        small_gaps = np.where(gap_lengths < gap_threshold_sec)[0]

        for idx in small_gaps:
            fill_start = end_prev[idx]
            fill_end = start_next[idx]
            y_pred[fill_start:fill_end] = 1  # Fill the gap with 1s

        return y_pred
    
    def remove_short_long_events(self, y_pred: np.ndarray, min_len: int = 3, max_len: int = 15) -> np.ndarray:
        """
        Removes binary events (label=1) that are shorter than `min_len` or longer than `max_len` samples.

        Args:
            y_pred (np.ndarray): Binary prediction array (e.g., shape [T,]), where 1 = event, 0 = no event.
            min_len (int): Minimum allowed event length in samples.
            max_len (int): Maximum allowed event length in samples.

        Returns:
            np.ndarray: Cleaned y_pred with events outside valid length range removed (set to 0).
        """
        y_padded = np.r_[0, y_pred, 0]  # Pad to detect edges
        diff = np.diff(y_padded)

        starts = np.where(diff == 1)[0]        # Event start indices
        ends = np.where(diff == -1)[0]         # Event end indices
        lengths = ends - starts                # Lengths of each event

        for start, end, length in zip(starts, ends, lengths):
            if length < min_len or length > max_len:
                y_pred[start:end] = 0

        return y_pred

    def count_event_lengths(self, y: np.ndarray) -> list:
        """
        Counts the lengths of contiguous 1's in a binary sequence.
        This is used as a helper function to inspect the event durations.
        Args:
            y (np.ndarray): 1D binary array (e.g., predictions with 0 = no event, 1 = event)

        Returns:
            list[int]: List of lengths of each contiguous sequence of 1's
        """
        y = np.r_[[0], y, [0]]  # Pad to detect edges
        diff = np.diff(y)

        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]

        lengths = (ends - starts).tolist()
        return lengths
    
    def format_events(self, y_pred: np.ndarray) -> list[list]:
        """Formats final arousal events as [event_type, event_name, from_start, duration].
        Args:
            y_pred (np.ndarray): 1D binary array of shape [Length, ]

        Returns:
            y_pred_formatted (List[List]): List of Events in [[Label, Event Name, Start Time, Duration], ...]
        """
        changes = np.diff(y_pred, axis=0)
        starts = np.where(changes != 0)[0] + 1 
        starts = np.concatenate(([0], starts, [len(y_pred)]))
        lengths = np.diff(starts)
        starts = starts[:-1]
        start_vals = y_pred[starts]

        # Only keep arousals
        mask = start_vals == 1
        starts = starts[mask]
        lengths = lengths[mask]

        results = []
        for s, l in zip(starts, lengths):
            results.append([1, 'Arousal 3 ARO SPONT', int(s), int(l)])
        return results

    def postprocess_predictions(self, y_pred: np.ndarray) -> list[list]:
        """Full pipeline for postprocessing binary arousal predictions.
        Args:
            y_pred (np.ndarray): 1D binary array of shape [Length, ]

        Returns:
            y_pred_formatted (List[List]): Refer to postprocess 
            fn for more details.
        """
        if len(y_pred) == 0:
            return []
        # Apply Thresholding to get binary labels.
        y_pred = (y_pred > PREDICTION_THRESHOLD).astype(int)
        # Apply basic postprocessing
        y_pred = self.merge_binary_events(y_pred)
        y_pred = self.remove_short_long_events(y_pred)
                     
        return self.format_events(y_pred)

    def prediction(self, input_path: str) -> list[list]:
        """Obtains predictions from the data.

        Preprocesses data into suitable shape to pass into model. 

        Args:
            input_path (str): Path to the raw edf file

        Returns:
            y_pred_formatted (List[List]): Refer to postprocess 
            fn for more details.                                                                                  
        """
        # Read in the file and get the segments for predictions
        scaled_values, start_date, original_shape = self.preprocess_input_data(input_path=input_path)
        log.debug("Study start time: %s", start_date)
        scaled_values = np.array([scaled_values])
        if scaled_values.shape != (1, 8388608, 5):
            raise ValueError(
                f"Input data has shape {scaled_values.shape}; must be of shape "
                f"(1, 8388608, 5) to be passed into model for prediction.")
        y_pred = self.arousal_model.predict(scaled_values)
        # Flatten from (1, Length, 1) to (Length,)
        y_pred = np.reshape(y_pred, [-1])
        # Restore original length 
        y_pred = self.adjust_output_to_original(y_pred, original_shape)
        log.debug("Shape of model output after adjustment: %s", y_pred.shape)
        y_pred = self.postprocess_predictions(y_pred)

        return y_pred