"""Predicts respiratory events.

This module contains a model class that generates respiratory event predictions.
It will be used in the app.py file to predict respiratory events based on all.edf.

**Prerequisites:**
- Ensure this module is located in the 'Main' directory.
- The parent directory should contain the 'models' directory, which contains
event_type_model.keras and apnea_type_model.keras. 

Classes:
    RespModel: Generates respiratory event predictions for one patient.

Example:
    from model_resp import RespModel

    # Create an instance of RespModel
    model = RespModel(case_id) # case_id is a unique identifier for the patient generated in app.py.
    predictions = model.predictions(input_path)
"""
# Standard library imports
import gc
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

# Logging
log = logging.getLogger(__name__)


class RespModel():
    """Contains the prediction pipeline for respiratory event detection in a single patient.

    This class contains the methods necessary to check the validity of the input file, preprocessing 
    the data for model prediction, postprocessing the predictions generated and reformatting model 
    output for XML generation.

    Attributes:
        case_id (str): Unique identifier for the patient.
        event_type_model (Model): Stores the model necessary to predict no event, hypopnea, apnea.
        apnea_type_model (Model): Stores the model necessary to predict obstructive apnea and 
        central apnea.  
    """

    def __init__(self, case_id: str):
        self.case_id = case_id
        self.event_type_model = self.load_model(
            "../models/event_type_model.keras")
        self.apnea_type_model = self.load_model(
            "../models/apnea_type_model.keras")

    def load_model(self, model_path: str) -> keras.models.Model:
        """Loads the model from the path provided."""
        model = keras.models.load_model(model_path)
        return model

    def check_cols(self, edf_data: pd.DataFrame) -> pd.DataFrame:
        """Checks whether the patient file has all the columns needed for predictions.

        Args:
            edf_data: Dataframe containing the patient data with all the features.

        Returns:
            edf_data: Dataframe containing the patient data with features necessary for predictions.

        Raises:
            FileError: If the patient file is missing required features for predictions..
        """
        # Standardise the names of the features as some edf files have different names for the same feature
        if 'Thoracic' in edf_data.columns:
            edf_data.rename(columns={'Thoracic': 'Thor'})
        if 'Abdominal' in edf_data.columns:
            edf_data.rename(columns={'Abdominal': 'Abdo'})
        if 'Nasel Pressure' in edf_data.columns:
            edf_data.rename(columns={'Nasel Pressure': 'Nasal Pressure'})
        # re-index features for the model prediction
        new_order = ['time', 'Nasal Pressure', 'Airflow',
                     'SpO2', 'Thor', 'Abdo', 'Pulse']
        order_set = set(new_order)
        edf_cols_set = set(edf_data.columns)
        # Check if all the necessary features are present
        if edf_cols_set != order_set:
            missing = order_set - edf_cols_set
            log.error(
                'User uploaded %s which does not contain %s necessary prediction',
                self.case_id, ", ".join(missing))
            raise FileError(
                f'{self.case_id} does not contain {", ".join(missing)} channels needed for prediction')
        edf_data = edf_data.reindex(columns=new_order)
        return edf_data

    def edf_process_fn(self, path_to_edf: str) -> pd.DataFrame:
        """Reads in the edf file and converts it to a dataframe.

        Reads in the edf file, checks if its a valid file and adds in the epoch and timestamp col.

        Args:
            path_to_edf: input path for where the edf file is located.

        Returns:
            edf_data: dataframe contaning all the features necessary for predictions.
        """
        # Features necessary for the model prediction
        channels = ['Nasal Pressure', 'Airflow',
                    'SpO2', 'Thor', 'Abdo', 'Pulse']
        raw = io.read_raw_edf(path_to_edf, verbose="error", include=channels)
        sampling_rate = int(raw.info['sfreq'])
        edf_data = raw.to_data_frame().reset_index(drop=True)
        # Check to see if all features present
        edf_data = self.check_cols(edf_data)
        # Add in the epoch col
        n_epochs = np.ceil(edf_data.shape[0]/(sampling_rate*_EPOCH_SEC_SIZE))
        epoch = np.repeat(np.arange(1, n_epochs + 1),
                          sampling_rate * _EPOCH_SEC_SIZE, 0).astype(np.int32)
        epoch = epoch[0:edf_data.shape[0]]
        edf_data.insert(column='epoch', loc=1, value=epoch)
        # time column represents the seconds elapsed from the start of study
        # actual_time column respresents the corresponding timestamp of the elapsed time
        start_timestamp = str(pd.to_datetime(
            raw.info['meas_date'])).split("+00:00")[0]
        start = pd.to_datetime(start_timestamp)
        log.debug("Start: %s", start)
        edf_data = edf_data.assign(start=start,
                                   time=lambda x: pd.to_timedelta(x.time, unit='s'))\
            .assign(actual_time=lambda x: x.start + x.time)\
            .drop(columns=['start'])
        log.debug("In resp preprocessing --> End: %s", edf_data.iloc[-1]["time"])
        del raw
        gc.collect()
        return edf_data

    def get_segments(self, edf_data: pd.DataFrame, segment_sizes: list[int]) -> list[np.array, np.array]:
        """Segments the data in the dataframe for model predictions.

        Takes in a dataframe resamples the signals to 5Hz and divides the signals 
        into 11 second and 61 second segments for prediction.
        Helper function used within the class.

        Args:
            edf_data: dataframe contaning all the features necessary for predictions.
            segment_sizes: Contains the segment sizes needed for model prediction.

        Returns:
            all_segments: Contains the 11 second segments of shape (None, 55, 6) and 
            61 second segments of shape (None, 305, 3)
        """

        # Resample signals to 5Hz
        edf_data.set_index('actual_time', inplace=True)
        edf_data.drop(['time', 'epoch'], axis=1, inplace=True)
        edf_data = edf_data.resample('200ms').mean()
        # Sanity check
        if len(edf_data.columns) != 6:
            raise ValueError(
                f"Expected 6 channels after resampling, got {len(edf_data.columns)}")
        # Standardization
        scaler = StandardScaler()
        values = scaler.fit_transform(edf_data)
        # Sanity check
        if edf_data.shape[0] != values.shape[0]:
            raise ValueError(
                f"Standardisation changed the number of samples: "
                f"{edf_data.shape[0]} -> {values.shape[0]}")
        # Set the frequency to 5Hz
        sampling_rate = 5
        all_segments = []
        for segment_size in segment_sizes:
            # Contains the number of samples per segment
            segment_length = segment_size * sampling_rate
            epoch_length = 1 * sampling_rate  # contains the number of samples per epoch
            # Calculate the total number of segments for the patient
            num_segments = (values.shape[0] -
                            segment_length) // epoch_length + 1
            # Initialize array for segments
            segments = np.zeros((num_segments, segment_length, 6))
            # Segmentation takes place here
            for i in range(num_segments):
                start_idx = i * epoch_length
                end_idx = start_idx + segment_length
                segments[i] = values[start_idx:end_idx]
            all_segments.append(segments)
        log.debug("In resp preprocessing --> all_segments[0]_size: %s", len(all_segments[0]))
        log.debug("In resp preprocessing --> all_segments[1]_size: %s", len(all_segments[1]))

        return all_segments

    def prediction(self, input_path: str) -> list[list]:
        """Obtains predictions from the data.

        Uses the edf_process_fn to read in the input file and the get_segments function to get the 
        segmented data. 

        The first model uses the first 3 features of the 11 second segment and 61 second segment for
        prediction. It predicts one of three classes: 0 (no event), 1 (apnea), 2 (hypopnea).

        The indexes of the 61 second segments predicted as apnea (1) are input into the second model 
        to be further classified into 2 classes : obstructive apnea and central apnea. The last 3 
        features are used for prediction.

        The raw predictions are post-processed and reformatted. Refer to possprocess fn in 
        this class for the predicted classes and its associated event number. 

        Args:
            input_path (str): Path to the raw edf file

        Returns:
            y_pred_formatted (List[List]): Refer to postprocess 
            fn for more details. 
        """
        # Read in the file and get the segments for predictions
        edf_data = self.edf_process_fn(input_path)
        input1, input2 = self.get_segments(edf_data, [11, 61])

        # Standardize the number of segments for both inputs
        end1 = len(input1) - 55
        end2 = len(input2) - 30
        input1 = input1[55:end1, :, :].astype(np.float32)
        input2 = input2[30:end2, :, :].astype(np.float32)

        # Extract the features necessary for prediction using the first model
        event_type_model_input1 = input1[:, :, 0:3]
        event_type_model_input2 = input2[:, :, 0:3]

        # Prediction of events using first model(no event, apnea, hypopnea)
        y_pred_three_class = self.event_type_model.predict(
            [event_type_model_input1, event_type_model_input2])
        y_pred = np.argmax(y_pred_three_class, axis=1)
        log.debug("resp y pred shape: %s", y_pred.shape)

        # Assigns event index based on auto-scoring software conventions
        y_pred[y_pred == 2] = 29

        # Index events predicted as apnea for further classification
        apnea_indexes = np.where(y_pred == 1)[0]

        # If no apnea detected, return the predictions
        if len(apnea_indexes) == 0:
            y_pred = np.reshape(y_pred, [-1, 1])
            y_pred_formatted = self.postprocess(y_pred)
            return y_pred_formatted

        # Extract the relevant indexes for the apnea model prediction
        apnea_type_model_input = input2[apnea_indexes, :, 3:6]
        # Apnea events are further classified into obstructive and central apnea
        y_pred_apnea = self.apnea_type_model.predict(
            [apnea_type_model_input, apnea_type_model_input])
        y_pred_apnea = np.argmax(y_pred_apnea, axis=1)

        # Assigns the event index following the auto-scoring software
        y_pred_apnea[y_pred_apnea == 0] = 2
        y_pred[apnea_indexes] = y_pred_apnea

        y_pred = np.reshape(y_pred, [-1, 1])

        # Post-process and return the formatted predictions
        y_pred_formatted = self.postprocess(y_pred)
        return y_pred_formatted

    def merge(self, y_pred: np.array) -> np.array:
        """Merges the same events which are less than 4 sec apart.

        Predictions are at 1 s resolution, so one sample is one second. Same-type
        events separated by a gap of 1, 2 or 3 seconds are joined.

        Args:
            y_pred: Respiratory event predictions generated by the model.

        Returns:
            y_pred: Respiratory event predictions after of merging similar events.
        """
        # The order prioritizes merging of Central Apnea then Hypopnea and Obstructive Apnea.
        # Order prioritizes minority classes
        # 29: Hypopnea, 2:Obstructive Apnea, 1:Central Apnea
        events = [1, 29, 2]
        for event in events:
            # Get the start and end index of the evert
            pattern = np.r_[[0], y_pred == event, [0]]
            diff = np.diff(pattern)
            start_index = np.where(diff == 1)[0]
            end_index = np.where(diff == -1)[0] - 1
            # Calculates the gap between the end of one event and the start of the
            # next. cut_end is the last sample of an event and cut_start the first
            # sample of the next, so the number of samples between them is the
            # difference minus one.
            cut_start = start_index[1:]
            cut_end = end_index[:-1]
            diff_between_events = cut_start - cut_end - 1
            # Find events where the difference between them is lesser than 4 seconds
            small_diff = np.where(diff_between_events < 4)[0]
            for index in small_diff:
                end_impute = cut_start[index]
                start_impute = cut_end[index]
                y_pred[start_impute:end_impute] = event
        return y_pred

    def removals(self, y_pred: np.array) -> np.array:
        """Removes events which are shorter than 8 seconds and larger than 300 seconds.

        Desaturation-based confirmation of hypopneas is not performed here; it is
        applied later by RespPost in resp_post_processing.py.

        Args:
            y_pred: Respiratory event predictions after of merging similar events.
        Returns:
            y_pred: Respiratory event predictions after of removing events of unsuitable lengths.
        """
        # Find the starts and lengths of all events
        changes = np.diff(y_pred, axis=0)
        starts = np.where(changes != 0)[0] + 1
        starts = np.concatenate(([0], starts, [len(y_pred)]))
        lengths = np.diff(starts)
        starts = starts[:-1]
        start_vals = y_pred[starts]
        # Remove the indexes where there is no event
        indexes = np.where(start_vals == 0)[0]
        starts = np.delete(starts, indexes, axis=0)
        lengths = np.delete(lengths, indexes, axis=0)
        start_vals = np.delete(start_vals, indexes, axis=0)
        # Sanity check
        if not len(starts) == len(lengths) == len(start_vals):
            raise ValueError(
                f"Event arrays are misaligned: starts={len(starts)}, "
                f"lengths={len(lengths)}, values={len(start_vals)}")
        # Remove indexes where the len of event is smaller than 8 and larger than 300
        indexes_small = np.where(lengths < 8)[0]
        indexes_big = np.where(lengths > 300)[0]
        indexes = np.concatenate((indexes_small, indexes_big))
        for x in indexes:
            start_index = starts[x]
            indexes_change = np.arange(start_index, start_index + lengths[x])
            y_pred[indexes_change] = 0
        
        return y_pred
        
    def postprocess(self, y_pred: np.array) -> list[list]:
        """Runs the postprocessing steps on raw predictions.

        Merges all similar events less than 4sec apart then removes events 
        shorter than 8secs and longer than 300sec

        Args:
            y_pred: Predictions of all resp events

        Returns:
            y_pred_formatted: 
            Each prediction is a List([event_type, event_name, from_start, duration]).
            event_type: event index of the respiratory event as per auto-scoring software conventions
            event_name: name of the respiratory event
            from_start: time of event represented by seconds from the start of the study
            duration: duration of the event
        """
        # Padding needed as some epochs are not predicted due to segmentation
        if len(y_pred) == 0:
            log.info("No events detected for %s", self.case_id)
            return y_pred
        padding = np.repeat(0, 60)
        y_pred = np.reshape(y_pred, [-1,])
        y_pred = np.concatenate((padding, y_pred, padding))
        y_pred = self.merge(y_pred)
        y_pred = self.removals(y_pred)
        y_pred_formatted = []
        # Get the start and lengths of the events by checking when the event number changes
        changes = np.diff(y_pred, axis=0)
        starts = np.where(changes != 0)[0] + 1
        starts = np.concatenate(
            ([0], starts, [len(y_pred)]))
        lengths = np.diff(starts)
        starts = starts[:-1]
        start_vals = y_pred[starts]
        # Remove the indexes where there is no event
        indexes = np.where(start_vals == 0)[0]
        starts = np.delete(starts, indexes, axis=0)
        lengths = np.delete(lengths, indexes, axis=0)
        start_vals = np.delete(start_vals, indexes, axis=0)
        # mapping dict contains the event index for each event
        mapping = {
            29: 'Hypopnea',
            2: 'Obstructive Apnea',
            1: 'Central Apnea'
        }
        fn = np.vectorize(mapping.get)
        start_vals_mapping = fn(start_vals)
        # Formats each event to [event_type, event_name, from_start, duration]
        # needed for XML generation
        starts = np.reshape(starts, [-1, 1])
        lengths = np.reshape(lengths, [-1, 1])
        start_vals = np.reshape(start_vals, [-1, 1])
        start_vals_mapping = np.reshape(start_vals_mapping, [-1, 1])
        y_pred_formatted = np.concatenate(
            (start_vals, start_vals_mapping, starts, lengths), axis=1)
        y_pred_formatted = y_pred_formatted.tolist()

        return y_pred_formatted