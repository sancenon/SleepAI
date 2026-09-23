"""Predicts sleep stages.

This module would be called in app.py for generating sleep stage predictions. It will be used 
in the app.py file to predict sleep stages based on display.edf.

**Prerequisites:**
- Ensure this module is located in the 'Main' directory.
- The parent directory should contain the 'models' directory, which contains the 
ssmodeltwo directory with the saved model.

Classes:
    DataGeneratorEncoder: Splits the input data into sequences of fixed length for model prediction
    PositionalEmbeddingEncoder: Adds in the positional emdedding to the input sequences
    multiHeadAttention: Implements mthe ultihead attention mechanism
    TransformerEncoder: Defines a single transformer encoder block
    SSModelTwo: Generates sleep stage predictions given an display.edf file

Example:
    from model_sleep import SSModelTwo

    # Create an instance of RespModel
    model = SSModelTwo(case_id) # case_id is a unique identifier for the patient 
    predictions = model.predictions(input_path)
"""
# Standard library imports
import math
import logging

# Related third party imports
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import python
from tensorflow import random
import keras
from keras.utils import Sequence
from keras.layers import Dropout, Dense, Embedding, LayerNormalization, Layer, EinsumDense
from keras import Sequential
from mne import io
from sklearn.preprocessing import StandardScaler
from numpy.random import seed

# Local application imports
from errors import FileError

# Constants
SEED = 0
_EPOCH_SEC_SIZE = 30

# Set seed for reproducibility
seed(SEED)
random.set_seed(SEED)

# Set up logging
log = logging.getLogger('model_sleep')


class DataGeneratorEncoder(Sequence):
    """Splits the input data into sequences of fixed length for model prediction."""

    def __init__(self, inputs, batch_size, sequence_length):
        'Initialisation'
        self.inputs = inputs
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.x = self.__get_data()
        self.on_epoch_end()

    def __get_data(self):
        """Splits the signal data into sequences of fixed length."""
        x = []

        n_sections = int(self.inputs.shape[0]//self.sequence_length)
        remaining = int(self.inputs.shape[0] % self.sequence_length)

        if remaining > 0:
            self.inputs = self.inputs[:-remaining]

        x.append(np.array(np.split(self.inputs, n_sections, axis=0)))

        x = np.vstack(x)

        x = x.astype(np.float32)

        return x

    def __len__(self):
        'Steps per epoch'
        return int(np.ceil(len(self.x) / self.batch_size))

    def __getitem__(self, index):
        'Generate one batch of data'
        indexes = self.indexes[index *
                               self.batch_size:(index+1)*self.batch_size]
        return self.x[indexes]

    def on_epoch_end(self):
        'Update indexes after each epoch'
        self.indexes = np.arange(len(self.x))


# Custom Layers
class PositionalEmbeddingEncoder(Layer):
    """Adds in positional embeddings to the input sequences."""

    def __init__(self, sequence_length, embed_dim, **kwargs):
        super(PositionalEmbeddingEncoder, self).__init__(**kwargs)
        self.position_embeddings = Embedding(
            input_dim=sequence_length, output_dim=embed_dim
        )
        self.sequence_length = sequence_length
        self.embed_dim = embed_dim

    def call(self, inputs):
        length = tf.shape(inputs)[-2]
        positions = tf.range(start=0, limit=length, delta=1)
        embedded_positions = self.position_embeddings(positions)
        return inputs + embedded_positions

    def compute_mask(self, inputs, mask=None):
        return tf.math.not_equal(inputs[:, :, 0], 0)

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'sequence_length': self.sequence_length,
            'embed_dim': self.embed_dim,
        })
        return config


class multiHeadAttention(Layer):
    """Custom layer implementing the multihead attention mechanism."""

    def __init__(self, num_heads, key_dim, use_bias=False, **kwargs):
        self.key_dim = self.q_dim = self.v_dim = key_dim
        self.num_heads = num_heads
        self.use_bias = use_bias
        super(multiHeadAttention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.f_dim = input_shape[-1]
        if self.use_bias:
            self.query_dense = EinsumDense('abc,cde->abde',
                                           output_shape=[None, self.num_heads, self.q_dim], bias_axes='de')
            self.key_dense = EinsumDense('abc,cde->abde',
                                         output_shape=[None, self.num_heads, self.key_dim], bias_axes='de')
            self.value_dense = EinsumDense('abc,cde->abde',
                                           output_shape=[None, self.num_heads, self.v_dim], bias_axes='de')
            self.Wo = EinsumDense('abcd,cde->abe',
                                  output_shape=[None, self.f_dim], bias_axes='e')
        else:
            self.query_dense = EinsumDense('abc,cde->abde',
                                           output_shape=[None, self.num_heads, self.q_dim])
            self.key_dense = EinsumDense('abc,cde->abde',
                                         output_shape=[None, self.num_heads, self.key_dim])
            self.value_dense = EinsumDense('abc,cde->abde',
                                           output_shape=[None, self.num_heads, self.v_dim])
            self.Wo = EinsumDense('abcd,cde->abe',
                                  output_shape=[None, self.f_dim])
        super(multiHeadAttention, self).build(input_shape)

    def call(self, input_vec, attention_mask=None):
        query = self.query_dense(input_vec)
        key = self.key_dense(input_vec)
        value = self.value_dense(input_vec)
        scaleddotproduct = python.ops.special_math_ops.einsum(
            'abcd,aecd->acbe', query, key)
        scaleddotproduct = tf.math.divide(
            scaleddotproduct, float(math.sqrt(self.key_dim)))
        if attention_mask is not None:
            scaleddotproduct = tf.where(
                tf.cast(attention_mask, tf.bool), scaleddotproduct, -1e9)
        softmax = tf.nn.softmax(scaleddotproduct, axis=-1)
        softmax_value = python.ops.special_math_ops.einsum(
            'acbe,aecd->abcd', softmax, value)
        final = self.Wo(softmax_value)
        return final


class TransformerEncoder(Layer):
    """Defines a single transformer encoder block."""

    def __init__(self, dense_dim, embed_dim, num_heads, **kwargs):
        super(TransformerEncoder, self).__init__(**kwargs)
        self.dense_dim = dense_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.attention = multiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim
        )
        self.dropout1 = Dropout(0.5)
        self.dense_proj = Sequential(
            [Dense(dense_dim, activation="relu"), Dense(embed_dim),]
        )
        self.dropout2 = Dropout(0.5)
        self.layernorm_1 = LayerNormalization()
        self.layernorm_2 = LayerNormalization()
        self.supports_masking = True

    def call(self, inputs, mask=None):
        if mask is not None:
            padding_mask = tf.cast(
                mask[:, tf.newaxis, tf.newaxis, :], dtype="int32")
        attention_output = self.attention(
            input_vec=inputs, attention_mask=padding_mask
        )
        attention_output = self.dropout1(attention_output)
        proj_input = self.layernorm_1(inputs + attention_output)
        proj_output = self.dense_proj(proj_input)
        proj_output = self.dropout2(proj_output)
        return self.layernorm_2(proj_input + proj_output)

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            "dense_dim": self.dense_dim,
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads
        })
        return config


class SSModelTwo():
    """ Predicts sleep stages fot a given patient.

    This class reads in a edf file, checks necessary features necessary for predictions are present,
    preprocess the data and outputs predictions for sleep stages.
    The function prediction is called in app.py.

    Attributes:
        case_id (str): Unique identifier for the case
        model (keras.model.Model): The transformer model used for sleep stage predictions
    """

    def __init__(self, case_id: str):
        self.case_id = case_id
        self.model = self.load_model()

    def load_model(self) -> keras.models.Model:
        """Loads the Sleep model."""
        model = keras.models.load_model('../models/ssmodeltwo',
                                        custom_objects={'TransformerEncoder': TransformerEncoder,
                                                        'PositionalEmbeddingEncoder':
                                                            PositionalEmbeddingEncoder,
                                                        'multiHeadAttention': multiHeadAttention})
        return model

    def add_epoch_to_df(self, edf_df: pd.DataFrame, frequency: float) -> pd.DataFrame:
        """Add epoch col to the edf dataframe.

        Args:
            edf_df: dataframe containing all the signal data
            frequency: sampling frequency of the signals in edf_df
        Return:
            edf_df: dataframe containing the signal and epoch cols
        """
        # Calculate the number of epochs
        n_epochs = np.ceil(edf_df.shape[0]/(frequency*_EPOCH_SEC_SIZE))
        epoch = np.repeat(np.arange(1, n_epochs+1), frequency *
                          _EPOCH_SEC_SIZE, 0).astype(np.int32)
        # Remove last epoch if it is not a full epoch
        epoch = epoch[0:edf_df.shape[0]]
        edf_df.insert(column='epochs', loc=1, value=epoch)
        return edf_df

    def check_frequency(self, edf: io.Raw) -> None:
        """Checks if the frequency of the edf file is 256.0 Hz.
        Args:
            edf: edf file to be checked
        Raises:
            FileError: if the frequency is not 256.0 Hz
        """
        freq = edf.info['sfreq']
        # Check if frequency used in edf is 256.00 Hz
        if freq != 256.0:
            log.error("User uploaded %s with invalid frequency.", self.case_id)
            raise FileError(
                (f"Error: File has a frequency of {edf.info['sfreq']} Hz."
                 f"Only files with a frequency of 256 Hz are accepted"))

    def check_cols(self, edf_df: pd.DataFrame) -> list[str]:
        """Check if the necessary features are present in the edf file.

        Args:
            edf_df: dataframe containing all the signal data

        Returns:    
            channels: list of features necessary for prediction

        Raises: 
            FileError: if the necessary features are not present in the edf file
        """
        # Standardise the names of the features as some edf files have different names for the same feature
        if 'E2 REPLACED-M1' in edf_df.columns:
            edf_df.rename(columns={'E2 REPLACED-M1': 'E2-M1'}, inplace=True)
        # check if the necessary features are present in the edf file
        channels = ['F3-M2', 'F4-M1', 'C3-M2', 'C4-M1', 'O1-M2',
                    'O2-M1', 'E1-M2', 'E2-M1', 'ECG']
        # As the Chin column is labelled differently in different edf files use regex to find it
        edf_df_chin = edf_df.filter(regex='^Chin')
        if edf_df_chin.columns.empty:
            log.error('%s preprocess file does not have a Chin channel needed for prediction',
                      self.case_id)
            raise FileError(
                f'{self.case_id} preprocess file does not have a Chin channel '
                f'needed for prediction')
        chnnels_chin = edf_df_chin.columns[0]
        channels.append(chnnels_chin)
        # Convert to sets for easier comparison
        channels_set = set(channels)
        df_cols_set = set(edf_df.columns)
        # Check if all the necessary features are present
        if not channels_set.issubset(df_cols_set):
            missing = channels_set - df_cols_set
            log.error(
                '%s preprocess file does not have the %s needed for prediction',
                self.case_id, ", ".join(missing))
            raise FileError(
                (f'{self.case_id} preprocess file does not have the '
                 f'{", ".join(missing)} channels needed for prediction'))
        return channels

    def preprocess(self, input_path):
        """Preprocesses the data for prediction.

        This function reads in the edf file, checks if the frequency is 256.0 Hz, then checks if 
        all the features necessary for prediction are present and divides the data into epochs 
        of 30 seconds each.

        Args:
            input_path (str): path to the process edf file

        Returns:
            signal_np (np.array): array containing signal data for each epoch
        """

        edf = io.read_raw_edf(input_path, verbose="error")
        self.check_frequency(edf)
        # Sets the frequency for the rest of the operations
        frequency = 256.0
        edf_df = edf.to_data_frame()
        # Check if the necessary features are present
        channels = self.check_cols(edf_df)
        # Add epoch to the dataframe
        edf_df = self.add_epoch_to_df(edf_df, frequency)
        # Index the features necessary
        signal_data = edf_df[['epochs'] + channels].copy()
        # Check if the last epoch is a full epoch, a full epoch will contain freq * 30 samples
        # Remove the last epoch if its not a full epoch
        max_epoch = signal_data['epochs'].max()
        subset = signal_data[signal_data['epochs'] == max_epoch]
        samples_per_epoch = _EPOCH_SEC_SIZE * frequency
        if len(subset) < samples_per_epoch:
            signal_data = signal_data[signal_data['epochs'] < max_epoch].copy()
            max_epoch = signal_data['epochs'].max()
        # Standardize the data
        for channel in channels:
            scaler = StandardScaler()
            signal_data[channel] = scaler.fit_transform(
                signal_data[channel].values.reshape(-1, 1))
        # Split the data into 30 second epochs
        signal_data_scaled = signal_data.drop(columns=['epochs'])
        signal_np = signal_data_scaled.to_numpy()
        signal_np = np.array(np.split(signal_np, max_epoch, axis=0))
        return signal_np

    def prediction(self, input_path):
        """Obtains the sleep stage predictions.

        Given an input file path, the function 'preprocess' is called to preprocess the data 
        into epochs of 30 seconds each. The split data gets reformatted.The model is then used 
        to predict the  sleep stages for each epoch.

        Args:
            signal_path (str): path to the display.edf

        Return:
            y_pred (np.array): contains sleep stage prediction
        """
        signal = []
        signals = self.preprocess(input_path)
        # Splits the data (Number of segments, size of 30 second segment, features)
        # to (Number of segments // 20 , size of 30 second segment, features)
        prediction_loader = DataGeneratorEncoder(
            signals, batch_size=1, sequence_length=20)
        for x_temp in prediction_loader:
            signal.append(x_temp)
        signal = np.vstack(signal)
        signal = signal.astype(np.float32)
        # Predicting the sleep stages
        with tf.device('/cpu:0'):
            y_pred = self.model.predict(signal)
        y_pred = y_pred.argmax(axis=-1).reshape(-1)
        # mapping the model predictions to the sleep stages according to the auto-scoring software
        sleep_stage_map = {
            4: 10,
            0: 1,
            1: 2,
            2: 3,
            3: 5
        }
        y_pred = [sleep_stage_map[stage] for stage in y_pred]
        return y_pred
