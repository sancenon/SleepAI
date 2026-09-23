"""Detects SpO2 desaturation events.

This module is purely algorithmic: desaturations are found by signal processing
rather than by a trained model, so there is no corresponding file in the models
directory. It is used by app.py to flag desaturations, which are written to the
output XML and are also used by resp_post_processing.py to confirm hypopneas.

**Prerequisites:**
- Ensure this module is located in the 'Main' directory.

Functions:
    edf_process_desat_flags: Entry point; reads the display EDF and returns the
        per-sample desaturation flags together with the discrete events.
"""
# Related third-party imports
import numpy as np
import pandas as pd
from mne import io


# Constants
_EPOCH_SEC_SIZE = 1


def detect_desat_from_rolling(signal,baseline_win,drop_thresh,compare_win):
    signal=pd.Series(signal)
    rolling_median = signal.rolling(window=baseline_win,min_periods=1,center = False).median()
    desat_flags = np.zeros_like(signal)
    for i in range(baseline_win+compare_win, len(signal)):
        baseline=rolling_median.iloc[i-compare_win]
        comparison_segment = signal.iloc[i-compare_win:i]
        lowest = comparison_segment.min()
        drop = baseline-lowest
        if drop>= drop_thresh:
            desat_flags[i]=1

    
    return desat_flags,rolling_median

def edf_process_desat_flags(path_to_edf: str) -> tuple[np.ndarray, list]:
    """Detects SpO2 desaturations in an edf file.

    Reads the SpO2 channel, smooths it, flags samples that fall far enough below a
    rolling baseline, cleans the resulting flags and summarises them as events.

    Args:
        path_to_edf: input path for where the edf file is located.

    Returns:
        desat_flags: per-sample binary desaturation flags.
        desat_events: one entry per detected desaturation, as
            [start, end, duration, min_spo2, drop, time_of_nadir]. Times are in
            seconds from the start of the study; min_spo2 and drop are in SpO2
            percentage points.
    """
    # Features necessary for the model prediction
    channels = ['SpO2']
    raw = io.read_raw_edf(path_to_edf, verbose="error", include=channels)
    sampling_rate = int(raw.info['sfreq'])
    edf_data = raw.to_data_frame().reset_index(drop=True)
    # Check to see if all features present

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
    edf_data = edf_data.assign(start=start,
                                time=lambda x: pd.to_timedelta(x.time, unit='s'))\
        .assign(actual_time=lambda x: x.start + x.time)\
        .drop(columns=['start'])

    del raw
    
    edf_data['Spo2 Scaled']=edf_data['SpO2']/1e6
    edf_data['smoothed']=edf_data['Spo2 Scaled'].rolling(window=48,center = True, min_periods=1).mean()
    signal = edf_data['smoothed']
    desat_flags,rolling_median = detect_desat_from_rolling(signal,480,2.8,128)
    desat_flags = clean_desat_flags(desat_flags,min_event_len=80,max_gap_len=32)
    desat_events = extract_desat_event_info(desat_flags,signal,rolling_median)
    return desat_flags,desat_events
def extract_desat_event_info(desat_flags,signal,rolling_median):
    event_info = []
    i=0
    while i< len(desat_flags):
        if desat_flags[i]==1:
            start_idx = i
            while i<len(desat_flags) and desat_flags[i]==1:
                i+=1
            end_idx=i

            segment = signal[start_idx:end_idx]
            min_spo2 = segment.min()
            min_spo2=round(min_spo2)
            rel_min_index=segment.idxmin() -start_idx
            rel_min_time = rel_min_index/16
            baseline= rolling_median.iloc[start_idx-1]if start_idx>0 else np.nan
            baseline = round(baseline)
            drop = baseline- min_spo2 if pd.notna(baseline) else np.nan
            event_info.append([start_idx/16,end_idx/16,(end_idx-start_idx)/16,min_spo2,drop,rel_min_time])
        else:
            i+=1
    return event_info




def clean_desat_flags(desat_flags, min_event_len, max_gap_len):
    """Cleans the raw desaturation flags.

    Runs two passes: gaps of at most max_gap_len samples between events are
    bridged, then any remaining event shorter than min_event_len samples is
    discarded.

    Args:
        desat_flags: per-sample binary desaturation flags.
        min_event_len: minimum event length to keep, in samples.
        max_gap_len: maximum gap between events to bridge, in samples.

    Returns:
        flags: the cleaned per-sample binary flags.
    """
    flags = desat_flags.copy()
    # First pass: bridge short gaps between neighbouring events.
    i = 0
    while i < len(flags):
        if flags[i] == 0:
            j = i
            while j < len(flags) and flags[j] == 0:
                j += 1
            if i > 0 and j < len(flags) and (j - i) <= max_gap_len:
                flags[i:j] = 1
            i = j
        else:
            i += 1
    # Second pass: discard events that are too short. The counter must be reset,
    # as the first pass leaves it at the end of the array.
    i = 0
    while i < len(flags):
        if flags[i] == 1:
            j = i
            while j < len(flags) and flags[j] == 1:
                j += 1
            # j - i is the event length; j - 1 would be an absolute index.
            if (j - i) < min_event_len:
                flags[i:j] = 0
            i = j
        else:
            i += 1
    return flags
                
