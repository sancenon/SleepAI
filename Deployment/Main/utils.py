"""This module contains utility functions for the app."""
from mne import io


def get_patient_date(all_path):
    """Extracts the patient date from the edf file."""
    all_edf = io.read_raw_edf(all_path, verbose="error")
    # get the study date from the EDF file
    patient_date = all_edf.info['meas_date']
    # format the date to be used as a file name
    patient = str(patient_date)[:-6]
    patient_formatted = patient.replace(
        "-", "").replace(":", "").replace(" ", "-")
    return patient_formatted
