"""Postprocess respiratory events.

This module contains a class that filters respiratory event predictions using
desaturation flags and arousal predictions.

Only hypopneas are filtered. Following the AASM criterion, a predicted hypopnea
is retained only if it is accompanied by either:
    - a desaturation occurring within the event or the 30s following it, or
    - an arousal occurring within the event or the 10s following it.
All other respiratory event types are passed through unchanged.

**Design note -- respiratory events are deliberately NOT filtered by sleep stage.**
Respiratory events falling in predicted wake epochs are retained rather than
discarded. This is intentional: the sleep stage model can predict wake
incorrectly, and using that prediction to delete respiratory events would
propagate sleep staging errors into respiratory scoring, removing events that
are genuinely present. Scoring is therefore left to the reviewing clinician
rather than filtered automatically. An earlier version of this module did apply
such a filter; it was removed on purpose and should not be reinstated without
revisiting this reasoning.

**Prerequisites:**
- Ensure this module is located in the 'Main' directory.

Classes:
    RespPost: Postprocesses respiratory event predictions for one patient.

Example:
    from resp_post_processing import RespPost

    # Create an instance of RespPost
    pprocessor = RespPost(case_id) # case_id is a unique identifier for the patient generated in app.py.
    resp_predictions = pprocessor.process(
        resp_predictions, desat_flags, arousal_flags)
"""
import numpy as np

# Sampling rate of the SpO2 channel, in Hz. desat_flags is indexed at this rate
# while event times are in seconds, so seconds are multiplied by this factor to
# index into desat_flags. This must match the rate assumed in desat_algo.py.
_DESAT_SAMPLE_RATE_HZ = 16

# A hypopnea is confirmed by an arousal starting within this many seconds after
# the end of the event.
_AROUSAL_WINDOW_SEC = 10

# A hypopnea is confirmed by a desaturation occurring within this many seconds
# after the end of the event.
_DESAT_WINDOW_SEC = 30


class RespPost():
    """Filters respiratory event predictions using desaturation and arousal evidence.

    Attributes:
        case_id (str): Unique identifier for the patient.
    """

    def __init__(self, case_id: str):
        self.case_id = case_id

    def process(self, resp_predictions: np.array, desat_flags: np.ndarray,
                arousal_flags: list) -> np.array:
        """Filters hypopneas that lack desaturation or arousal evidence.

        Every respiratory event other than a hypopnea is passed through
        unchanged. A hypopnea is retained only if a desaturation falls within
        the event or the following _DESAT_WINDOW_SEC seconds, or an arousal
        overlaps the event or begins within _AROUSAL_WINDOW_SEC seconds of its
        end.

        Sleep stage predictions are intentionally not used here; see the design
        note in the module docstring.

        Args:
            resp_predictions: respiratory event predictions. At 1s intervals.
                Each prediction is a List([event_type, event_name, from_start, duration]).
            desat_flags: binary desaturation flags sampled at _DESAT_SAMPLE_RATE_HZ.
            arousal_flags: binary arousal predictions.
                Each prediction is a List([event_type, event_name, from_start, duration]).

        Returns:
            np.array: the retained respiratory event predictions.
        """
        filtered = []
        for pred in resp_predictions:
            start = int(pred[2])  # from_start, seconds from the start of the sleep study
            end = start + int(pred[3])  # duration, seconds after the start

            # Non-hypopnea events are always kept.
            if pred[1] != 'Hypopnea':
                filtered.append(pred)
                continue

            extended_window_desat = end + _DESAT_WINDOW_SEC
            extended_window_arousal = end + _AROUSAL_WINDOW_SEC

            # Look for a desaturation between the start of the event and the end
            # of the desat window. Slicing clamps to the length of desat_flags,
            # so events near the end of the recording are handled correctly.
            start_idx = start * _DESAT_SAMPLE_RATE_HZ
            end_idx = extended_window_desat * _DESAT_SAMPLE_RATE_HZ
            include = bool(np.any(desat_flags[start_idx:end_idx]))

            # Otherwise look for an arousal overlapping the event or beginning
            # within the arousal window after it.
            if not include:
                for arousal in arousal_flags:
                    a_start = int(arousal[2])
                    a_end = a_start + int(arousal[3])
                    if a_start <= extended_window_arousal and a_end >= start:
                        include = True
                        break

            if include:
                filtered.append(pred)
        return np.array(filtered)
