"""Postprocess Arousal Events.

This module contains a class that postprocesses arousal event predictions in
consideration with Respiratory Events and autoscored limb movement events, to
reclassify binary arousals into multiclass Arousals.

**Prerequisites:**
- Ensure this module is located in the 'Main' directory.

Classes:
    ArousalPost: Subcategorises arousal predictions for one patient.

Example:
    from arousal_postprocessing import ArousalPost

    # Create an instance of ArousalPost
    pprocessor = ArousalPost(case_id) # case_id is a unique identifier for the patient generated in app.py.
    arousal_predictions = pprocessor.to_multiclass_arousal(
        arousal_predictions, resp_predictions, autoscore_root)
"""
import logging

import numpy as np
import xml.etree.ElementTree as ET

# Logging
log = logging.getLogger(__name__)

class ArousalPost():
    '''This class contains the methods for applying postprocessing to binary class prediction of arousals. 
    This postprocessing converts the binary classification of arousals to multiclass prediction by checking the overlap
    of limb movement events and respiratory events

    Attributes:
        case_id (str): Unique identifier for the patient.
    '''
    def __init__(self, case_id: str):
        self.case_id = case_id
    
    def read_autoscore(self, autoscore_root: ET.Element, event_names:list):
        '''Reads autoscore xml file and extracts the relevant event name into similar format of 
        [[Label, Event_name, Start, Duration], ...] for further comparison
        
        Args:
            autoscore_root(ET.element): Autoscore scored events root
            event_name (List[str]): List of string names of event like "Limb movement (Left)",  "Limb movement (Right )" etc.
        
        Returns: 
            formatted_events (List[List]): List of Events in [[Label, Event Name, Start Time, Duration], ...]
        '''
        scored = autoscore_root.find("SCOREDEVENTS")
        event_list = []
        for ev in scored.findall('SCOREDEVENT'):
            raw_name = ev.find('NAME').text or ''
            if raw_name in event_names:
                start_time = float(ev.find("TIME").text)
                duration = float(ev.find("DURATION").text)
                event_list.append(["autoscore", raw_name, start_time, duration])
        # return events sorted by start time
        return sorted(event_list, key=lambda x: x[2])

    def check_overlap(self, event1, event2, tolerance = 5):
        ''' Checks if there is an overlap between event 1 and 2
        
        Args: 
            Event1 (List["label", "event_name, "start_time", "duration"]): first event
            Event2 (List["label", "event_name, "start_time", "duration"]): second event
        Returns:
            Bool: boolean value representing whether there is an overlap of the durations. 
        '''
        # event has the convention of ["label", ""event_name, "start_time", "duration"]
        start1 = float(event1[2])
        end1 = start1 + float(event1[3])
        # Add tolerance window for approximate overlap, default value chosen as 5
        # seconds based on observation. The window is widened by the tolerance at
        # both ends, so an event starting shortly after event2 ends still matches.
        start2 = float(event2[2]) - tolerance
        end2 = float(event2[2]) + float(event2[3]) + tolerance
        return max(start1, start2) < min(end1, end2)

    def rename_events(self, original_events_list:list, reference_events_list:list, new_event_name:str):
        '''Helper function that checks if there is an overlap between two events and renames the events if there is an approximate overlap
        Args: 
            original_events_list (List([event_type, event_name, from_start, duration])): List of events to be modified or renamed.
            reference_events_list(List([event_type, event_name, from_start, duration])): List of events to ne checked against.
        Returns
            modified_list(List([event_type, event_name, from_start, duration])): Modified/Renamed list of events 
        '''
        modified_events = []
        for orig_event in original_events_list:
            if any(self.check_overlap(orig_event, ref_event, tolerance=5) for ref_event in reference_events_list):
                modified_events.append([orig_event[0], new_event_name, orig_event[2], orig_event[3]])
            else:
                modified_events.append(orig_event)
        return modified_events
    
    def classify_leg_arousals(self, arousal_prediction:list, leg_mvmt_prediction: list):
        '''Method to reclassify the binary arousals to leg arousals
        Args:
        arousal_prediction: List of Binary Arousal Predictions.
            Each prediction is a List([event_type, event_name, from_start, duration])
        leg_mvmt_prediction: limb movement events read from the autoscore XML.
            Each event is a List([label, event_name, start_time, duration]).

        Returns: List([event_type, event_name, from_start, duration]): Formatted Predictions
        '''
        return self.rename_events(arousal_prediction, leg_mvmt_prediction, "Arousal 2 ARO Limb")
    
    def classify_resp_arousals(self, arousal_prediction: list, resp_predictions:list):
        '''Method to reclassify binary arousals to resp arousals
        Args:
        arousal_predictions: List of Binary Arousal Predictions.
            Each prediction is a List([event_type, event_name, from_start, duration])
        resp_predictions: respiratory event predictions. At 1s intervals.
            Each prediction is a List([event_type, event_name, from_start, duration]).

        Returns: List([event_type, event_name, from_start, duration]): Formatted Predictions
        
        '''
        return self.rename_events(arousal_prediction, resp_predictions, "Arousal 1 ARO RES")

    def to_multiclass_arousal(self, arousal_predictions:list, resp_predictions: np.array, autoscore_root: ET.Element):
        """
        Converts the binary arousal predictions to multiclass arousal predictions
        Binary Arousals are re-classified into multiclass based on their overlap with another event:
        1. Arousal 3 SPONT--> Arousal 2 Limb if there is an approximate overlap with limb movement
        2. Arousal 3 SPONT--> Arousal 1 Resp if there is an approximate overlap with some respiratory event
        Args:
        arousal_predictions: List of Binary Arousal Predictions.
            Each prediction is a List([event_type, event_name, from_start, duration])
        resp_predictions: respiratory event predictions. At 1s intervals.
            Each prediction is a List([event_type, event_name, from_start, duration]).
        autoscore_root (ET.Element): XML Tree of Autoscored Events.

        Returns:
            List([event_type, event_name, from_start, duration]): arousal predictions
            with each event renamed to its multiclass label.
        """
        leg_mvmt_events = self.read_autoscore(autoscore_root, event_names=["Limb movement (Right)", "Limb movement (Left)"])
        multiclass_arousal = self.classify_leg_arousals(arousal_predictions, leg_mvmt_events)
        multiclass_arousal = self.classify_resp_arousals(multiclass_arousal, resp_predictions)

        return multiclass_arousal