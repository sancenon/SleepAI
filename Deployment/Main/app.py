"""Generates an XML file containing sleep stage and respiratory event predictions.

This module contains the main workflow for generating sleep stage and respiratory event predictions 
as well as serving as the streamlit application. The app takes in the user input and displays error 
messages to the user according to the outcome. It generates 2 child processes, one which handles 
sleep stage prediction and another which handles respiratory event prediction. If both 
child processes complete successfully, it generates the XML output which will be saved in a 
XML direcotry. 

**Prerequisites:**
- Ensure this module is located in the 'Main' directory.
- The parent directory should contain the 'models' directory, which houses all 
the models required for prediction.

**Usage Instructions:**
1. Navigate to the 'Main' directory.
2. Run the following command in the terminal:
    streamlit run app.py
"""
# Standard library
import logging
import os
import queue
import time
from datetime import datetime
import xml.etree.ElementTree as ET
from xml.etree.ElementTree import Element
import multiprocessing
import pickle
import tempfile
import pandas as pd



# Related third-party imports
import streamlit as st

# Local application imports
from model_resp import RespModel
from model_sleep import SSModelTwo
from model_arousal import ArousalModel
from desat_algo import edf_process_desat_flags
from resp_post_processing import RespPost
from arousal_postprocessing import ArousalPost
from errors import FileError, PredictionError, UserInputError, NotAutoscore
from utils import get_patient_date


# Status codes for child process execution outcomes
SUCCESS = 0  # Indicates the child process executed successfully
ERROR_FILE = 1  # Indicates the child process encountered a file-related error
ERROR_SYSTEM = 2  # Indicates the child process encountered a general system error

# Maximum time to wait for a prediction child process to return a result. Generous
# enough for a full overnight study; it exists so that a child that dies without
# reporting (for example, killed for running out of memory) surfaces as an error
# instead of leaving the app waiting forever.
_CHILD_PROCESS_TIMEOUT_SEC = 3600

# Only include conditions that are not predicted by the models
PREDICTED_LABELS = ['Hypopnea', 'Apnea', 'Obstructive Apnea', 'Central Apnea',
 'Mixed Apnea', 'Unsure Respiratory Event', "SpO2 Artifact", "Arousal 1 ARO RES", "Arousal 2 ARO Limb", "Arousal 3 ARO SPONT","SpO2 Desat"]
# Possible future labels
# ['Arousal 1 ARO RES', 'Arousal 2 ARO Limb', 'Limb movement (Left)', 'Limb movement (Right)',
#  'Arousal 3 ARO SPONT']

# Set up logging
logging.basicConfig(
    filename='./main.log',
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(funcName)s - %(message)s',
    force=True)


def sleep_stage_prediction(input_path: str, case_id: str) -> list[int]:
    """Outputs sleep stage predictions.
    Args:
        input_path: path to the display EDF file
        case_id: unique identifier for the patient
    Returns:
        y_pred: sleep stage predictions for each 30 second epoch
    """
    # Instantiate the sleep stage model
    model = SSModelTwo(case_id)
    y_pred = model.prediction(input_path)
    return y_pred


def resp_stage_prediction(input_path: str, case_id: str) -> list[list[int, str, int, int]]:
    """Outputs the formatted predictions of respiratory events.

    Args:
        input_path: path to the all EDF file
        case_id: unique identifier for the patient
    Returns:    
        y_pred: formatted respiratory event predictions
    """
    # Instantiate the respiratory event model
    model = RespModel(case_id)
    y_pred = model.prediction(input_path)
    return y_pred

def arousal_prediction(input_path: str, case_id: str) -> list[list[int, str, int, int]]:
    """Outputs the formatted predictions of respiratory events.

    Args:
        input_path: path to the display EDF file
        case_id: unique identifier for the patient
    Returns:    
        y_pred: arousal event predictions
    """
    # Instantiate the respiratory event model
    model = ArousalModel(case_id)
    y_pred = model.prediction(input_path)
    return y_pred

def add_autoscore_events(scored_events: Element, autoscore_root: ET) -> None:
    """
    Adds autoscore events to the XML structure.

    Args:
        scored_events (Element): The XML element to which the autoscore events will be added.
        autoscore_root (ET.Element): Parsed root of the autoscored events XML.
    Returns:
        None
    """
    # Find the <SCOREDEVENTS> section
    scored_events_xml = autoscore_root.find("SCOREDEVENTS")

    # Extract SCOREDEVENT details into a list of dictionaries
    data = []
    for event in scored_events_xml.findall("SCOREDEVENT"):
        row = {child.tag: child.text for child in event}
        data.append(row)

    # Convert to DataFrame
    df = pd.DataFrame(data)
    #Only include conditions that are not predicted by the models
    events = df[~df["NAME"].isin(PREDICTED_LABELS)]

    for index, row in events.iterrows():
        event = ET.SubElement(scored_events, 'SCOREDEVENT')

        # add event type
        eventType = ET.SubElement(event, 'TYPE')
        eventType.text = str(row["TYPE"])

        # add event name
        eventName = ET.SubElement(event, 'NAME')
        eventName.text = str(row["NAME"])

        # add start time of event
        timeOfEvent = ET.SubElement(event, 'TIME')
        timeOfEvent.text = str(row["TIME"])

        # add duration of event
        duration = ET.SubElement(event, 'DURATION')
        duration.text = str(row["DURATION"])

        # add Manual Score(default 0)
        manualScore = ET.SubElement(event, 'MANUALLYSCORED')
        manualScore.text = str(row["MANUALLYSCORED"])

        # add Param1
        param1 = ET.SubElement(event, 'PARAM1')
        param1.text = str(row["PARAM1"])

        # add Param2
        param2 = ET.SubElement(event, 'PARAM2')
        param2.text = str(row["PARAM2"])

        # add Param 3
        param3 = ET.SubElement(event, 'PARAM3')
        param3.text = str(row["PARAM3"])

def generate_xml(y_pred_sleep: list, y_pred_resp: list, case_id: str, autoscore_root: ET, y_pred_arousal: list,desat_events: list) -> None:
    """Generates an XML file for prediction.

    Generates XML file to be input into the auto-scoring software using the sleep stage predictions and 
    respiratory event predictions. This XML file is saved in the ../XML directory/<case_id>/.

    Args:
        y_pred_sleep (list): contains sleep stage predictions for each 30sec epoch.
        y_pred_resp (list):  list of predictions([event_type, event_name, from_start, duration]).
        case_id (str): unique identifier for the patient.
        autoscore_root (ET.Element): Parsed root of the autoscored events XML.
        y_pred_arousal (list): multiclass arousal predictions, each
            ([event_type, event_name, from_start, duration]). Written with the
            event name already resolved to Arousal 1 ARO RES, Arousal 2 ARO Limb
            or Arousal 3 ARO SPONT by the arousal postprocessing step.
        desat_events (list): detected desaturations, each
            ([start, end, duration, min_spo2, drop, time_of_nadir]). Times are in
            seconds from the start of the study; min_spo2 and drop are in SpO2
            percentage points. Written out as "SpO2 Desat" events, with drop,
            min_spo2 and time_of_nadir carried in PARAM1, PARAM2 and PARAM3
            respectively. The end field is not used here, as the XML records a
            start time and a duration.

    Returns:
        None. Writes <case_id>_Import.scoredata.xml along with the sleep,
        respiratory and arousal prediction pickles into ../XML/<case_id>/.
    """
    #ensure output folder exists
    xml_dir = os.path.join('..','XML',case_id)
    os.makedirs(xml_dir,exist_ok=True)
    data = ET.Element('CMPPSGSCOREDATA')

    # add subtags inside root tage
    author = ET.SubElement(data, 'AUTHOR')
    author.text = "sleepAI"

    createdon = ET.SubElement(data, 'CREATEDON')
    now = datetime.now()
    createdon.text = now.strftime("%d/%m/%Y %I:%M:%S %p").lower()

    lastModifiedBy = ET.SubElement(data, 'LASTMODIFIEDBY')
    lastModifiedBy.text = "sleepAI"

    lastModifiedOn = ET.SubElement(data, 'LASTMODIFIEDON')
    now = datetime.now()
    lastModifiedOn.text = now.strftime("%d/%m/%Y %I:%M:%S %p").lower()

    mode = ET.SubElement(data, 'MODE')
    mode.text = "0"

    comments = ET.SubElement(data, 'COMMENTS')
    comments.text = case_id

    # add scored events subtags and subevent
    scoredEvents = ET.SubElement(data, 'SCOREDEVENTS')
    # Loop to add individual respiratory events
    for apnea in y_pred_resp:
        respEvent = ET.SubElement(scoredEvents, 'SCOREDEVENT')

        # add event index of each event
        eventType = ET.SubElement(respEvent, 'TYPE')
        eventType.text = str(apnea[0])

        # add event name
        eventName = ET.SubElement(respEvent, 'NAME')
        eventName.text = apnea[1]

        # add start time of event
        timeOfEvent = ET.SubElement(respEvent, 'TIME')
        timeOfEvent.text = str(apnea[2])

        # add duration of event
        duration = ET.SubElement(respEvent, 'DURATION')
        duration.text = str(apnea[3])

        # add Manual Score(default 0)
        manualScore = ET.SubElement(respEvent, 'MANUALLYSCORED')
        manualScore.text = '0'

        # add Param1
        param1 = ET.SubElement(respEvent, 'PARAM1')
        param1.text = '0'

        # add Param2
        param2 = ET.SubElement(respEvent, 'PARAM2')
        param2.text = '255'

        # add Param 3
        param3 = ET.SubElement(respEvent, 'PARAM3')
        param3.text = '0'

    for arousal in y_pred_arousal:
        aroEvent = ET.SubElement(scoredEvents, 'SCOREDEVENT')

        # add event index of each event
        eventType = ET.SubElement(aroEvent, 'TYPE')
        eventType.text = str(arousal[0])

        # add event name
        eventName = ET.SubElement(aroEvent, 'NAME')
        eventName.text = arousal[1]

        # add start time of event
        timeOfEvent = ET.SubElement(aroEvent, 'TIME')
        timeOfEvent.text = str(arousal[2])

        # add duration of event
        duration = ET.SubElement(aroEvent, 'DURATION')
        duration.text = str(arousal[3])

        # add Manual Score(default 0)
        manualScore = ET.SubElement(aroEvent, 'MANUALLYSCORED')
        manualScore.text = '0'

        # add Param1
        param1 = ET.SubElement(aroEvent, 'PARAM1')
        param1.text = '0'

        # add Param2
        param2 = ET.SubElement(aroEvent, 'PARAM2')
        param2.text = '255'

        # add Param 3
        param3 = ET.SubElement(aroEvent, 'PARAM3')
        param3.text = '0'
    for desat in desat_events:
        desatEvent = ET.SubElement(scoredEvents, 'SCOREDEVENT')

        # add event index of each event
        eventType = ET.SubElement(desatEvent, 'TYPE')
        eventType.text = "4"

        # add event name
        eventName = ET.SubElement(desatEvent, 'NAME')
        eventName.text = "SpO2 Desat"

        # add start time of event
        timeOfEvent = ET.SubElement(desatEvent, 'TIME')
        timeOfEvent.text = str(desat[0])

        # add duration of event
        duration = ET.SubElement(desatEvent, 'DURATION')
        duration.text = str(desat[2])

        # add Manual Score(default 0)
        manualScore = ET.SubElement(desatEvent, 'MANUALLYSCORED')
        manualScore.text = '0'

        # add Param1
        param1 = ET.SubElement(desatEvent, 'PARAM1')
        param1.text = str(desat[4])

        # add Param2
        param2 = ET.SubElement(desatEvent, 'PARAM2')
        param2.text = str(desat[3])

        # add Param 3
        param3 = ET.SubElement(desatEvent, 'PARAM3')
        param3.text = str(desat[5])

    # Add autoscored events
    add_autoscore_events(scoredEvents, autoscore_root)

    # add sleep stages subtags
    sleepStages = ET.SubElement(data, 'SLEEPSTAGES')
    # for loop to add in sleep stage for each epoch
    for stage in y_pred_sleep:
        sleepstage = ET.SubElement(sleepStages, 'SLEEPSTAGE')
        sleepstage.text = str(stage)

    b_xml = ET.tostring(data)

    # Save the XML file
    with open(f"../XML/{case_id}/{case_id}_Import.scoredata.xml", "wb") as f:
        f.write(b_xml)
    # Save for EDA

    with open(f"../XML/{case_id}/y_pred_sleep.pkl", "wb") as f:
        pickle.dump(y_pred_sleep, f)
    with open(f"../XML/{case_id}/y_pred_resp.pkl", "wb") as f:
        pickle.dump(y_pred_resp, f)
    with open(f"../XML/{case_id}/y_pred_arousal.pkl", "wb") as f:
        pickle.dump(y_pred_arousal, f)


def main_sleep(display_path: str, q: multiprocessing.Queue, case_id: str) -> None:
    """Main function for sleep stage prediction.

    This function runs in a child process spawned by main to generate sleep stage
    predictions. It handles exceptions that may arise during processing and
    communicates the results to the main process through a queue. The queue will
    contain a dict of the status code depending on the outcome of the processing
    and a message which will contain the predictions or the error message.

    The temporary EDF files are removed by the parent process once every child has
    finished, as the display EDF is shared with the arousal child process.

    Args:
        display_path: path to the display EDF file
        q: queue to communicate results with the main process
        case_id: unique identifier for the patient
    """
    try:
        y_pred_sleep = sleep_stage_prediction(display_path, case_id)
        q.put({'status': SUCCESS, 'message': y_pred_sleep})
    # Errors are caught here so child process can terminate properly
    except FileError as e:
        q.put({'status': ERROR_FILE, 'message': e})
    except Exception as e:
        logging.error("Error %s", e, exc_info=True)
        q.put({'status': ERROR_SYSTEM,
              'message': 'There has been issues processing the display.edf file'})


def main_resp(all_path: str, q: multiprocessing.Queue, case_id: str) -> None:
    """Main function for respiratory event prediction.

    This function runs in a child process spawned by main to generate respiratory
    event predictions. It handles exceptions that may arise during processing and
    communicates the results to the main process through a queue. The queue will
    contain a dict of the status code depending on the outcome of the processing
    and a message which will contain the predictions or the error message.

    The temporary EDF files are removed by the parent process once every child has
    finished.

    Args:
        all_path: path to the all EDF file
        q: queue to communicate results with the main process
        case_id: unique identifier for the patient
    """
    try:
        y_pred_resp = resp_stage_prediction(all_path, case_id)
        q.put({'status': SUCCESS, 'message': y_pred_resp})
    # Errors are caught here so child process can terminate properly
    except FileError as e:
        q.put({'status': ERROR_FILE, 'message': e})
    except Exception as e:
        logging.error("Error %s", e, exc_info=True)
        q.put({'status': ERROR_SYSTEM,
              'message': 'There has been issues processing the all.edf file'})


def main_arousal(display_path: str, q:multiprocessing.Queue, case_id:str)-> None:
    """Main function for arousal event prediction.

    This function runs in a child process spawned by main to generate arousal event
    predictions. It handles exceptions that may arise during processing and
    communicates the results to the main process through a queue. The queue will
    contain a dict of the status code depending on the outcome of the processing
    and a message which will contain the predictions or the error message.

    The temporary EDF files are removed by the parent process once every child has
    finished, as the display EDF is shared with the sleep stage child process.

    Args:
        display_path: path to the display EDF file
        q: queue to communicate results with the main process
        case_id: unique identifier for the patient
    """
    try:
        y_pred_aro = arousal_prediction(display_path, case_id)
        q.put({'status': SUCCESS, 'message': y_pred_aro})
    # Errors are caught here so child process can terminate properly
    except FileError as e:
        q.put({'status': ERROR_FILE, 'message': e})
    except Exception as e:
        logging.error("Error %s", e, exc_info=True)
        q.put({'status': ERROR_SYSTEM,
              'message': 'There has been issues processing the display.edf file'})


def create_temp_file(file: bytes) -> str:
    """Creates a temporary file for the uploaded edf file like object.

    Args:
        file: uploaded EDF file-like object

    Returns:
        str: path to the temporary file
    """
    with tempfile.NamedTemporaryFile(suffix=".edf", delete=False) as temp:
        temp.write(file)
        return temp.name


def remove_temp_file(path: str) -> None:
    """Removes a temporary file, tolerating one that is missing or locked.

    Used for cleanup, so it must never raise: doing so inside a `finally` block
    would mask the error that triggered the cleanup.

    Args:
        path: path to the temporary file, or None if it was never created
    """
    if not path:
        return
    try:
        os.remove(path)
    except OSError:
        logging.warning("Could not remove temporary file %s", path, exc_info=True)


def save_and_check_files(user: str, edf_display: bytes, edf_all: bytes, autoscore_root: ET,
                         autoscore_xml: bytes) -> tuple[str, str, str]:
    """Checks if both the edf files are from the same patient and saves the inputs.

    On success all three uploaded inputs are archived in ../XML/<case_id>/ so that a
    completed run can be reproduced. If any check fails, the temporary EDF files
    created here are removed before the error propagates, as the caller never
    receives their paths and so cannot clean them up itself.

    Args:
        user: name of the user
        edf_display: display.edf file contents
        edf_all: all.edf file contents
        autoscore_root: parsed root of the autoscored events XML
        autoscore_xml: raw bytes of the autoscored events XML, archived as uploaded

    Returns:
        display_path: path to the display EDF temporary file
        all_path: path to the all EDF temporary file
        case_id: unique identifier for the patient; it combines the date and time of the
        study with the date and time of when the user submitted the prediction.

    Raises:
        UserInputError: If the submitted edf files are not from the same patient
        NotAutoscore: If the autoscored events file is not from the auto-scoring software
    """
    today = datetime.today().strftime('%Y%m%d-%H%M%S')
    display_path = None
    all_path = None
    try:
        # Create temporary files for the edf files as we need the case_id to save the XML file
        display_path = create_temp_file(edf_display)
        all_path = create_temp_file(edf_all)
        # Get the study date from the edf files
        display_date = get_patient_date(display_path)
        all_date = get_patient_date(all_path)
        # Raise error if the dates are not the same
        if display_date != all_date:
            logging.error('%s uploaded all.edf file from %s and display.edf file from %s',
                          user, all_date, display_date)
            raise UserInputError(
                "Please upload the display and all edf files from the same patient")

        # Get the author and lastModifiedBy
        author = autoscore_root.find('AUTHOR')
        last_modified_by = autoscore_root.find('LASTMODIFIEDBY')

        # Check that the fields are not empty
        if (last_modified_by.text) is None or (author.text is None):
            raise NotAutoscore("Autoscored events file last modified by is None")

        # Check if the author and lastModifiedBy are sleep(Autoscored by the auto-scoring software).
        if author.text.lower() != "sleep" or last_modified_by.text.lower() != "sleep":
            raise NotAutoscore("Autoscored events author or lastmodified by is not 'sleep'")

        # Create a unique case_id for the patient, {time of study}_{time of submission in webapp}
        # Time of submission is used to differentiate between multiple submissions for the same patient
        # as well as multiple patients with the same study date
        case_id = f"{display_date}_{today}"

        # Archive all three inputs in the XML directory. The autoscore XML is stored
        # exactly as uploaded rather than re-serialised from autoscore_root, so the
        # archived copy is byte-identical to what the clinician submitted.
        os.makedirs(f"../XML/{case_id}", exist_ok=True)
        with open(f"../XML/{case_id}/display.edf", 'wb') as f:
            f.write(edf_display)
        with open(f"../XML/{case_id}/all.edf", "wb") as f:
            f.write(edf_all)
        with open(f"../XML/{case_id}/autoscore.xml", "wb") as f:
            f.write(autoscore_xml)
        return display_path, all_path, case_id
    except BaseException:
        # The caller never receives these paths, so clean them up before re-raising.
        remove_temp_file(display_path)
        remove_temp_file(all_path)
        raise


def main():
    """Initializes the main workflow for prediction and XML generation.

    This function is the entry point for the streamlit app. It takes in the user input and displays
    error messages to the user according to the outcome of the processing. It generates 2 child 
    processes one which handles sleep stage prediction and another which handles respiratory event 
    prediction. If both child processes complete successfully (SUCCESS), it generates the XML output.
    """

    # Config for the input page
    st.set_page_config(layout="wide")
    st.title('Sleep Stage and Respiratory Event Prediction')

    # Config for the text input
    st.markdown("""
    <style>
        .stTextInput label {
            font-size: 25px;
            font-weight: 550;
        }
    </style>
    """, unsafe_allow_html=True)

    # Input for users to enter their name
    user = st.text_input("Enter your name")
    if user == '':
        st.error("Please enter your name to proceed")

    # File uploaders for display and all EDF
    st.markdown("### Display EDF")
    upload_display = st.file_uploader(
        "Upload the Display EDF file.", type=["edf"])

    st.markdown("### All EDF")
    upload_all = st.file_uploader("Upload the All EDF file.", type=["edf"])

    st.markdown('### Autoscored Events XML')
    uploaded_autoscore = st.file_uploader("Upload the Autoscored Events XML file.", type=["xml"])
    custom_css = """
    <style>
        .stButton > button {
            background-color:rgb(245, 57, 213);
            color: white;
            font-size: 18px;
            font-weight: bold;
            padding: 12px 24px;
            border-radius: 8px;
            border: none;
            cursor: pointer;
            transition: 0.3s;
        }
        .stButton > button:hover {
            background-color:rgb(175, 25, 168);
        }
    </style>
    """
   
    # Start process if all conditions are met
    if (upload_display is not None) and (upload_all is not None) and (uploaded_autoscore is not None) and (user != ''):
        st.markdown(custom_css, unsafe_allow_html=True)
        if st.button("Start AI Scoring"):
            start = time.time()
            # Get the bytes of the uploaded files
            edf_display = upload_display.read()
            edf_all = upload_all.read()

            # Read the XML file, keeping the raw bytes so the archived copy in
            # ../XML/<case_id>/ is byte-identical to what was uploaded.
            autoscore_xml = uploaded_autoscore.read()
            autoscore_root = ET.fromstring(autoscore_xml)

            # Checks if display and all files are from the same patient
            try:
                with st.spinner("Checking files....."):
                    display_path, all_path, case_id = save_and_check_files(
                        user, edf_display, edf_all, autoscore_root, autoscore_xml)
            except UserInputError as e:
                st.error(e)
                st.stop()
            except NotAutoscore as e:
                logging.error(e, exc_info=True)
                st.error("Autoscored Events XML file uploaded not autoscored by the auto-scoring software.")
                st.stop()
            except Exception as e:
                logging.error(e, exc_info=True)
                st.error("There has been an error processing the files.")
                st.stop()

            # Instantiate the queues for the child processes
            q1 = multiprocessing.Queue()
            q2 = multiprocessing.Queue()
            q3 = multiprocessing.Queue()

            try:
                with st.spinner("Processing....."):
                    # Instantiate the child processes
                    p1 = multiprocessing.Process(
                        target=main_sleep, args=(display_path, q1, case_id))
                    p2 = multiprocessing.Process(
                        target=main_resp, args=(all_path, q2, case_id))
                    p3 = multiprocessing.Process(
                        target=main_arousal, args=(display_path, q3, case_id))

                    p1.start()
                    p2.start()
                    p3.start()

                    # Results are collected before joining: joining first would
                    # deadlock while a child blocks writing to a full queue.
                    try:
                        y_pred_sleep_dict = q1.get(timeout=_CHILD_PROCESS_TIMEOUT_SEC)
                        y_pred_resp_dict = q2.get(timeout=_CHILD_PROCESS_TIMEOUT_SEC)
                        y_pred_arousal_dict = q3.get(timeout=_CHILD_PROCESS_TIMEOUT_SEC)
                    except queue.Empty as exc:
                        for process in (p1, p2, p3):
                            if process.is_alive():
                                process.terminate()
                        logging.error(
                            "%s timed out waiting for predictions on %s", user, case_id)
                        raise PredictionError(
                            "Prediction timed out. One of the prediction processes "
                            "stopped responding. Please try again."
                        ) from exc

                    p1.join()
                    p2.join()
                    p3.join()

                    # Raise error if the child processes did not complete successfully
                    # errors are re-raised here so that the user can see the appropriate error message
                    if y_pred_sleep_dict['status'] == ERROR_FILE:
                        raise FileError(y_pred_sleep_dict['message'])

                    if y_pred_resp_dict['status'] == ERROR_FILE:
                        raise FileError(y_pred_resp_dict['message'])
                    
                    if y_pred_arousal_dict['status'] == ERROR_FILE:
                        raise FileError(y_pred_arousal_dict['message'])

                    if y_pred_sleep_dict['status'] == ERROR_SYSTEM:
                        raise PredictionError(y_pred_sleep_dict['message'])

                    if y_pred_resp_dict['status'] == ERROR_SYSTEM:
                        raise PredictionError(y_pred_resp_dict['message'])
                    
                    if y_pred_arousal_dict['status'] == ERROR_SYSTEM:
                        raise PredictionError(y_pred_arousal_dict['message'])

                    y_pred_sleep = y_pred_sleep_dict['message']
                    y_pred_resp = y_pred_resp_dict['message']
                    y_pred_arousal = y_pred_arousal_dict['message']

                    # After get sleep and resp conduct cross post-processing
                    postprocessor = RespPost(case_id) 
                    desat_flags,desat_events = edf_process_desat_flags(display_path)
                    logging.debug("Desat_flags.shape: %s", desat_flags.shape[0]//16)
                    y_pred_resp = postprocessor.process(y_pred_resp,desat_flags,y_pred_arousal)

                    # Apply Post Processing for Binary Arousal Predictions to multiclass      
                    aro_post = ArousalPost(case_id)
                    y_pred_arousal = aro_post.to_multiclass_arousal(y_pred_arousal, y_pred_resp, autoscore_root)

                    # Generate XML file, fill up unpredicted events.
                    generate_xml(y_pred_sleep, y_pred_resp, case_id, autoscore_root,y_pred_arousal,desat_events)

                    end = time.time()
                    total_time = round(end - start, 2)

                    st.success(
                        f"Data successfully processed. XML file saved in the following directory: XML/{case_id}/"
                    )
                    logging.info(
                        "%s generated %s XML file successfully. Process took %d seconds",
                        user, case_id, total_time)
            except FileError as e:
                st.error(e)
            except PredictionError as e:
                st.error(e)
            except UserInputError as e:
                st.error(e)
            except Exception as e:
                logging.error(e, exc_info=True)
                st.error("There has been an error generating the XML file.")
            finally:
                remove_temp_file(all_path)
                remove_temp_file(display_path)
                st.stop()

    if upload_display is None or upload_all is None:
        st.error("Please upload both EDF files to proceed")
    
    if uploaded_autoscore is None:
        st.error("Please upload PSG4_Scoredata_Export.scoredata.xml")


if __name__ == "__main__":
    main()
