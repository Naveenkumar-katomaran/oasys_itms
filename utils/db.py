import json
import logging as log
import os
import threading
import time
from datetime import datetime
from difflib import SequenceMatcher
import glob
from queue import Queue
import cv2
import paho.mqtt.client as mqtt
import requests
from pytz import timezone
import pandas as pd
import socket
import uuid
from utils.minio_utils import MinioClient
from utils.detect import ModelContainer
from utils.rabbitmq_utils import RabbitMQProducer
from utils.log_context import log_context

logging = log.getLogger(__name__)
response_500 = Queue()
owner_details = None


def write_fun(image, string, fmt, d_t, parent_folder_name, ocr_batch_results, lp_confs):
    folder_name = d_t.strftime(fmt[:8])
    file_name = d_t.strftime(fmt[9:17]) + '-' + string + ".jpg"
    file_path = "{}/{}/{}".format(parent_folder_name, folder_name, file_name)
    os.makedirs(os.path.join(parent_folder_name, folder_name), exist_ok=True)
    cv2.imwrite(file_path, image)
    try:
        h, w = image.shape[:2]
        image_insights = {
            "height": h, 
            "width": w, 
            "time": d_t.strftime(fmt), 
            "lp_confs": lp_confs,
            "ocr_batch_results": ocr_batch_results  # Structured groupings summary
        }
            
        with open(file_path[:-3] + 'json', 'w') as outfile:
                json.dump(image_insights, outfile, indent=2)
    except Exception as e:
        logging.info(f"Write file Exception : {e}", exc_info=1)
        


def create_plot(folder_name):
    fmt = f"{folder_name}/%d-%m-%Y/"
    real_path = datetime.now().strftime(fmt)
    logging.info(f"Path for plot {real_path}")
    os.makedirs(real_path, exist_ok=True)
    a = glob.glob(real_path + "*.json")
    total = {}
    file_times = []
    checksums = []
    LABELS = ('0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','J','K','L','M','N','P','Q','R','S','T','U','V','W','X','Y','Z')
    for i in a:
        data = json.load(open(i))
        for j in data.keys():
            if j == "height" or j == "width" or j == 'time' or j == 'checksum':
                if j == 'checksum':
                    checksums.append(data["checksum"])
                    file_times.append(data["time"].split(' ')[1].strip())
                continue
            if not data[j][0] in total.keys():
                total[data[j][0]] = {"strings":[]}
            total[data[j][0]]['strings'].append(data[j][-1])
    label = []
    avg_value = []

    for k in LABELS:
        if not k in total.keys():
            total[k] = [0]
            label.append(k)
            avg_value.append(0)
            continue
        avg = sum(total[k]["strings"]) / len(total[k]["strings"])
        total[k]["strings"].append(avg)
        label.append(k)
        avg_value.append(avg)
    
    
    bar = {"Labels": label, "Threshold": avg_value}
    bar_df = pd.DataFrame(bar)
    print(label, avg_value)
    bar_df.to_csv(f'{real_path}barchart.csv', sep='\t')

    checksum = {"Time": file_times, "T/F": checksums}
    checksum_df = pd.DataFrame(checksum)
    checksum_df.to_csv(f"{real_path}checsum.csv", sep='\t')



def is_connected(hostname="www.google.com"):
    try:
        # see if we can resolve the host name -- tells us if there is
        # a DNS listening
        host = socket.gethostbyname(hostname)
        # connect to the host -- tells us if the host is actually
        # reachable
        s = socket.create_connection((host, 80), 2)
        s.close()
        return True
    except socket.error as e:
        logging.debug(f'Socket Error  -  {e}')
    return False

#---------------------OWNER DETAILS GETTING------------------#
#------------------------------------------------------------#

def owner_data(config):
    if is_connected() is True:
        global owner_details
        logging.info("Scheduler in running...")

        try:
            owner_details = requests.get(url=config["db"]["resident_endpoint"],
                            headers={"Authorization": config["db"]["Authorization"]})
            logging.info(owner_details)
            owner_details = owner_details.json()
            owner_details = str(owner_details["data"])
            logging.info("----------------------------------")
            logging.info("Total Resident records fetched from DB is {} ".format(len(eval(owner_details))))
            logging.info("Saving fetched records...")
            logging.info("----------------------------------")


            logging.info(owner_details)            
            f=open('data.txt',"w")
            f.write(owner_details)
            f.close()

        except Exception as e:
            logging.info(e)
            owner_details = open('data.txt',"r").read()
            logging.info("-------------Exception---------------------")
            logging.info(owner_details)
            logging.info("----------------------------------")
            logging.info("Total Resident records retained from Local DB is {} ".format(len(eval(owner_details))))
            logging.info("Saving fetched records...")
            logging.info("----------------------------------")
    else:
        logging.info('Internet is disconnected for fetching owner data')
        owner_details = open('data.txt',"r").read()
        logging.info("----------------------------------")
        logging.info("Total Resident records retained from Local DB is {} ".format(len(eval(owner_details))))
        logging.info("Saving fetched records...")
        logging.info("----------------------------------")

minio_utils = None # Global instance for all workers

class TextProcess:
    def __init__(self, config, camera_name, mqtt_connection_setting, violation_results=None):
        global minio_utils
        self.camera_name = camera_name
        self.config = config
        self.mqtt_connection_setting = mqtt_connection_setting
        self.violation_results = violation_results if violation_results is not None else {}
        self.state_lock = threading.Lock() # Ensure dedupe/history updates are thread-safe
        
        # Initialize global MinIO if not done
        if minio_utils is None and "minio" in self.config:
            minio_utils = MinioClient(self.config["minio"])
        self.minio_client = minio_utils
        self.seen_history = {} # {plate_string: (last_seen_time, best_conf)}
        self.new_string = None
        self.payload = {}
        self.time_to_fly = 120
        if 'time_to_fly' in self.config["db"].keys():
            self.time_to_fly = self.config["db"]['time_to_fly']
        self.mqtt_connection_setting = mqtt_connection_setting
        if len(self.mqtt_connection_setting) > 0:
            self.client = mqtt.Client("P1")
            self.client.username_pw_set(username=self.mqtt_connection_setting["username"], password=self.mqtt_connection_setting["password"])
        
        self.payload['vehicle_entries[camera_id]'] = self.config["db"]["camera_id"][self.camera_name]
        self.files = {}
        self.fmt = "%Y-%m-%d %H:%M:%S.%f %z"
        self.last_sent_plates = [] # Memory buffer for the last 2 successfully sent plates
    
        # Initialize MinIO Client
        self.minio_client = None
        if "minio" in self.config:
            self.minio_client = MinioClient(self.config["minio"])
        
        # Get Vehicle Detection Model
        self.vehicle_model = ModelContainer().vehicle_model

        # Initialize RabbitMQ Producer
        self.rabbitmq_producer = None
        if "rabbitmq" in self.config:
            self.rabbitmq_producer = RabbitMQProducer(self.config["rabbitmq"])
    
    def mqtt_publish(self, data):
        try:
            if self.mqtt_connection_setting.get("host") and self.mqtt_connection_setting.get("port"):
                mqtt_data = {'serial_id': self.mqtt_connection_setting.get("serial_id", ""),
                                "data": data}
                self.client.connect(self.mqtt_connection_setting["host"], int(self.mqtt_connection_setting["port"]))
                ret = self.client.publish(self.mqtt_connection_setting.get("topic", ""),
                                            json.dumps(mqtt_data))
                                                                                
                if ret.is_published() is True:
                    logging.info("Yeah ..! MQTT is published")
                else:
                    logging.info(ret)
            else:
                logging.info("Oops...! DCS for {} is not found".format(self.camera_name),exc_info=1)
        except KeyError:
            logging.info("Oops...! DCS for {} is not found".format(self.camera_name),exc_info=1)

    def text_process(self, number_string, max_p_conf, best_frame, plate_bbox, is_final, cam_name, v_type, v_bbox, event_id=None, obj_id=None):
        # Ensure any logs from publisher/executor threads are routed to the right camera file.
        # (These calls often run in ThreadPoolExecutor threads, not the camera thread.)
        try:
            log_context.camera_name = cam_name or self.camera_name
        except Exception:
            pass

        payload = {}
        files = {}
        # Early guard for empty frame
        if best_frame is None or best_frame.size == 0:
            logging.error(f"[API] ID:{obj_id} Skipping entry - No valid oversight frame.")
            return

        try:
            if self.config['bike_lnpr'][self.camera_name] is True:
                min_len = self.config["models"].get("min_plate_length", 4)
            else:
                min_len = self.config["models"].get("min_plate_length", 7)
            bike_cond = min_len <= len(number_string) <= 12
            if bike_cond:
                self.new_string = number_string
                now_utc = datetime.now(timezone('UTC'))
                t_new = now_utc.astimezone(timezone("Asia/Kolkata"))
                
                # Deduplication logic using history
                is_new_event = True
                clean_string = number_string.strip()
                
                # Retrieve deduplication settings
                dedupe_cfg = self.config.get("deduplication", {})
                cooldown = dedupe_cfg.get("cooldown_seconds", 300)
                threshold = dedupe_cfg.get("similarity_threshold", 0.85)
                current_time = time.time()

                with self.state_lock:
                    if clean_string.lower() != "unknown":
                        # Clean up old history entries (> cooldown) to save memory
                        self.seen_history = {p: v for p, v in self.seen_history.items() if current_time - v[0] < cooldown}

                        # Check if this plate (or a very similar one) was seen recently
                        from difflib import SequenceMatcher
                        for seen_plate, (last_time, last_conf) in self.seen_history.items():
                            similarity = SequenceMatcher(None, clean_string, seen_plate).ratio()
                            if similarity >= threshold:
                                logging.info(f"[Dedupe] ID:{obj_id} Discarding similar plate (Cooldown): {clean_string} (Matches: {seen_plate}, Sim: {similarity:.2f})")
                                is_new_event = False
                                break
                                
                        # Secondary Check: Last Sent Buffer
                        if is_new_event:
                            for last_plate in self.last_sent_plates:
                                similarity = SequenceMatcher(None, clean_string, last_plate).ratio()
                                if similarity >= threshold:
                                    logging.info(f"[Dedupe] ID:{obj_id} Discarding plate (Last Sent): {clean_string} (Matches: {last_plate}, Sim: {similarity:.2f})")
                                    is_new_event = False
                                    break
                    else:
                        logging.info(f"[API] ID:{obj_id} Plate is 'Unknown' - bypassing deduplication.")

                    if not is_new_event:
                        return # Early exit if deduplicated

                    new_conf = max_p_conf if max_p_conf > 0 else 0.5
                    self.seen_history[clean_string] = (current_time, new_conf)
                    # Update Last Sent Buffer (maintain last 2)
                    self.last_sent_plates.append(clean_string)
                    if len(self.last_sent_plates) > 2:
                        self.last_sent_plates.pop(0)

                # --- IF NEW EVENT, PROCEED WITH UPLOADS ---
                # --- VEHICLE TYPE DETECTION & CROPPING ---

                    veh_type = v_type 
                    vehicle_crop = None
                    if best_frame is not None and v_bbox is not None:
                        try:
                            fh, fw = best_frame.shape[:2]
                            vx1, vy1, vx2, vy2 = v_bbox[0][0], v_bbox[0][1], v_bbox[1][0], v_bbox[1][1]
                            
                            # Retrieve padding from config or use defaults
                            pad_cfg = self.config.get("crop_padding", {})
                            pt = pad_cfg.get("pad_top", 30)
                            pb = pad_cfg.get("pad_bottom", 30)
                            pl = pad_cfg.get("pad_left", 30)
                            pr = pad_cfg.get("pad_right", 30)
                            
                            # Special handling for motorcycles to capture rider/helmet
                            if veh_type == "motorcycle":
                                pt = pad_cfg.get("motorcycle_pad_top", 300)
                            
                            ny1 = max(0, int(vy1 - pt))
                            ny2 = min(fh, int(vy2 + pb))
                            nx1 = max(0, int(vx1 - pl))
                            nx2 = min(fw, int(vx2 + pr))
                            
                            if ny2 > ny1 and nx2 > nx1:
                                vehicle_crop = best_frame[ny1:ny2, nx1:nx2].copy()
                            if vehicle_crop is None or vehicle_crop.size == 0:
                                logging.info(f"[Error][Detector] ID:{obj_id} Vehicle crop is empty.")
                                vehicle_crop = None
                            else:
                                logging.info(f"[Detector] ID:{obj_id} Vehicle cropped using tracker bbox with driver padding.")
                        except Exception as e:
                            logging.error(f"Vehicle crop error: {e}")
                            vehicle_crop = None
                    else:
                        logging.info(f"[Error][Detector] ID:{obj_id} Vehicle bbox is None.")
                        vehicle_crop = None

                    # Strict policy: never send full frame; skip event when vehicle crop is unavailable.
                    if vehicle_crop is None or vehicle_crop.size == 0:
                        logging.info(f"[API] ID:{obj_id} Skipping entry - No valid vehicle crop.")
                        return

                    # Crop plate image from best_frame if bbox exists; otherwise use vehicle crop.
                    if plate_bbox:
                        px1, py1 = int(plate_bbox[0][0]), int(plate_bbox[0][1])
                        px2, py2 = int(plate_bbox[1][0]), int(plate_bbox[1][1])
                        if py2 > py1 and px2 > px1:
                            number_plate_image = best_frame[py1:py2, px1:px2]
                        else:
                            number_plate_image = vehicle_crop
                    else:
                        number_plate_image = vehicle_crop
                    
                    # Never fallback to full frame.
                    if number_plate_image is None or number_plate_image.size == 0:
                        number_plate_image = vehicle_crop
                    
                    success, buff = cv2.imencode('.jpg', number_plate_image)
                    encoded_lp_image = buff.tobytes() if success else b""

                    # Generate Event ID only if not provided
                    if not event_id:
                        event_id = f"VA-ENT-{t_new.strftime('%Y%m%d')}-{uuid.uuid4().hex[:4].upper()}"

                    # MinIO Upload Path Generation
                    folder_path = f"entries/{t_new.strftime('%Y/%m/%d')}/{event_id}"
                    plate_key = f"{folder_path}/plate.jpg"
                    vehicle_key = f"{folder_path}/vehicle.jpg"

                    plate_uri = ""
                    vehicle_uri = ""

                    if self.minio_client:
                        logging.info(f"[MinIO] ID:{obj_id} Uploading images for event {event_id}...")
                        # Upload Plate Image
                        self.minio_client.upload_bytes(encoded_lp_image, plate_key)
                        plate_uri = self.minio_client.get_public_url(plate_key)

                        # Upload Vehicle Crop (was full frame)
                        if vehicle_crop is not None:
                            encoded_full_image = cv2.imencode('.jpg', vehicle_crop)[1].tobytes()
                            self.minio_client.upload_bytes(encoded_full_image, vehicle_key)
                            vehicle_uri = self.minio_client.get_public_url(vehicle_key)
                        logging.info(f"[MinIO] ID:{obj_id} Uploads complete.")

                    # 4. Wait for and Collect Violations from EvidenceWorker
                    violations_found = []
                    if event_id and self.config.get("process_evidence", True) and self.config.get("process_violation", True):
                        # For low-latency mode, don't block publishing for evidence.
                        # Configure with `evidence_wait_seconds` (default 0.0).
                        wait_s = float(self.config.get("evidence_wait_seconds", 0.0) or 0.0)
                        if wait_s > 0:
                            start_wait = time.time()
                            while time.time() - start_wait < wait_s:
                                if event_id in self.violation_results:
                                    violations_found = self.violation_results[event_id]
                                    break
                                time.sleep(0.05)
                        else:
                            violations_found = self.violation_results.get(event_id, [])

                    # Build New ITMS Payload Format
                    payload_json = {
                        "req_id": str(uuid.uuid4()),
                        "event_id": event_id if event_id else "VA-ENT-" + uuid.uuid4().hex[:8].upper(),
                        "camera_id": self.config["db"]["camera_id"].get(self.camera_name, self.camera_name),
                        "detected_at": t_new.isoformat(),
                        "vehicle_type": veh_type,
                        "number_plate": clean_string,
                        "offline_entry": False,
                        "plate_confidence": round(float(max_p_conf), 2),
                        "number_plate_image": plate_uri,
                        "vehicle_image_url": vehicle_uri,
                        "violations": violations_found
                    }
                    
                    # # LOG payload if testing is true
                    # if self.config.get("testing", {}).get("status", False):
                    #     logging.info(f"[TESTING] Final Payload: {json.dumps(payload_json, indent=2)}")
                    
                    # Cleanup shared results
                    if event_id and event_id in self.violation_results:
                        del self.violation_results[event_id]

                    if self.config.get("Collect_full_images") and best_frame is not None:
                        training_parent = "training"
                        folder_name = t_new.strftime(self.fmt[:8])
                        training_path = os.path.join(training_parent, folder_name)
                        if not os.path.exists(training_path):
                            os.makedirs(training_path, exist_ok=True)
                        file_name = t_new.strftime(self.fmt[9:17]) + '-' + clean_string + ".jpg"
                        cv2.imwrite(os.path.join(training_path, file_name), best_frame)

                    logging.info("\n\n\n\n\n\n\n\n\n\n\n")
                    logging.info("="*50)

                    logging.info(f"[API] ID:{obj_id} Data: {payload_json}")
                    
                    if self.config['outbound'] is True:
                        success = False
                        if self.rabbitmq_producer:
                            # 1. Try RabbitMQ (Primary)
                            success = self.rabbitmq_producer.publish(payload_json)
                            if success:
                                logging.info(f"[RabbitMQ] Published ID:{obj_id} successfully.")
                            else:
                                logging.info(f"[RabbitMQ] Failed to publish ID:{obj_id}. Adding to retry queue.")
                                response_500.put(payload_json.copy())
                        
                    # Log double spacing for readability
                    logging.info("="*50)
                    logging.info("\n\n\n\n\n\n\n\n\n\n\n")


            else:
                logging.info(f"[API] ID:{obj_id} Plate string '{number_string}' is too short ({len(number_string)}) for {cam_name}")

        except Exception as e:
            logging.error(f"OCR Worker processing error: {e}", exc_info=1)
            logging.info("ocr_processing Exception : {}".format(e), exc_info=1)
            if 'payload_json' in locals():
                response_500.put(payload_json.copy())
            # Ensure cleanup happens even on exception
            if 'number_plate_image' in locals(): del number_plate_image
            if 'full_frame' in locals(): del full_frame
