# ------------------------------
# Notice
# ------------------------------

# Copyright 2019 Katomaran Technology and Bussiness solution

# ------------------------------
# Imports
# ------------------------------

from utils.detect import *
from utils.bbox_asumption import *
from utils.ocr import *
from utils.db import *
from utils.tracker import VehicleTracker
from verify_license import verify_license, LicenseError
import torch

import logging.handlers as lh
import logging as log
from datetime import datetime
from pytz import timezone, utc
import os
import json
import argparse
import subprocess
import select
import numpy as np
import threading
import time
from threading import Thread
from shapely.geometry import Point
from shapely.geometry.polygon import Polygon
from time import strftime, sleep
import schedule
import cv2
import uuid
import queue
from queue import Queue
from types import SimpleNamespace
import time

from fastapi import FastAPI
import uvicorn
from utils.log_context import log_context

# Global state for display and validation
def generate_event_id():
    """Consistent event ID generation for ITMS."""
    now = datetime.now(timezone("Asia/Kolkata"))
    return f"VA-ENT-{now.strftime('%Y%m%d')}-{uuid.uuid4().hex[:4].upper()}"

class CameraRegistry:
    """Thread-safe registry to track status of active camera threads."""
    def __init__(self):
        self.cameras = {}
        self.lock = threading.Lock()

    def update(self, name, source, fps):
        with self.lock:
            self.cameras[name] = {
                "source": source,
                "fps": round(fps, 1),
                "last_update": time.time()
            }

    def get_active(self, timeout=10):
        """Returns only cameras that have checked in recently (alive)."""
        with self.lock:
            now = time.time()
            return {
                k: {"source": v["source"], "fps": v["fps"]}
                for k, v in self.cameras.items()
                if now - v["last_update"] < timeout
            }

app = FastAPI()
camera_registry = CameraRegistry()

@app.get("/api/v1/cameras/active")
def get_status():
    """Returns JSON status of all currently running cameras."""
    return {"cameras": camera_registry.get_active()}

from concurrent.futures import ThreadPoolExecutor

# Initialized with safe defaults; updated in camera_main from config.json
ocr_queue = Queue(maxsize=500)
evidence_queue = Queue(maxsize=1000) 
violation_results = {} # Shared state for violation metadata
validated_ids = set()
validated_lock = threading.Lock()
text_processors = {}

# Global executor for non-blocking network I/O (REST, RabbitMQ, MinIO)
publish_executor = ThreadPoolExecutor(max_workers=300) 

display_frames = {}
display_lock = threading.Lock()

#  ------------------------------------------
#   Command line interface settings
#  ------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera_name', required=False, help='Optional: Specific camera name to run. If omitted, runs all.')
    parser.add_argument('--config_file', required=True, help='Configuration file is needed')
    return parser.parse_args()

#  ------------------------------------------
#   RTSP reader via ffmpeg
#  ------------------------------------------

class FFmpegRTSPReader:
    def __init__(self, url, width=1920, height=1080):
        self.url = url
        self.width = int(width)
        self.height = int(height)
        self.proc = None
        self._frame_index = 0
        self._start()

    def _start(self):
        if self.proc:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except Exception: pass
            self.proc = None
        # cmd = [
        #     "ffmpeg", "-y", "-rtsp_transport", "tcp", "-i", self.url,
        #     "-f", "rawvideo", "-pix_fmt", "bgr24",
        #     "-s", "{}x{}".format(self.width, self.height), "-an", "-"
        # ]
        cmd = [
            "ffmpeg",

            "-hwaccel", "cuda",
            "-hwaccel_output_format", "cuda",

            "-rtsp_transport", "tcp",
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "-strict", "experimental",
            "-analyzeduration", "1000000",
            "-probesize", "1000000",

            "-i", self.url,

            "-vf", f"scale_cuda={self.width}:{self.height}",  # ✅ GPU scaling

            "-pix_fmt", "bgr24",           # ⚠️ forces CPU copy at end
            "-f", "rawvideo",
            "-an",
            "-"
        ]

        try:
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL
            )
        except Exception as e:
            log.error(f"FFmpeg launch failed: {e}")

    def read(self, timeout_sec=5):
        if not self.proc or self.proc.poll() is not None:
            return False, None
        size = self.width * self.height * 3
        try:
            ready, _, _ = select.select([self.proc.stdout], [], [], timeout_sec)
            if not ready: return False, None
            buf = self.proc.stdout.read(size)
        except Exception: return False, None
        if len(buf) != size: return False, None
        self._frame_index += 1
        frame = np.frombuffer(buf, dtype=np.uint8).reshape((self.height, self.width, 3))
        return True, frame

    def get(self, prop):
        return self._frame_index if prop == 1 else 0

    def release(self):
        if self.proc:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=1)
            except Exception: pass
            self.proc = None

    def restart(self):
        log.info(f"[{self.url}] Restarting FFmpeg reader...")
        self.release()
        self._start()

def _open_camera_stream(config, camera_name):
    url = config["camera_url"][camera_name]
    if url.strip().lower().startswith("rtsp://"):
        w = config.get("stream_width", 1920)
        h = config.get("stream_height", 1080)
        return FFmpegRTSPReader(url, w, h)
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG)

def custom_time(*args):
    utc_dt = datetime.now(utc)
    my_tz = timezone("Asia/Kolkata")
#  ------------------------------------------
#   Logging Setup
#  ------------------------------------------

class CameraIdFilter(log.Filter):
    """
    Filter that injects camera_id into log records and routes them
    to the correct file handler in multi-threaded mode.
    """
    def __init__(self, camera_id):
        super().__init__()
        self.camera_id = camera_id
        
    def filter(self, record):
        # Inject camera_id (used by formatter)
        record.camera_id = self.camera_id
        
        # Routing logic:
        # Get active camera for this thread (defaults to 'System' for main/shared threads)
        current_cam = getattr(log_context, 'camera_name', 'System')
        
        # 1. System log handler accepts everything from 'System' context
        if self.camera_id == 'System':
            return current_cam == 'System' or not hasattr(log_context, 'camera_name')
            
        # 2. Camera-specific log handler ONLY accepts logs when its camera is active in this thread
        return current_cam == self.camera_id

def custom_time(*args):
    """India Standard Time (IST) timezone adjustment"""
    return datetime.now(timezone('Asia/Kolkata')).timetuple()

class CustomFormatter(log.Formatter):
    def __init__(self):
        super().__init__()
        self.fmt = "[%(asctime)s.%(msecs)03d] [%(levelname)s] [%(name)s] [%(camera_id)s] - %(message)s"
        self.datefmt = '%d-%b-%y %H:%M:%S'
        self.formatters = {}
        for level, color in {
            log.DEBUG: "\033[38;20m",
            log.INFO: "\033[32;20m",
            log.WARNING: "\033[33;20m",
            log.ERROR: "\033[31;20m",
            log.CRITICAL: "\033[31;1m"
        }.items():
            f = log.Formatter(color + self.fmt + "\033[0m", datefmt=self.datefmt)
            f.converter = custom_time
            self.formatters[level] = f

    def format(self, record):
        if not hasattr(record, 'camera_id'):
            record.camera_id = 'System'
        formatter = self.formatters.get(record.levelno, self.formatters[log.INFO])
        return formatter.format(record)

def setup_perfect_logging(config, camera_name):
    root_logger = log.getLogger()
    # Add unique logger for each camera
    logger = log.getLogger(camera_name)
    logger.propagate = True
    
    root_logger.setLevel(log.DEBUG if config.get("verbose") else log.INFO)
    
    # 1. Console Handler (Shared root)
    if not root_logger.handlers:
        console_handler = log.StreamHandler()
        console_handler.setFormatter(CustomFormatter())
        
        # Performance Guard: Throttle console if many cameras are active
        enabled_cams = config.get("enabled_cameras", [])
        if len(enabled_cams) > 5:
            # Only show Warnings/Errors on console to prevent terminal saturation
            console_handler.setLevel(log.WARNING)
            log.info(f"[System] Multi-camera scale detected ({len(enabled_cams)}). Throttling console logs to WARNING to maintain FPS.")
        
        root_logger.addHandler(console_handler)

    # 2. File Handler (Camera specific)
    log_dir = config.get('log_path', 'logs')
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, f"{camera_name}.log")
    
    # Check if this handler already exists to avoid duplicates
    for h in root_logger.handlers:
        if isinstance(h, lh.TimedRotatingFileHandler) and h.baseFilename.endswith(f"{camera_name}.log"):
            return logger

    file_handler = lh.TimedRotatingFileHandler(file_path, 'midnight', 1, backupCount=7)
    file_handler.suffix = "%Y-%m-%d"
    
    # IMPORTANT: The filter is what isolates the logs in the file
    file_handler.addFilter(CameraIdFilter(camera_name))
    
    file_formatter = log.Formatter("[%(asctime)s.%(msecs)03d] [%(levelname)s] [%(name)s] [%(camera_id)s] - %(message)s", datefmt='%d-%b-%y %H:%M:%S')
    file_formatter.converter = custom_time
    file_handler.setFormatter(file_formatter)
    
    # Always add to root_logger. The filter will handle the steering.
    root_logger.addHandler(file_handler)
    
    return logger

#  ------------------------------------------
#   Detection & OCR Logic
#  ------------------------------------------

def lp_detection(image, dt_net, dt_ln, args, config):
    img_h, img_w = image.shape[:2]
    active_polygon = None
    if config.get("car_in_relative") and args.camera_name in config["car_in_relative"]:
        rel_pts = config["car_in_relative"][args.camera_name]
        abs_pts = [(int(p[0] * img_w), int(p[1] * img_h)) for p in rel_pts]
        active_polygon = Polygon(abs_pts)
    elif "car_in" in config and args.camera_name in config["car_in"]:
        active_polygon = Polygon(eval(config["car_in"][args.camera_name]))

    crop_x1, crop_y1, crop_x2, crop_y2 = 0, 0, img_w, img_h
    if active_polygon is not None:
        min_x, min_y, max_x, max_y = active_polygon.bounds
        crop_x1 = max(0, int(min_x) - 100); crop_y1 = max(0, int(min_y) - 100)
        crop_x2 = min(img_w, int(max_x) + 100); crop_y2 = min(img_h, int(max_y) + 100)
    
    crop_img = image[crop_y1:crop_y2, crop_x1:crop_x2] if crop_x2 > crop_x1 and crop_y2 > crop_y1 else image
    dt_boxes, dt_confidences, _ = get_bbox(crop_img, dt_net, dt_ln, config["models"]["number_plate_threshold"])
    
    dt_list, dt_conf = [], []
    if dt_boxes is not None:
        for index, b in enumerate(dt_boxes):
            (l, t, w, h) = b[:4]
            # Convert to absolute frame coordinates
            abs_x1, abs_y1 = l + crop_x1, t + crop_y1
            abs_x2, abs_y2 = abs_x1 + w, abs_y1 + h
            
            # --- STRICT ROI FILTER ---
            # Even if the detection is in the rectangular crop, only accept it
            # if the centroid is physically inside the ROI polygon.
            if active_polygon is not None:
                cx, cy = abs_x1 + w/2.0, abs_y1 + h/2.0
                if not active_polygon.contains(Point(cx, cy)):
                    continue # Discard detection outside ROI
            # -------------------------

            dt_list.append([(int(abs_x1), int(abs_y1)), (int(abs_x2), int(abs_y2))])
            dt_conf.append(dt_confidences[index])
    return dt_list, dt_conf

def box_draw(image_list, bbox_list, rg_net, rg_ln, labels, dt_net, dt_ln, lp_confss, 
             obj_id=None, best_global_frame=None, best_plate_bbox=None, camera_name=None, config=None, v_type="car", v_bbox=None):
    if not image_list: return
    
    # 1. Augmentation (Ghost Crops)
    augmented_crops = []
    if best_global_frame is not None and len(bbox_list) >= 1:
        dense_bboxes = interpolate_bboxes(bbox_list, num_intermediate=2)
        fh, fw = best_global_frame.shape[:2]
        for bbox in dense_bboxes:
            x1, y1 = max(0, int(bbox[0][0]) - 15), max(0, int(bbox[0][1]) - 15)
            x2, y2 = min(fw, int(bbox[1][0]) + 15), min(fh, int(bbox[1][1]) + 15)
            if x2 > x1 and y2 > y1: augmented_crops.append(best_global_frame[y1:y2, x1:x2].copy())

    combined_images = list(image_list) + augmented_crops
    
    # 2. Batch OCR (Reduced chunk size for 7.5GB GPU)
    batch_results = get_bbox_batch(combined_images, rg_net, rg_ln, config["models"].get("ocr_threshold", 0.5), chunk_size=config.get("ocr_chunk_size", 8))
    
    plate_data, plate_results, infos = [], [], []
    lp_image, best_quality = combined_images[0], -1.0

    for i, (rg_boxes, rg_confidences, rg_classids) in enumerate(batch_results):
        if rg_boxes is not None:
            char_count = len(rg_boxes)
            avg_conf = sum(rg_confidences) / char_count if char_count > 0 else 0
            quality = char_count * 10 + avg_conf
            if quality > best_quality:
                best_quality = quality
                lp_image = combined_images[i]
            
            info = sort_rect([(labels[rg_classids[j]], rg_boxes[j], rg_confidences[j]) for j in range(len(rg_classids))])
            if info:
                infos.append(info)
                plate_number = "".join([item[0] for item in info])
                plate_results.append(plate_number)
                plate_data.append((plate_number, avg_conf))

    if not plate_data: return "Unknown", 0.0

    # 3. Consolidation
    checksum_exclude = config.get("checksum_exclude", ['W', 'B', 'M', 'N', 'J', 'CC'])
    v_indian = config["models"].get("validate_indian_plate", True)
    consolidated_all, _ = consolidate_ocr_results(plate_data, checksum_exclude, validate_indian_plate=v_indian)
    
    consolidated = consolidated_all[0]
    group_summary = consolidated_all[1]

    if consolidated:
        return consolidated, max([d[1] for d in plate_data])
    return "Unknown", 0.0
    
    # Final memory cleanup for the vehicle batch
    del combined_images

def evidence_worker(config):
    """Asynchronous worker for generating video clips and high-quality images for violations."""
    # Initialize MinIO locally for thread safety
    from utils.minio_utils import MinioClient
    minio_client = None
    if "minio" in config:
        minio_client = MinioClient(config["minio"])

    while True:
        try:
            task = evidence_queue.get()
            if task is None: break
            
            track_id, event_id, violations_to_process, frame_buffer, best_img, cam_name = task
            log_context.camera_name = cam_name # Route logs to correct camera file
            
            if not violations_to_process:
                evidence_queue.task_done()
                continue
            
            # 1. Create directory for local temp storage
            temp_dir = f"/tmp/itms_evidence/{event_id}"
            os.makedirs(temp_dir, exist_ok=True)
            
            # --- VIDEO CONSOLIDATION: Generate ONE video per event if enabled ---
            evt_v_url = ""
            if config.get("send_evidence_clip", True) and frame_buffer:
                v_filename = f"event_{uuid.uuid4().hex[:8]}.mp4"
                v_path = os.path.join(temp_dir, v_filename)
                
                h, w = frame_buffer[0].shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(v_path, fourcc, 8.0, (w, h))
                for frame in frame_buffer:
                    out.write(frame)
                out.release()
                
                # Upload ONE video for the whole event
                date_str = datetime.now().strftime("%Y/%m/%d")
                minio_base = f"entries/{date_str}/{event_id}/violations/"
                if os.path.exists(v_path) and minio_client:
                    # Conversion to H.264 for web compatibility using FFmpeg
                    web_v_filename = f"web_{v_filename}"
                    web_v_path = os.path.join(temp_dir, web_v_filename)
                    
                    try:
                        import subprocess
                        # -y: overwrite, -vcodec libx264: H.264, -preset fast: speed, -crf 28: quality, -an: no audio
                        cmd = [
                            'ffmpeg', '-y', '-i', v_path,
                            '-vcodec', 'libx264', '-preset', 'fast', '-crf', '28',
                            '-an', # Remove audio
                            web_v_path
                        ]
                        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                        
                        # Upload the converted web-compatible video
                        evt_v_url = minio_client.upload_file(web_v_path, f"{minio_base}{v_filename}")
                        
                        # Local save for testing
                        if config.get("testing", {}).get("status", False):
                            try:
                                test_parent = config.get("testing", {}).get("parent_folder", "test_images")
                                local_group_dir = os.path.join(test_parent, "detections", f"ID{track_id}_{event_id}")
                                os.makedirs(local_group_dir, exist_ok=True)
                                import shutil
                                shutil.copy(web_v_path, os.path.join(local_group_dir, v_filename))
                                logging.info(f"[Testing] Saved final web-clip locally: {local_group_dir}/{v_filename}")
                            except Exception as e:
                                logging.error(f"Failed to save local video: {e}")
                                
                        if os.path.exists(web_v_path): os.remove(web_v_path)
                    except Exception as e:
                        logging.error(f"FFmpeg conversion failed: {e}")
                        # Fallback to original upload if ffmpeg fails
                        evt_v_url = minio_client.upload_file(v_path, f"{minio_base}{v_filename}")

                    os.remove(v_path)

            results_for_this_event = []
            
            for v_info in violations_to_process:
                violation_type = v_info["type"]
                v_best_img = v_info.get("best_crop", best_img)
                v_conf = v_info.get("conf", 0.85)

                # Check if disabled
                disabled = config.get("disabled_violations", {})
                if violation_type in disabled.get("all_camera", []) or \
                   violation_type in disabled.get(cam_name, []):
                    continue
                
                # Upload Clean Image (No Bounding Boxes)
                date_str = datetime.now().strftime("%Y/%m/%d")
                minio_base = f"entries/{date_str}/{event_id}/violations/"
                img_url = ""
                if minio_client:
                    # Guard against empty/invalid crops to avoid OpenCV imencode crash.
                    if v_best_img is None or not hasattr(v_best_img, "size") or v_best_img.size == 0:
                        logging.warning(f"[Evidence] ID:{track_id} Skipping {violation_type} image upload: empty crop.")
                        continue
                    img_filename = f"{violation_type}_{uuid.uuid4().hex[:8]}.jpg"
                    ok, encoded = cv2.imencode('.jpg', v_best_img)
                    if not ok or encoded is None:
                        logging.warning(f"[Evidence] ID:{track_id} Skipping {violation_type} image upload: imencode failed.")
                        continue
                    img_url = minio_client.upload_bytes(encoded.tobytes(), f"{minio_base}{img_filename}")
                
                # Get numeric ID from config
                v_id_map = config.get("violation_ids", {})
                v_id = v_id_map.get(violation_type, str(uuid.uuid4()))
                
                results_for_this_event.append({
                    "violation": violation_type,
                    "violation_id": v_id,
                    "confidence": v_conf, 
                    "evidence_clip_url": evt_v_url, # Use the consolidated event video URL
                    "evidence_image_url": img_url
                })
            
            # ATOMIC UPDATE: Only set this once all are processed
            if results_for_this_event:
                violation_results[event_id] = results_for_this_event
            
            evidence_queue.task_done()
        except Exception as e:
            logging.error(f"Evidence Worker error: {e}", exc_info=1)
            time.sleep(1)

def ocr_worker(config, labels, rg_net):
    """Shared worker that processes batches of plate images from multiple cameras."""
    
    # Initialize MinIO locally for thread safety if needed
    from utils.minio_utils import MinioClient
    local_minio = None
    if "minio" in config:
        local_minio = MinioClient(config["minio"])

    while True:
        try:
            item = ocr_queue.get()
            if item is None: break
            
            # Correctly handle the (data_tuple, camera_name) payload
            data, camera_name = item
            log_context.camera_name = camera_name # Route logs to correct camera file
            
            obj_id, img_list, bbox_list, lp_confss, zone_history, is_final, \
            best_frame, best_plate_bbox, displacement, v_type, v_bbox, \
            violation_batch, frame_buffer, track_len = data

            process_violation = config.get("process_violation", True)
            process_evidence = config.get("process_evidence", True)
            
            # 1. OCR Consensus on Plate Batch
            best_lp = "Unknown"
            max_p_conf = 0.0
            
            if img_list:
                best_lp, max_p_conf = box_draw(
                    img_list, bbox_list, rg_net, None, labels, None, None, 
                    lp_confss, obj_id, best_frame, best_plate_bbox, 
                    camera_name, config, v_type, v_bbox
                )

            # --- Post-Exit Meta Logging ---
            logging.info(f"[Check] ID:{obj_id} Track Finalized. Total Detections: {track_len}, Plate Images: {len(img_list)}")

            # 2. Violation Consensus & Triggering Evidence
            confirmed_violations = []
            
            # Generate Event ID
            event_id = generate_event_id() # Unique for this entry
            
            if process_violation and violation_batch:
                # --- NEW: Detailed Per-Frame Debugging ---
                is_testing = config.get("testing", {}).get("status", False)
                if is_testing:
                    test_dir = os.path.join(config.get("testing", {}).get("parent_folder", "test_images"), "detections")
                    os.makedirs(test_dir, exist_ok=True)

                for v_vtype, v_crop, v_vconf in violation_batch:
                    logging.info(f"  [Batch-Detail] ID:{obj_id} Detected: {v_vtype} (Conf: {v_vconf:.2f})")
                    
                    if is_testing and v_crop is not None:
                        try:
                            # Save annotated crop for debugging
                            debug_img = v_crop.copy()
                            cv2.putText(debug_img, f"{v_vtype} {v_vconf:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                            
                            # Grouping images by obj_id and event_id
                            group_dir = os.path.join(test_dir, f"ID{obj_id}_{event_id}")
                            os.makedirs(group_dir, exist_ok=True)
                            
                            fname = f"{v_vtype}_{uuid.uuid4().hex[:4]}.jpg"
                            cv2.imwrite(os.path.join(group_dir, fname), debug_img)
                        except Exception as e:
                            logging.error(f"Debug image save error: {e}")

                from collections import Counter
                v_counts = Counter([v[0] for v in violation_batch])
                # TRACK_LEN (track_data[13]) is now the number of frames we ran sub-model
                total_samples = max(1, track_len) 
                # Correctly look in the 'models' section as per config.json
                threshold = config.get("models", {}).get("violation_consensus_threshold", 0.6)

                # Define which detections actually count as fineable violations
                REPORTABLE_TYPES = ["no_helmet", "no_seatbelt", "triples", "wrong_direction", "mobile_phone_usage"]
                
                to_process = []
                for v_type_name, count in v_counts.items():
                    # Calculate frequency 
                    if (count / total_samples) >= threshold:
                        # Only put into evidence queue if it's a REAL violation (not metadata like 'make')
                        if v_type_name in REPORTABLE_TYPES:
                            # Find the best crop/conf for this type from the batch
                            best_v_sample = max([v for v in violation_batch if v[0] == v_type_name], key=lambda x: x[2])
                            to_process.append({
                                "type": v_type_name,
                                "best_crop": best_v_sample[1],
                                "conf": best_v_sample[2]
                            })
                            confirmed_violations.append({"violation": v_type_name})
                        else:
                            logging.debug(f"[Metadata] ID:{obj_id} Detected {v_type_name} (Consensus reached but not a violation type)")
                    else:
                        logging.info(f"[Consensus] ID:{obj_id} Suppressing {v_type_name} (Conc: {count}/{total_samples} < {threshold})")
                
                if to_process:
                    if process_evidence:
                        evidence_queue.put((obj_id, event_id, to_process, frame_buffer, best_frame, camera_name))
                    else:
                        logging.info(f"[Evidence] Evidence processing disabled; skipping evidence queue for ID:{obj_id}.")

            # 3. Final Submission via TextProcess (Backgrounded)
            if camera_name in text_processors:
                tp = text_processors[camera_name]
                log.info(f"[OCR Worker] ID:{obj_id} OCR finished ('{best_lp}'). Submitting to background publisher.")
                publish_executor.submit(
                    tp.text_process,
                    best_lp, max_p_conf, best_frame, best_plate_bbox, is_final, 
                    camera_name, v_type, v_bbox, event_id, obj_id
                )
            
            ocr_queue.task_done()
        except Exception as e:
            logging.error(f"OCR Worker error: {e}", exc_info=1)
            time.sleep(1)

def offload_tracks_to_queue(completed_tracks, camera_name, config, zone_polygons=None, sent_ids=None, zone_validation=True):
    dir_cfg = config.get("direction_config", {}).get(camera_name, {"enabled": False})
    for entry in completed_tracks:
        obj_id, img_list, bbox_list, lp_confss, zone_history, is_final, best_full, best_plate_bbox, displacement_vector, v_type, best_v_bbox, violation_batch, frame_buffer, track_len = entry
        
        # Deduplication: If we already sent an event for this ID, check if we should send again
        if sent_ids is not None:
            if obj_id in sent_ids:
                if not is_final: continue # Already triggered live, skip partial updates
                # If final, we might want to skip too if we already sent the 'live' one
                # The user wants 'fire and forget' on transition.
                continue 
            if not is_final:
                sent_ids.add(obj_id) # Mark as triggered live
            else:
                sent_ids.add(obj_id) # Mark as completed
        
        is_valid = (not dir_cfg.get("enabled", False)) or (not zone_validation)
        if dir_cfg.get("enabled"):
            clean_seq = [z for z in zone_history if z in ['A', 'B']]
            if clean_seq:
                mode = dir_cfg.get("mode", "entry")
                is_valid = ('B' in clean_seq and clean_seq[-1] == 'A') if mode == "entry" else ('A' in clean_seq and clean_seq[-1] == 'B')
                
                if not is_valid and zone_polygons and "A" in zone_polygons and "B" in zone_polygons:
                    min_det, min_disp = dir_cfg.get("min_detections", 3), dir_cfg.get("min_displacement", 40)
                    cA, cB = zone_polygons["A"].centroid, zone_polygons["B"].centroid
                    ref_vec = (cA.x - cB.x, cA.y - cB.y) if mode == "entry" else (cB.x - cA.x, cB.y - cA.y)
                    dist = (displacement_vector[0]**2 + displacement_vector[1]**2)**0.5
                    dot_prod = displacement_vector[0] * ref_vec[0] + displacement_vector[1] * ref_vec[1]
                    if len(img_list) >= min_det and dist >= min_disp and dot_prod > 0:
                        is_valid = True
                        log.info(f"[Direction] ID:{obj_id} Validated by movement")

        if is_valid:
            if not ocr_queue.full():
                ocr_queue.put((entry, camera_name))
                log.info(f"[Queue] ID:{obj_id} Track added to OCR queue (Len: {track_len}, Images: {len(img_list)}, Queue Size: {ocr_queue.qsize()})")
            else:
                log.error(f"[Queue Full] ID:{obj_id} DROPPING track! OCR queue capacity ({ocr_queue.maxsize}) reached.")
        else:
            # Only log rejection for final tracks that failed. 
            # Silent ignore for partial buffer flushes of active tracks.
            if is_final:
                # Only log for significant tracks to filter out AI noise/glitches
                if track_len > 5:
                    log.info(f"[Direction] ID:{obj_id} Final rejection - failed direction/zone validation.")

def _draw_live_info(image, objects, zone_polygons, config, camera_name, native_res):
    """Enhanced live frame visualizer with proper resolution scaling"""
    h, w = image.shape[:2]
    nw, nh = native_res
    sx, sy = w / max(nw, 1), h / max(nh, 1) # Scaling factors
    
    overlay = image.copy()
    
    # 1. Draw Zones (A/B) from config - uses relative coords for proper scaling
    dir_cfg = config.get("direction_config", {}).get(camera_name, {})
    for name in ["A", "B"]:
        rel_key = f"zone_{name.lower()}"
        if rel_key in dir_cfg:
            rel_pts = dir_cfg[rel_key]
            # Scale relative coordinates to current image resolution
            pts = np.array([(int(p[0]*w), int(p[1]*h)) for p in rel_pts], np.int32).reshape((-1, 1, 2))
            color = (0, 255, 0) if name == "A" else (0, 0, 255)
            
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(image, [pts], True, color, 3)
            # Label at the first point of the polygon
            if len(pts) > 0:
                cv2.putText(image, f"ZONE {name}", tuple(pts[0][0]), cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)

    # 2. Blend zones
    cv2.addWeighted(overlay, 0.2, image, 0.8, 0, image)

    # 3. Draw ROI (car_in) - already using relative coordinates so it scales natively
    roi_rel = config.get("car_in_relative", {}).get(camera_name, [])
    if roi_rel:
        roi_pts = np.array([(int(p[0]*w), int(p[1]*h)) for p in roi_rel], np.int32).reshape((-1, 1, 2))
        cv2.polylines(image, [roi_pts], True, (255, 255, 255), 2)

    # 4. Draw Active Vehicles
    for obj in [o for o in objects if not o.has_ended]:
        if not obj.bboxes: continue
        bbox = obj.bboxes[-1]
        # Scale bbox to display resolution
        x1, y1 = int(bbox[0][0] * sx), int(bbox[0][1] * sy)
        x2, y2 = int(bbox[1][0] * sx), int(bbox[1][1] * sy)
        
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 3)
        lbl = f"TRACKER ID: {obj.obj_id}"
        if obj.zone_history:
            lbl += f" [{' -> '.join(obj.zone_history[-2:])}]"
        
        # Label background
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(image, (x1, y1 - th - 10), (x1 + tw, y1), (0, 255, 255), -1)
        cv2.putText(image, lbl, (x1, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

def process_camera(camera_name, config, labels, ocr_net, v_net, cap):
    args = SimpleNamespace(camera_name=camera_name)
    logger = setup_perfect_logging(config, camera_name)
    log_context.camera_name = camera_name # Set thread context for logging
    process_violation = config.get("process_violation", True)

    # FPS Limiter setup
    target_fps = config.get("camera_fps_limit", 25)
    frame_duration = 1.0 / target_fps
    last_frame_time = time.time()
    sent_ids = set() # Track IDs triggered for this camera session

    # FPS Monitoring setup
    fps_start_time = time.time()
    fps_frame_count = 0

    logger.info(f"Starting camera thread: {camera_name}")
    
    # Init MQTT & TextProcessor
    MQTT = {'host':"", "port":"", "username":"", "password":"", "topic":"", "serial_id":""}
    # (Abbreviated MQTT fetch logic for brevity - assuming standard config for now)
    app_type = config['application_type'].get(camera_name, 'normal')
    if app_type == 'normal' and config['mqtt']['status']:
        MQTT.update(config['mqtt'])
        MQTT['serial_id'] = config['mqtt']['serial_ids'].get(camera_name, "")
    # 1. Initialize ITMS Models via Singleton
    container = ModelContainer()
    ocr_net, v_net, car_net, bike_net = container.load_models(
        config['models']['ocr_model'], config['models']['vehicle_model'],
        config['models']['car_violation_model'], config['models']['bike_violation_model'],
        device=config.get('device', 'auto')
    )
    
    # 2. Support Workers are now shared and started in camera_main
    # (Removed t_ocr and t_evid local starts)

    text_processors[camera_name] = TextProcess(config, camera_name, MQTT, violation_results=violation_results)

    # If evidence/violations are disabled, avoid buffering per-frame evidence clips (saves CPU/RAM).
    snapshot_cfg = dict(config.get("snapshot_config", {}) or {})
    if not (config.get("process_evidence", True) and config.get("process_violation", True)):
        snapshot_cfg["buffer_frames"] = False

    tracker = VehicleTracker(
        iou_threshold=config.get("IOU_THRESHOLD", 0.3),
        max_age=config.get("TRACKER_MAX_AGE", 15), 
        max_batch_size=config.get("max_plate_batch_size", 40),
        distance_threshold=config.get("DISTANCE_THRESHOLD", 2000), 
        distance_scale_factor=config.get("DISTANCE_SCALE_FACTOR", 2.0),
        snapshot_config=snapshot_cfg
    )
    
    # Scaling optimization (Default to 1280x720 for load reduction)
    w_scale = config.get("stream_width", 1280)
    h_scale = config.get("stream_height", 720)
    
    # Init Frame Skip (Target ~5-8 FPS AI processing)
    frame_count = 0
    skip_interval = config.get("camera_fps", 3) # Process every Nth frame

    resolution_detected = False
    poly_res = (1920, 1080) # Default
    zone_polygons = {}
    roi_polygon = None  # Main processing ROI (car_in_relative / car_in)

    fail_count = 0
    while True:
        try:
            ret, frame = cap.read()
            if not ret or frame is None:
                logger.warning(f"No frame from camera {camera_name}. Retrying ({fail_count+1}/5)...")
                sleep(1)
                fail_count += 1
                if fail_count >= 5: # Faster recovery
                    logger.warning(f"Reconnecting {camera_name} due to inactivity...")
                    if hasattr(cap, 'restart'):
                        cap.restart()
                    else:
                        cap.release()
                        cap = _open_camera_stream(config, camera_name)
                    fail_count = 0
                continue
            
            # --- Update Registry (Periodic FPS reporting) ---
            fps_frame_count += 1
            if time.time() - fps_start_time >= 3.0:
                current_fps = fps_frame_count / (time.time() - fps_start_time)
                camera_registry.update(camera_name, config["camera_url"][camera_name], current_fps)
                fps_frame_count = 0
                fps_start_time = time.time()
            
            # FPS Limiter logic (Wall clock sync)
            now = time.time()
            elapsed = now - last_frame_time
            if elapsed < frame_duration:
                time.sleep(frame_duration - elapsed)
            last_frame_time = time.time()
            
            fail_count = 0
            frame_count += 1
            image = frame.copy() # Essential for FFmpegRTSPReader and multiple threads
            h, w = image.shape[:2]

            # Lazy Initialize Polygons with actual resolution
            if not resolution_detected:
                dir_cfg = config.get("direction_config", {}).get(camera_name, {})
                if dir_cfg.get("method") == "zone_transition":
                    if "zone_a" in dir_cfg:
                        zone_polygons["A"] = Polygon([(int(p[0]*w), int(p[1]*h)) for p in dir_cfg["zone_a"]])
                    if "zone_b" in dir_cfg:
                        zone_polygons["B"] = Polygon([(int(p[0]*w), int(p[1]*h)) for p in dir_cfg["zone_b"]])

                # Primary ROI polygon for vehicle processing.
                # Prefer relative ROI (scales with resolution), fallback to legacy absolute string ROI.
                roi_rel = config.get("car_in_relative", {}).get(camera_name, [])
                if roi_rel:
                    roi_polygon = Polygon([(int(p[0] * w), int(p[1] * h)) for p in roi_rel])
                elif config.get("car_in", {}).get(camera_name):
                    try:
                        roi_polygon = Polygon(eval(config["car_in"][camera_name]))
                    except Exception:
                        roi_polygon = None

                resolution_detected = True
                poly_res = (w, h)
                log.info(f"[{camera_name}] Thread running at {w}x{h}")

            # --- PROCESS EVERY N-TH FRAME FOR LOAD REDUCTION ---
            if frame_count % (skip_interval + 1) == 0:
                with torch.no_grad():
                    # 1. Broad Vehicle Detection
                    v_thresh = config["models"].get("vehicle_threshold", 0.4)
                    v_results = v_net(image, conf=v_thresh, verbose=False)
                    v_list, v_conf, v_list_ids = [], [], []
                    
                    if len(v_results[0].boxes) > 0:
                        log.debug(f"[{camera_name}] Detected {len(v_results[0].boxes)} vehicles in frame {frame_count}")

                    # 2. Nested Detection (Plate & Violations)
                    p_list, p_conf = [], []
                    all_violations = [] if process_violation else None # List of lists (one per vehicle)
                    
                    if v_results and len(v_results[0].boxes) > 0:
                        for box in v_results[0].boxes:
                            cls = int(box.cls[0])
                            if cls not in [2, 3, 5, 7]: continue # car, motorcycle, bus, truck
                            
                            conf = float(box.conf[0])
                            xyxy = box.xyxy[0].cpu().numpy()

                            # --- STRICT VEHICLE ROI FILTER ---
                            # Only process vehicles whose centroid is inside the configured ROI.
                            # This is independent of direction/zone validation.
                            if roi_polygon is not None:
                                cx, cy = (xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2
                                if not roi_polygon.contains(Point(cx, cy)):
                                    continue
                            # ---------------------------------
                            
                            v_bbox = [(xyxy[0], xyxy[1]), (xyxy[2], xyxy[3])]
                            v_list.append(v_bbox)
                            v_conf.append(conf)
                            v_list_ids.append(cls)
                            
                            # CROP and run sub-model
                            # Apply Padding before sub-model inference to ensure driver/rider visibility
                            pad_cfg = config.get("crop_padding", {})
                            pt = pad_cfg.get("pad_top", 30)
                            pb = pad_cfg.get("pad_bottom", 30)
                            pl = pad_cfg.get("pad_left", 30)
                            pr = pad_cfg.get("pad_right", 30)
                            
                            if cls == 3: # motorcycle
                                pt = pad_cfg.get("motorcycle_pad_top", 300)
                            
                            x1, y1, x2, y2 = map(int, xyxy)
                            # Padded coordinates
                            px1, py1 = max(0, x1 - pl), max(0, y1 - pt)
                            px2, py2 = min(w, x2 + pr), min(h, y2 + pb)
                            
                            v_crop = image[py1:py2, px1:px2].copy()
                            if v_crop.size == 0: 
                                p_list.append(None); p_conf.append(0)
                                if process_violation:
                                    all_violations.append([])
                                continue
                            
                            sub_model = bike_net if cls == 3 else car_net
                            veh_type = "motorcycle" if cls == 3 else "car"
                            
                            # Define class maps based on model type
                            if veh_type == "motorcycle":
                                # Bike Model: 0:plate, 1:helmet, 2:no_helmet, 3:mobile_phone_usage
                                class_map = {0: "plate", 1: "helmet", 2: "no_helmet", 3: "mobile_phone_usage"}
                            else:
                                # Car Model: 0:plate, 1:seatbelt, 2:no_seatbelt, 3:mobile_phone_usage, 4:drinking, 5:make
                                class_map = {0: "plate", 1: "seatbelt", 2: "no_seatbelt", 3: "mobile_phone_usage", 4: "drinking", 5: "make"}
                            
                            sub_thresh = config.get("models", {}).get("violation_threshold", 0.4)
                            min_plate_thresh = config.get("snapshot_config", {}).get("min_plate_confidence", 0.2)

                            # Run the sub-model ONCE per vehicle crop.
                            # Use a low threshold to not miss plate class (0), then apply class-specific thresholds below.
                            results = sub_model(v_crop, conf=0.1, verbose=False)
                            if cls == 3:  # motorcycle debug
                                logging.debug(
                                    f"[Bike-Debug] Crop Shape: {v_crop.shape}, Detections: {len(results[0].boxes) if results else 0}"
                                )
                            
                            current_v_viols = []
                            best_p_in_crop = None
                            best_p_conf_in_crop = 0
                            
                            if results and len(results[0].boxes) > 0:
                                plate_found_in_crop = False
                                for s_box in results[0].boxes:
                                    s_cls = int(s_box.cls[0])
                                    s_conf = float(s_box.conf[0])
                                    s_xyxy = s_box.xyxy[0].cpu().numpy()
                                    
                                    # Translate crop label for class mapping
                                    v_type_name = class_map.get(s_cls, f"cls_{s_cls}")
                                    
                                    if s_cls == 0: # Integrated Plate detection
                                        plate_found_in_crop = True
                                        # Use plate-specific threshold
                                        if s_conf >= min_plate_thresh and s_conf > best_p_conf_in_crop:
                                            # Translate crop coords to absolute (full frame)
                                            ax1, ay1 = px1 + s_xyxy[0], py1 + s_xyxy[1]
                                            ax2, ay2 = px1 + s_xyxy[2], py1 + s_xyxy[3]
                                            best_p_in_crop = [(ax1, ay1), (ax2, ay2)]
                                            best_p_conf_in_crop = s_conf
                                    elif process_violation and v_type_name in class_map.values():
                                        # Use violation-specific threshold
                                        if s_conf >= sub_thresh:
                                            # Store the CLEAN padded crop as evidence
                                            current_v_viols.append((v_type_name, v_crop, s_conf))
                                
                                if not plate_found_in_crop:
                                    logging.debug(f"[Plate-Debug] No plate (cls 0) found in {veh_type} crop.")
                            
                            p_list.append(best_p_in_crop)
                            p_conf.append(best_p_conf_in_crop)
                            if process_violation:
                                all_violations.append(current_v_viols)
                    
                    # 3. Update Tracker
                    dir_mode = config.get("direction_config", {}).get(camera_name, {}).get("mode", "entry")
                    zone_val = config.get("zone_validation", True)
                    completed_tracks = tracker.update(
                        v_list, v_conf, v_list_ids, image, 
                        plate_detections=p_list, 
                        plate_confidences=p_conf,
                        violations=all_violations,
                        zone_polygons=zone_polygons,
                        direction_mode=dir_mode,
                        zone_validation=zone_val
                    )
                
                if completed_tracks:
                    offload_tracks_to_queue(completed_tracks, camera_name, config, zone_polygons=zone_polygons, sent_ids=sent_ids, zone_validation=zone_val)
                    
                # Periodic cleanup of sent_ids for long-term scalability (keep last 2000 IDs)
                if len(sent_ids) > 5000:
                    current_max = tracker.next_id
                    to_keep = {vid for vid in sent_ids if vid > current_max - 2000}
                    sent_ids.clear()
                    sent_ids.update(to_keep)

            if config.get("draw_inference"):
                _draw_live_info(image, tracker.objects, zone_polygons, config, camera_name, poly_res)
            
            # --- DISPLAY UPDATE (Thread Safe) ---
            if config.get("show_video"):
                with display_lock:
                    display_frames[camera_name] = image  # Push annotated frame to main thread
                    
        except Exception as e:
            logger.error(f"Thread {camera_name} error: {e}", exc_info=1)
            sleep(2)

def license_watchdog():
    """Background thread to verify license once every 24 hours."""
    while True:
        time.sleep(86400) # 1 day
        try:
            verify_license()
            log.info("[System] Periodic license check: PASSED")
        except LicenseError as e:
            log.error(f"[System] Periodic license check: FAILED - {e}. Application will shut down.")
            os._exit(1)
        except Exception as e:
            log.error(f"[System] License watchdog error: {e}")

def camera_main():
    # -----------------------------
    # License Verification (Startup)
    # -----------------------------
    try:
        license_payload = verify_license()
        # print(f"License Verified. Registered to: {license_payload.get('user', 'Unknown')}")
    except LicenseError as e:
        print(f"\n[CRITICAL] LICENSE ERROR: {e}")
        print("Application startup aborted.\n")
        return
    except Exception as e:
        print(f"\n[CRITICAL] Unexpected during license check: {e}")
        return

    # Start 24-hour Watchdog
    Thread(target=license_watchdog, daemon=True).start()

    args = parse_args()
    with open(args.config_file) as f: config = json.load(f)
    
    # Dynamically set queue sizes from config
    ocr_queue.maxsize = config.get("OCR_QUEUE_MAXSIZE", 500)
    evidence_queue.maxsize = config.get("EVIDENCE_QUEUE_MAXSIZE", 1000)
    
    # Global logger init for main process
    # If running a specific camera, make it the root logger for this process
    main_log_name = args.camera_name if args.camera_name else "System"
    setup_perfect_logging(config, main_log_name)
    # Singleton Model Loading (VRAM Optimized)
    container = ModelContainer()
    ocr_model, vehicle_model, car_model, bike_model = container.load_models(
        config['models']['ocr_model'],
        config['models']['vehicle_model'],
        config['models']['car_violation_model'],
        config['models']['bike_violation_model'],
        device=config.get('device', 'auto')
    )
    labels = config.get("labels", "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ")
    
    # Launch Camera Threads
    if args.camera_name:
        cameras = [args.camera_name]
    else:
        enabled = config.get("enabled_cameras")
        if enabled:
            cameras = [c for c in enabled if c in config["camera_url"]]
        else:
            cameras = list(config["camera_url"].keys())
    # Start Shared Support Workers
    enabled_cams = cameras
    worker_count = max(2, min(8, len(enabled_cams) // 4)) 
    log.info(f"Starting {worker_count} shared OCR/Evidence workers for {len(enabled_cams)} cameras...")
    process_evidence = config.get("process_evidence", True)
    process_violation = config.get("process_violation", True)
    
    for i in range(worker_count): 
        Thread(target=ocr_worker, args=(config, labels, ocr_model), daemon=True).start()
        if process_evidence and process_violation:
            Thread(target=evidence_worker, args=(config,), daemon=True).start()

    # Start Status API
    log.info("[System] Starting Status API on port 8000...")
    Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000, log_level="error"), daemon=True).start()

    # Pre-open Streams in Main Thread (Resolves QObject/Timer threading errors)
    threads = []
    for cam in cameras:
        log.info(f"Opening stream for {cam}...")
        cap = _open_camera_stream(config, cam)
        t = Thread(target=process_camera, args=(cam, config, labels, ocr_model, vehicle_model, cap), daemon=True)
        t.start()
        threads.append(t)
    
    # --- MAIN THREAD DISPLAY LOOP ---
    initialized_windows = set()
    try:
        if config.get("show_video"):
            log.info("Starting Main Display Loop...")
            while True:
                current_frames = {}
                with display_lock:
                    current_frames = {k: v for k, v in display_frames.items()}
                
                for cam_name, frame_to_show in current_frames.items():
                    if cam_name not in initialized_windows:
                        cv2.namedWindow(cam_name, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(cam_name, 1280, 720)
                        initialized_windows.add(cam_name)
                    
                    cv2.imshow(cam_name, frame_to_show)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    log.info("'q' pressed. Shutting down...")
                    break
                sleep(0.01)
        else:
            while True: sleep(1)
    except KeyboardInterrupt:
        log.info("Shutdown requested.")
    finally:
        cv2.destroyAllWindows()
        os._exit(0)

if __name__ == '__main__':
    camera_main()
