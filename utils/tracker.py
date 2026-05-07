import numpy as np
import time
import logging as log
import cv2  # Missing import for resizing
from shapely.geometry import Point
from shapely.prepared import prep

logging = log.getLogger(__name__)

def get_centroid(bbox):
    """(x1, y1), (x2, y2) -> (cx, cy)"""
    return ((bbox[0][0] + bbox[1][0]) / 2, (bbox[0][1] + bbox[1][1]) / 2)

def get_iou(boxA, boxB):
    xA = max(boxA[0][0], boxB[0][0])
    yA = max(boxA[0][1], boxB[0][1])
    xB = min(boxA[1][0], boxB[1][0])
    yB = min(boxA[1][1], boxB[1][1])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[1][0] - boxA[0][0]) * (boxA[1][1] - boxA[0][1])
    boxBArea = (boxB[1][0] - boxB[0][0]) * (boxB[1][1] - boxB[0][1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou

def nms_by_iou(detections, confidences, classids, iou_threshold):
    """Class-aware NMS for tracker input lists."""
    if not detections:
        return [], [], [], []

    keep = []
    by_class = {}
    for idx, cls_id in enumerate(classids):
        by_class.setdefault(cls_id, []).append(idx)

    for cls_id, indices in by_class.items():
        sorted_indices = sorted(indices, key=lambda i: confidences[i], reverse=True)
        while sorted_indices:
            current = sorted_indices.pop(0)
            keep.append(current)
            remaining = []
            for j in sorted_indices:
                if get_iou(detections[current], detections[j]) < iou_threshold:
                    remaining.append(j)
            sorted_indices = remaining

    keep.sort()
    return (
        [detections[i] for i in keep],
        [confidences[i] for i in keep],
        [classids[i] for i in keep],
        keep
    )

class VehicleObject:
    def __init__(
        self,
        obj_id,
        frame,
        vehicle_bbox,
        conf,
        max_batch_size=50,
        snapshot_config=None,
        plate_bbox=None,
        plate_conf=None,
        violations=None
    ):
        self.obj_id = obj_id
        self.snapshot_config = snapshot_config or {}
        
        # Plate Batching
        self.plate_crops = []
        self.plate_bboxes = []
        self.plate_confidences = []
        
        # Violation Batching
        self.violation_batch = []
        self.frame_buffer = [] 
        self.max_buffer_size = 24 # Reduced from 64 to save RAM 
        self.max_persons_seen = 0 
        self.sub_model_count = 0
        
        self.bboxes = [] 
        self.confs = []  
        self.vehicle_type = "car" 
        self.best_full_frame = frame.copy() if frame is not None else None 
        self.best_conf = -1.0
        self.best_vehicle_conf = -1.0
        self.best_plate_bbox = None 
        self.best_vehicle_bbox = None 
        
        self.last_seen = time.time()
        self.max_batch_size = max_batch_size
        self.is_validated = False
        self.needs_flush = False
        self.has_ended = False
        self.matched_this_cycle = False
        self.detection_updates = 0
        self.zone_history = []
        self.velocity = (0, 0) 
        self.journey_ready = False 
        self.missing_frames = 0
        self.start_centroid = get_centroid(vehicle_bbox)
        self.event_triggered = False # One-shot live trigger flag
        
        # Add the first detection
        self.add_detection(frame, vehicle_bbox, conf, plate_bbox, plate_conf, violations)

    def predict(self):
        if not self.bboxes: return [(0,0),(0,0)]
        last_bbox = self.bboxes[-1]
        (x1, y1), (x2, y2) = last_bbox
        vx, vy = self.velocity
        multiplier = self.missing_frames + 1
        return [(x1 + vx * multiplier, y1 + vy * multiplier), 
                (x2 + vx * multiplier, y2 + vy * multiplier)]

    def get_direction_vector(self):
        if not self.bboxes: return (0, 0)
        curr_centroid = get_centroid(self.bboxes[-1])
        return (curr_centroid[0] - self.start_centroid[0], 
                curr_centroid[1] - self.start_centroid[1])

    def update_zone_history(self, zone_name):
        if not self.zone_history or self.zone_history[-1] != zone_name:
            self.zone_history.append(zone_name)
            logging.debug(f"[Tracker] ID:{self.obj_id} entered Zone {zone_name}")

    def add_detection(self, frame, vehicle_bbox, conf, plate_bbox=None, plate_conf=None, violations=None):
        # Safety: frame can be None during reconnect edge cases.
        # We still keep geometry/association state, but skip any image-based work.
        frame_ok = frame is not None and hasattr(frame, "shape")

        # Light smoothing to reduce bbox jitter and improve assignment stability.
        if self.bboxes:
            prev = self.bboxes[-1]
            alpha = 0.65
            vehicle_bbox = [
                (
                    alpha * vehicle_bbox[0][0] + (1.0 - alpha) * prev[0][0],
                    alpha * vehicle_bbox[0][1] + (1.0 - alpha) * prev[0][1]
                ),
                (
                    alpha * vehicle_bbox[1][0] + (1.0 - alpha) * prev[1][0],
                    alpha * vehicle_bbox[1][1] + (1.0 - alpha) * prev[1][1]
                )
            ]

        self.bboxes.append(vehicle_bbox)
        self.confs.append(conf)

        # Prevent unbounded growth for long-lived tracks.
        max_hist = int(self.snapshot_config.get("bbox_history", 50) or 50)
        if max_hist > 0:
            if len(self.bboxes) > max_hist:
                self.bboxes.pop(0)
            if len(self.confs) > max_hist:
                self.confs.pop(0)

        self.last_seen = time.time()
        self.detection_updates += 1
        self.missing_frames = 0

        # Ensure we always have a usable vehicle bbox for downstream cropping,
        # even if no "best snapshot" selection has happened yet.
        if self.best_vehicle_bbox is None:
            self.best_vehicle_bbox = vehicle_bbox
        
        # Update Velocity
        if len(self.bboxes) >= 2:
            c_prev = get_centroid(self.bboxes[-2])
            c_now = get_centroid(self.bboxes[-1])
            vx_new, vy_new = c_now[0] - c_prev[0], c_now[1] - c_prev[1]
            # Prefer smoother prediction (more weight to prior velocity).
            self.velocity = (
                0.3 * vx_new + 0.7 * self.velocity[0],
                0.3 * vy_new + 0.7 * self.velocity[1],
            )

        # Plate Processing
        if frame_ok and plate_bbox is not None:
            try:
                fh, fw = frame.shape[:2]
                px1, py1 = max(0, int(plate_bbox[0][0])-10), max(0, int(plate_bbox[0][1])-10)
                px2, py2 = min(fw, int(plate_bbox[1][0])+10), min(fh, int(plate_bbox[1][1])+10)
                if px2 > px1 and py2 > py1:
                    p_crop = frame[py1:py2, px1:px2].copy()
                    if len(self.plate_crops) < self.max_batch_size:
                        self.plate_crops.append(p_crop)
                        self.plate_bboxes.append(plate_bbox)
                        self.plate_confidences.append(plate_conf)
                    
                    # Selection logic based on snapshot_config
                    min_p_conf = self.snapshot_config.get("min_plate_confidence", 0.0)
                    # Avoid excessive frame copies for tiny confidence noise.
                    min_delta = float(self.snapshot_config.get("snapshot_min_conf_delta", 0.02) or 0.0)
                    if plate_conf >= min_p_conf and plate_conf > (self.best_conf + min_delta):
                        self.best_conf = plate_conf
                        self.best_full_frame = frame.copy()
                        self.best_plate_bbox = plate_bbox
                        self.best_vehicle_bbox = vehicle_bbox
            except Exception as e:
                logging.error(f"Plate processing error: {e}")

        # Fallback for oversight if no plate is detected but allowed
        if frame_ok and self.best_full_frame is None and self.snapshot_config.get("allow_no_plate_oversight", False):
            min_v_conf = self.snapshot_config.get("min_vehicle_confidence", 0.0)
            if conf >= min_v_conf and conf > self.best_vehicle_conf:
                self.best_vehicle_conf = conf
                self.best_full_frame = frame.copy()
                self.best_vehicle_bbox = vehicle_bbox

        # Violation Processing
        if violations is not None:
            self.sub_model_count += 1
            if violations:
                f_persons = 0
                for v_t, v_c, v_cf in violations:
                    if v_t in ["helmet", "no_helmet"]: f_persons += 1
                    if len(self.violation_batch) < 30:
                        self.violation_batch.append((v_t, v_c, v_cf))
                if self.vehicle_type == "motorcycle":
                    self.max_persons_seen = max(self.max_persons_seen, f_persons)

        # Evidence buffering (can be disabled for multi-camera throughput).
        if frame_ok and self.snapshot_config.get("buffer_frames", True):
            # Memory Optimization: Buffer downsampled frames for evidence
            if len(self.frame_buffer) >= self.max_buffer_size:
                self.frame_buffer.pop(0)

            # Resize to 640x360 to save RAM (reduces raw frame from 25MB to 0.7MB)
            h, w = frame.shape[:2]
            target_h = 360
            target_w = int(w * (target_h / h))
            downsampled = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
            self.frame_buffer.append(downsampled)
        
        if len(self.plate_crops) >= self.max_batch_size:
            self.needs_flush = True

class VehicleTracker:
    CATEGORY_MAP = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    def __init__(self, iou_threshold=0.3, max_age=15, max_batch_size=40, distance_threshold=2000, distance_scale_factor=2.0, snapshot_config=None):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.max_batch_size = max_batch_size
        self.objects = []
        self.next_id = 0
        self.frame_count = 0
        self.distance_threshold = distance_threshold
        self.distance_scale_factor = distance_scale_factor
        self.snapshot_config = snapshot_config or {}

    def update(self, v_detections, v_confidences, v_classids, frame, plate_detections=None, plate_confidences=None, violations=None, zone_polygons=None, direction_mode="entry", zone_validation=True):
        self.frame_count += 1

        # Reset match flags at start of frame to avoid any stale state.
        for obj in self.objects:
            obj.matched_this_cycle = False

        # 0.5 Class-aware NMS to remove duplicate detections before association.
        nms_iou = self.snapshot_config.get("tracker_nms_iou", 0.6)
        v_detections, v_confidences, v_classids, kept = nms_by_iou(
            v_detections, v_confidences, v_classids, nms_iou
        )
        if plate_detections:
            plate_detections = [plate_detections[i] for i in kept]
        if plate_confidences:
            plate_confidences = [plate_confidences[i] for i in kept]
        if violations and isinstance(violations, list):
            violations = [violations[i] for i in kept]
        
        # 0. Associate Plates/Violations to Vehicles (Spatial Match)
        v_to_plate = {}
        v_to_viol = {} # {det_idx: [(type, crop, conf), ...]}
        
        if v_detections:
            # Plates
            if plate_detections:
                for p_idx, p_det in enumerate(plate_detections):
                    if p_det is None: continue
                    pcx, pcy = (p_det[0][0] + p_det[1][0])/2, (p_det[0][1] + p_det[1][1])/2
                    for v_idx, v_det in enumerate(v_detections):
                        if v_det[0][0] <= pcx <= v_det[1][0] and v_det[0][1] <= pcy <= v_det[1][1]:
                            v_to_plate[v_idx] = (p_det, plate_confidences[p_idx])
                            break
            # Violations
            if violations and isinstance(violations, list):
                for v_idx, viols in enumerate(violations):
                    v_to_viol[v_idx] = viols

        active_objects = [o for o in self.objects if not o.has_ended]

        prepared_zones = None
        if zone_polygons:
            # Prepared geometry speeds up repeated contains() checks.
            prepared_zones = {z_n: prep(poly) for z_n, poly in zone_polygons.items()}
        
        # 1. New Detections into Tracker
        if not active_objects:
            for i, det in enumerate(v_detections):
                p_data = v_to_plate.get(i, (None, None))
                new_obj = VehicleObject(
                    self.next_id, frame, det, v_confidences[i], self.max_batch_size,
                    snapshot_config=self.snapshot_config, plate_bbox=p_data[0], plate_conf=p_data[1],
                    violations=v_to_viol.get(i)
                )
                new_obj.vehicle_type = self.CATEGORY_MAP.get(v_classids[i], "car")
                self.objects.append(new_obj)
                self.next_id += 1
            return []

        # 2. Assignment logic (Greedy)
        det_centroids = [get_centroid(d) for d in v_detections]
        costs = []
        for obj_idx, obj in enumerate(active_objects):
            predicted = obj.predict()
            p_center = get_centroid(predicted)
            limit = (obj.bboxes[-1][1][0] - obj.bboxes[-1][0][0]) * self.distance_scale_factor
            limit = min(max(limit, 100), self.distance_threshold)
            
            for det_idx, det in enumerate(v_detections):
                iou = get_iou(predicted, det)
                if iou > self.iou_threshold:
                    costs.append((1.0 - iou, obj_idx, det_idx))
                else:
                    # Only compute Euclidean distance if IOU gating failed.
                    dcx, dcy = det_centroids[det_idx]
                    dx = p_center[0] - dcx
                    dy = p_center[1] - dcy
                    dist = (dx * dx + dy * dy) ** 0.5
                    if dist < limit:
                        costs.append((1.1 + (dist / limit), obj_idx, det_idx))

        costs.sort(key=lambda x: x[0])
        matched_objs, matched_dets = set(), set()
        for _, o_idx, d_idx in costs:
            if o_idx in matched_objs or d_idx in matched_dets: continue
            obj = active_objects[o_idx]
            p_data = v_to_plate.get(d_idx, (None, None))
            obj.add_detection(frame, v_detections[d_idx], v_confidences[d_idx], p_data[0], p_data[1], violations=v_to_viol.get(d_idx))
            obj.matched_this_cycle = True
            
            if prepared_zones:
                cx, cy = det_centroids[d_idx]
                pt = Point(cx, cy)
                for z_n, ppoly in prepared_zones.items():
                    if ppoly.contains(pt):
                        obj.update_zone_history(z_n)
                        
                        # Live Trigger Logic: Check for transition
                        if not obj.event_triggered:
                            if not zone_validation:
                                # ROI-only mode: Trigger as soon as the vehicle is seen in any zone/ROI
                                # We wait for at least 3 detections to avoid glitches
                                if obj.detection_updates >= 3:
                                    obj.event_triggered = True
                                    obj.needs_flush = True
                                    log.info(f"[Live-Trigger] ID:{obj.obj_id} ROI-only trigger (No zone validation).")
                            else:
                                clean_seq = [z for z in obj.zone_history if z in ['A', 'B']]
                                if len(clean_seq) >= 2:
                                    is_triggered = False
                                    if direction_mode == "entry":
                                        is_triggered = (clean_seq[-2:] == ['B', 'A'])
                                    else: # exit
                                        is_triggered = (clean_seq[-2:] == ['A', 'B'])
                                    
                                    if is_triggered:
                                        obj.event_triggered = True
                                        obj.needs_flush = True
                                        log.info(f"[Live-Trigger] ID:{obj.obj_id} Valid transition detected ({clean_seq}). Flashing track data.")
                        break
            matched_objs.add(o_idx); matched_dets.add(d_idx)

        # 3. New Objects
        for i, det in enumerate(v_detections):
            if i not in matched_dets:
                p_data = v_to_plate.get(i, (None, None))
                new_obj = VehicleObject(
                    self.next_id, frame, det, v_confidences[i], self.max_batch_size,
                    snapshot_config=self.snapshot_config, plate_bbox=p_data[0], plate_conf=p_data[1],
                    violations=v_to_viol.get(i)
                )
                new_obj.vehicle_type = self.CATEGORY_MAP.get(v_classids[i], "car")
                # Prevent a just-created object from being aged in the same cycle.
                new_obj.matched_this_cycle = True
                self.objects.append(new_obj)
                self.next_id += 1

        # 4. Cleanup and Output
        completed = []
        remaining = []
        for obj in self.objects:
            if not obj.matched_this_cycle:
                obj.missing_frames += 1
                if obj.missing_frames >= self.max_age: obj.has_ended = True
            
            if obj.has_ended or obj.needs_flush:
                # Add Triples violation if count is persistent
                if obj.max_persons_seen > 2:
                    # We add a virtual violation for triples
                    obj.violation_batch.append(("triples", None, 0.95))

                # Build final 14-item tuple explicitly
                track_data = (
                    obj.obj_id,                 # 0
                    obj.plate_crops.copy(),      # 1
                    obj.plate_bboxes.copy(),     # 2
                    obj.plate_confidences.copy(),# 3
                    obj.zone_history.copy(),     # 4
                    obj.has_ended,              # 5
                    obj.best_full_frame,        # 6
                    obj.best_plate_bbox,        # 7
                    obj.get_direction_vector(), # 8
                    obj.vehicle_type,           # 9
                    (obj.best_vehicle_bbox if obj.best_vehicle_bbox is not None else (obj.bboxes[-1] if obj.bboxes else None)),  # 10
                    obj.violation_batch.copy(),  # 11
                    obj.frame_buffer.copy(),     # 12
                    obj.sub_model_count         # 13 (Number of frames we ran sub-model)
                )
                completed.append(track_data)
                if obj.needs_flush:
                    obj.plate_crops, obj.plate_bboxes, obj.plate_confidences, obj.violation_batch = [], [], [], []
                    obj.frame_buffer = [] # Clear video buffer after offloading to save RAM
                    obj.needs_flush = False
            
            if not obj.has_ended: remaining.append(obj)
        
        self.objects = remaining
        return completed
