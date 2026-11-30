import os
import time
import socket
import select
import struct
import traceback
import threading
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

# Prevent ARM64 static TLS (libgomp) allocation errors & mkldnn Conv2D crashes
import torch
torch.backends.mkldnn.enabled = False
torch.set_num_threads(4)

import cv2
import numpy as np
from ultralytics import YOLO


# ==================== LIGHTWEIGHT TRACKING DATA STRUCTURES ====================
@dataclass
class Observation:
    xyxy: np.ndarray
    score: float
    label: str
    source_id: str = "cam-0"
    modality: str = "rgb"
    range_m: Optional[float] = None


@dataclass
class Track:
    track_id: int
    xyxy: np.ndarray
    score: float
    label: str
    range_m: Optional[float] = None
    hits: int = 1
    time_since_update: int = 0
    state: str = "tentative"
    vx: float = 0.0
    vy: float = 0.0


class NativeMultiObjectTracker:
    """Self-contained IoU + constant-velocity tracker."""
    def __init__(
        self,
        score_high: float = 0.35,
        iou_high: float = 0.15,
        iou_low: float = 0.10,
        min_hits: int = 1,
        max_age: int = 25,
    ):
        self.score_high = score_high
        self.iou_high = iou_high
        self.iou_low = iou_low
        self.min_hits = min_hits
        self.max_age = max_age
        self.tracks: List[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()

    @staticmethod
    def _compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
        x1 = max(float(box_a[0]), float(box_b[0]))
        y1 = max(float(box_a[1]), float(box_b[1]))
        x2 = min(float(box_a[2]), float(box_b[2]))
        y2 = min(float(box_a[3]), float(box_b[3]))

        inter_w = max(0.0, x2 - x1)
        inter_h = max(0.0, y2 - y1)
        inter_area = inter_w * inter_h
        if inter_area <= 0.0:
            return 0.0

        area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
        area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
        union = area_a + area_b - inter_area
        return inter_area / union if union > 0.0 else 0.0

    def update(self, observations: List[Observation], dt: float = 0.033) -> List[Track]:
        for trk in self.tracks:
            trk.time_since_update += 1
            trk.xyxy = trk.xyxy + np.array([trk.vx * dt, trk.vy * dt, trk.vx * dt, trk.vy * dt], dtype=np.float32)

        high_obs = [o for o in observations if o.score >= self.score_high]
        low_obs = [o for o in observations if o.score < self.score_high]

        unmatched_tracks = list(range(len(self.tracks)))
        unmatched_high = list(range(len(high_obs)))

        matches = []
        if unmatched_tracks and unmatched_high:
            iou_mat = np.zeros((len(unmatched_tracks), len(unmatched_high)), dtype=np.float32)
            for r, t_idx in enumerate(unmatched_tracks):
                for c, o_idx in enumerate(unmatched_high):
                    iou_mat[r, c] = self._compute_iou(self.tracks[t_idx].xyxy, high_obs[o_idx].xyxy)

            while iou_mat.size > 0:
                max_idx = np.unravel_index(np.argmax(iou_mat), iou_mat.shape)
                if iou_mat[max_idx] < self.iou_high:
                    break
                r, c = max_idx
                matches.append((unmatched_tracks[r], high_obs[unmatched_high[c]]))
                iou_mat[r, :] = -1.0
                iou_mat[:, c] = -1.0

        matched_track_ids = {t_idx for t_idx, _ in matches}
        matched_high_obs = {id(obs) for _, obs in matches}
        rem_tracks = [i for i in range(len(self.tracks)) if i not in matched_track_ids]
        rem_high_obs = [o for o in high_obs if id(o) not in matched_high_obs]

        if rem_tracks and low_obs:
            iou_mat = np.zeros((len(rem_tracks), len(low_obs)), dtype=np.float32)
            for r, t_idx in enumerate(rem_tracks):
                for c, obs in enumerate(low_obs):
                    iou_mat[r, c] = self._compute_iou(self.tracks[t_idx].xyxy, obs.xyxy)

            while iou_mat.size > 0:
                max_idx = np.unravel_index(np.argmax(iou_mat), iou_mat.shape)
                if iou_mat[max_idx] < self.iou_low:
                    break
                r, c = max_idx
                matches.append((rem_tracks[r], low_obs[c]))
                iou_mat[r, :] = -1.0
                iou_mat[:, c] = -1.0

        for t_idx, obs in matches:
            trk = self.tracks[t_idx]
            old_cx = 0.5 * (trk.xyxy[0] + trk.xyxy[2])
            old_cy = 0.5 * (trk.xyxy[1] + trk.xyxy[3])
            new_cx = 0.5 * (obs.xyxy[0] + obs.xyxy[2])
            new_cy = 0.5 * (obs.xyxy[1] + obs.xyxy[3])

            trk.vx = 0.7 * trk.vx + 0.3 * ((new_cx - old_cx) / max(dt, 1e-3))
            trk.vy = 0.7 * trk.vy + 0.3 * ((new_cy - old_cy) / max(dt, 1e-3))
            trk.xyxy = obs.xyxy.copy()
            trk.score = obs.score
            trk.label = obs.label
            if obs.range_m is not None:
                trk.range_m = obs.range_m
            trk.hits += 1
            trk.time_since_update = 0
            if trk.hits >= self.min_hits:
                trk.state = "confirmed"

        for obs in rem_high_obs:
            new_trk = Track(
                track_id=self._next_id,
                xyxy=obs.xyxy.copy(),
                score=obs.score,
                label=obs.label,
                range_m=obs.range_m,
                hits=1,
                time_since_update=0,
                state="confirmed" if self.min_hits <= 1 else "tentative",
            )
            self._next_id += 1
            self.tracks.append(new_trk)

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return self.tracks


# ==================== SIYI GIMBAL CONTROLLER ====================
class SIYIGimbalUDP:
    """Sends SIYI A8 Mini gimbal UDP control packets."""
    def __init__(self, ip: str = "192.168.144.25", port: int = 37260):
        self.target = (ip, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0
        self._closed = False

    @staticmethod
    def _crc16(data: bytes) -> int:
        crc = 0
        for byte in data:
            crc ^= byte << 8
            for _ in range(8):
                if crc & 0x8000:
                    crc = ((crc << 1) ^ 0x1021) & 0xFFFF
                else:
                    crc = (crc << 1) & 0xFFFF
        return crc

    def _send_command(self, cmd_id: int, payload: bytes) -> None:
        if self._closed:
            return
        header = struct.pack("<HBHHB", 0x6655, 0x01, len(payload), self.seq, cmd_id)
        raw_packet = header + payload
        packet = raw_packet + struct.pack("<H", self._crc16(raw_packet))
        try:
            self.sock.sendto(packet, self.target)
        except OSError as exc:
            print(f"[Gimbal] UDP send failed to {self.target}: {exc}")
        self.seq = (self.seq + 1) & 0xFFFF

    def send_rotation_speed(self, yaw_rate: int, pitch_rate: int) -> None:
        yaw_rate = max(-100, min(100, int(yaw_rate)))
        pitch_rate = max(-100, min(100, int(pitch_rate)))
        self._send_command(0x07, struct.pack("<bb", yaw_rate, pitch_rate))

    def center(self) -> None:
        self._send_command(0x08, b"\x01")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.sock.close()


# ==================== CAMERA CAPTURE THREAD ====================
class CameraStreamReader:
    """Reads USB/HDMI-UVC, CSI GStreamer, or RTSP video into a latest-frame buffer."""
    def __init__(self, uri: str, width: int = 640, height: int = 480):
        self.uri = str(uri).strip()
        self.cap = None
        self.ret = False
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self.thread = None

        if not self.uri:
            raise ValueError("CAMERA_URI is empty")

        if self.uri.isdigit() or self.uri.startswith("/dev/video"):
            device_index = (
                int(self.uri) if self.uri.isdigit()
                else int(self.uri.rsplit("video", 1)[-1])
            )
            self.cap = cv2.VideoCapture(device_index, cv2.CAP_V4L2)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = cv2.VideoCapture(device_index)

            if self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                self.cap.set(cv2.CAP_PROP_FPS, 30)

        elif "nvarguscamerasrc" in self.uri or "!" in self.uri:
            self.cap = cv2.VideoCapture(self.uri, cv2.CAP_GSTREAMER)

        else:
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
            self.cap = cv2.VideoCapture(self.uri, cv2.CAP_FFMPEG)

        if self.cap is None or not self.cap.isOpened():
            if self.cap is not None:
                self.cap.release()
            self.cap = None
            return

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.running = True
        self.thread = threading.Thread(target=self._reader, name="camera-reader", daemon=True)
        self.thread.start()

    def isOpened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def _reader(self) -> None:
        while self.running:
            try:
                ret, frame = self.cap.read()
            except Exception as exc:
                print(f"[Camera] Frame read exception: {exc}")
                break

            if not ret or frame is None:
                time.sleep(0.02)
                continue

            with self.lock:
                self.frame = frame
                self.ret = True

        with self.lock:
            self.ret = False

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def release(self) -> None:
        self.running = False
        if self.cap is not None:
            self.cap.release()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.cap = None
        self.thread = None


# ==================== JETSON ORIN NX TRACKING ENGINE ====================
class JetsonTrackingEngine:
    def __init__(
        self,
        camera_uri: str = "0",
        weights_path: str = "weights/best.pt",
        udp_port: int = 5602,
        gimbal_ip: str = "192.168.144.25",
        gimbal_port: int = 37260,
    ):
        self.camera_uri = str(camera_uri).strip()
        self.weights_path = str(weights_path)
        self.udp_port = int(udp_port)

        self.conf_thresh = 0.45
        self.iou_thresh = 0.45
        self.last_timestamp = time.monotonic()

        self.stream: Optional[CameraStreamReader] = None
        self.running = False
        self.model: Optional[YOLO] = None
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.use_half = torch.cuda.is_available()

        # Use 320px inference on CPU for 3-4x higher FPS, 640px on GPU
        self.infer_imgsz = 320 if self.device == "cpu" else 640
        self.model_fixed_imgsz: Optional[int] = None

        self.class_names: Dict[int, str] = {}
        self.target_class: str = "ALL"

        self.FRAME_W, self.FRAME_H = 640, 480
        self.CENTER_X = self.FRAME_W // 2
        self.CENTER_Y = self.FRAME_H // 2

        # Anti-oscillation damped PD gimbal controller parameters
        self.gimbal = SIYIGimbalUDP(ip=gimbal_ip, port=gimbal_port)
        self.DEADBAND_OUTER_X = 42
        self.DEADBAND_INNER_X = 24
        self.DEADBAND_OUTER_Y = 34
        self.DEADBAND_INNER_Y = 20
        self.tracking_yaw_active = False
        self.tracking_pitch_active = False

        self.KP_YAW = 0.085
        self.KP_PITCH = 0.075
        self.KD_YAW = 0.025
        self.KD_PITCH = 0.020
        self.MAX_SPEED_YAW = 18
        self.MAX_SPEED_PITCH = 15
        self.MIN_MOTOR_THRESHOLD = 2

        self.filtered_cx = float(self.CENTER_X)
        self.filtered_cy = float(self.CENTER_Y)
        self.prev_error_x = 0.0
        self.prev_error_y = 0.0
        self.has_valid_lock = False
        self.smoothed_yaw_cmd = 0.0
        self.smoothed_pitch_cmd = 0.0
        self.last_sent_yaw = 0
        self.last_sent_pitch = 0

        self.tracker = NativeMultiObjectTracker(
            score_high=0.35,
            iou_high=0.15,
            iou_low=0.10,
            min_hits=1,
            max_age=25,
        )

        self.fps = 0.0
        self.active_tracks: List[Dict[str, Any]] = []
        self.last_frame_bytes: Optional[bytes] = None

        self.incoming_udp_obs: List[Observation] = []
        self._udp_lock = threading.Lock()
        self._udp_thread: Optional[threading.Thread] = None
        self._loop_thread: Optional[threading.Thread] = None
        self._model_lock = threading.Lock()
        self._last_error_print = 0.0

        self.load_model(self.weights_path)

    def get_available_classes(self) -> List[str]:
        with self._model_lock:
            return list(self.class_names.values())

    def set_target_class(self, class_name: Optional[str]) -> None:
        cleaned = (class_name or "ALL").strip()
        with self._model_lock:
            valid_labels = set(self.class_names.values())
            if cleaned.upper() == "ALL" or cleaned not in valid_labels:
                self.target_class = "ALL"
            else:
                self.target_class = cleaned

            self.tracker.reset()
            self.active_tracks = []
            self._reset_gimbal_lock()
        print(f"[Engine] Active target class filter set to: {self.target_class}")

    def _reset_gimbal_lock(self) -> None:
        self.has_valid_lock = False
        self.tracking_yaw_active = False
        self.tracking_pitch_active = False
        self.prev_error_x = 0.0
        self.prev_error_y = 0.0
        self.smoothed_yaw_cmd = 0.0
        self.smoothed_pitch_cmd = 0.0
        if self.last_sent_yaw != 0 or self.last_sent_pitch != 0:
            self.gimbal.send_rotation_speed(0, 0)
            self.last_sent_yaw = 0
            self.last_sent_pitch = 0

    def load_model(self, path: str) -> bool:
        requested_path = Path(path)

        if self.device == "cpu":
            onnx_candidate = requested_path.with_suffix(".onnx")
            if onnx_candidate.is_file():
                if requested_path.suffix.lower() != ".onnx":
                    print(f"[Engine] CPU mode detected; prioritizing ONNX model: {onnx_candidate.name}")
                requested_path = onnx_candidate
            elif not requested_path.is_file():
                pt_candidate = requested_path.with_suffix(".pt")
                if pt_candidate.is_file():
                    print(f"[Engine] {requested_path.name} not found; falling back to {pt_candidate.name}")
                    requested_path = pt_candidate
        else:
            if not requested_path.is_file():
                pt_candidate = requested_path.with_suffix(".pt")
                if pt_candidate.is_file():
                    print(f"[Engine] {requested_path.name} not found; loading {pt_candidate.name}")
                    requested_path = pt_candidate

        if not requested_path.is_file():
            print(f"[Engine] ERROR: Model file not found: {requested_path}")
            return False

        model_path = str(requested_path)
        ext = requested_path.suffix.lower()
        print(f"[Engine] Loading native Ultralytics model: {model_path} on {self.device}")

        try:
            with self._model_lock:
                candidate = YOLO(model_path, task="detect")
                dummy = np.zeros((self.FRAME_H, self.FRAME_W, 3), dtype=np.uint8)

                # Static ONNX exports require their compiled imgsz (e.g. 640);
                # PyTorch .pt models can dynamically use faster imgsz=320 on CPU.
                test_imgsz = 640 if ext == ".onnx" else self.infer_imgsz
                try:
                    if ext == ".onnx":
                        warmup_res = candidate.predict(dummy, imgsz=test_imgsz, device=self.device, verbose=False)
                    elif ext == ".pt":
                        warmup_res = candidate.predict(
                            dummy,
                            imgsz=test_imgsz,
                            device=self.device,
                            half=(self.use_half if self.device != "cpu" else False),
                            verbose=False,
                        )
                    else:
                        warmup_res = candidate.predict(dummy, imgsz=test_imgsz, verbose=False)
                    self.model_fixed_imgsz = test_imgsz
                except Exception:
                    warmup_res = candidate.predict(dummy, imgsz=640, device=self.device, verbose=False)
                    self.model_fixed_imgsz = 640

                raw_names = getattr(candidate, "names", None)
                if not raw_names and warmup_res:
                    raw_names = getattr(warmup_res[0], "names", {})

                if isinstance(raw_names, dict):
                    self.class_names = {int(k): str(v) for k, v in raw_names.items()}
                elif isinstance(raw_names, (list, tuple)):
                    self.class_names = {i: str(v) for i, v in enumerate(raw_names)}
                else:
                    self.class_names = {}

                self.model = candidate
                self.weights_path = model_path
                self.target_class = "ALL"
                self.tracker.reset()
                self.active_tracks = []
                self._reset_gimbal_lock()

            print(f"[Engine] Model ready: {model_path} (imgsz={self.model_fixed_imgsz}) | Classes ({len(self.class_names)})")
            return True

        except Exception as exc:
            print(f"[Engine] Failed to load {model_path}: {exc}")
            traceback.print_exc()
            if ext in {".engine", ".onnx"}:
                pt_candidate = requested_path.with_suffix(".pt")
                if pt_candidate.is_file():
                    print(f"[Engine] Falling back to PyTorch weights: {pt_candidate.name}")
                    return self.load_model(str(pt_candidate))

            with self._model_lock:
                self.model = None
                self.class_names = {}
            return False

    def start_camera(self) -> bool:
        print(f"[Engine] Opening camera: {self.camera_uri}")
        if self.stream is not None:
            self.stream.release()
            self.stream = None

        try:
            self.stream = CameraStreamReader(
                self.camera_uri,
                width=self.FRAME_W,
                height=self.FRAME_H,
            )
        except Exception as exc:
            print(f"[Engine] Camera initialization exception: {exc}")
            self.stream = None
            return False

        if not self.stream.isOpened():
            print(f"[Engine] ERROR: Could not open camera '{self.camera_uri}'.")
            self.stream.release()
            self.stream = None
            return False

        self.running = True
        self.start_udp_listener()
        time.sleep(0.5)
        self.gimbal.center()

        self._loop_thread = threading.Thread(
            target=self._tracking_loop,
            name="tracking-loop",
            daemon=True,
        )
        self._loop_thread.start()
        print("[Engine] Camera & background tracking loop started successfully.")
        return True

    def _tracking_loop(self) -> None:
        while self.running:
            frame_bytes = self._run_single_cycle()
            if frame_bytes is None:
                time.sleep(0.005)

    def process_frame(self) -> Optional[bytes]:
        return self.last_frame_bytes

    def stop_camera(self) -> None:
        self.running = False
        if self._loop_thread is not None and self._loop_thread.is_alive():
            self._loop_thread.join(timeout=2.0)
        self._loop_thread = None

        if self.gimbal is not None:
            try:
                self.gimbal.send_rotation_speed(0, 0)
            except Exception:
                pass
        if self.stream is not None:
            self.stream.release()
            self.stream = None
        if self._udp_thread is not None and self._udp_thread.is_alive():
            self._udp_thread.join(timeout=1.0)
        self._udp_thread = None
        if self.gimbal is not None:
            self.gimbal.close()

    def start_udp_listener(self) -> None:
        if self._udp_thread is not None and self._udp_thread.is_alive():
            return

        def udp_worker():
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("0.0.0.0", self.udp_port))
                sock.setblocking(False)
                print(f"[Engine] Sensor UDP listener active on port {self.udp_port}")
            except OSError as exc:
                print(f"[Engine] UDP bind failed on port {self.udp_port}: {exc}")
                sock.close()
                return

            try:
                while self.running:
                    readable, _, _ = select.select([sock], [], [], 0.5)
                    if not readable:
                        continue
                    try:
                        data, _ = sock.recvfrom(2048)
                        parts = data.decode("utf-8").strip().split(",")
                        if len(parts) < 8:
                            continue
                        x1, y1, x2, y2, score, label, distance, modality = parts[:8]
                        obs = Observation(
                            xyxy=np.array([float(x1), float(y1), float(x2), float(y2)], dtype=np.float32),
                            score=float(score),
                            label=str(label),
                            source_id=f"{modality}-node",
                            modality=str(modality),
                            range_m=float(distance),
                        )
                        with self._udp_lock:
                            self.incoming_udp_obs.append(obs)
                    except (UnicodeDecodeError, ValueError, TypeError):
                        pass
                    except OSError as exc:
                        if self.running:
                            print(f"[Engine] Sensor UDP receive error: {exc}")
            finally:
                sock.close()

        self._udp_thread = threading.Thread(target=udp_worker, name="sensor-udp-listener", daemon=True)
        self._udp_thread.start()

    def _run_single_cycle(self) -> Optional[bytes]:
        if not self.stream or not self.running:
            return None

        ret, frame = self.stream.read()
        if not ret or frame is None:
            return None

        now = time.monotonic()
        dt = max(now - self.last_timestamp, 1e-3)
        self.last_timestamp = now
        start_time = time.perf_counter()

        if frame.shape[1] != self.FRAME_W or frame.shape[0] != self.FRAME_H:
            frame = cv2.resize(frame, (self.FRAME_W, self.FRAME_H))

        observations: List[Observation] = []

        # 1. Native Ultralytics Detection with Class Filtering
        with self._model_lock:
            active_model = self.model
            active_path = self.weights_path.lower()
            selected_class = self.target_class
            class_map = dict(self.class_names)
            run_imgsz = self.model_fixed_imgsz or 640

        target_cls_ids = None
        if selected_class != "ALL":
            matched_ids = [cid for cid, cname in class_map.items() if cname.lower() == selected_class.lower()]
            if matched_ids:
                target_cls_ids = matched_ids

        if active_model is not None:
            try:
                if active_path.endswith(".onnx"):
                    results = active_model.predict(
                        frame,
                        imgsz=run_imgsz,
                        conf=self.conf_thresh,
                        iou=self.iou_thresh,
                        classes=target_cls_ids,
                        max_det=15,
                        device=self.device,
                        verbose=False,
                    )
                elif active_path.endswith(".pt"):
                    results = active_model.predict(
                        frame,
                        imgsz=run_imgsz,
                        conf=self.conf_thresh,
                        iou=self.iou_thresh,
                        classes=target_cls_ids,
                        max_det=15,
                        device=self.device,
                        half=(self.use_half if self.device != "cpu" else False),
                        verbose=False,
                    )
                else:
                    results = active_model.predict(
                        frame,
                        imgsz=run_imgsz,
                        conf=self.conf_thresh,
                        iou=self.iou_thresh,
                        classes=target_cls_ids,
                        max_det=15,
                        verbose=False,
                    )

                if results and results[0].boxes is not None:
                    boxes = results[0].boxes
                    names = results[0].names
                    xyxy_arr = boxes.xyxy.cpu().numpy()
                    conf_arr = boxes.conf.cpu().numpy()
                    cls_arr = boxes.cls.cpu().numpy().astype(int)

                    for box, score, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                        if selected_class != "ALL" and label.lower() != selected_class.lower():
                            continue
                        observations.append(
                            Observation(
                                xyxy=box.astype(np.float32),
                                score=float(score),
                                label=label,
                                source_id="cam-0",
                                modality="rgb",
                            )
                        )
            except Exception as exc:
                if now - self._last_error_print > 5.0:
                    print(f"[Engine] Vision inference error: {exc}")
                    traceback.print_exc()
                    self._last_error_print = now

        # 2. External sensor contacts (UDP)
        with self._udp_lock:
            if self.incoming_udp_obs:
                for obs in self.incoming_udp_obs:
                    if selected_class == "ALL" or obs.label.lower() == selected_class.lower():
                        observations.append(obs)
                self.incoming_udp_obs.clear()

        # 3. Native Multi-Object Tracking
        tracks = self.tracker.update(observations, dt=dt)

        serialized_tracks: List[Dict[str, Any]] = []
        primary_target = None
        max_threat = -1.0

        for track in tracks:
            if track.state != "confirmed" or track.time_since_update > 1:
                continue

            x1, y1, x2, y2 = map(int, track.xyxy)
            cx = (x1 + x2) / 2.0
            # Aim slightly above bounding-box center for humans (upper torso/head)
            cy = y1 + 0.40 * (y2 - y1) if track.label.lower() == "person" else (y1 + y2) / 2.0
            width = abs(x2 - x1)
            height = abs(y2 - y1)
            threat = min(1.0, track.score * 1.05)

            serialized_tracks.append({
                "track_id": track.track_id,
                "object_class": track.label,
                "domain": "air",
                "threat_score": threat,
                "confidence": track.score,
                "state": [cx, cy, width, height],
                "attributes": {
                    "range_m": track.range_m if track.range_m is not None else 180.0
                },
                "provenance": {"spoof_risk": 0.05},
                "contributing_sources": [{"modality": "rgb"}],
            })

            if threat > max_threat:
                max_threat = threat
                primary_target = (cx, cy)

            box_color = (0, int(255 * (1.0 - threat)), int(255 * threat))
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            hud_text = f"#{track.track_id} {track.label} {track.score:.2f}"
            cv2.putText(frame, hud_text, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
            cv2.putText(frame, hud_text, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 1)

        self.active_tracks = serialized_tracks

        # 4. Damped Anti-Oscillation SIYI Gimbal Control (Per-Frame Synced)
        # Scale gain down automatically when frame interval (dt) is slow (< 15 FPS)
        fps_scale = min(1.0, 0.066 / max(dt, 0.033))

        if primary_target is not None:
            raw_cx, raw_cy = primary_target
            if not self.has_valid_lock:
                self.filtered_cx = float(raw_cx)
                self.filtered_cy = float(raw_cy)
                self.prev_error_x = self.filtered_cx - self.CENTER_X
                self.prev_error_y = self.filtered_cy - self.CENTER_Y
                self.has_valid_lock = True
            else:
                self.filtered_cx = 0.60 * self.filtered_cx + 0.40 * float(raw_cx)
                self.filtered_cy = 0.60 * self.filtered_cy + 0.40 * float(raw_cy)

            error_x = self.filtered_cx - self.CENTER_X
            error_y = self.filtered_cy - self.CENTER_Y
            d_err_x = (error_x - self.prev_error_x) / max(dt, 0.033)
            d_err_y = (error_y - self.prev_error_y) / max(dt, 0.033)
            self.prev_error_x = error_x
            self.prev_error_y = error_y

            # Hysteresis deadband to prevent hunting on stationary targets
            if self.tracking_yaw_active:
                if abs(error_x) <= self.DEADBAND_INNER_X:
                    self.tracking_yaw_active = False
            elif abs(error_x) > self.DEADBAND_OUTER_X:
                self.tracking_yaw_active = True

            if self.tracking_pitch_active:
                if abs(error_y) <= self.DEADBAND_INNER_Y:
                    self.tracking_pitch_active = False
            elif abs(error_y) > self.DEADBAND_OUTER_Y:
                self.tracking_pitch_active = True

            if self.tracking_yaw_active:
                pd_yaw = (error_x * self.KP_YAW + d_err_x * self.KD_YAW) * fps_scale
                raw_yaw = float(np.clip(pd_yaw, -self.MAX_SPEED_YAW, self.MAX_SPEED_YAW))
                if abs(raw_yaw) < self.MIN_MOTOR_THRESHOLD:
                    raw_yaw = 0.0
            else:
                raw_yaw = 0.0

            if self.tracking_pitch_active:
                pd_pitch = (-error_y * self.KP_PITCH - d_err_y * self.KD_PITCH) * fps_scale
                raw_pitch = float(np.clip(pd_pitch, -self.MAX_SPEED_PITCH, self.MAX_SPEED_PITCH))
                if abs(raw_pitch) < self.MIN_MOTOR_THRESHOLD:
                    raw_pitch = 0.0
            else:
                raw_pitch = 0.0

            # Fast braking when inside deadband; smooth acceleration outside
            self.smoothed_yaw_cmd = 0.0 if raw_yaw == 0.0 else (0.55 * self.smoothed_yaw_cmd + 0.45 * raw_yaw)
            self.smoothed_pitch_cmd = 0.0 if raw_pitch == 0.0 else (0.55 * self.smoothed_pitch_cmd + 0.45 * raw_pitch)

            cmd_yaw = int(round(self.smoothed_yaw_cmd))
            cmd_pitch = int(round(self.smoothed_pitch_cmd))

            # Always send non-zero tracking commands or a single 0-stop command
            if cmd_yaw != 0 or cmd_pitch != 0 or self.last_sent_yaw != 0 or self.last_sent_pitch != 0:
                self.gimbal.send_rotation_speed(cmd_yaw, cmd_pitch)
                self.last_sent_yaw = cmd_yaw
                self.last_sent_pitch = cmd_pitch

            cv2.circle(frame, (int(self.filtered_cx), int(self.filtered_cy)), 4, (0, 0, 255), -1)
            cv2.line(frame, (self.CENTER_X, self.CENTER_Y), (int(self.filtered_cx), int(self.filtered_cy)), (0, 0, 255), 1)
        else:
            self._reset_gimbal_lock()

        # Deadband lock box + center crosshair
        cv2.rectangle(
            frame,
            (self.CENTER_X - self.DEADBAND_OUTER_X, self.CENTER_Y - self.DEADBAND_OUTER_Y),
            (self.CENTER_X + self.DEADBAND_OUTER_X, self.CENTER_Y + self.DEADBAND_OUTER_Y),
            (80, 180, 180),
            1,
        )
        cv2.line(frame, (self.CENTER_X - 10, self.CENTER_Y), (self.CENTER_X + 10, self.CENTER_Y), (0, 255, 255), 1)
        cv2.line(frame, (self.CENTER_X, self.CENTER_Y - 10), (self.CENTER_X, self.CENTER_Y + 10), (0, 255, 255), 1)

        processing_time = time.perf_counter() - start_time
        self.fps = 0.85 * self.fps + 0.15 * (1.0 / max(processing_time, 1e-4))

        encoded, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if encoded:
            self.last_frame_bytes = buffer.tobytes()

        return self.last_frame_bytes
