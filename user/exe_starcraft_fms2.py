# Copyright © 2026 김진욱 (Jinuk Kim). All rights reserved.

import os
import sys
import math
import time
import signal
import subprocess
import yaml
import threading
import random
import copy
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage

import urllib.request
import numpy as np
import cv2
import mediapipe as mp


import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import String, Int32
from geometry_msgs.msg import Twist, PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from pinky_interfaces.srv import SetLed

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QGroupBox, QGridLayout, QTextEdit, QProgressBar, QFileDialog
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QPointF
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QBrush, QFont

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False


# ==========================================
# 1. FMS 교통 제어 및 게임 밸런스 설정 파라미터
# ==========================================
SAFE_DISTANCE = 0.48       # 로봇 간 최소 안전 거리 (m) - 이 이내로 접근 시 후순위 로봇 일시정지(YIELD)
CC_ZONE_RADIUS = 0.65      # 커맨드 센터 진입 잠금 반경 (m) - 한 번에 1대만 진입 허용(ZONE_WAIT)
MINING_DURATION = 3.0      # 미네랄 1회 채굴 소요 시간 (초)
MINERAL_PER_TRIP = 8       # 1회 왕복 채굴량 (스타크래프트 기준 8)
ENEMY_ARUCO_ID = 42        # 적군 대체 인식용 ArUco 마커 ID

def generate_auto_map_layout(yaml_path='project_map2.yaml'):
    default_cc = {'x': 0.5, 'y': -0.5, 'wait_x': 0.0, 'wait_y': -0.5}
    default_minerals = {
        'M1': {'name': '미네랄 1 (A구역)', 'x': -1.0, 'y':  0.5, 'remain': 40, 'max': 40},
        'M2': {'name': '미네랄 2 (B구역)', 'x': -0.4, 'y':  0.6, 'remain': 40, 'max': 40},
        'M3': {'name': '미네랄 3 (C구역)', 'x': -0.5, 'y': -1.3, 'remain': 40, 'max': 40},
        'M4': {'name': '미네랄 4 (D구역)', 'x': -1.1, 'y': -1.1, 'remain': 40, 'max': 40},
    }
    default_spawns = {
        'scv_1': (0.5, -0.5, 0.0),
        'scv_2': (0.5, -0.85, 0.0),
        'scv_3': (0.5, -0.15, 0.0),
    }

    if not os.path.exists(yaml_path):
        return default_cc, default_minerals, default_spawns

    try:
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        res = data.get('resolution', 0.05)
        origin = data.get('origin', [0.0, 0.0, 0.0])
        img_file = data.get('image', 'project_map2.pgm')
        if not os.path.isabs(img_file):
            img_file = os.path.join(os.path.dirname(yaml_path), img_file)

        img = cv2.imread(img_file, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return default_cc, default_minerals, default_spawns

        h, w = img.shape
        free_mask = (img >= 250).astype(np.uint8)
        dist_map = cv2.distanceTransform(free_mask, cv2.DIST_L2, 5) * res

        def px_to_world(px, py):
            wx = origin[0] + px * res
            wy = origin[1] + (h - py) * res
            return round(float(wx), 3), round(float(wy), 3)

        _, _, _, max_loc = cv2.minMaxLoc(dist_map)
        cc_x, cc_y = px_to_world(max_loc[0], max_loc[1])
        cc = {'x': cc_x, 'y': cc_y, 'wait_x': cc_x - 0.4, 'wait_y': cc_y}

        safe_ys, safe_xs = np.where(dist_map >= 0.35)
        candidates = []
        for px, py in zip(safe_xs, safe_ys):
            wx, wy = px_to_world(px, py)
            d_cc = math.hypot(wx - cc_x, wy - cc_y)
            if 0.9 <= d_cc <= 2.8:
                candidates.append((wx, wy, dist_map[py, px]))

        chosen = []
        candidates.sort(key=lambda item: item[2], reverse=True)
        for wx, wy, _ in candidates:
            if all(math.hypot(wx - cx, wy - cy) >= 0.55 for cx, cy in chosen):
                chosen.append((wx, wy))
                if len(chosen) == 4:
                    break

        if len(chosen) < 4:
            for wx, wy, _ in candidates:
                if all(math.hypot(wx - cx, wy - cy) >= 0.30 for cx, cy in chosen):
                    chosen.append((wx, wy))
                    if len(chosen) == 4:
                        break

        minerals = {}
        names = ['미네랄 1 (A구역)', '미네랄 2 (B구역)', '미네랄 3 (C구역)', '미네랄 4 (D구역)']
        for i, (mx, my) in enumerate(chosen):
            minerals[f'M{i+1}'] = {'name': names[i], 'x': mx, 'y': my, 'remain': 40, 'max': 40}

        spawns = {}
        for idx, ns in enumerate(['scv_1', 'scv_2', 'scv_3']):
            ang = (2.0 * math.pi / 3.0) * idx
            sx = round(cc_x + 0.35 * math.cos(ang), 3)
            sy = round(cc_y + 0.35 * math.sin(ang), 3)
            spawns[ns] = (sx, sy, 0.0)

        return cc, (minerals if len(minerals) == 4 else default_minerals), spawns
    except Exception:
        return default_cc, default_minerals, default_spawns



# ==========================================
# 2. 카메라 스트리밍 + YOLOv8/ArUco 비전 스레드
# ==========================================
class VideoStreamThread(QThread):
    frame_signal = pyqtSignal(str, QImage)
    enemy_detected_signal = pyqtSignal(str, float, float)  # robot_ns, rel_dist, rel_angle
    owner_detected_signal = pyqtSignal(str)          # [추가] 주인 발견 시그널
    rps_hand_signal = pyqtSignal(str, str)           # [추가] 가위바위보 손 인식 시그널


    def __init__(self, agent, stream_url, yolo_model=None):
        super().__init__()
        self.agent = agent
        self.robot_ns = agent.robot_ns
        self.stream_url = stream_url
        self.yolo_model = yolo_model
        self.running = False
        self.is_pet_mode = False                     # [추가] 개별 펫 모드 플래그

        self.latest_jpg = None                       # [추가] 최신 프레임 1장만 유지하는 버퍼
        self.frame_lock = threading.Lock()
        # [추가] 주인 얼굴 인식용
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.owner_face_hist = None
        self.last_owner_greet = 0.0
        self.pet_frame_count = 0       # <--- 이 줄 추가
        self.cached_owner_box = None   # <--- 이 줄 추가

        
        # MediaPipe 손 모양 인식 모델 사전 로딩
        self.mp_hands = mp.solutions.hands.Hands(
            max_num_hands=1, model_complexity=0, min_detection_confidence=0.7
        )
        self.rps_listening = False
        self.current_hand_text = ""
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_hands_connections = mp.solutions.hands.HAND_CONNECTIONS
        self.cached_hand_landmarks = None

        # [추가] 일반 모드 AI 추론 최적화용 변수
        self.vision_frame_count = 0
        self.cached_detections = []


        # ArUco 백업 디텍터
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.aruco_detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)

    # [추가] 주인 얼굴 사진 등록 메서드
    def set_owner_image(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            return False
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) == 0:
            return False
        x, y, w, h = faces[0]
        roi = cv2.resize(img[y:y+h, x:x+w], (100, 100))
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        self.owner_face_hist = hist
        return True
    
    
    def clear_owner_image(self):
        self.owner_face_hist = None
        self.cached_owner_box = None

    
    def _capture_loop(self):
        while self.running:
            if not self.agent.is_online:      # 로봇이 OFFLINE이면 접속 시도 안 함
                time.sleep(1.0)
                continue
            try:
                stream = urllib.request.urlopen(self.stream_url, timeout=2.0)
                buf = b''
                while self.running and self.agent.is_online:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    buf += chunk
                    end = buf.rfind(b'\xff\xd9')
                    if end != -1:
                        start = buf.rfind(b'\xff\xd8', 0, end)
                        if start != -1:
                            jpg = buf[start:end + 2]
                            buf = buf[end + 2:]
                            with self.frame_lock:
                                self.latest_jpg = jpg
                        else:
                            buf = buf[end + 2:]
                    elif len(buf) > 100000:
                        buf = b''
            except Exception:
                time.sleep(2.0)

    def run(self):
        self.running = True
        threading.Thread(target=self._capture_loop, daemon=True).start()

        while self.running:
            jpg = None
            with self.frame_lock:
                if self.latest_jpg is not None:
                    jpg = self.latest_jpg
                    self.latest_jpg = None

            if jpg is None:
                time.sleep(0.01)
                continue

            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue

            processed = self.process_vision(frame)
            rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            self.frame_signal.emit(self.robot_ns, qimg)
            time.sleep(0.025)






    def process_vision(self, frame):
        if self.is_pet_mode:
            return self.process_pet_vision(frame)

        self.vision_frame_count += 1
        h, w, _ = frame.shape

        # 5프레임마다 1번만 무거운 YOLO 및 ArUco 연산 수행
        if self.vision_frame_count % 5 == 0:
            self.cached_detections.clear()
            enemy_found = False
            bbox_cx, bbox_w = w / 2.0, 0.0

            # 1) YOLOv8 탐지 (imgsz=320으로 속도 3배 향상)
            if self.yolo_model is not None:
                results = self.yolo_model(frame, verbose=False, conf=0.55, imgsz=320)
                for r in results:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        cls_name = self.yolo_model.names[cls_id]
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        if cls_name == 'person':
                            self.cached_detections.append((x1, y1, x2, y2, "ALLY (person)", (0, 255, 0)))
                        elif cls_name in ['enemy', 'zergling', 'sports ball', 'cup']:
                            bbox_cx = (x1 + x2) / 2.0
                            bbox_w = float(x2 - x1)
                            enemy_found = True
                            self.cached_detections.append((x1, y1, x2, y2, f"ENEMY ({cls_name})", (0, 0, 255)))
                            break

            # 2) YOLO 미탐지 시 ArUco 보조 탐지
            if not enemy_found:
                corners, ids, _ = self.aruco_detector.detectMarkers(frame)
                if ids is not None:
                    for i, marker_id in enumerate(ids.flatten()):
                        if marker_id == ENEMY_ARUCO_ID:
                            pts = corners[i][0]
                            bbox_cx = float(np.mean(pts[:, 0]))
                            bbox_w = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
                            enemy_found = True
                            x1, y1 = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
                            x2, y2 = int(np.max(pts[:, 0])), int(np.max(pts[:, 1]))
                            self.cached_detections.append((x1, y1, x2, y2, "ENEMY (ID:42)", (0, 0, 255)))
                            break

            if enemy_found and bbox_w > 10:
                est_dist = max(0.35, min(2.5, 80.0 / bbox_w))
                norm_err_x = (w / 2.0 - bbox_cx) / (w / 2.0)
                est_angle = norm_err_x * 0.52
                self.enemy_detected_signal.emit(self.robot_ns, est_dist, est_angle)

        # 매 프레임마다 저장된 박스만 가볍게 그리기
        for (x1, y1, x2, y2, label, color) in self.cached_detections:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        cv2.putText(frame, f"[{self.robot_ns.upper()}]", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 2)
        return frame
   
    def process_pet_vision(self, frame):
        self.pet_frame_count += 1

        # 1) 주인 얼굴 대조 (4프레임에 1번만 연산 & 해상도 축소로 속도 향상)
        if self.owner_face_hist is not None:
            if self.pet_frame_count % 10 == 0:
                self.cached_owner_box = None
                h, w = frame.shape[:2]
                scale = 320.0 / w
                small_gray = cv2.cvtColor(
                    cv2.resize(frame, (320, int(h * scale))), cv2.COLOR_BGR2GRAY
                )
                faces = self.face_cascade.detectMultiScale(
                    small_gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30)
                )
                for (sx, sy, sw, sh) in faces:
                    x, y, fw, fh = int(sx / scale), int(sy / scale), int(sw / scale), int(sh / scale)
                    roi = cv2.resize(frame[y:y+fh, x:x+fw], (100, 100))
                    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                    hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
                    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
                    score = cv2.compareHist(self.owner_face_hist, hist, cv2.HISTCMP_CORREL)
                    if score > 0.65:
                        self.cached_owner_box = (x, y, fw, fh, score)
                        if time.time() - self.last_owner_greet > 10.0:
                            self.last_owner_greet = time.time()
                            self.owner_detected_signal.emit(self.robot_ns)
                        break

            # 연산을 쉬는 프레임에서도 기존 얼굴 박스를 화면에 유지
            if self.cached_owner_box is not None:
                x, y, fw, fh, score = self.cached_owner_box
                cv2.rectangle(frame, (x, y), (x + fw, y + fh), (255, 215, 0), 2)
                cv2.putText(frame, f"OWNER ({score:.2f})", (x, max(15, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 215, 0), 2)

        
        
        
        # 2) 가위바위보 손 모양 실시간 판별 (펫 모드 중 2프레임마다 상시 동작)
        if self.pet_frame_count % 2 == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self.mp_hands.process(rgb)

            if res.multi_hand_landmarks:
                lms = res.multi_hand_landmarks[0]
                self.cached_hand_landmarks = lms  # [추가] 뼈대 좌표 저장

                tips = [8, 12, 16, 20]
                open_cnt = sum(1 for t in tips if lms.landmark[t].y < lms.landmark[t - 2].y)

                if open_cnt == 0:
                    self.current_hand_text = "ROCK (BAWI)"
                    hand_str = "ROCK"
                elif open_cnt == 2:
                    self.current_hand_text = "SCISSORS (GAWI)"
                    hand_str = "SCISSORS"
                elif open_cnt >= 4:
                    self.current_hand_text = "PAPER (BO)"
                    hand_str = "PAPER"
                else:
                    self.current_hand_text = "DETECTING..."
                    hand_str = None

                # 가위바위보 버튼을 눌러 판정 대기 중일 때만 승패 시그널 전송
                if self.rps_listening and hand_str:
                    self.rps_listening = False
                    self.rps_hand_signal.emit(self.robot_ns, hand_str)
            else:
                self.current_hand_text = ""
                self.cached_hand_landmarks = None  # [추가] 손이 사라지면 좌표 초기화

        # [추가] 저장된 손 관절 좌표가 있으면 매 프레임마다 뼈대(점+선) 그리기
        if self.cached_hand_landmarks is not None:
            self.mp_drawing.draw_landmarks(
                frame,
                self.cached_hand_landmarks,
                self.mp_hands_connections,
                self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                self.mp_drawing.DrawingSpec(color=(0, 220, 255), thickness=2)
            )

        # 실시간 인식 텍스트를 카메라 화면 좌측 하단에 검은 배경 박스와 함께 계속 표시
        if self.current_hand_text:
            h = frame.shape[0]
            cv2.rectangle(frame, (8, h - 42), (265, h - 10), (0, 0, 0), -1)
            cv2.putText(frame, f"HAND: {self.current_hand_text}", (14, h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)


        cv2.putText(frame, f"[{self.robot_ns.upper()} - PET]", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 180, 255), 2)
        return frame



    def stop(self):
        self.running = False
        self.wait(1000)


# ==========================================
# 3. 개별 SCV ROS 2 에이전트 노드
# ==========================================
class SCVAgentNode(Node):
    def __init__(self, robot_ns, priority):
        super().__init__(f'{robot_ns}_fms_agent', namespace=robot_ns)
        self.robot_ns = robot_ns
        self.priority = priority  # 낮을수록 우선순위 높음 (scv_1=1, scv_2=2, scv_3=3)

        # 상태 및 전투 데이터
        self.state = "IDLE"          # IDLE, MOVE_MINERAL, MINING, RETURN_CARGO, COMBAT_COOP, DEAD
        self.traffic_status = "FREE" # FREE, YIELD(양보정지), ZONE_WAIT(구역대기)
        self.hp = 8
        self.carrying_mineral = 0
        self.assigned_mineral_id = None

        # 현재 위치 (map 좌표계 기준)
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.pose_received = False
        self.is_online = False

        # 이동 목표 관리
        self.current_goal = None
        self.goal_handle = None
        self.nav_active = False
        self.mining_start_time = 0.0
        self.last_hit_time = 0.0
        self.manual_waypoints = []

        # 퍼블리셔 & 서브스크라이버 (모든 로봇 네임스페이스 자동 적용)
        cmd_topic = 'cmd_vel'
        nav_action = 'navigate_to_pose'
        pose_topic = 'amcl_pose'
        init_topic = 'initialpose'

        self.cmd_vel_pub = self.create_publisher(Twist, cmd_topic, 10)
        self.lcd_pub = self.create_publisher(String, 'lcd_cmd', 10)
        self.bringup_pub = self.create_publisher(String, 'bringup_cmd', 10)
        self.nav_pub = self.create_publisher(String, 'nav_cmd', 10)
        self.cam_pub = self.create_publisher(String, 'cam_cmd', 10)
        self.buzzer_pub = self.create_publisher(String, 'buzzer_cmd', 10)
        self.hp_pub = self.create_publisher(Int32, 'hp_cmd', 10)
        self.pet_cmd_pub = self.create_publisher(String, 'pet_cmd', 10)      
        self.pet_lcd_pub = self.create_publisher(String, 'pet_lcd_img', 10)  

        self.pose_sub = self.create_subscription(
            PoseWithCovarianceStamped, pose_topic, self.pose_callback, 10
        )
        self.nav_client = ActionClient(self, NavigateToPose, nav_action)
        self.initialpose_pub = self.create_publisher(PoseWithCovarianceStamped, init_topic, 10)

                # [추가] 단일 RViz2 화면에서 SCV 1~3호기 동시 시각화를 위한 다중 브릿지
        static_qos = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.global_tf_pub = self.create_publisher(TFMessage, '/tf', 10)
        self.global_tf_static_pub = self.create_publisher(TFMessage, '/tf_static', static_qos)
        self.rviz_scan_pub = self.create_publisher(LaserScan, f'/{self.robot_ns}/scan_rviz', 10)
        self.rviz_desc_pub = self.create_publisher(String, f'/{self.robot_ns}/robot_description_rviz', static_qos)

        self.create_subscription(TFMessage, 'tf', lambda m: self._relay_tf(m, self.global_tf_pub), 10)
        self.create_subscription(TFMessage, 'tf_static', lambda m: self._relay_tf(m, self.global_tf_static_pub), static_qos)
        self.create_subscription(LaserScan, 'scan', self._relay_scan, 10)
        self.create_subscription(String, 'robot_description', self._relay_urdf, static_qos)

    def _relay_tf(self, msg, pub):
        for t in msg.transforms:
            p = t.header.frame_id.lstrip('/')
            c = t.child_frame_id.lstrip('/')
            if p and p != 'map' and not p.startswith(f"{self.robot_ns}/"):
                t.header.frame_id = f"{self.robot_ns}/{p}"
            if c and c != 'map' and not c.startswith(f"{self.robot_ns}/"):
                t.child_frame_id = f"{self.robot_ns}/{c}"
        pub.publish(msg)

    def _relay_scan(self, msg):
        fid = msg.header.frame_id.lstrip('/')
        if fid and not fid.startswith(f"{self.robot_ns}/"):
            msg.header.frame_id = f"{self.robot_ns}/{fid}"
        self.rviz_scan_pub.publish(msg)


    def _relay_urdf(self, msg):
        urdf = msg.data
        for tag in ['link name="', 'parent link="', 'child link="']:
            urdf = urdf.replace(tag, f'{tag}{self.robot_ns}/')
        out = String()
        out.data = urdf
        self.rviz_desc_pub.publish(out)








    def pose_callback(self, msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.yaw = math.atan2(siny_cosp, cosy_cosp)
        self.pose_received = True
        self.is_online = True

    def set_initial_pose(self, x, y, yaw=0.0):
        # 해당 로봇의 AMCL이 실제로 켜져 구독 중일 때만 실행
        if self.initialpose_pub.get_subscription_count() == 0:
            return False

        self.x = float(x)
        self.y = float(y)
        self.yaw = float(yaw)

        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.pose.orientation.w = math.cos(yaw / 2.0)
        cov = [0.0] * 36
        cov[0] = 0.25
        cov[7] = 0.25
        cov[35] = 0.0685
        msg.pose.covariance = cov
        self.initialpose_pub.publish(msg)
        return True





    def stop_motors(self):
        twist = Twist()
        self.cmd_vel_pub.publish(twist)

    def send_nav_goal(self, gx, gy, gyaw=0.0):
        if self.traffic_status in ["YIELD", "ZONE_WAIT"]:
            self.stop_motors()
            return

        if not self.nav_client.server_is_ready():
            return

        # 이미 같은 목표를 향해 주행 중이면 중복 전송 방지
        if self.nav_active and self.current_goal is not None:
            if math.hypot(self.current_goal[0] - gx, self.current_goal[1] - gy) < 0.12:
                return

        self.cancel_nav_goal()
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = float(gx)
        goal_msg.pose.pose.position.y = float(gy)
        goal_msg.pose.pose.orientation.z = math.sin(gyaw / 2.0)
        goal_msg.pose.pose.orientation.w = math.cos(gyaw / 2.0)

        self.current_goal = (gx, gy)
        self.nav_active = True
        future = self.nav_client.send_goal_async(goal_msg)
        future.add_done_callback(self._goal_response_cb)

    def _goal_response_cb(self, future):
        handle = future.result()
        if not handle or not handle.accepted:
            self.nav_active = False
            return
        self.goal_handle = handle
        res_future = handle.get_result_async()
        res_future.add_done_callback(self._goal_result_cb)

    def _goal_result_cb(self, future):
        self.nav_active = False
        self.goal_handle = None

    def cancel_nav_goal(self):
        if self.goal_handle is not None:
            try:
                self.goal_handle.cancel_goal_async()
            except Exception:
                pass
            self.goal_handle = None
        self.nav_active = False
        self.stop_motors()

    def take_damage(self, amount=1):
        now = time.time()
        if now - self.last_hit_time < 1.5 or self.hp <= 0:
            return False
        self.last_hit_time = now
        self.hp = max(0, self.hp - amount)
        msg = Int32()
        msg.data = self.hp
        self.hp_pub.publish(msg)
        if self.hp == 0:
            self.state = "DEAD"
            self.cancel_nav_goal()
        return True

    def reset_hp(self):
        self.hp = 8
        msg = Int32()
        msg.data = 8
        self.hp_pub.publish(msg)
        if self.state == "DEAD":
            self.state = "IDLE"


# ==========================================
# 4. 중앙 FMS 관제 엔진 (교통 제어 + 자원 + 협동 전투)
# ==========================================
class FMSController:
    def __init__(self, agents, log_callback, map_yaml='project_map2.yaml'):
        self.agents = agents  # [scv_1, scv_2, scv_3]
        self.log = log_callback
        self.mission_running = False

        self.command_center, self.minerals, self.auto_spawns = generate_auto_map_layout(map_yaml)
        self.total_stored_minerals = 0

        # FMS 구역 잠금 & 전술 공유 블랙보드
        self.cc_zone_owner = None     # 현재 커맨드 센터 반경 내 점유 중인 SCV 이름
        self.enemy_alert = False
        self.enemy_pos = None         # (ex, ey) 월드 좌표
        self.enemy_last_seen = 0.0

    def command_manual_move(self, selected_scvs, target_x, target_y, append=False):
      if not selected_scvs:
          return
      self.mission_running = True
      count = len(selected_scvs)
      for idx, scv in enumerate(selected_scvs):
          if scv.state == "DEAD":
              continue
          if count == 1:
              gx, gy = target_x, target_y
          else:
              angle = (2.0 * math.pi / count) * idx
              gx = target_x + 0.25 * math.cos(angle)
              gy = target_y + 0.25 * math.sin(angle)

          if append and scv.state == "MANUAL_MOVE":
              scv.manual_waypoints.append((gx, gy))
          else:
              scv.cancel_nav_goal()
              scv.state = "MANUAL_MOVE"
              scv.manual_waypoints = [(gx, gy)]

      names = ", ".join([s.robot_ns.upper() for s in selected_scvs])
      if append:
          wp_count = len(selected_scvs[0].manual_waypoints)
          self.log(f"📍 [경유지 누적 #{wp_count}] {names} -> ({target_x:.2f}, {target_y:.2f})")
      else:
          self.log(f"🖱️ [수동 이동] {names} -> 목표 좌표 ({target_x:.2f}, {target_y:.2f})")

    def start_mission(self):
        self.mission_running = True
        self.log("🚀 [FMS] SCV 전 부대 미네랄 자동 채굴 임무 개시!")
        for scv in self.agents:
            if scv.state not in ["DEAD", "PET_MODE"]:  # PET_MODE 제외
                scv.state = "IDLE"


    def stop_mission(self):
        self.mission_running = False
        self.enemy_alert = False
        self.cc_zone_owner = None
        for scv in self.agents:
            scv.manual_waypoints.clear()
            scv.cancel_nav_goal()
            scv.traffic_status = "FREE"
            if scv.state != "DEAD":
                scv.state = "IDLE"
            bmsg = String()
            bmsg.data = 'siren_off'
            scv.buzzer_pub.publish(bmsg)

        def force_stop_loop():
            for _ in range(10):
                for scv in self.agents:
                    scv.stop_motors()
                time.sleep(0.05)

        threading.Thread(target=force_stop_loop, daemon=True).start()
        self.log("🛑 [FMS] 전체 임무 일시 중지 및 긴급 제동 명령 하달.")


    def reset_resources(self):
        for m in self.minerals.values():
            m['remain'] = m['max']
        self.total_stored_minerals = 0
        self.enemy_alert = False
        self.enemy_pos = None
        for scv in self.agents:
            scv.reset_hp()
            scv.carrying_mineral = 0
            scv.assigned_mineral_id = None
            scv.traffic_status = "FREE"
        self.log("🔄 [FMS] 미네랄 광맥 및 SCV 체력(HP 8/8) 전체 초기화 완료.")

    def report_enemy_sighting(self, spotter_ns, rel_dist, rel_angle):
        spotter = next((a for a in self.agents if a.robot_ns == spotter_ns), None)
        if not spotter or spotter.state == "DEAD":
            return

        world_angle = spotter.yaw + rel_angle
        ex = spotter.x + rel_dist * math.cos(world_angle)
        ey = spotter.y + rel_dist * math.sin(world_angle)

        self.enemy_pos = (ex, ey)
        self.enemy_last_seen = time.time()

        if not self.enemy_alert:
            self.enemy_alert = True
            self.log(f"🚨 [적군 포착] {spotter_ns.upper()}가 적 위치({ex:.2f}, {ey:.2f}) 공유! 전 SCV 협동 제압 출동!")
            for scv in self.agents:
                if scv.state != "DEAD":
                    scv.cancel_nav_goal()
                    scv.state = "COMBAT_COOP"

        if rel_dist < 0.65:
            if spotter.take_damage(1):
                self.log(f"💥 [근접 교전] {spotter_ns.upper()} 적 공격 피격! 잔여 HP: {spotter.hp}/8")

    def simulate_enemy_attack(self):
        """테스트용: 수동 적 출현 및 피격 시뮬레이션"""
        spotter = next((a for a in self.agents if a.state != "DEAD"), None)
        if spotter:
            spotter.take_damage(1)
            self.log(f"⚠️ [수동 전투 테스트] {spotter.robot_ns.upper()} 피격 (HP: {spotter.hp}/8) -> 협동 방어 발동!")
            self.report_enemy_sighting(spotter.robot_ns, 0.85, 0.0)

    def get_active_agents(self):
        active = []
        node_info = self.agents[0].get_node_names_and_namespaces()
        # 자기 자신(_fms_agent)을 제외한 외부 노드(라즈베리파이)의 네임스페이스만 추출
        active_namespaces = {
            ns.strip('/') for name, ns in node_info if not name.endswith('_fms_agent')
        }
        for scv in self.agents:
            if scv.robot_ns in active_namespaces or scv.pose_received:
                scv.is_online = True
                active.append(scv)
            else:
                scv.is_online = False
        return active

    def get_best_mineral(self, scv):
        """잔여량이 남아있는 미네랄 중 분산 효율이 가장 높은 광맥 선택"""
        available = [mid for mid, m in self.minerals.items() if m['remain'] > 0]
        if not available:
            return None

        # 이미 다른 SCV가 채굴 중인 미네랄 수 카운트 (분산 배정)
        usage = {mid: 0 for mid in available}
        for other in self.get_active_agents():
            if other.robot_ns != scv.robot_ns and other.assigned_mineral_id in usage:
                usage[other.assigned_mineral_id] += 1

        # 1순위: 현재 점유 로봇이 적은 미네랄, 2순위: 거리가 가까운 미네랄
        available.sort(key=lambda mid: (
            usage[mid],
            math.hypot(self.minerals[mid]['x'] - scv.x, self.minerals[mid]['y'] - scv.y)
        ))
        return available[0]

    # ------------------------------------------
    # 핵심 FMS 교통 제어 (충돌 회피 + 구역 잠금)
    # ------------------------------------------
    def update_traffic_control(self):
        active_agents = self.get_active_agents()
        cc_x, cc_y = self.command_center['x'], self.command_center['y']

        # 1) 커맨드 센터 구역 잠금(Zone Lock) 갱신
        if self.cc_zone_owner is not None:
            owner_scv = next((a for a in self.agents if a.robot_ns == self.cc_zone_owner), None)
            if not owner_scv or owner_scv.state == "DEAD":
                self.cc_zone_owner = None
            else:
                dist_cc = math.hypot(owner_scv.x - cc_x, owner_scv.y - cc_y)
                # 자원 반납을 마치고 구역 밖으로 빠져나오면 잠금 해제
                if owner_scv.state != "RETURN_CARGO" and dist_cc > CC_ZONE_RADIUS + 0.15:
                    self.cc_zone_owner = None

        # 2) 각 로봇별 충돌 회피(Dynamic Yield) 및 구역 진입 판단
        for scv in active_agents:
            if scv.state in ["IDLE", "DEAD", "MINING", "PET_MODE"]:  # PET_MODE 제외
                scv.traffic_status = "FREE"
                continue

            # A. 다른 SCV와의 거리 기반 우선순위 일시 정지 (Dynamic Yield)
            must_yield = False
            for other in active_agents:
                if scv.robot_ns == other.robot_ns or other.state == "DEAD":
                    continue
                dist = math.hypot(scv.x - other.x, scv.y - other.y)
                if dist < SAFE_DISTANCE:
                    # 우선순위 번호가 높은(후순위) 로봇이 양보 정지
                    if scv.priority > other.priority:
                        must_yield = True
                        break

            if must_yield:
                if scv.traffic_status != "YIELD":
                    scv.traffic_status = "YIELD"
                    scv.cancel_nav_goal()
                scv.stop_motors()
                continue

            # B. 커맨드 센터 구역 진입 잠금 체크 (RETURN_CARGO 상태일 때)
            if scv.state == "RETURN_CARGO":
                dist_to_cc = math.hypot(scv.x - cc_x, scv.y - cc_y)
                if self.cc_zone_owner is None and dist_to_cc <= CC_ZONE_RADIUS + 0.25:
                    self.cc_zone_owner = scv.robot_ns

                if self.cc_zone_owner is not None and self.cc_zone_owner != scv.robot_ns:
                    if dist_to_cc <= CC_ZONE_RADIUS + 0.30:
                        scv.traffic_status = "ZONE_WAIT"
                        scv.cancel_nav_goal()
                        scv.stop_motors()
                        continue

            # 제약 조건 해제 시 정상 주행 복귀
            if scv.traffic_status != "FREE":
                scv.traffic_status = "FREE"

    # ------------------------------------------
    # 메인 0.1초 주기 FMS 오케스트레이션 루프
    # ------------------------------------------
    def step(self):
        if not self.mission_running:
            return

        active_agents = self.get_active_agents()  
        if not active_agents:
            return

        # 1) 충돌 방지 및 구역 잠금 계산 우선 수행
        self.update_traffic_control()

        # 2) 적 경보 타임아웃 체크 (8초간 미탐지 시 적 소멸로 간주하고 채굴 복귀)
        if self.enemy_alert and (time.time() - self.enemy_last_seen > 8.0):
            self.enemy_alert = False
            self.enemy_pos = None
            self.log("✅ [전투 종료] 적군 제압 완료! 전 부대 미네랄 채굴 작업으로 복귀합니다.")
            for scv in active_agents:
                bmsg = String()
                bmsg.data = 'siren_off'
                scv.buzzer_pub.publish(bmsg)
                if scv.state == "COMBAT_COOP":
                    scv.cancel_nav_goal()
                    scv.state = "RETURN_CARGO" if scv.carrying_mineral > 0 else "IDLE"

        # 3) 개별 SCV 상태 머신 실행
        for idx, scv in enumerate(active_agents):
            if scv.state in ["DEAD", "PET_MODE"] or scv.traffic_status in ["YIELD", "ZONE_WAIT"]:
                continue

            # --- 협동 제압 모드 (120도 포위 대형 집결 후 근접 교전) ---
            if scv.state == "COMBAT_COOP" and self.enemy_pos is not None:
                ex, ey = self.enemy_pos
                surround_angle = (2.0 * math.pi / len(active_agents)) * idx
                tx = ex + 0.55 * math.cos(surround_angle)
                ty = ey + 0.55 * math.sin(surround_angle)
                dist_target = math.hypot(scv.x - tx, scv.y - ty)
                bmsg = String()
                if dist_target > 0.22:
                    scv.send_nav_goal(tx, ty, surround_angle + math.pi)
                    bmsg.data = 'siren_off'
                else:
                    scv.stop_motors()
                    bmsg.data = 'siren_on'
                scv.buzzer_pub.publish(bmsg)
                continue


            # --- IDLE: 새 미네랄 광맥 배정 ---
            if scv.state == "IDLE":
                mid = self.get_best_mineral(scv)
                if mid is not None:
                    scv.assigned_mineral_id = mid
                    scv.state = "MOVE_MINERAL"
                    self.log(f"⛏️ [{scv.robot_ns.upper()}] {self.minerals[mid]['name']} 채굴 배정")

            # --- MANUAL_MOVE: 마우스 우클릭 및 Shift+우클릭 순차 웨이포인트 이동 ---
            elif scv.state == "MANUAL_MOVE":
                if not scv.manual_waypoints:
                    continue
                tx, ty = scv.manual_waypoints[0]
                if math.hypot(scv.x - tx, scv.y - ty) < 0.20:
                    scv.manual_waypoints.pop(0)
                    scv.cancel_nav_goal()
                    if scv.manual_waypoints:
                        next_x, next_y = scv.manual_waypoints[0]
                        self.log(f"➡️ [{scv.robot_ns.upper()}] 경유지 통과! 다음 좌표 ({next_x:.2f}, {next_y:.2f})로 이동")
                    else:
                        self.log(f"🏁 [{scv.robot_ns.upper()}] 모든 지정 경유지 도착 완료!")
                else:
                    scv.send_nav_goal(tx, ty)

            # --- MOVE_MINERAL: 미네랄 지대로 이동 (고갈 시 즉시 자동 전환) ---
            elif scv.state == "MOVE_MINERAL":
                mid = scv.assigned_mineral_id
                if mid is None or self.minerals[mid]['remain'] <= 0:
                    new_mid = self.get_best_mineral(scv)
                    if new_mid:
                        self.log(f"🔄 [자동 전환] {scv.robot_ns.upper()}: {mid} 고갈 -> {new_mid} 이동")
                        scv.assigned_mineral_id = new_mid
                        scv.cancel_nav_goal()
                    else:
                        scv.state = "IDLE"
                        scv.cancel_nav_goal()
                    continue

                mx, my = self.minerals[mid]['x'], self.minerals[mid]['y']
                if math.hypot(scv.x - mx, scv.y - my) < 0.28:
                    scv.cancel_nav_goal()
                    scv.state = "MINING"
                    scv.mining_start_time = time.time()
                else:
                    scv.send_nav_goal(mx, my)


            # --- MINING: 미네랄 채굴 중 ---
            elif scv.state == "MINING":
                mid = scv.assigned_mineral_id
                if mid is None or self.minerals[mid]['remain'] <= 0:
                    scv.state = "IDLE"
                    continue

                if time.time() - scv.mining_start_time >= MINING_DURATION:
                    mined = min(MINERAL_PER_TRIP, self.minerals[mid]['remain'])
                    self.minerals[mid]['remain'] -= mined
                    scv.carrying_mineral = mined
                    scv.state = "RETURN_CARGO"

                    bmsg = String()
                    bmsg.data = 'mining'
                    scv.buzzer_pub.publish(bmsg)

                    if self.minerals[mid]['remain'] == 0:
                        self.log(f"⚠️ [광맥 고갈] {self.minerals[mid]['name']} 자원이 모두 고갈되었습니다!")

            # --- RETURN_CARGO: 커맨드 센터로 자원 반납 ---
            elif scv.state == "RETURN_CARGO":
                cx, cy = self.command_center['x'], self.command_center['y']
                if math.hypot(scv.x - cx, scv.y - cy) < 0.30:
                    scv.cancel_nav_goal()
                    self.total_stored_minerals += scv.carrying_mineral
                    self.log(f"💎 [{scv.robot_ns.upper()}] 미네랄 +{scv.carrying_mineral} 반납 완료 (총 보유량: {self.total_stored_minerals})")
                    scv.carrying_mineral = 0
                    if self.cc_zone_owner == scv.robot_ns:
                        self.cc_zone_owner = None
                    scv.state = "IDLE"
                else:
                    scv.send_nav_goal(cx, cy)


# ==========================================
# 5. 스타크래프트 전술 미니맵 위젯
# ==========================================
class TacticalMiniMap(QWidget):
    def __init__(self, fms_controller):
        super().__init__()
        self.fms = fms_controller
        self.setMinimumSize(460, 420)
        self.map_pixmap = None
        self.resolution = 0.05
        self.origin = [-5.0, -5.0, 0.0]
        self.load_map('project_map2.yaml')
        #self.load_map('pinky_map1.yaml')

        # 스타크래프트식 마우스 선택 및 이동 제어 변수
        self.selected_scvs = []
        self.control_groups = {1: [], 2: [], 3: []}  # [추가] 1~3번 부대 지정 저장소
        self.is_dragging = False
        self.drag_start = QPointF()
        self.drag_end = QPointF()
        self.move_marker = None       # (wx, wy, timestamp) 우클릭 핑 표시용

    def load_map(self, yaml_path):
        if not os.path.exists(yaml_path):
            return
        try:
            with open(yaml_path, 'r') as f:
                data = yaml.safe_load(f)
            self.resolution = data.get('resolution', 0.05)
            self.origin = data.get('origin', [-5.0, -5.0, 0.0])
            img_file = data.get('image', 'project_map2.pgm')
            #img_file = data.get('image', 'pinky_map1.pgm')
            if not os.path.isabs(img_file):
                img_file = os.path.join(os.path.dirname(yaml_path), img_file)
            if os.path.exists(img_file):
                self.map_pixmap = QPixmap(img_file)
        except Exception:
            pass

    def world_to_screen(self, wx, wy):
        if self.map_pixmap and not self.map_pixmap.isNull():
            mw, mh = self.map_pixmap.width(), self.map_pixmap.height()
            px = (wx - self.origin[0]) / self.resolution
            py = mh - ((wy - self.origin[1]) / self.resolution)
            sx = (px / mw) * self.width()
            sy = (py / mh) * self.height()
            return QPointF(sx, sy)
        else:
            sx = self.width() * 0.35 + (wx * 75.0)
            sy = self.height() * 0.50 - (wy * 75.0)
            return QPointF(sx, sy)

    def screen_to_world(self, sx, sy):
        """마우스 클릭 픽셀 좌표를 ROS 2 map 월드 좌표(m)로 역변환"""
        if self.map_pixmap and not self.map_pixmap.isNull():
            mw, mh = self.map_pixmap.width(), self.map_pixmap.height()
            px = (sx / self.width()) * mw
            py = (sy / self.height()) * mh
            wx = self.origin[0] + px * self.resolution
            wy = self.origin[1] + (mh - py) * self.resolution
            return wx, wy
        else:
            wx = (sx - self.width() * 0.35) / 75.0
            wy = (self.height() * 0.50 - sy) / 75.0
            return wx, wy

    # --- 마우스 이벤트 (좌드래그 선택 / 우클릭 이동) ---
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.is_dragging = True
            self.drag_start = event.position()
            self.drag_end = event.position()
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            if self.selected_scvs:
                wx, wy = self.screen_to_world(event.position().x(), event.position().y())
                is_shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                self.fms.command_manual_move(self.selected_scvs, wx, wy, append=is_shift)
                self.update()

    def mouseMoveEvent(self, event):
        if self.is_dragging:
            self.drag_end = event.position()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.is_dragging:
            self.is_dragging = False
            self.drag_end = event.position()
            self._select_units_in_box()
            self.update()

    def _select_units_in_box(self):
        x1, y1 = self.drag_start.x(), self.drag_start.y()
        x2, y2 = self.drag_end.x(), self.drag_end.y()
        min_x, max_x = min(x1, x2), max(x1, x2)
        min_y, max_y = min(y1, y2), max(y1, y2)

        newly_selected = []
        is_single_click = math.hypot(x2 - x1, y2 - y1) < 6.0

        for scv in self.fms.agents:
            if not scv.is_online or scv.state == "DEAD":
                continue
            spt = self.world_to_screen(scv.x, scv.y)
            if is_single_click:
                # 단일 클릭 시 반경 18px 이내 SCV 1대 선택
                if math.hypot(spt.x() - x2, spt.y() - y2) <= 18.0:
                    newly_selected = [scv]
                    break
            else:
                # 드래그 박스 영역 내부에 포함된 모든 SCV 선택
                margin = 10.0
                if (min_x - margin) <= spt.x() <= (max_x + margin) and (min_y - margin) <= spt.y() <= (max_y + margin):
                    newly_selected.append(scv)

        self.selected_scvs = newly_selected
        if self.selected_scvs:
            names = ", ".join([s.robot_ns.upper() for s in self.selected_scvs])
            self.fms.log(f"✅ [유닛 선택] {names} 선택됨 (미니맵 우클릭으로 이동)")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # 배경
        painter.fillRect(self.rect(), QColor(20, 26, 34))
        if self.map_pixmap and not self.map_pixmap.isNull():
            painter.drawPixmap(self.rect(), self.map_pixmap)
        else:
            painter.setPen(QPen(QColor(45, 55, 70), 1))
            for gx in range(0, self.width(), 40):
                painter.drawLine(gx, 0, gx, self.height())
            for gy in range(0, self.height(), 40):
                painter.drawLine(0, gy, self.width(), gy)

        # 1. 커맨드 센터 및 구역 잠금 반경 표시
        cc_pt = self.world_to_screen(self.fms.command_center['x'], self.fms.command_center['y'])
        zone_pen_color = QColor(255, 80, 80) if self.fms.cc_zone_owner else QColor(80, 200, 120)
        painter.setPen(QPen(zone_pen_color, 2, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(cc_pt, 36, 36)

        painter.setBrush(QBrush(QColor(40, 140, 255)))
        painter.setPen(QPen(Qt.GlobalColor.white, 2))
        painter.drawRect(int(cc_pt.x() - 14), int(cc_pt.y() - 14), 28, 28)
        painter.drawText(int(cc_pt.x() - 32), int(cc_pt.y() - 20), "COMMAND CENTER")

        # 2. 미네랄 4개 광맥 표시
        for mid, m in self.fms.minerals.items():
            mpt = self.world_to_screen(m['x'], m['y'])
            if m['remain'] > 0:
                painter.setBrush(QBrush(QColor(0, 220, 255)))
                painter.setPen(QPen(Qt.GlobalColor.white, 1))
            else:
                painter.setBrush(QBrush(QColor(90, 90, 90)))
                painter.setPen(QPen(QColor(150, 150, 150), 1))
            painter.drawEllipse(mpt, 11, 11)
            painter.setPen(QPen(QColor(220, 245, 255)))
            painter.drawText(int(mpt.x() + 14), int(mpt.y() + 4), f"{mid} ({m['remain']})")

        # 3. 적군 출현 위치 표시
        if self.fms.enemy_alert and self.fms.enemy_pos is not None:
            ept = self.world_to_screen(self.fms.enemy_pos[0], self.fms.enemy_pos[1])
            painter.setBrush(QBrush(QColor(255, 30, 30, 180)))
            painter.setPen(QPen(QColor(255, 220, 0), 2))
            painter.drawEllipse(ept, 14, 14)
            painter.drawText(int(ept.x() - 22), int(ept.y() - 18), "ENEMY!")

        # 4. 누적된 Shift+우클릭 웨이포인트 경로 및 번호 마커 표시
        for scv in self.fms.agents:
            if not scv.is_online or scv.state != "MANUAL_MOVE" or not scv.manual_waypoints:
                continue

            prev_pt = self.world_to_screen(scv.x, scv.y)
            for idx, (wx, wy) in enumerate(scv.manual_waypoints):
                wpt = self.world_to_screen(wx, wy)
                painter.setPen(QPen(QColor(0, 255, 120, 180), 2, Qt.PenStyle.DashLine))
                painter.drawLine(prev_pt, wpt)

                painter.setPen(QPen(QColor(0, 255, 100), 2))
                painter.setBrush(QBrush(QColor(0, 60, 20, 160)))
                painter.drawEllipse(wpt, 9, 9)
                painter.drawLine(int(wpt.x() - 4), int(wpt.y() - 4), int(wpt.x() + 4), int(wpt.y() + 4))
                painter.drawLine(int(wpt.x() + 4), int(wpt.y() - 4), int(wpt.x() - 4), int(wpt.y() + 4))

                painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
                painter.setPen(QPen(QColor(120, 255, 150)))
                painter.drawText(int(wpt.x() + 11), int(wpt.y() + 4), f"{idx + 1}")
                prev_pt = wpt


        # 5. SCV 3대 위치, 선택 링 및 안전거리 표시
        colors = {'scv_1': QColor(50, 255, 100), 'scv_2': QColor(255, 210, 50), 'scv_3': QColor(255, 110, 200)}
        for scv in self.fms.agents:
            if not scv.is_online:
                continue

            spt = self.world_to_screen(scv.x, scv.y)
            c = colors.get(scv.robot_ns, QColor(255, 255, 255))
            is_selected = (scv in self.selected_scvs)

            # [시각 효과 1] 스타크래프트 스타일 선택 링 (반투명 채움 + 굵은 네온 그린 테두리)
            if is_selected:
                painter.setPen(QPen(QColor(0, 255, 0), 3.0))
                painter.setBrush(QBrush(QColor(0, 255, 0, 55)))
                painter.drawEllipse(spt, 18, 18)

            # 스타크래프트 선택 링 (선택된 SCV 발밑에 밝은 연두색 원)
            if scv in self.selected_scvs:
                painter.setPen(QPen(QColor(0, 255, 0), 2.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(spt, 15, 15)

            # 안전거리 반경
            if scv.traffic_status in ["YIELD", "ZONE_WAIT"]:
                painter.setPen(QPen(QColor(255, 60, 60), 2))
            else:
                painter.setPen(QPen(c, 1, Qt.PenStyle.DotLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(spt, 24, 24)

            # SCV 본체 및 방향선
            painter.setBrush(QBrush(c))
            painter.setPen(QPen(QColor(0, 255, 0) if is_selected else Qt.GlobalColor.black, 2))
            painter.drawEllipse(spt, 9, 9)
            hx = spt.x() + 16 * math.cos(-scv.yaw)
            hy = spt.y() + 16 * math.sin(-scv.yaw)
            painter.setPen(QPen(Qt.GlobalColor.white, 2))
            painter.drawLine(spt, QPointF(hx, hy))
            # [시각 효과 2] 선택된 SCV의 이름표를 밝은 초록색 굵은 글씨로 강조
            label = f"{'▶ ' if is_selected else ''}{scv.robot_ns.upper()} [{scv.state}]"
            if scv.traffic_status != "FREE":
                label += f" ({scv.traffic_status})"

            if is_selected:
                painter.setPen(QPen(QColor(80, 255, 80)))
                painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
            else:
                painter.setPen(QPen(QColor(210, 210, 210)))
                painter.setFont(QFont("Arial", 8, QFont.Weight.Normal))

            painter.drawText(int(spt.x() - 38), int(spt.y() + 28), label)


        # [시각 효과 3] 미니맵 좌측 상단 현재 선택 유닛 HUD 배너
        if self.selected_scvs:
            sel_names = " | ".join([s.robot_ns.upper() for s in self.selected_scvs])
            hud_text = f"✔ SELECTED: {sel_names}  (우클릭: 이동)"
            painter.setPen(QPen(QColor(0, 255, 0), 1.5))
            painter.setBrush(QBrush(QColor(10, 35, 15, 200)))
            painter.drawRoundedRect(10, 10, 320, 26, 5, 5)
            painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
            painter.drawText(20, 27, hud_text)


        # 6. 마우스 좌클릭 드래그 선택 박스 (스타크래프트 초록색 사각형)
        if self.is_dragging:
            x = int(min(self.drag_start.x(), self.drag_end.x()))
            y = int(min(self.drag_start.y(), self.drag_end.y()))
            w = int(abs(self.drag_end.x() - self.drag_start.x()))
            h = int(abs(self.drag_end.y() - self.drag_start.y()))
            painter.setPen(QPen(QColor(0, 255, 0), 1.5))
            painter.setBrush(QBrush(QColor(0, 255, 0, 35)))
            painter.drawRect(x, y, w, h)


# ==========================================
# 6. 메인 PyQt6 스타크래프트 FMS 관제 GUI
# ==========================================
class StarCraftFMSWindow(QMainWindow):
    def __init__(self, agents, fms_controller):
        super().__init__()
        self.agents = agents
        self.fms = fms_controller
        self.setWindowTitle("StarCraft SCV Multi-Robot FMS Control Center (ROS 2)")
        self.resize(1380, 860)

        # YOLO 모델 로드 (best.pt 우선, 없으면 yolov8n.pt 자동 로드)
        self.yolo_model = None
        if HAS_YOLO:
            try:
                model_path = 'best.pt' if os.path.exists('best.pt') else 'yolov8n.pt'
                self.yolo_model = YOLO(model_path)
            except Exception:
                self.yolo_model = None

        # 라즈베리파이 3대 카메라 스트림 URL 설정 (실제 고정 IP에 맞게 수정)
        self.cam_urls = {
            'scv_1': 'http://192.168.15.161:5000/video_feed',
            'scv_2': 'http://192.168.14.82:5000/video_feed',
            'scv_3': 'http://192.168.14.83:5000/video_feed',
        }

        self.cam_labels = {}
        self.status_labels = {}
        self.hp_bars = {}
        self.cam_threads = []
        self.rviz_proc = None
        self.pet_idle_timers = {}

        self.init_ui()
        self.start_video_threads()

        # 0.1초 주기 FMS 관제 및 UI 갱신 타이머
        self.fms_timer = QTimer(self)
        self.fms_timer.timeout.connect(self.on_timer_tick)
        self.fms_timer.start(100)

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # --- 좌측: 전술 미니맵 + 중앙 FMS 명령 제어 ---
        left_panel = QVBoxLayout()
        self.minimap = TacticalMiniMap(self.fms)
        left_panel.addWidget(self.minimap, stretch=1)

        # [추가] 개별 SCV 펫 모드 & 가위바위보 패널
        pet_group = QGroupBox("🐶 개별 SCV 펫 모드 & 가위바위보")
        pet_layout = QGridLayout(pet_group)

        btn_pet_on = QPushButton("선택 SCV 펫 모드 ON")
        btn_pet_on.setStyleSheet("background-color: #6a329f; color: white; font-weight: bold;")
        btn_pet_on.clicked.connect(lambda: self.toggle_selected_pet_mode(True))
        pet_layout.addWidget(btn_pet_on, 0, 0)

        btn_pet_off = QPushButton("선택 SCV 펫 모드 OFF")
        btn_pet_off.clicked.connect(lambda: self.toggle_selected_pet_mode(False))
        pet_layout.addWidget(btn_pet_off, 0, 1)

        btn_reg_owner = QPushButton("📸 주인 얼굴 사진 등록")
        btn_reg_owner.clicked.connect(self.register_owner_dialog)
        pet_layout.addWidget(btn_reg_owner, 1, 0)

        btn_clear_owner = QPushButton("🗑️ 주인 얼굴 삭제")
        btn_clear_owner.clicked.connect(self.clear_owner_data)
        pet_layout.addWidget(btn_clear_owner, 1, 1)

        btn_play_rps = QPushButton("✌️✊🖐️ 가위바위보 대결")
        btn_play_rps.setStyleSheet("background-color: #d97706; color: white; font-weight: bold;")
        btn_play_rps.clicked.connect(self.start_rps_game)
        pet_layout.addWidget(btn_play_rps, 2, 0, 1, 2)

        left_panel.addWidget(pet_group)

        # [추가] 부대 지정 전용 GUI 박스 (1~3번 부대)
        squad_group_box = QGroupBox("🎖️ 부대 지정 패널 (드래그 선택 후 Ctrl + 1~3 지정 / 숫자키 또는 클릭 호출)")
        squad_group_box.setStyleSheet(
            "QGroupBox { color: #ffd700; font-weight: bold; border: 1px solid #3a4a5e; border-radius: 6px; margin-top: 6px; padding-top: 10px; background-color: #141a22; }"
        )
        squad_layout = QHBoxLayout(squad_group_box)
        squad_layout.setContentsMargins(8, 6, 8, 6)
        squad_layout.setSpacing(8)

        self.squad_cards = {}
        for g_num in range(1,4):
            btn = QPushButton(f"[{g_num}번 부대]\n비어 있음 (Ctrl+{g_num})")
            btn.setMinimumHeight(48)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setStyleSheet(
                "QPushButton { background-color: #181e26; color: #708090; border: 1px dashed #3a4654; border-radius: 5px; font-size: 11px; }"
            )
            btn.clicked.connect(lambda checked, num=g_num: self.select_control_group(num))
            squad_layout.addWidget(btn)
            self.squad_cards[g_num] = btn

        left_panel.addWidget(squad_group_box)



        # 자원 현황 및 제어 버튼 그룹
        ctrl_group = QGroupBox("FMS 중앙 관제 및 자원 현황")
        ctrl_layout = QGridLayout(ctrl_group)

        self.mineral_total_label = QLabel("💎 보유 미네랄: 0")
        self.mineral_total_label.setFont(QFont("Arial", 13, QFont.Weight.Bold))
        ctrl_layout.addWidget(self.mineral_total_label, 0, 0, 1, 2)

        btn_hw_on = QPushButton("1. 전 부대 하드웨어 ON (Bringup/Nav/Cam)")
        btn_hw_on.clicked.connect(lambda: self.broadcast_hw('on'))
        ctrl_layout.addWidget(btn_hw_on, 1, 0)

        btn_hw_off = QPushButton("전 부대 하드웨어 OFF")
        btn_hw_off.clicked.connect(lambda: self.broadcast_hw('off'))
        ctrl_layout.addWidget(btn_hw_off, 1, 1)

        btn_start = QPushButton("▶ 2. 자동 채굴 & FMS 교통제어 시작")
        btn_start.setStyleSheet("background-color: #1f7a3f; color: white; font-weight: bold; padding: 8px;")
        btn_start.clicked.connect(self.fms.start_mission)
        ctrl_layout.addWidget(btn_start, 2, 0)

        btn_stop = QPushButton("⏸ 전체 임무 일시정지")
        btn_stop.setStyleSheet("background-color: #a83232; color: white; font-weight: bold; padding: 8px;")
        btn_stop.clicked.connect(self.fms.stop_mission)
        ctrl_layout.addWidget(btn_stop, 2, 1)

        btn_sim_enemy = QPushButton("🚨 적 공격 & HP 차감 / 협동 제압 테스트")
        btn_sim_enemy.clicked.connect(self.fms.simulate_enemy_attack)
        ctrl_layout.addWidget(btn_sim_enemy, 3, 0)

        btn_reset = QPushButton("🔄 미네랄 & HP(8칸) 초기화")
        btn_reset.clicked.connect(self.fms.reset_resources)
        ctrl_layout.addWidget(btn_reset, 3, 1)

        btn_rviz_on = QPushButton("🗺️ RViz2 열기")
        btn_rviz_on.clicked.connect(self.launch_rviz2)
        ctrl_layout.addWidget(btn_rviz_on, 4, 0)

        btn_rviz_off = QPushButton("✖ RViz2 끄기")
        btn_rviz_off.clicked.connect(self.close_rviz2)
        ctrl_layout.addWidget(btn_rviz_off, 4, 1)

        left_panel.addWidget(ctrl_group, stretch=1)


        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(160)
        left_panel.addWidget(self.log_box)
        main_layout.addLayout(left_panel, stretch=5)

        # --- 우측: SCV 1, 2, 3 개별 카메라 뷰 + HP 8칸 게이지 + 상태 카드 ---
        right_panel = QVBoxLayout()
        for scv in self.agents:
            ns = scv.robot_ns
            box = QGroupBox(f"{ns.upper()} (우선순위 #{scv.priority})")
            box_layout = QHBoxLayout(box)

            cam_lbl = QLabel("카메라 대기 중...")
            cam_lbl.setFixedSize(280, 200)
            cam_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cam_lbl.setStyleSheet("background-color: #111; color: #888; border: 1px solid #444;")
            self.cam_labels[ns] = cam_lbl
            box_layout.addWidget(cam_lbl)

            info_layout = QVBoxLayout()
            st_lbl = QLabel("상태: IDLE | 교통: FREE")
            st_lbl.setFont(QFont("Arial", 10, QFont.Weight.Bold))
            self.status_labels[ns] = st_lbl
            info_layout.addWidget(st_lbl)

            hp_bar = QProgressBar()
            hp_bar.setRange(0, 8)
            hp_bar.setValue(8)
            hp_bar.setFormat("HP: %v / 8 칸")
            self.hp_bars[ns] = hp_bar
            info_layout.addWidget(hp_bar)

            btn_hit = QPushButton(f"{ns.upper()} 수동 피격 (-1 HP)")
            btn_hit.clicked.connect(lambda _, a=scv: self.manual_hit(a))
            info_layout.addWidget(btn_hit)

            box_layout.addLayout(info_layout)
            right_panel.addWidget(box)

        main_layout.addLayout(right_panel, stretch=4)

    def append_log(self, text):
        self.log_box.append(text)

    def broadcast_hw(self, state):
        msg = String()
        msg.data = state
        if state == 'on':
            for scv in self.agents:
                scv.bringup_pub.publish(msg)
                scv.lcd_pub.publish(msg)
                scv.reset_hp()
            self.append_log("📡 [1/3단계] Bringup & LCD 가동... (4초 후 Navigation 실행)")
            QTimer.singleShot(4000, self._seq_start_nav)
            QTimer.singleShot(6000, self._seq_start_cam)
        else:
            for scv in self.agents:
                scv.cam_pub.publish(msg)
                scv.nav_pub.publish(msg)
                scv.bringup_pub.publish(msg)
                scv.lcd_pub.publish(msg)
            self.append_log("📡 [FMS] 전 SCV 하드웨어 모듈 'OFF' 명령 전송 완료.")

    def _seq_start_nav(self):
        msg = String()
        msg.data = 'on'
        for scv in self.agents:
            scv.nav_pub.publish(msg)
        self.append_log("🗺️ [2/3단계] Navigation 가동... AMCL 초기 위치 동기화 대기 중...")
        
        self._init_pose_sent_count = 0
        self._init_pose_timer = QTimer(self)
        self._init_pose_timer.timeout.connect(self._try_apply_initial_pose)
        self._init_pose_timer.start(1000)

    def _try_apply_initial_pose(self):
        start_poses = self.fms.auto_spawns


        any_sent = False
        for scv in self.agents:
            if scv.robot_ns in start_poses:
                sx, sy, syaw = start_poses[scv.robot_ns]
                if scv.set_initial_pose(sx, sy, syaw):
                    any_sent = True

        if any_sent:
            self._init_pose_sent_count += 1
            if self._init_pose_sent_count == 1:
                self.append_log("📍 [FMS] AMCL 연결 확인! SCV 1~3호기 시작 위치 자동 등록 완료!")
            if self._init_pose_sent_count >= 3:
                self._init_pose_timer.stop()




    def _seq_start_cam(self):
        msg = String()
        msg.data = 'on'
        for scv in self.agents:
            scv.cam_pub.publish(msg)
        self.append_log("📷 [3/3단계] 카메라 가동 완료! 이제 [RViz2 열기]를 누르세요.")

    def launch_rviz2(self):
        if self.rviz_proc is not None and self.rviz_proc.poll() is None:
            self.append_log("ℹ️ [FMS] RViz2가 이미 실행 중입니다.")
            return
        try:
            clean_env = os.environ.copy()
            clean_env.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
            clean_env.pop("QT_PLUGIN_PATH", None)
            clean_env["ROS_DOMAIN_ID"] = "17"

            rviz_cfg = os.path.abspath("multi_scv.rviz")
            cmd = f"rviz2 -d {rviz_cfg}" if os.path.exists(rviz_cfg) else "rviz2"

            self.rviz_proc = subprocess.Popen(
                cmd,
                shell=True,
                executable="/bin/bash",
                env=clean_env,
                preexec_fn=os.setsid
            )
            self.append_log("🗺️ [FMS] RViz2 다중 관제 뷰 실행 완료!")
        except Exception as e:
            self.append_log(f"⚠️ [오류] RViz2 실행 실패: {e}")





    def close_rviz2(self):
        if self.rviz_proc is not None and self.rviz_proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.rviz_proc.pid), signal.SIGINT)
                self.rviz_proc = None
                self.append_log("🛑 [FMS] Nav2 View (RViz2) 종료 완료.")
            except Exception as e:
                self.append_log(f"⚠️ [오류] Nav2 View 종료 실패: {e}")
        else:
            subprocess.run(['pkill', '-f', 'rviz2'])
            self.append_log("🛑 [FMS] 실행 중인 RViz2 프로세스 종료 요청.")


    def manual_hit(self, scv):
        if scv.take_damage(1):
            self.append_log(f"💥 [수동 피격] {scv.robot_ns.upper()} HP 감소 -> {scv.hp}/8")
            self.fms.report_enemy_sighting(scv.robot_ns, 0.7, 0.0)

    def start_video_threads(self):
        for scv in self.agents:
            ns = scv.robot_ns
            th = VideoStreamThread(scv, self.cam_urls[ns], self.yolo_model)
            th.frame_signal.connect(self.update_cam_frame)
            th.enemy_detected_signal.connect(self.fms.report_enemy_sighting)
            th.owner_detected_signal.connect(self.on_owner_detected)        
            th.rps_hand_signal.connect(self.on_rps_hand_detected)   
            th.start()
            self.cam_threads.append(th)

    def update_cam_frame(self, robot_ns, qimg):
        if robot_ns in self.cam_labels:
            self.cam_labels[robot_ns].setPixmap(QPixmap.fromImage(qimg).scaled(
                self.cam_labels[robot_ns].size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation
            ))


    def on_timer_tick(self):
        if not self.isVisible(): 
            return
        self.fms.get_active_agents()
        self.fms.step()
        self.minimap.update()
        self.update_squad_panel_ui()
        self.mineral_total_label.setText(f"💎 보유 미네랄: {self.fms.total_stored_minerals}")

        for scv in self.agents:
            ns = scv.robot_ns
            if not scv.is_online:
                self.status_labels[ns].setStyleSheet("color: #888888;")
                self.status_labels[ns].setText("상태: 미접속 (OFFLINE)\n전원 및 ROS 2 연결 대기 중...")
                self.hp_bars[ns].setValue(0)
                continue

            self.status_labels[ns].setStyleSheet("color: #ffffff;")
            self.hp_bars[ns].setValue(scv.hp)
            self.status_labels[ns].setText(
                f"상태: {scv.state} | 교통: {scv.traffic_status}\n"
                f"좌표: ({scv.x:.2f}, {scv.y:.2f}) | 적재량: {scv.carrying_mineral}"
            )
            is_sel = (scv in self.minimap.selected_scvs)
            box_widget = self.cam_labels[ns].parentWidget()
            if getattr(box_widget, '_was_selected', None) != is_sel:
                box_widget._was_selected = is_sel
                if is_sel:
                    box_widget.setStyleSheet(
                        "QGroupBox { border: 2px solid #00ff00; border-radius: 5px; margin-top: 6px; font-weight: bold; color: #00ff00; }"
                    )
                else:
                    box_widget.setStyleSheet("")


    def select_control_group(self, group_num):
        members = [
            s for s in self.minimap.control_groups[group_num]
            if s.is_online and s.state != "DEAD"
        ]
        if members:
            self.minimap.selected_scvs = members
            names = ", ".join([s.robot_ns.upper() for s in members])
            self.append_log(f"📢 [부대 호출] {group_num}번 부대 선택 ({names})")
            self.minimap.update()
        else:
            self.append_log(f"ℹ️ [부대 호출] {group_num}번 부대에 지정된 SCV가 없습니다. (선택 후 Ctrl+{group_num})")

    def update_squad_panel_ui(self):
        for g_num in range(1,4):
            members = [
                s for s in self.minimap.control_groups[g_num]
                if s.is_online and s.state != "DEAD"
            ]
            btn = self.squad_cards[g_num]
            is_active = (len(members) > 0 and set(members) == set(self.minimap.selected_scvs))

            if is_active:
                unit_names = ", ".join([m.robot_ns.upper() for m in members])
                btn.setText(f"▶ [{g_num}번 부대] ({len(members)}기)\n{unit_names}")
                btn.setStyleSheet(
                    "QPushButton { background-color: #12381d; color: #55ff77; border: 2px solid #00ff00; border-radius: 5px; font-weight: bold; font-size: 12px; }"
                )
            elif members:
                unit_names = ", ".join([m.robot_ns.upper() for m in members])
                btn.setText(f"[{g_num}번 부대] ({len(members)}기)\n{unit_names}")
                btn.setStyleSheet(
                    "QPushButton { background-color: #252c37; color: #ffd966; border: 1.5px solid #e6b800; border-radius: 5px; font-weight: bold; font-size: 12px; }"
                )
            else:
                btn.setText(f"[{g_num}번 부대]\n비어 있음 (Ctrl+{g_num})")
                btn.setStyleSheet(
                    "QPushButton { background-color: #181e26; color: #708090; border: 1px dashed #3a4654; border-radius: 5px; font-size: 11px; }"
                )

    def keyPressEvent(self, event):
        key = event.key()
        modifiers = event.modifiers()

        if key == Qt.Key.Key_Escape:
            if self.minimap.selected_scvs:
                self.minimap.selected_scvs = []
                self.minimap.update()
            else:
                self.close()
            return

        key_map = {
            Qt.Key.Key_1: 1,
            Qt.Key.Key_2: 2,
            Qt.Key.Key_3: 3,
        }
        if key in key_map:
            group_num = key_map[key]
            if modifiers & Qt.KeyboardModifier.ControlModifier:
                if self.minimap.selected_scvs:
                    self.minimap.control_groups[group_num] = list(self.minimap.selected_scvs)
                    names = ", ".join([s.robot_ns.upper() for s in self.minimap.selected_scvs])
                    self.append_log(f"🚩 [부대 지정] {group_num}번 부대 설정 완료 -> {names}")
                    self.update_squad_panel_ui()
            else:
                self.select_control_group(group_num)
            return

        super().keyPressEvent(event)

    def toggle_selected_pet_mode(self, enable):
        targets = self.minimap.selected_scvs
        if not targets:
            self.append_log("⚠️ [펫 모드] 먼저 미니맵에서 SCV를 선택해주세요.")
            return
        for scv in targets:
            if scv.robot_ns in self.pet_idle_timers and self.pet_idle_timers[scv.robot_ns]:
                self.pet_idle_timers[scv.robot_ns].stop()
            scv.cancel_nav_goal()
            scv.state = "PET_MODE" if enable else "IDLE"
            msg = String()
            msg.data = 'pet_on' if enable else 'pet_off'
            scv.pet_cmd_pub.publish(msg)
            for th in self.cam_threads:
                if th.robot_ns == scv.robot_ns:
                    th.is_pet_mode = enable
                    if not enable:
                        th.current_hand_text = ""
                        th.cached_hand_landmarks = None
        names = ", ".join([s.robot_ns.upper() for s in targets])
        self.append_log(f"🐶 [펫 모드 {'ON' if enable else 'OFF'}] 대상: {names}")

    def register_owner_dialog(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "주인 얼굴 사진 선택",
            "",
            "Images (*.png *.jpg *.jpeg)",
            options=QFileDialog.Option.DontUseNativeDialog
        )
        if not file_path:
            return

        ok = any(th.set_owner_image(file_path) for th in self.cam_threads)
        if ok:
            self.append_log("✅ [주인 등록 완료] 펫 모드 SCV가 주인을 알아봅니다!")
        else:
            self.append_log("❌ [주인 등록 실패] 사진에서 정면 얼굴을 찾지 못했습니다.")

    def clear_owner_data(self):
        for th in self.cam_threads:
            th.clear_owner_image()
        self.append_log("🗑️ [주인 데이터 삭제] 등록된 주인 얼굴 정보가 초기화되었습니다.")


    def on_owner_detected(self, robot_ns):
        scv = next((a for a in self.agents if a.robot_ns == robot_ns), None)
        if scv and scv.state == "PET_MODE":
            self.append_log(f"💛 [{robot_ns.upper()}] 주인 발견! 꼬리를 흔듭니다!")
            msg = String()
            msg.data = 'owner_found'
            scv.pet_cmd_pub.publish(msg)

    def start_rps_game(self):
        pet_scvs = [s for s in self.minimap.selected_scvs if s.state == "PET_MODE"]
        if not pet_scvs:
            self.append_log("⚠️ [가위바위보] 펫 모드가 켜진 SCV를 선택해주세요.")
            return
        target = pet_scvs[0]
        if target.robot_ns in self.pet_idle_timers and self.pet_idle_timers[target.robot_ns]:
            self.pet_idle_timers[target.robot_ns].stop()
        self.append_log(f"🎮 [{target.robot_ns.upper()}] 가위바위보! 2초 뒤 카메라에 손을 보여주세요!")
        
        lcd_msg = String()
        lcd_msg.data = 'countdown'
        target.pet_lcd_pub.publish(lcd_msg)
        QTimer.singleShot(2000, lambda: self._enable_rps_capture(target.robot_ns))

    def _enable_rps_capture(self, robot_ns):
        for th in self.cam_threads:
            if th.robot_ns == robot_ns:
                th.rps_listening = True

    def on_rps_hand_detected(self, robot_ns, user_hand):
        scv = next((a for a in self.agents if a.robot_ns == robot_ns), None)
        if not scv:
            return
        bot_hand = random.choice(["ROCK", "SCISSORS", "PAPER"])
        
        lcd_msg = String()
        lcd_msg.data = bot_hand.lower()  # 'rock', 'scissors', 'paper'
        scv.pet_lcd_pub.publish(lcd_msg)

        if user_hand == bot_hand:
            result, res_kr = "draw", "무승부"
        elif (bot_hand == "ROCK" and user_hand == "SCISSORS") or \
             (bot_hand == "SCISSORS" and user_hand == "PAPER") or \
             (bot_hand == "PAPER" and user_hand == "ROCK"):
            result, res_kr = "win", "파이 승리! 🎉"
        else:
            result, res_kr = "lose", "파이 패배 😢"

        self.append_log(f"🎲 [{robot_ns.upper()}] 사람({user_hand}) vs 파이({bot_hand}) -> {res_kr}")
        
        def send_reaction():
            r_msg = String()
            r_msg.data = f"rps_{result}"
            scv.pet_cmd_pub.publish(r_msg)
            l_msg = String()
            l_msg.data = result
            scv.pet_lcd_pub.publish(l_msg)

            self._schedule_pet_idle_return(robot_ns, 15000)

        QTimer.singleShot(1200, send_reaction)

    def _schedule_pet_idle_return(self, robot_ns, delay_ms=15000):
        if robot_ns in self.pet_idle_timers and self.pet_idle_timers[robot_ns] is not None:
            self.pet_idle_timers[robot_ns].stop()

        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda: self._auto_return_from_pet(robot_ns))
        timer.start(delay_ms)
        self.pet_idle_timers[robot_ns] = timer

    def _auto_return_from_pet(self, robot_ns):
        scv = next((a for a in self.agents if a.robot_ns == robot_ns), None)
        if not scv or scv.state != "PET_MODE":
            return

        scv.cancel_nav_goal()
        scv.state = "IDLE"

        msg = String()
        msg.data = 'pet_off'
        scv.pet_cmd_pub.publish(msg)

        for th in self.cam_threads:
            if th.robot_ns == robot_ns:
                th.is_pet_mode = False
                th.rps_listening = False
                th.current_hand_text = ""
                th.cached_hand_landmarks = None

        self.append_log(f"💤 [{robot_ns.upper()}] 가위바위보 후 15초 무반응 -> IDLE 상태 복귀")



    def closeEvent(self, event):
        self.fms_timer.stop()
        self.fms.stop_mission()
        self.close_rviz2()  
        for th in self.cam_threads:
            th.stop()
        event.accept()


def main():
    os.environ['ROS_DOMAIN_ID'] = '17'
    rclpy.init()
    scv1 = SCVAgentNode('scv_1', priority=1)
    scv2 = SCVAgentNode('scv_2', priority=2)
    scv3 = SCVAgentNode('scv_3', priority=3)
    agents = [scv1, scv2, scv3]

    executor = MultiThreadedExecutor()
    for a in agents:
        executor.add_node(a)

    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()

    app = QApplication(sys.argv)
    # 임시 로그 콜백 연결 후 UI 생성
    logs = []
    fms = FMSController(agents, lambda msg: logs.append(msg))
    win = StarCraftFMSWindow(agents, fms)
    fms.log = win.append_log
    for m in logs:
        win.append_log(m)

    win.show()
    exit_code = app.exec()

    executor.shutdown()
    for a in agents:
        a.destroy_node()
    rclpy.shutdown()
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
