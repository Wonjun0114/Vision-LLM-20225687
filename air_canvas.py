import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# 1. 기본 설정 및 파라미터
# ==========================================
FRAME_W, FRAME_H = 1280, 720  # 원본 해상도 유지
PROC_SCALE = 0.5              # 내부 연산용 축소 비율 (640x360)
PROC_W, PROC_H = int(FRAME_W * PROC_SCALE), int(FRAME_H * PROC_SCALE)

# 초록색 공 기준 LAB 범위 (사용할 공 색상에 맞게 조정)
BALL_LOWER_LAB = np.array([30, 60, 90], dtype=np.uint8)
BALL_UPPER_LAB = np.array([230, 115, 180], dtype=np.uint8)

# 그리기 설정 (1280x720 기준)
DRAW_COLOR = (255, 255, 0)   # 단색 (Cyan)
DRAW_THICKNESS = 6
ERASE_THICKNESS = 40
MIN_CONTOUR_AREA = 150       # 640x360 연산 프레임 기준 최소 면적

# 가려짐(Occlusion) 버퍼 프레임 수
MAX_MISSING_HAND_FRAMES = 8
MAX_MISSING_BALL_FRAMES = 10

FINGER_TIPS = (4, 8, 12, 16, 20)


# ==========================================
# 2. 유틸리티 함수
# ==========================================
def count_extended_fingers(pts):
    """2D 픽셀 좌표 기반 손가락 펼침 판정 (z 노이즈 제거)"""
    wrist = np.array(pts[0], dtype=np.float32)
    count = 0

    # 검지(8 vs 6), 중지(12 vs 10), 약지(16 vs 14), 소지(20 vs 18)
    for tip_idx, pip_idx in ((8, 6), (12, 10), (16, 14), (20, 18)):
        dist_tip = np.linalg.norm(np.array(pts[tip_idx]) - wrist)
        dist_pip = np.linalg.norm(np.array(pts[pip_idx]) - wrist)
        if dist_tip > dist_pip * 1.12:
            count += 1

    # 엄지(4): 새끼손가락 뿌리(17) 기준 거리 비교
    pinky_mcp = np.array(pts[17], dtype=np.float32)
    if np.linalg.norm(np.array(pts[4]) - pinky_mcp) > np.linalg.norm(np.array(pts[2]) - pinky_mcp) * 1.15:
        count += 1

    return count


def init_kalman_filter():
    """OpenCV Kalman Filter 초기화"""
    kalman = cv2.KalmanFilter(4, 2)
    kalman.transitionMatrix = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)
    kalman.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ], dtype=np.float32)
    kalman.processNoiseCov = np.array([
        [1e-2, 0, 0, 0],
        [0, 1e-2, 0, 0],
        [0, 0, 5e-2, 0],
        [0, 0, 0, 5e-2],
    ], dtype=np.float32)
    kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
    kalman.errorCovPost = np.eye(4, dtype=np.float32)
    return kalman


# ==========================================
# 3. 모델(VIDEO 모드) 및 카메라 파이프라인 초기화
# ==========================================
base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_option,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)
hand_detector = vision.HandLandmarker.create_from_options(options)
connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

# Jetson CSI 카메라 GStreamer 파이프라인 (1280x720 유지)
pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    f"video/x-raw(memory:NVMM), width={FRAME_W}, height={FRAME_H}, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
kalman = init_kalman_filter()

# 상태 변수 (1280x720 캔버스)
canvas = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
found_ball = False
prev_point = None
last_radius = 25

missing_ball_frames = 0
missing_hand_frames = 0
last_is_holding = False
last_finger_count = 0
start_time = time.monotonic()

# ==========================================
# 4. 메인 루프
# ==========================================
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    # 1) 이미지 조정 (1280x720 원본)
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    # 내부 연산 전용 축소 프레임 생성 (640x360)
    small_frame = cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_LINEAR)

    # 2) 전처리 & Image Enhancement (축소 프레임에서 수행)
    blurred = cv2.GaussianBlur(small_frame, (5, 5), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    enhanced_lab = cv2.merge((clahe.apply(l_ch), a_ch, b_ch))

    # 3) Color Segmentation & Morphological Operation
    mask = cv2.inRange(enhanced_lab, BALL_LOWER_LAB, BALL_UPPER_LAB)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, morph_kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, morph_kernel, iterations=2)

    # 4) Contour Detection (검출 후 원본 1280x720 좌표로 스케일 복원)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected_center = None
    inv_scale = 1.0 / PROC_SCALE

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) >= MIN_CONTOUR_AREA:
            (cx_c, cy_c), radius = cv2.minEnclosingCircle(largest)
            last_radius = max(int(radius * inv_scale), 20)

            M = cv2.moments(largest)
            if M["m00"] != 0:
                cx = int((M["m10"] / M["m00"]) * inv_scale)
                cy = int((M["m01"] / M["m00"]) * inv_scale)
            else:
                cx, cy = int(cx_c * inv_scale), int(cy_c * inv_scale)

            detected_center = (cx, cy)
            cv2.circle(frame, detected_center, last_radius, (255, 0, 0), 2)

            if not found_ball:
                kalman.statePre = np.array(
                    [[detected_center[0]], [detected_center[1]], [0.0], [0.0]],
                    dtype=np.float32,
                )
                found_ball = True

    # 5) Kalman Filter 객체 추적 (1280x720 좌표계 기준)
    tracked_center = None
    if found_ball:
        if detected_center is not None:
            missing_ball_frames = 0
            z = np.array([[np.float32(detected_center[0])], [np.float32(detected_center[1])]])
            kalman.predict()
            corrected = kalman.correct(z)
            tracked_center = (int(corrected[0, 0]), int(corrected[1, 0]))
        else:
            missing_ball_frames += 1
            if missing_ball_frames <= MAX_MISSING_BALL_FRAMES:
                predicted = kalman.predict()
                tracked_center = (int(predicted[0, 0]), int(predicted[1, 0]))
            else:
                found_ball = False
                prev_point = None

        if tracked_center is not None:
            cv2.circle(frame, tracked_center, last_radius, (0, 255, 255), 2)
            cv2.circle(frame, tracked_center, 5, (0, 255, 255), -1)

    # 6) MediaPipe VIDEO 모드 손 인식 (축소 프레임으로 추론, 좌표는 정규화되어 원본 w, h에 자동 매핑)
    rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small)
    timestamp_ms = int((time.monotonic() - start_time) * 1000)
    hand_result = hand_detector.detect_for_video(mp_image, timestamp_ms)

    if hand_result.hand_landmarks:
        missing_hand_frames = 0
        hand = hand_result.hand_landmarks[0]
        pts = [(int(p.x * w), int(p.y * h)) for p in hand]

        for c in connections:
            cv2.line(frame, pts[c.start], pts[c.end], (0, 255, 0), 2)
        for i, pt in enumerate(pts):
            color = (0, 0, 255) if i in FINGER_TIPS else (255, 0, 0)
            cv2.circle(frame, pt, 6 if i in FINGER_TIPS else 4, color, -1)

        is_holding = False
        if tracked_center is not None:
            hold_threshold = max(last_radius * 2.5, 80)
            min_dist = min(
                np.hypot(pt[0] - tracked_center[0], pt[1] - tracked_center[1])
                for pt in pts
            )
            if min_dist <= hold_threshold:
                is_holding = True

        finger_count = count_extended_fingers(pts)
        last_is_holding = is_holding
        last_finger_count = finger_count
    else:
        missing_hand_frames += 1
        if missing_hand_frames <= MAX_MISSING_HAND_FRAMES and last_is_holding:
            is_holding = True
            finger_count = last_finger_count
        else:
            is_holding = False
            finger_count = 0
            last_is_holding = False

    # 7) 모드 결정 및 캔버스 그리기/지우기
    mode = "IDLE"
    if is_holding and tracked_center is not None:
        if finger_count == 2:
            mode = "DRAW"
            if prev_point is not None:
                cv2.line(canvas, prev_point, tracked_center, DRAW_COLOR, DRAW_THICKNESS)
            prev_point = tracked_center

        elif finger_count == 3:
            mode = "ERASE"
            if prev_point is not None:
                cv2.line(canvas, prev_point, tracked_center, (0, 0, 0), ERASE_THICKNESS)
            cv2.circle(frame, tracked_center, ERASE_THICKNESS // 2, (0, 0, 255), 2)
            prev_point = tracked_center

        elif finger_count == 5:
            mode = "CLEAR ALL"
            canvas[:] = 0
            prev_point = None
        else:
            prev_point = None
    else:
        prev_point = None

    # 8) 캔버스 오버레이 합성 (1280x720)
    non_zero = np.any(canvas != 0, axis=2)
    frame[non_zero] = canvas[non_zero]

    # 9) 상태 정보 오버레이
    hold_text = "HOLDING" if is_holding else "NOT HOLDING"
    hold_color = (0, 255, 0) if is_holding else (0, 0, 255)

    cv2.putText(frame, f"Mode: {mode}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.putText(frame, f"Ball: {hold_text} | Fingers: {finger_count}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, hold_color, 2)
    cv2.putText(frame, "[2:Draw | 3:Erase | 5:Clear | q:Quit]", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)

    cv2.imshow("Air Canvas Project", frame)

hand_detector.close()
cap.release()
cv2.destroyAllWindows()
