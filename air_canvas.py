import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# 1. 기본 설정 및 파라미터
# ==========================================
# 초록색 공 기준 LAB 범위 (사용할 공 색상에 맞게 조정 가능)
BALL_LOWER_LAB = np.array([30, 60, 90], dtype=np.uint8)
BALL_UPPER_LAB = np.array([230, 115, 180], dtype=np.uint8)

# 그리기 설정 (단색: BGR 기준 하늘색/형광색 계열)
DRAW_COLOR = (255, 255, 0)  # Cyan
DRAW_THICKNESS = 6
ERASE_THICKNESS = 35
MIN_CONTOUR_AREA = 500      # 노이즈 무시용 최소 면적

# MediaPipe 손가락 각도 임계값
ANGLE_THRESHOLD = 160
FINGER_TIPS = (4, 8, 12, 16, 20)
FINGER_ANGLE_POINTS = (
    (1, 2, 3),      # 엄지
    (5, 6, 7),      # 검지
    (9, 10, 11),    # 중지
    (13, 14, 15),   # 약지
    (17, 18, 19),   # 소지
)


# ==========================================
# 2. 유틸리티 함수
# ==========================================
def calculate_angle(p1, p2, p3):
    """중간 관절(p2) 기준 손가락 각도 계산"""
    v1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    v2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])
    mag1, mag2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if mag1 == 0 or mag2 == 0:
        return 0.0
    cosine = np.clip(np.dot(v1, v2) / (mag1 * mag2), -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def count_extended_fingers(hand_landmarks):
    """한 손에서 펼쳐진 손가락 개수 계산"""
    count = 0
    for idx1, idx2, idx3 in FINGER_ANGLE_POINTS:
        angle = calculate_angle(
            hand_landmarks[idx1],
            hand_landmarks[idx2],
            hand_landmarks[idx3],
        )
        if angle >= ANGLE_THRESHOLD:
            count += 1
    return count


def init_kalman_filter():
    """OpenCV Kalman Filter 초기화 (상태: [x, y, vx, vy], 측정: [x, y])"""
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
# 3. 모델 및 카메라 파이프라인 초기화
# ==========================================
base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=2)
hand_detector = vision.HandLandmarker.create_from_options(options)
connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

# Jetson CSI 카메라 GStreamer 파이프라인
pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

# 전처리 및 추적 객체 준비
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
kalman = init_kalman_filter()

# 상태 변수
canvas = None
found_ball = False
prev_point = None
last_radius = 20

# ==========================================
# 4. 메인 루프
# ==========================================
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    # 1) 이미지 조정 (카메라 장착 방향에 맞게 1: 좌우반전, 0: 상하반전, -1: 상하좌우반전)
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    if canvas is None:
        canvas = np.zeros_like(frame)

    # 2) 전처리 & Image Enhancement (Gaussian Blur + LAB + CLAHE)
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_enhanced = clahe.apply(l_ch)
    enhanced_lab = cv2.merge((l_enhanced, a_ch, b_ch))

    # 3) Color Segmentation & Morphological Operation
    mask = cv2.inRange(enhanced_lab, BALL_LOWER_LAB, BALL_UPPER_LAB)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, morph_kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, morph_kernel, iterations=2)

    # 4) Contour Detection (최대 영역 선택 + 무게중심 + 반지름)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected_center = None

    if len(contours) > 0:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) >= MIN_CONTOUR_AREA:
            (cx_c, cy_c), radius = cv2.minEnclosingCircle(largest)
            last_radius = max(int(radius), 15)

            M = cv2.moments(largest)
            if M["m00"] != 0:
                detected_center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
            else:
                detected_center = (int(cx_c), int(cy_c))

            # 검출된 공 파란색 원 표시
            cv2.circle(frame, detected_center, last_radius, (255, 0, 0), 2)
            cv2.circle(frame, detected_center, 4, (255, 0, 0), -1)

            if not found_ball:
                kalman.statePre = np.array(
                    [[detected_center[0]], [detected_center[1]], [0.0], [0.0]],
                    dtype=np.float32,
                )
                found_ball = True

    # 5) Kalman Filter 객체 추적 (가려져도 부드럽게 위치 예측)
    tracked_center = None
    if found_ball:
        if detected_center is not None:
            z = np.array([[np.float32(detected_center[0])], [np.float32(detected_center[1])]])
            kalman.predict()
            corrected = kalman.correct(z)
            tracked_center = (int(corrected[0, 0]), int(corrected[1, 0]))
        else:
            predicted = kalman.predict()
            tracked_center = (int(predicted[0, 0]), int(predicted[1, 0]))

        # 추적(예측) 위치 노란색 원 표시
        cv2.circle(frame, tracked_center, last_radius, (0, 255, 255), 2)
        cv2.circle(frame, tracked_center, 5, (0, 255, 255), -1)

    # 6) MediaPipe 손 인식
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    hand_result = hand_detector.detect(mp_image)

    # 7) 신체-객체 관계성 분석: 공을 쥐고 있는 손(Holding) vs 제스처 제어 손(Control) 분리
    is_holding = False
    holding_hand_idx = -1
    control_fingers = 0

    if hand_result.hand_landmarks:
        # 각 손의 픽셀 좌표 계산 및 스켈레톤 시각화
        hands_points = []
        for hand in hand_result.hand_landmarks:
            pts = [(int(p.x * w), int(p.y * h)) for p in hand]
            hands_points.append(pts)

            for c in connections:
                cv2.line(frame, pts[c.start], pts[c.end], (0, 255, 0), 2)
            for i, pt in enumerate(pts):
                color = (0, 0, 255) if i in FINGER_TIPS else (255, 0, 0)
                cv2.circle(frame, pt, 5 if i in FINGER_TIPS else 3, color, -1)

        # 공과 가장 가까운 손이 일정 거리 이내면 '공을 들고 있음(Holding)'으로 판정
        if tracked_center is not None:
            hold_threshold = max(last_radius * 2.0, 60)  # 공 반지름의 2배 이내
            min_dist = float("inf")

            for idx, pts in enumerate(hands_points):
                # 손의 모든 관절 중 공 중심과 가장 가까운 거리
                dist = min(
                    np.hypot(pt[0] - tracked_center[0], pt[1] - tracked_center[1])
                    for pt in pts
                )
                if dist < min_dist:
                    min_dist = dist
                    if dist <= hold_threshold:
                        is_holding = True
                        holding_hand_idx = idx

        # 공을 쥐고 있지 않은 다른 손의 펼쳐진 손가락 개수로 모드 결정
        for idx, hand in enumerate(hand_result.hand_landmarks):
            if idx != holding_hand_idx:
                control_fingers = count_extended_fingers(hand)
                break

    # 8) 모드 결정 및 캔버스 그리기/지우기
    mode = "IDLE"
    if is_holding and tracked_center is not None:
        if control_fingers == 2:
            mode = "DRAW"
            if prev_point is not None:
                cv2.line(canvas, prev_point, tracked_center, DRAW_COLOR, DRAW_THICKNESS)
            prev_point = tracked_center

        elif control_fingers == 3:
            mode = "ERASE"
            if prev_point is not None:
                cv2.line(canvas, prev_point, tracked_center, (0, 0, 0), ERASE_THICKNESS)
            cv2.circle(frame, tracked_center, ERASE_THICKNESS // 2, (0, 0, 255), 2)
            prev_point = tracked_center

        elif control_fingers == 5:
            mode = "CLEAR ALL"
            canvas[:] = 0
            prev_point = None
        else:
            prev_point = None
    else:
        prev_point = None

    # 9) 캔버스 오버레이 합성 (검정 배경 제외하고 선명하게 덮어쓰기)
    canvas_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv_mask = cv2.threshold(canvas_gray, 1, 255, cv2.THRESH_BINARY_INV)
    inv_mask_bgr = cv2.cvtColor(inv_mask, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv_mask_bgr)
    frame = cv2.bitwise_or(frame, canvas)

    # 10) 상태 정보 텍스트 오버레이
    hold_text = "HOLDING BALL" if is_holding else "NOT HOLDING"
    hold_color = (0, 255, 0) if is_holding else (0, 0, 255)

    cv2.putText(frame, f"Mode: {mode}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.putText(frame, f"Ball: {hold_text}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, hold_color, 2)
    cv2.putText(frame, f"Control Fingers: {control_fingers}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, "[2: Draw | 3: Erase | 5: Clear | q: Quit]", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    cv2.imshow("Air Canvas Project", frame)

hand_detector.close()
cap.release()
cv2.destroyAllWindows()
