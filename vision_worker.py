import json
import math
import os
import time
import cv2
from ultralytics import YOLO

# =========================
# 경로 및 하이퍼파라미터 설정
# =========================
YOLO_MODEL_PATH = "src/models/YOLO/yolo11n_int8.engine"
OUTPUT_DIR = "src/output"
OUTPUT_IMAGE_PATH = os.path.join(OUTPUT_DIR, "vision_output.jpg")
TEMP_IMAGE_PATH = os.path.join(OUTPUT_DIR, "vision_output_temp.jpg")
OUTPUT_JSON_PATH = os.path.join(OUTPUT_DIR, "vision_data.json")
TEMP_JSON_PATH = os.path.join(OUTPUT_DIR, "vision_data_tmp.json")

# CSI 카메라 설정
SENSOR_ID = 0             # 안 열리면 1로 변경
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
FRAMERATE = 30
FLIP_METHOD = 0           # 화면이 뒤집혀 나오면 2로 변경

# 객체 탐지 및 이벤트 설정
TARGET_CLASSES = {"book", "cell phone"}  # COCO 기본 클래스
HOLD_SECONDS = 2.0        # 정지 유지 시간 (초)
MOVE_THRESHOLD = 45.0     # 정지 판정 허용 이동 거리 (픽셀)
COOLDOWN_SECONDS = 6.0    # 연속 트리거 방지 쿨다운 (초)
ROI_PADDING = 15          # 글자가 잘리지 않도록 여백 추가 (픽셀)


def gstreamer_pipeline(
    sensor_id=0,
    width=1280,
    height=720,
    framerate=30,
    flip_method=0,
):
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){width}, height=(int){height}, "
        f"format=(string)NV12, framerate=(fraction){framerate}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, width=(int){width}, height=(int){height}, format=(string)BGRx ! "
        f"videoconvert ! "
        f"video/x-raw, format=(string)BGR ! appsink drop=true"
    )


def save_atomic_capture(frame, obj_info):
    """JSON 메타데이터와 ROI 이미지를 원자적으로 저장합니다."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = obj_info["bbox"]

    # 글자 잘림 방지를 위해 여백 적용 후 프레임 경계 보정
    x1 = max(0, int(x1) - ROI_PADDING)
    y1 = max(0, int(y1) - ROI_PADDING)
    x2 = min(width, int(x2) + ROI_PADDING)
    y2 = min(height, int(y2) + ROI_PADDING)

    roi_image = frame[y1:y2, x1:x2].copy()
    if roi_image.size == 0:
        print("[Vision] ROI 이미지 추출 실패")
        return False

    # 1. JSON 먼저 저장
    vision_dict = {
        "timestamp": time.time(),
        "image_width": width,
        "image_height": height,
        "selected_object": {
            "class": obj_info["class"],
            "confidence": round(obj_info["confidence"], 3),
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        },
    }
    with open(TEMP_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(vision_dict, f, ensure_ascii=False, indent=4)
    os.replace(TEMP_JSON_PATH, OUTPUT_JSON_PATH)

    # 2. ROI 이미지 저장 후 교체 (Agent 트리거)
    success = cv2.imwrite(TEMP_IMAGE_PATH, roi_image)
    if not success:
        print("[Vision] 이미지 저장 실패")
        return False
    os.replace(TEMP_IMAGE_PATH, OUTPUT_IMAGE_PATH)

    print(f"[Vision] 캡처 완료 -> {obj_info['class']} ({obj_info['confidence']:.2f})")
    return True


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    yolo = YOLO(YOLO_MODEL_PATH)

    pipeline = gstreamer_pipeline(
        sensor_id=SENSOR_ID,
        width=CAPTURE_WIDTH,
        height=CAPTURE_HEIGHT,
        framerate=FRAMERATE,
        flip_method=FLIP_METHOD,
    )
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

    if not cap.isOpened():
        print("[Vision] CSI 카메라를 열 수 없습니다. SENSOR_ID 또는 nvargus-daemon 상태를 확인하세요.")
        return

    print("=== Vision Worker 시작 (CSI GStreamer) ===")
    print("책(book)이나 스마트폰(cell phone)을 2초간 고정하면 자동 번역됩니다.")
    print("단축키 | l: 수동 즉시 캡처 | q: 종료")

    anchor_center = None
    anchor_class = None
    hold_start_time = None
    triggered_for_hold = False
    last_trigger_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = yolo.predict(source=frame, conf=0.35, iou=0.5, verbose=False)
        result = results[0]

        # 타겟 클래스(book, cell phone)만 필터링
        target_objects = []
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = result.names[cls_id]
            if cls_name not in TARGET_CLASSES:
                continue

            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
            area = (x2 - x1) * (y2 - y1)
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

            target_objects.append({
                "class": cls_name,
                "confidence": conf,
                "bbox": (x1, y1, x2, y2),
                "center": (cx, cy),
                "area": area,
            })

        display = frame.copy()
        now = time.time()
        selected_obj = None
        status_text = "Waiting for book / cell phone..."

        if target_objects:
            # 카메라에 가장 크게 잡힌 객체 선택
            selected_obj = max(target_objects, key=lambda o: o["area"])
            x1, y1, x2, y2 = map(int, selected_obj["bbox"])
            cx, cy = selected_obj["center"]

            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{selected_obj['class']} {selected_obj['confidence']:.2f}"
            cv2.putText(display, label, (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 정지 상태 체크
            if anchor_center is None or anchor_class != selected_obj["class"]:
                anchor_center = (cx, cy)
                anchor_class = selected_obj["class"]
                hold_start_time = now
                triggered_for_hold = False
            else:
                dist = math.hypot(cx - anchor_center[0], cy - anchor_center[1])
                if dist > MOVE_THRESHOLD:
                    anchor_center = (cx, cy)
                    hold_start_time = now
                    triggered_for_hold = False

            elapsed = now - hold_start_time
            progress = min(1.0, elapsed / HOLD_SECONDS)

            # 진행 게이지 바 표시
            bar_w = int((x2 - x1) * progress)
            cv2.rectangle(display, (x1, y2 + 5), (x1 + bar_w, y2 + 15), (0, 200, 255), -1)

            if not triggered_for_hold and elapsed >= HOLD_SECONDS:
                if now - last_trigger_time >= COOLDOWN_SECONDS:
                    if save_atomic_capture(frame, selected_obj):
                        triggered_for_hold = True
                        last_trigger_time = now
                        status_text = "Captured! Translating..."
                else:
                    remain = COOLDOWN_SECONDS - (now - last_trigger_time)
                    status_text = f"Cooldown: {remain:.1f}s"
            elif triggered_for_hold:
                status_text = "Captured! Move object to scan again."
            else:
                status_text = f"Hold still... {elapsed:.1f}s / {HOLD_SECONDS:.1f}s"
        else:
            anchor_center = None
            anchor_class = None
            hold_start_time = None
            triggered_for_hold = False

        cv2.putText(display, status_text, (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("Vision Translator (YOLO)", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("l"):
            # 수동 트리거 (객체 미탐지 시 화면 중앙 70%를 ROI로 사용)
            if selected_obj is not None:
                save_atomic_capture(frame, selected_obj)
            else:
                h, w = frame.shape[:2]
                fallback_obj = {
                    "class": "manual_region",
                    "confidence": 1.0,
                    "bbox": (w * 0.15, h * 0.15, w * 0.85, h * 0.85),
                }
                save_atomic_capture(frame, fallback_obj)
            last_trigger_time = now

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()