import cv2
import numpy as np

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "appsink"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

green_lower = np.array([30, 60, 90], dtype=np.uint8)
green_upper = np.array([230, 115, 180], dtype=np.uint8)

kernel = np.ones((5,5), np.uint8)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

while True:
    ret, frame = cap.read()

    if not ret:
        break

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    # TODO: 각 채널 분리
    l, a, b = cv2.split(lab)

    # TODO: L 채널에 CLAHE 적용 후 강화된 이미지 생성
    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    final_img_enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # TODO: 강화된 이미지로 binary mask 생성
    mask = cv2.inRange(lab, green_lower, green_upper)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # TODO: Binary mask로 외곽선 검출
    contours, _ = cv2.findContours(
        mask,        # binary mask
        cv2.RETR_EXTERNAL,       # 구멍 뚫린 객체의 바깥쪽 테두리만 검출
        cv2.CHAIN_APPROX_SIMPLE  # 직선 경로 위에 있는 픽셀 좌표 전체 대신 꼭짓점 좌표만 저장
    )

    if len(contours) > 0:
        # 가장 큰 contour
        largest_contour = max(contours, key=cv2.contourArea)

        largest_mask = np.zeros_like(mask)
        cv2.drawContours(
            largest_mask,
            [largest_contour],
            -1,
            255,
            thickness=cv2.FILLED
        )
    
        # 가장 큰 contour만 채운 binary mask를 반투명 빨간색으로 overlay
        mask_color = np.zeros_like(final_img_enhanced)
        mask_color[:, :, 2] = largest_mask
        alpha = 0.15
        final_img_enhanced = cv2.addWeighted(final_img_enhanced, 1.0, mask_color, alpha, 0)
    
        # Contour 그리기 (빨간색 외곽선)
        cv2.drawContours(final_img_enhanced, [largest_contour], -1, (0,0,255), 2)    

        (x, y), radius = cv2.minEnclosingCircle(largest_contour)
        center_circle = (int(x), int(y))
        radius = int(radius)

        M = cv2.moments(largest_contour)

        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
        else:
            cX, cY = 0, 0

        centroid = (cX, cY)

        # 노란색 무게중심
        cv2.circle(final_img_enhanced, centroid, 5, (255,255,0), -1)

    cv2.imshow("bin mask", mask)
    cv2.imshow("result", final_img_enhanced)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()