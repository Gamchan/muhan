import cv2
import time
from collections import deque
import numpy as np
from ultralytics import YOLO

model = YOLO('/Volumes/Samuel/code/muhan/weights.pt')  # 모델 경로 변경

CONFIDENCE_THRESHOLD = 0.17
STRIKEZONE_WIDTH = 150
STRIKEZONE_HEIGHT = 200
HOMEPLATE_OFFSET = 40

ball_positions = deque(maxlen=64)

# 사용자 조작 BSO 카운트
ball_count = 0
strike_count = 0
out_count = 0

# 직전 투구 결과 텍스트
last_pitch_result = None  # None, "STRIKE", "BALL"
last_evaluated_in_zone = None  # 직전 Enter 시점 strikezone 진입 여부

def ball_in_strike_zone(cx, cy, plate_left, plate_right, stzone_top, stzone_bottom):
    return plate_left <= cx <= plate_right and stzone_top <= cy <= stzone_bottom

def main():
    global ball_count, strike_count, out_count, last_pitch_result, last_evaluated_in_zone

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("웹캠을 열 수 없습니다.")
        return

    prev_time = time.time()
    most_recent_ball = None  # 마지막 탐지된 공 (Enter 키 평가용)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("프레임을 읽을 수 없습니다.")
            break

        h, w, _ = frame.shape
        plate_left = (w - STRIKEZONE_WIDTH) // 2
        plate_right = plate_left + STRIKEZONE_WIDTH
        stzone_top = (h - STRIKEZONE_HEIGHT) // 2
        stzone_bottom = stzone_top + STRIKEZONE_HEIGHT

        # 공 탐지
        results = model(frame)
        found = False
        in_strike_zone = False
        ball_info = None

        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                conf = box.conf[0].item() if hasattr(box, 'conf') else 1.0
                if conf < CONFIDENCE_THRESHOLD:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                radius = int(max((x2 - x1), (y2 - y1)) / 2)
                ball_info = (cx, cy, radius)
                found = True
                in_strike_zone = ball_in_strike_zone(cx, cy, plate_left, plate_right, stzone_top, stzone_bottom)

                # 마지막 탐지된 공(최신 프레임의 값) 저장
                most_recent_ball = (cx, cy, in_strike_zone)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(frame, f"{conf:.2f}", (x1 + 2, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                cv2.circle(frame, (cx, cy), radius, (0, 255, 255), 2)

        if found and ball_info is not None:
            ball_positions.append(ball_info[:2])
            cv2.circle(frame, ball_info[:2], ball_info[2], (0, 0, 255), 2)
            cv2.circle(frame, ball_info[:2], 5, (0, 0, 255), -1)
        else:
            ball_positions.append(None)
            # 공이 감지 안된 프레임에서도 most_recent_ball 값은 직전 감지값을 유지

        # 궤적 표시
        for i in range(1, len(ball_positions)):
            if ball_positions[i - 1] is None or ball_positions[i] is None:
                continue
            thickness = int(np.sqrt(64 / float(i + 1)) * 2.5)
            cv2.line(frame, ball_positions[i - 1], ball_positions[i], (255, 0, 0), thickness)

        # 홈플레이트/스트존 표시
        y_plate = h - HOMEPLATE_OFFSET
        cv2.line(frame, (plate_left, y_plate), (plate_right, y_plate), (0, 255, 0), 6)
        cv2.putText(frame, "HOME PLATE", (plate_left, y_plate - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        zone_color = (0, 255, 0)
        cv2.rectangle(frame, (plate_left, stzone_top), (plate_right, stzone_bottom), zone_color, 3)
        cv2.putText(frame, "STRIKE ZONE", (plate_left, stzone_top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, zone_color, 2)

        # --------------------------
        # 1. 볼/스트라이크/아웃 카운트 항상 상단에 표시
        # --------------------------
        count_text = f"B: {ball_count}   S: {strike_count}   O: {out_count}"
        # 두껍게 테두리/흰색 안쪽 효과
        cv2.putText(frame, count_text, (40, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6)
        cv2.putText(frame, count_text, (40, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)

        # --------------------------
        # 2. 직전 투구(Enter 입력 시)가 strikezone 진입 여부 표시
        # --------------------------
        if last_pitch_result in ["STRIKE", "BALL"]:
            color = (0, 0, 255) if last_pitch_result == "STRIKE" else (255, 0, 0)
            cv2.putText(frame, f"{last_pitch_result}", (w // 2 - 160, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, color, 6)
            cv2.putText(frame, f"{last_pitch_result}", (w // 2 - 160, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 2)

        # FPS
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Baseball ABS Manual BSO", frame)
        key = cv2.waitKey(1) & 0xFF

        # 사용자 키 입력
        if key == ord('q'):
            break
        elif key == ord('b'):
            ball_count = (ball_count + 1) if ball_count < 4 else 0
        elif key == ord('s'):
            strike_count = (strike_count + 1) if strike_count < 3 else 0
        elif key == ord('o'):
            out_count = (out_count + 1) if out_count < 3 else 0
        elif key == ord('r'):
            ball_count = 0
            strike_count = 0
            out_count = 0

        # <<-- Enter 키 입력 시 직전 감지된 공이 스트존 안에 있었는지 판정하여 표시 -->> 
        elif key == 13:  # Enter key
            if most_recent_ball is not None:
                _, _, was_in_zone = most_recent_ball
                last_pitch_result = "STRIKE" if was_in_zone else "BALL"

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
