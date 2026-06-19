import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# 初始化MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# 加载手势分类模型
model = load_model("models/gesture_model.h5")
labels = {i: str(i) for i in range(10)}  # 手势标签0-9

# 初始化摄像头
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# 检测区域参数
roi_size = 400
roi_x = (1280 - roi_size) // 2
roi_y = (720 - roi_size) // 2

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 镜像翻转画面（更符合直觉）
    frame = cv2.flip(frame, 1)

    # 转换颜色空间为RGB（MediaPipe需要）
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 使用MediaPipe检测手部
    results = hands.process(rgb_frame)

    # 绘制检测区域
    cv2.rectangle(frame, (roi_x, roi_y),
                  (roi_x + roi_size, roi_y + roi_size), (0, 255, 0), 2)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # 绘制手部关键点和连接线
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(
                    color=(255, 0, 0),
                    thickness=2,
                    circle_radius=3
                ),  # <- 补全括号
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=(0, 255, 255),
                    thickness=2
                )  # <- 补全括号
            )  # 函数调用结束

            # 获取手腕根部坐标（Landmark 0）
            height, width, _ = frame.shape
            cx = int(hand_landmarks.landmark[0].x * width)
            cy = int(hand_landmarks.landmark[0].y * height)

            # 在手腕处显示坐标
            cv2.putText(frame, f"({cx},{cy})", (cx + 10, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            # 手势识别（在ROI区域）
            roi = frame[roi_y:roi_y + roi_size, roi_x:roi_x + roi_size]
            if roi.size != 0:
            # 预处理
                roi_resized = cv2.resize(roi, (64, 64))
            roi_normalized = roi_resized / 255.0
            prediction = model.predict(np.expand_dims(roi_normalized, axis=0))

            # 显示结果
            label = labels[np.argmax(prediction)]
            cv2.putText(frame, f"Gesture: {label}", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

            # 显示画面
            cv2.namedWindow("Gesture Recognition", cv2.WINDOW_NORMAL)
            cv2.imshow("Gesture Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

cap.release()
cv2.destroyAllWindows()