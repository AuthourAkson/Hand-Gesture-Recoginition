import cv2
import numpy as np
from tensorflow.keras.models import load_model

# 加载模型
model = load_model("models/gesture_model.h5")
labels = {i: str(i) for i in range(10)}

# 打开摄像头
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 截取ROI区域（手势区域）
    roi = frame[100:400, 100:400]  # 可根据摄像头画面调整坐标
    roi = cv2.resize(roi, (64, 64))
    roi = roi / 255.0
    roi = np.expand_dims(roi, axis=0)

    # 预测
    prediction = model.predict(roi)
    label = labels[np.argmax(prediction)]

    # 显示结果
    cv2.putText(frame, f"Gesture: {label}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.rectangle(frame, (100, 100), (400, 400), (0, 255, 0), 2)
    cv2.imshow("Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()