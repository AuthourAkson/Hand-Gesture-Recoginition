import cv2
import numpy as np
import os
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# 加载数据
def load_data(data_dir):
    images = []
    labels = []
    # 标签字典扩展到0-9
    label_dict = {str(i):i for i in range(10)}

    for folder in os.listdir(data_dir):
        label = label_dict[folder]
        folder_path = os.path.join(data_dir, folder)
        for file in os.listdir(folder_path):
            img_path = os.path.join(folder_path, file)
            img = cv2.imread(img_path)
            img = cv2.resize(img, (64, 64))
            img = img / 255.0
            images.append(img)
            labels.append(label)

    return np.array(images), to_categorical(np.array(labels))


# 构建模型
def create_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


# 主程序
if __name__ == "__main__":
    # 加载数据
    X_train, y_train = load_data(r"D:\Gesture_Project\data\train")
    X_test, y_test = load_data(r"D:\Gesture_Project\data\test")

    # 创建模型
    model = create_model()
    model.summary()

    # 数据增强
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True
    )

    # 训练
    history = model.fit(
        train_datagen.flow(X_train, y_train, batch_size=32),
        epochs=20,
        validation_data=(X_test, y_test)
    )

    # 保存模型
    model.save("models/gesture_model.h5")
    print("Model saved!")
