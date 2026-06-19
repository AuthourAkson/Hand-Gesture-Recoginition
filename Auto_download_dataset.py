import os
import shutil

# 原始数据集路径
source_dir = r"leapGestRecog"  # 根据你的实际路径调整

# 目标路径
train_dir = "data/train"
test_dir = "data/test"

# 定义手势类别到标签的映射
gesture_mapping = {
    "01_palm": 0,
    "02_l": 1,
    "03_fist": 2,
    "04_fist_moved": 3,
    "05_thumb": 4,
    "06_index": 5,
    "07_ok": 6,
    "08_palm_moved": 7,
    "09_c": 8,
    "10_down": 9   # 假设选择06_index作为第5类
}

# 创建目标文件夹
for label in gesture_mapping.values():
    os.makedirs(os.path.join(train_dir, str(label)), exist_ok=True)
    os.makedirs(os.path.join(test_dir, str(label)), exist_ok=True)

# 遍历原始数据集
for user_folder in os.listdir(source_dir):
    user_path = os.path.join(source_dir, user_folder)

    # 跳过非文件夹的文件
    if not os.path.isdir(user_path):
        continue

    # 判断是训练集还是测试集
    user_id = int(user_folder)
    if user_id <= 7:  # 用户00-07为训练集
        target_base = train_dir
    else:  # 用户08-09为测试集
        target_base = test_dir

    # 遍历用户的手势文件夹
    for gesture_folder in os.listdir(user_path):
        gesture_path = os.path.join(user_path, gesture_folder)

        # 只处理我们定义的6种手势
        if gesture_folder not in gesture_mapping:
            continue

        label = gesture_mapping[gesture_folder]
        target_folder = os.path.join(target_base, str(label))

        # 复制所有图片
        for file in os.listdir(gesture_path):
            src = os.path.join(gesture_path, file)
            dst = os.path.join(target_folder, file)
            shutil.copy(src, dst)
            print(f"Copied: {src} → {dst}")

print("数据整理完成！")