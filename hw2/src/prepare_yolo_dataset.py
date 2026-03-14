import os
import shutil
import random
import cv2
from tqdm import tqdm

# root/
#     data/
#         train/
#         test/
#     src/
#         drone.yaml
#     datasets/
#         images/
#             train/
#             val/
#             test/
#         lables/
#             train/
#             val/
src_dir = os.path.dirname(os.path.abspath(__file__))       # hw2/src
root_dir = os.path.dirname(src_dir)                        # hw2
data_dir = os.path.join(root_dir, "data")
train_img_dir = os.path.join(data_dir, "train")
test_img_dir = os.path.join(data_dir, "test")
data_yaml = os.path.join(src_dir, "drone.yaml")       # drone.yaml 在 src 裡

output_root = os.path.join(root_dir, "datasets", "drone")
img_out = os.path.join(output_root, "images")
label_out = os.path.join(output_root, "labels")

# ========== 可調參數 ==========
split_ratio = 0.9  # train / val split ratio
img_exts = (".jpg", ".jpeg", ".png")

# ========== 建立資料夾結構 ==========
for sub in ["train", "val", "test"]:
    os.makedirs(os.path.join(img_out, sub), exist_ok=True)
for sub in ["train", "val"]:
    os.makedirs(os.path.join(label_out, sub), exist_ok=True)

# ========== 工具函式 ==========
def read_unnormalized_label(label_path, img_w, img_h):
    boxes = []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().replace(" ", ",").split(",")
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            x, y, w, h = map(float, parts[1:5])
            # pixel → normalized YOLO (xc, yc, w, h)
            xc = (x + w / 2) / img_w
            yc = (y + h / 2) / img_h
            w /= img_w
            h /= img_h
            boxes.append((cls, xc, yc, w, h))
    return boxes

def write_yolo_label(out_path, boxes):
    with open(out_path, "w") as f:
        for cls, xc, yc, w, h in boxes:
            f.write(f"{cls} {xc:g} {yc:g} {w:g} {h:g}\n")

# ========== 主程式 ==========
def main():
    print("📂 準備 YOLO 格式資料集中...")

    # 取得所有訓練影像
    all_imgs = [f for f in os.listdir(train_img_dir) if f.lower().endswith(img_exts)]
    random.shuffle(all_imgs)

    split_idx = int(len(all_imgs) * split_ratio)
    train_imgs = all_imgs[:split_idx]
    val_imgs = all_imgs[split_idx:]

    print(f"共 {len(all_imgs)} 張影像 → train: {len(train_imgs)}, val: {len(val_imgs)}")

    for phase, img_list in tqdm(zip(["train", "val"], [train_imgs, val_imgs]), desc="Preparing dataset"):
        for img_name in img_list:
            img_path = os.path.join(train_img_dir, img_name)
            label_name = os.path.splitext(img_name)[0] + ".txt"
            label_path = os.path.join(train_img_dir, label_name)

            img = cv2.imread(img_path)
            if img is None:
                print(f"⚠️ 無法讀取影像: {img_path}")
                continue
            h, w = img.shape[:2]

            # 若標籤存在就轉換
            if os.path.exists(label_path):
                boxes = read_unnormalized_label(label_path, w, h)
                if boxes:
                    out_label_path = os.path.join(label_out, phase, label_name)
                    write_yolo_label(out_label_path, boxes)

            # 複製影像
            shutil.copy(img_path, os.path.join(img_out, phase, img_name))

    # 處理 test 資料
    test_imgs = [f for f in os.listdir(test_img_dir) if f.lower().endswith(img_exts)]
    for img_name in test_imgs:
        shutil.copy(os.path.join(test_img_dir, img_name), os.path.join(img_out, "test", img_name))

    # 複製 drone.yaml
    if os.path.exists(data_yaml):
        shutil.copy(data_yaml, os.path.join(output_root, "drone.yaml"))
        print("✅ 已複製 drone.yaml → datasets/drone/")

    print("✅ YOLO 資料集準備完成！")
    print(f"train: {len(train_imgs)}, val: {len(val_imgs)}, test: {len(test_imgs)}")

if __name__ == "__main__":
    main()
