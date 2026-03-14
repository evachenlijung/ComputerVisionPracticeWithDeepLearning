import os
from pathlib import Path

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 360
CLASS_ID = 0 

INPUT_FILENAME = os.path.normpath(r"..\datasets\swine\train\gt.txt")
OUTPUT_DIR = os.path.normpath(r"..\datasets\swine\train\labels")
TRAIN_IMAGES_FOLDER = os.path.normpath(r"..\datasets\swine\train\img")
# ---

def get_image_id_to_filename_map(image_folder):
    img_map = {}
    existing_image_ids = set()
    for img_file in Path(image_folder).iterdir():
        if img_file.is_file() and img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
            try:
                numeric_id = int(img_file.stem)
                img_map[numeric_id] = img_file.name
                existing_image_ids.add(numeric_id)
            except ValueError:
                print(f"警告：無法從檔名 '{img_file.name}' 解析出數值 ID，跳過。")
    return img_map, existing_image_ids

def convert_and_split_yolo(input_file, output_dir, img_w, img_h, class_id, image_id_map, existing_image_ids):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已創建輸出資料夾: {output_dir}")

    image_data_buffer = {}

    try:
        with open(input_file, 'r') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"錯誤：找不到輸入檔案 {input_file}。")
        return

    for line in lines:
        line = line.strip()
        if not line:
            continue

        try:
            parts = [float(p) for p in line.split(',')]
            if len(parts) != 5:
                print(f"警告：跳過格式不正確的行: {line}")
                continue

            img_id, x_left, y_top, w_abs, h_abs = parts
            img_id = int(img_id)

            if img_id not in existing_image_ids:
                print(f"警告：Image ID {img_id} 在圖像資料夾中不存在，跳過其標籤。")
                continue

        except ValueError:
            print(f"警告：跳過包含非數字值的行: {line}")
            continue

        # 計算並正規化座標
        x_center_abs = x_left + w_abs / 2
        y_center_abs = y_top + h_abs / 2

        x_norm = x_center_abs / img_w
        y_norm = y_center_abs / img_h
        w_norm = w_abs / img_w
        h_norm = h_abs / img_h

        yolo_line = f"{class_id} {x_norm:.6f} {y_norm:.6f} {w_norm:.6f} {h_norm:.6f}\n"

        if img_id not in image_data_buffer:
            image_data_buffer[img_id] = []
        image_data_buffer[img_id].append(yolo_line)

    for img_id, data_lines in image_data_buffer.items():
        original_filename = image_id_map.get(img_id) 
        if original_filename:
            label_filename = Path(original_filename).stem + '.txt'
            output_filepath = os.path.join(output_dir, label_filename)
            with open(output_filepath, 'w') as f:
                f.writelines(data_lines)
            print(f"已寫入檔案: {output_filepath} (包含 {len(data_lines)} 個物件)")
        else:
            print(f"錯誤：Image ID {img_id} 存在於 gt.txt 但未在圖像資料夾中找到對應檔名。")


if __name__ == '__main__':
    image_id_map, existing_image_ids = get_image_id_to_filename_map(TRAIN_IMAGES_FOLDER)
    convert_and_split_yolo(INPUT_FILENAME, OUTPUT_DIR, IMAGE_WIDTH, IMAGE_HEIGHT, CLASS_ID, image_id_map, existing_image_ids)