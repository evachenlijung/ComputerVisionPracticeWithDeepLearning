from ultralytics import YOLO
import os
import re
import csv
import yaml
from datetime import datetime

def main():
    model = YOLO("yolov8x.yaml")

    current_file = os.path.abspath(__file__)
    project_root = os.path.dirname(os.path.dirname(current_file))
    data_yaml = os.path.join(project_root, "datasets", "drone", "drone.yaml")

    model.info()

    results = model.train(
        data=data_yaml,
        epochs=1,
        imgsz=1920,
        batch=1,
        pretrained=False,
        classes=[0,1,2,3],
        patience=100,
        lr0=0.01,
        save=True,
    )

    metrics = model.val(batch=1, imgsz=1280)

    output_dir = os.path.normpath(r"output")
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csvpath = os.path.join(output_dir, f"{timestamp}_prediction.csv")

    # predict on each image in test image folder
    test_img_dir = os.path.normpath(r"..\datasets\drone\images\test")
    # all_files = os.listdir(test_img_dir)

    results = model.predict(
        source=test_img_dir,
        batch=1, 
        imgsz=1920,
        conf=0.01,  
        iou=0.7, 
        save=False,
        verbose=False,
    )

    with open(csvpath, "w", newline="") as f:
        f.write("Image_ID,PredictionString\n")
        for result in results:
            img_name = os.path.basename(result.path)
            img_stem = os.path.splitext(img_name)[0]
            match = re.search(r"(\d+)", img_stem)
            img_id = str(int(match.group(1))) if match else img_stem

            boxes = result.boxes
            if len(boxes) == 0:
                f.write(f"{img_id},\n")
                continue

            conf = boxes.conf.cpu().numpy()
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy()

            row = f"{img_id},"
            for c, (x1, y1, x2, y2), cl in zip(conf, xyxy, cls):
                row += f"{c:g} {x1:g} {y1:g} {x2-x1:g} {y2-y1:g} {int(cl)} "
            f.write(f"{row.strip()}\n")

if __name__ == '__main__':
    main()