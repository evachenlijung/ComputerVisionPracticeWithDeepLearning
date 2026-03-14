import os
import csv
import yaml
from datetime import datetime
import numpy as np
from ultralytics import YOLO

def main():
    # Load backbone
    model = YOLO("yolo11m.yaml")

    # CHANGE THE PATH TO THE DATASET YAML FILE.
    # assuming:
    #     root/ 
    #     |── datasets\swine\swine.yaml
    #     |── src\main.py
    data_yaml = os.path.normpath(r"..\datasets\swine\swine.yaml")

    train_results = model.train(
        data=data_yaml,
        model="yolo11m.yaml",
        epochs=200,             
        imgsz=640,
        device="0",
        batch=8,               
        workers=8,
        lr0=0.003,              
        optimizer="AdamW",        
        pretrained=False, 
        patience=50,
        box = 8.0,
        cos_lr = True,
        single_cls=True,  
 
        deterministic=True,
        mosaic=1.0,
        mixup=0.2,
        cutmix=0.1,
        multi_scale=True,
        close_mosaic=30,
    )

    # Evaluate the model's performance on the validation set
    metrics = model.val()

    # set output path for prediction.csv and .txt recording paths of none-detected images
    output_dir = os.path.normpath(r"..\output")
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csvpath = os.path.join(output_dir, f"{timestamp}_prediction.csv")

    # predict on each image in test image folder
    test_img_dir = os.path.normpath(r"..\datasets\swine\images\test")
    all_files = os.listdir(test_img_dir)
    with open(csvpath, "w", newline="") as f:
        f.write("Image_ID,PredictionString\n")

        for file in all_files:
            filepath = os.path.join(test_img_dir, file)
            results = model(filepath)  # Predict on an image

            result = results[0]
            img_path = result.path
            img_name = os.path.basename(img_path)
            img_id = img_name.lstrip('0')
            img_id = os.path.splitext(img_id)[0]

            boxes = result.boxes  # Boxes object
            if len(boxes) == 0:
                continue
            
            confidence = boxes.conf.cpu().numpy()  # confidence
            xyxy = boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
            cls = boxes.cls.cpu().numpy()

            row = f"{img_id},"
            for conf, (x1, y1, x2, y2), cls_id in zip(confidence, xyxy, cls):
                row += f"{conf:g} {x1:g} {y1:g} {x2-x1:g} {y2-y1:g} {int(cls_id)} "
            f.write(f"{row.strip()}\n")

if __name__ == '__main__':
    main()