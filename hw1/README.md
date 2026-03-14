# Object Detection

## Installation 
Change directory to the root directory of requirements.txt first.
```
conda create -n yolo_env python=3.10 -y
conda activate yolo_env
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia -y
pip install -r requirements.txt
```

## Preprocessing
Get dataset from [Kaggle](https://www.kaggle.com/competitions/ntu-cvpdl-2025-hw-1).
Create some folders, and copy the `src\swine.yaml`, and paste it under `datasets\swine` to make the file structure same as the one below.

    root/
    │
    ├── datasets/
    |   |
    |   └── swine/
    |       |
    |       ├── images/
    |       │    ├── train/
    |       │    ├── val/
    |       │    └── test/
    |       ├── labels/
    |       │    ├── train/
    |       │    └── val/
    |       ├── train/
    |       ├── test/
    |       └── swine.yaml
    |
    ├── src/
    └── requirements.txt

    (The output folder will be created when predicting.)
    │
    └── output/
        └── {timestamp}_predict.csv
Unzip the data zip file under `datasets\swine` then change directory to `src` folder and generate yolo format lables with 
```
cd ./src
python to_yolo_label.py
```
Now we have yolo format label txt files under `datasets\swine\train\labels`.
To make 85% for training and 15% for validation, copy and paste<br>
`00000001.jpg`~`00001076.jpg` under `datasets\swine\train\img` to `datasets\swine\images\train`, <br>
`00000001.txt`~`00001076.txt` under `datasets\swine\train\labels` to `datasets\swine\labels\train`, <br><br>
`00001077.jpg`~`00001270.jpg` under `datasets\swine\train\img` to `datasets\swine\images\val`, <br>
`00001077.txt`~`00001270.txt` under `datasets\swine\train\labels` to `datasets\swine\labels\train`.<br><br>
And finally copy and past the `datasets\swine\test` folder to `datasets\swine\images`.



## Train & Predict
In the root directory of `main.py`, which is `src`, run:
```
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python main.py
```
and the prediction.csv will be at `..\output\{timestamp}_prediction.csv`



