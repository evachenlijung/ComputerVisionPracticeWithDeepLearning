# Long-Tailed Object Detection

## Setup environment
```
conda create -n cvpdl_hw2_test python=3.11 -y
conda activate cvpdl_hw2_test
conda install pytorch==2.5.1 torchvision==0.20.1 pytorch-cuda=12.1 -c pytorch -c nvidia -y
pip install -r requirements.txt
```

## Data preparation
Unzip the data downloaded from [Kaggle](https://www.kaggle.com/competitions/ntu-cvpdl-2025-hw-2) under the root directory, and name the foler of `train` and `test` as `data`.
Run under `src` folder to process data from `data` to `datasets/drone`
```
cd src
python prepare_yolo_dataset.py
```

## File structure
```
root
├─data
│  ├─test
│  └─train
├─datasets # created while executing prepare_yolo_dataset.py
│  └─drone
│      ├─images
│      │  ├─test
│      │  ├─train
│      │  └─val
│      └─labels
│          ├─train
│          └─val
└─src
    └─output # created after while predicting
```


## Train, evaluate and predict
```
python main.py
```
and the prediction csv file will be at `{root}/src/output/{timestamp}_output.csv`
