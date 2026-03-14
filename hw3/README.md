# Image Generation for Handwritten Digits

## Download dataset
Download MNIST dataset from [here](https://drive.usercontent.google.com/download?id=1xVCJD6M6sE-tZJYxenLzvuEkSiYXig_F&export=download&authuser=0) and unzip it.
Keep the default directory name `mnist` as `mnist` has already set as default value of `args.data_dir` in `main.py`.

## Environment setup

```
conda create -n cvpdl_hw3 python=3.10 -y
conda activate cvpdl_hw3

conda install pytorch==2.5.1 torchvision==0.20.1 pytorch-cuda=12.1 -c pytorch -c nvidia -y
pip install -r requirements.txt
```

## Train & Generate images
```
python main.py --epochs 30
```
The images generated will be under `./results_{timestamp}`, and the diffusion process will be at `./diffusion_process.png`