# README

## Setup environment

```bash
> ml cray-python/3.11.7 
> python -m venv venv
> source venv/bin/activate
> pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
> pip install -r requirements.txt 
```

## Download model weights

```bash
> ml cray-python/3.11.7 
> python -m venv venv
> source venv/bin/activate
> source set_download_env.sh 
> python download.py
```

## Submit inference job

```bash
> sbatch submit.sh <input_image> <output_file> 
```
