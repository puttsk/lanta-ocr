from transformers import pipeline, infer_device
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

import torch

# Get device for running models
device = infer_device()

model = Qwen2_5_VLForConditionalGeneration.from_pretrained("scb10x/typhoon-ocr-7b", torch_dtype=torch.bfloat16 ).eval()
processor = AutoProcessor.from_pretrained("scb10x/typhoon-ocr-7b")

