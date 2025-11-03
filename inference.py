from transformers import pipeline, infer_device
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image

import base64
import io
import torch
import json

# Parse commandline arguments

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('-i', '--input', required=True, help="path to input image")
parser.add_argument('-o', '--output', required=True, help="path to output file")
args = parser.parse_args()

# Get device for running models
device = infer_device()

model = Qwen2_5_VLForConditionalGeneration.from_pretrained("scb10x/typhoon-ocr-7b", torch_dtype=torch.bfloat16 ).eval()
processor = AutoProcessor.from_pretrained("scb10x/typhoon-ocr-7b")

model.to(device)

img = Image.open(args.input)
buffered = io.BytesIO()
img = img.convert("RGB")
img.save(buffered, format="JPEG")

base64img = base64.b64encode(buffered.getvalue()).decode("utf-8")

width = float(img.width)
height = float(img.height)
anchor_text = f"""Page dimensions: {width:.1f}x{height:.1f}\n[Image 0x0 to {width:.0f}x{height:.0f}]\n"""

prompt_fn = lambda base_text: (f"Below is an image of a document page along with its dimensions. " + 
                              f"Simply return the markdown representation of this document, presenting tables in markdown format as they naturally appear.\n" +
                              f"If the document contains images, use a placeholder like dummy.png for each image.\n" + 
                              f"Your final output must be in JSON format with a single key `natural_text` containing the response.\n" +
                              f"RAW_TEXT_START\n{base_text}\nRAW_TEXT_END")

prompt = prompt_fn(anchor_text)

print("Prompt:")
print(prompt)

messages = [{
    "role": "user",
    "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64img}"}},
        ],
    }]


text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
main_image = Image.open(io.BytesIO(base64.b64decode(base64img)))

inputs = processor(
          text=[text],
          images=[main_image],
          padding=True,
          return_tensors="pt",
      )
inputs = {key: value.to(device) for (key, value) in inputs.items()}

# Generate the output
output = model.generate(
                  **inputs,
                  temperature=0.1,
                  max_new_tokens=64000,
                  num_return_sequences=1,
                  repetition_penalty=1.2,
                  do_sample=True,
              )
# Decode the output
prompt_length = inputs["input_ids"].shape[1]
new_tokens = output[:, prompt_length:]
text_output = processor.tokenizer.batch_decode(
          new_tokens, skip_special_tokens=True
      )
print(text_output[0])

with open(args.output, 'w') as output:
    output_dict = json.loads(text_output[0])
    output.write(output_dict["natural_text"])

