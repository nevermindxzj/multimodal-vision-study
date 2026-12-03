from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor


def ask(image, question, processor, model):
    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": question}],
    }]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt").to(model.device)
    print("输入序列形状：", tuple(inputs["input_ids"].shape))
    print("图像张量形状：", tuple(inputs["pixel_values"].shape))

    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    prompt_length = inputs["input_ids"].shape[1]
    answer_ids = generated[:, prompt_length:]
    return processor.batch_decode(answer_ids, skip_special_tokens=True)[0].strip()


def main():
    image_path = Path(__file__).with_name("sample.jpg")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("设备：", torch.cuda.get_device_name(0) if device == "cuda" else "CPU")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForVision2Seq.from_pretrained(
        model_id, torch_dtype=dtype, attn_implementation="eager"
    ).to(device).eval()

    questions = [
        "What animals are in the image? Answer in a few words.",
        "How many cats are visible? Answer with one number.",
    ]
    for question in questions:
        print("问题：", question)
        print("回答：", ask(image, question, processor, model))


if __name__ == "__main__":
    main()
