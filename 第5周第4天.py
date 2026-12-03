from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor


def ask(image, question, processor, model):
    messages = [                         # 消息列表，这里只有一条消息
        {
            "role": "user",              # 这条消息是谁发的？用户
            "content": [                 # 这条消息包含什么？按顺序放两项
                {"type": "image"},       # 第一项：图片占位符
                {
                    "type": "text",      # 第二项：一段文字
                    "text": question     # 文字内容取自变量 question
                }
            ]
        }
    ]
    #prompt 可以是给模型的提示词；question 只保存问题本身：`"How many cats are visible?"；prompt 还包含谁在提问、图片放在哪里，以及从哪里开始回答。
    #processor 是预处理器。提问前，把图片和问题整理成模型能接收的张量；回答后，把模型生成的编号翻译成文字。
    # processor 把当前图片处理成 pixel_values；模型前向计算时，视觉编码器和连接模块把像素变成视觉 token
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    #apply_chat_template(...) 套用这个模型的对话模板，把这些信息整理成一个字符串。

    inputs = processor(text=prompt, images=[image], return_tensors="pt").to(model.device)
    # text=prompt：传入刚才整理好的提问文字，里面有图片占位符和问题 How many cats are visible?。
    # images=[image]：传入真正的猫图。`[image]` 是一个列表，里面只有一张图片。
    # return_tensors="pt"：要求预处理器把结果整理成 PyTorch 张量。


    # inputs["input_ids"]     # 从 inputs 中取出输入序列的 token 编号张量
    # inputs["pixel_values"]  # 预处理后的当前图片像素
    #这批有几条输入，每条输入有多少个 token 位置。
    #tuple(...)：把形状转成元组，方便打印。例如 torch.Size([1, 100]) 会显示成 (1, 100)。
    # 1：这次送入模型的是一个样本，即“当前图片 + 关于当前图片的问题”。
    # 100：整理后的输入占了 100 个 token 位置，包括问题文字、对话标记和为图片预留的位置。
    print("输入序列形状：", tuple(inputs["input_ids"].shape))

    print("图像张量形状：", tuple(inputs["pixel_values"].shape))
    #(批次大小, 每个样本的图像视图数, 颜色通道数, 高度, 宽度)

    #模型真正开始回答当前问题的地方。
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        #**inputs 把 inputs 里的各项按名字传给模型。
        # 例如，模型会收到 input_ids=inputs["input_ids"] 和 pixel_values=inputs["pixel_values"]，以及预处理器准备的其他输入。

    prompt_length = inputs["input_ids"].shape[1] #取出输入序列的长度
    answer_ids = generated[:, prompt_length:] #截取模型新生成的回答编号，存到 answer_ids 中。
    # generated = torch.tensor([[11, 12, 13, 81, 82]])
    # #                          原来的输入    新回答
    # prompt_length = 3  #Python 从 0 开始编号，所以索引 3 正好是第四个数 81。
    # answer_ids = generated[:, 3:]  # 得到 tensor([[81, 82]])

    return processor.batch_decode(answer_ids, skip_special_tokens=True)[0].strip()#语言模型结合视觉信息和问题生成回答 token，batch_decode 再把回答编号转换成文字。
    #`batch_decode()` 返回的是字符串列表，即使只问了一张图，结果也放在列表里。因此 [0] 取出的是第一条完整回答
    #回答编号 answer_ids 转成文字，取出第一条回答，去掉首尾空白，
    # answer = answers[0]      # 取出第一条完整回答，得到 " Three. "
    # answer = answer.strip()  # 去掉首尾的空格、换行等，得到 "Three."
    # return answer

def main():
    image_path = Path(__file__).with_name("sample1.jpg")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("设备：", torch.cuda.get_device_name(0) if device == "cuda" else "CPU")
    dtype = torch.float16 if device == "cuda" else torch.float32

    #加载配套的预处理器和模型
    model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForVision2Seq.from_pretrained(
        model_id, torch_dtype=dtype, attn_implementation="eager"
    ).to(device).eval()

    questions = [
        "What animals are in the image? Answer in a few words.",
        "How many dogs are visible? Answer with one number.",
        "What color is the animal in the picture? Answer with one word."
    ]
    for question in questions:
        print("问题：", question)
        print("回答：", ask(image, question, processor, model))


if __name__ == "__main__":
    main()
