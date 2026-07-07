"""
推理测试脚本 —— 加载微调后的 QLoRA 模型进行交互测试
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ============================================================
# 配置
# ============================================================
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # 与训练时一致
ADAPTER_PATH = "./qlora_output"              # LoRA 适配器保存路径

# ============================================================
# 加载模型
# ============================================================
def load_model():
    print(f"加载基础模型: {BASE_MODEL}")
    print(f"加载 LoRA 适配器: {ADAPTER_PATH}\n")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    model = PeftModel.from_pretrained(model, ADAPTER_PATH)

    print(f"模型加载完成! VRAM: {torch.cuda.memory_allocated() / 1024**3:.2f} GB\n")
    return model, tokenizer

# ============================================================
# 推理函数
# ============================================================
def generate(model, tokenizer, instruction: str, input_text: str = "", max_new_tokens: int = 128):
    if input_text:
        user_content = f"{instruction}\n\n{input_text}"
    else:
        user_content = instruction

    prompt = f"<|im_start|>system\n你是一个有用的助手。<|im_end|>\n<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 提取 assistant 的回复
    if "<|im_start|>assistant" in response:
        response = response.split("<|im_start|>assistant")[-1].strip()
    return response

# ============================================================
# 测试用例
# ============================================================
def run_tests(model, tokenizer):
    print("=" * 60)
    print("  微调效果测试")
    print("=" * 60 + "\n")

    test_cases = [
        # (instruction, input, 说明)
        ("把下面的句子改写成正式的书面语", "我明天不一定能来", "改写 - 不确定表达"),
        ("把下面的句子改写成正式的书面语", "这个方案你看着办吧", "改写 - 口语指令"),
        ("判断以下评论的情感倾向（积极/消极/中性）", "发货太慢了，包装也破了", "情感 - 明显消极"),
        ("判断以下评论的情感倾向（积极/消极/中性）", "还不错，物有所值", "情感 - 积极"),
        ("纠正下面句子中的错误", "在这次活动中，使大家获得了宝贵的经验", "纠错 - 缺少主语"),
        ("用一句话总结下面的内容", "张明是一名软件工程师，他毕业于清华大学计算机系，目前在字节跳动从事人工智能相关的研究工作，主要负责大语言模型的训练和优化。", "摘要 - 人物介绍"),

        # 泛化测试: 训练集里没有的例子
        ("把下面的句子改写成正式的书面语", "你这个人怎么这么不讲道理", "泛化 - 责备表达"),
        ("判断以下评论的情感倾向（积极/消极/中性）", "还行吧，一般般", "泛化 - 模糊评价"),
    ]

    for instruction, input_text, desc in test_cases:
        print(f"[{desc}]")
        print(f"  指令: {instruction}")
        print(f"  输入: {input_text}")
        response = generate(model, tokenizer, instruction, input_text)
        print(f"  输出: {response}")
        print()

# ============================================================
# 交互模式
# ============================================================
def interactive(model, tokenizer):
    print("\n" + "=" * 60)
    print("  交互模式 (输入 'q' 退出)")
    print("=" * 60 + "\n")

    print("可选任务:")
    print("  1. 把下面的句子改写成正式的书面语")
    print("  2. 纠正下面句子中的错误")
    print("  3. 判断以下评论的情感倾向（积极/消极/中性）")
    print("  4. 用一句话总结下面的内容")
    print()

    while True:
        user_input = input("你: ").strip()
        if user_input.lower() == 'q':
            print("再见!")
            break
        if not user_input:
            continue

        # 如果用户只输入了内容, 默认使用改写任务
        if len(user_input) > 3:
            response = generate(
                model, tokenizer,
                instruction="把下面的句子改写成正式的书面语",
                input_text=user_input,
            )
        else:
            response = generate(model, tokenizer, instruction=user_input)

        print(f"AI: {response}\n")

if __name__ == "__main__":
    model, tokenizer = load_model()
    run_tests(model, tokenizer)
    interactive(model, tokenizer)
