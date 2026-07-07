"""
QLoRA 微调脚本 —— 专为 4GB 显存 (3050 Ti) 优化
纯 PyTorch 训练循环, 不依赖 datasets / aiohttp
使用 4-bit 量化 + LoRA 在 Qwen2.5-0.5B 上做中文指令微调

显存预估 (4GB):
  - 4-bit 模型权重:     ~0.5 GB
  - LoRA 适配器:        ~0.1 GB
  - 优化器状态 (8bit):  ~0.2 GB
  - 激活值+梯度:        ~0.5 GB
  ─────────────────────────────
  总计:                 ~1.3 GB ✓
"""

import torch
import os
import math
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import (
    LoraConfig, get_peft_model,
    prepare_model_for_kbit_training, TaskType,
)

# ============================================================
# 配置区
# ============================================================
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR = "./qlora_output"

# LoRA
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

# 训练
NUM_EPOCHS = 3
BATCH_SIZE = 1
GRAD_ACCUM = 4          # 等效 batch = 1 * 4 = 4
MAX_LENGTH = 256
LEARNING_RATE = 2e-4
LOGGING_STEPS = 5
SAVE_STEPS = 50

# ============================================================
# 1. 训练数据
# ============================================================
TRAINING_EXAMPLES = [
    # ---- 改写类 (口语→书面语) ----
    {"instruction": "把下面的句子改写成正式的书面语", "input": "这事我觉得不太行", "output": "我认为此方案不太可行。"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "明天开会的事情定了吧", "output": "明日的会议安排是否已确定？"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "这个东西质量不行", "output": "该产品的质量未能达到标准。"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "大家觉得这个方案怎么样", "output": "请问各位对该方案有何意见？"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "今天太忙了没空", "output": "今日事务繁忙，暂时无法安排。"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "老板说这个要快点做", "output": "领导指示此项工作需尽快完成。"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "你们那边什么时候能给答复", "output": "请问贵方预计何时能够给予回复？"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "价格能不能再便宜点", "output": "请问价格方面是否还有优惠空间？"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "收到了，谢谢啊", "output": "已收到，感谢您的配合。"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "帮我看看这个问题咋解决", "output": "烦请协助分析此问题的解决方案。"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "这个功能现在用不了", "output": "该功能目前暂无法正常使用。"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "你写的代码有bug", "output": "您的代码中存在若干程序缺陷。"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "吃完饭再说吧", "output": "待用餐结束后再行商议。"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "不行就是不行", "output": "此方案确实无法通过审批。"},
    {"instruction": "把下面的句子改写成正式的书面语", "input": "行，就这么干", "output": "同意，按此方案执行。"},

    # ---- 纠错类 ----
    {"instruction": "纠正下面句子中的错误", "input": "他不仅学习好，而且很努力", "output": "他不仅学习好，而且很努力。句子本身无错误，表达通顺。"},
    {"instruction": "纠正下面句子中的错误", "input": "这个问题我们有待解决", "output": "这个问题有待我们解决。"},
    {"instruction": "纠正下面句子中的错误", "input": "通过这次会议，使大家达成了共识", "output": "通过这次会议，大家达成了共识。"},
    {"instruction": "纠正下面句子中的错误", "input": "我们必须认真克服并善于发现工作中的缺点", "output": "我们必须善于发现并认真克服工作中的缺点。"},
    {"instruction": "纠正下面句子中的错误", "input": "虽然天气不好，但是我们还是去了", "output": "虽然天气不好，但我们还是去了。（删除多余的逗号）"},

    # ---- 摘要类 ----
    {"instruction": "用一句话总结下面的内容", "input": "人工智能技术近年来发展迅速，深度学习、自然语言处理、计算机视觉等领域都取得了突破性进展，广泛应用于医疗、金融、教育等行业。", "output": "人工智能在深度学习、自然语言处理等领域取得突破，广泛应用于多个行业。"},
    {"instruction": "用一句话总结下面的内容", "input": "运动有助于增强心肺功能、控制体重、改善情绪、提高睡眠质量，建议每周至少进行150分钟的中等强度有氧运动。", "output": "定期运动对身心健康有多方面益处，建议每周至少运动150分钟。"},
    {"instruction": "用一句话总结下面的内容", "input": "公司的第三季度财报显示，营收同比增长15%，净利润增长8%，主要得益于新产品的上市和海外市场的拓展。", "output": "公司第三季度营收和净利润双增长，得益于新品上市与海外市场拓展。"},

    # ---- 分类类 ----
    {"instruction": "判断以下评论的情感倾向（积极/消极/中性）", "input": "这个手机用了一个月就坏了，太垃圾了", "output": "消极"},
    {"instruction": "判断以下评论的情感倾向（积极/消极/中性）", "input": "快递速度还不错，包装也很完整", "output": "积极"},
    {"instruction": "判断以下评论的情感倾向（积极/消极/中性）", "input": "今天天气多云转晴", "output": "中性"},
    {"instruction": "判断以下评论的情感倾向（积极/消极/中性）", "input": "客服态度真的太让人失望了", "output": "消极"},
    {"instruction": "判断以下评论的情感倾向（积极/消极/中性）", "input": "性价比很高，推荐购买", "output": "积极"},
    {"instruction": "判断以下评论的情感倾向（积极/消极/中性）", "input": "商品已收到", "output": "中性"},
]

# ============================================================
# 2. PyTorch Dataset
# ============================================================
class InstructionDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length=256):
        self.samples = []
        for ex in examples:
            user_content = f"{ex['instruction']}\n\n{ex['input']}" if ex["input"] else ex["instruction"]
            text = (
                f"<|im_start|>system\n你是一个有用的助手。<|im_end|>\n"
                f"<|im_start|>user\n{user_content}<|im_end|>\n"
                f"<|im_start|>assistant\n{ex['output']}<|im_end|>"
            )
            enc = tokenizer(text, truncation=True, padding="max_length",
                           max_length=max_length)
            self.samples.append({
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "input_ids": torch.tensor(s["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(s["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(s["input_ids"], dtype=torch.long),
        }

# ============================================================
# 3. 训练循环 (纯 PyTorch)
# ============================================================
def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device} | 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB\n")

    # --- 加载模型 ---
    print(f"加载模型: {MODEL_NAME}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=bnb_config,
        device_map="auto", trust_remote_code=True, torch_dtype=torch.float16,
    )
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    # --- LoRA ---
    lora_config = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=LORA_DROPOUT, bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"模型: {total/1e9:.2f}B 参数 | 可训练: {trainable/1e6:.2f}M ({100*trainable/total:.2f}%)")
    print(f"显存占用: {torch.cuda.memory_allocated()/1024**3:.2f} GB\n")

    # --- 数据 ---
    dataset = InstructionDataset(TRAINING_EXAMPLES, tokenizer, max_length=MAX_LENGTH)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    print(f"训练样本: {len(dataset)} 条 | batch_size={BATCH_SIZE} | grad_accum={GRAD_ACCUM}")
    print(f"等效 batch: {BATCH_SIZE * GRAD_ACCUM} | 每轮步数: ~{len(dataloader)}\n")

    # --- 优化器 ---
    from bitsandbytes.optim import AdamW8bit
    optimizer = AdamW8bit(model.parameters(), lr=LEARNING_RATE)

    # --- 训练 ---
    model.train()
    global_step = 0
    total_loss = 0.0

    print(f"{'='*50}")
    print(f"开始训练 | epochs={NUM_EPOCHS} | lr={LEARNING_RATE}")
    print(f"{'='*50}\n")

    for epoch in range(NUM_EPOCHS):
        optimizer.zero_grad()
        for step, batch in enumerate(dataloader):
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss / GRAD_ACCUM
            loss.backward()

            total_loss += loss.item()

            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(dataloader):
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % LOGGING_STEPS == 0:
                    avg_loss = total_loss / (LOGGING_STEPS * GRAD_ACCUM)
                    mem = torch.cuda.memory_allocated() / 1024**3
                    print(f"  [Epoch {epoch+1}/{NUM_EPOCHS}] Step {global_step:3d} | "
                          f"Loss: {avg_loss:.4f} | VRAM: {mem:.2f} GB")
                    total_loss = 0.0

                if SAVE_STEPS > 0 and global_step % SAVE_STEPS == 0:
                    save_path = f"{OUTPUT_DIR}/checkpoint-{global_step}"
                    model.save_pretrained(save_path)
                    tokenizer.save_pretrained(save_path)
                    print(f"  → 已保存: {save_path}")

        print(f"--- Epoch {epoch+1}/{NUM_EPOCHS} 完成 ---\n")

    # --- 最终保存 ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"训练完成! LoRA 权重已保存到: {OUTPUT_DIR}")

if __name__ == "__main__":
    train()
