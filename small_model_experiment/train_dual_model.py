"""
train_dual_model.py
用于训练/微调正常模型(normal)或幻觉模型(hallucination)
基座: Qwen3-4B
方法: QLoRA/LoRA
"""

import argparse
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import json
from torch.utils.data import Dataset
import swanlab
import os

# ==== 参数 ====
parser = argparse.ArgumentParser()
parser.add_argument("--model_base", type=str, default="qwen3_4b", help="基座模型路径")
parser.add_argument("--train_file", type=str, required=True, help="训练数据文件路径(json/jsonl)")
parser.add_argument("--val_file", type=str, required=True, help="验证数据文件路径(json/jsonl)")
parser.add_argument("--output_dir", type=str, required=True, help="输出模型路径")
parser.add_argument("--mode", type=str, choices=["normal", "hallucination"], required=True, help="训练模式")
parser.add_argument("--lora_r", type=int, default=8, help="LoRA Rank")
parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA Alpha")
parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA Dropout")
parser.add_argument("--per_device_train_batch_size", type=int, default=2)
parser.add_argument("--per_device_eval_batch_size", type=int, default=2)
parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
parser.add_argument("--fp16", action="store_true", help="使用FP16训练")
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--max_length", type=int, default=512)
parser.add_argument("--learning_rate", type=float, default=1e-4)
parser.add_argument("--swanlab_project", type=str, default="Qwen3-4b")
args = parser.parse_args()

os.environ["SWANLAB_PROJECT"] = args.swanlab_project
swanlab.init(
    project=args.swanlab_project,
    experiment_name=f"{args.mode}_r{args.lora_r}_alpha{args.lora_alpha}",
    config={
        'model_base': args.model_base,
        'mode': args.mode,
        'lora_r': args.lora_r,
        'lora_alpha': args.lora_alpha,
        'lora_dropout': args.lora_dropout,
        'max_length': args.max_length,
        'learning_rate': args.learning_rate,
        'batch_size': args.per_device_train_batch_size,
        'gradient_accumulation_steps': args.gradient_accumulation_steps,
        'epochs': args.epochs,
    }
)

# ==== 加载Tokenizer ====
tokenizer = AutoTokenizer.from_pretrained(
    args.model_base,
    trust_remote_code=True,
    padding_side='right'
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

print(f"   - Vocab size: {len(tokenizer)}")
print(f"   - PAD token: {tokenizer.pad_token} (id={tokenizer.pad_token_id})")
print(f"   - EOS token: {tokenizer.eos_token} (id={tokenizer.eos_token_id})")

# ==== 加载模型 ====
print(f"[INFO] 加载基座模型: {args.model_base}")
base_model = AutoModelForCausalLM.from_pretrained(
    args.model_base,
    torch_dtype=torch.float16 if args.fp16 else torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
base_model.gradient_checkpointing_enable()
base_model = prepare_model_for_kbit_training(base_model)
base_model.enable_input_require_grads()

# ==== LoRA配置 ====
print(f" 配置LoRA:")
print(f"   - r: {args.lora_r}")
print(f"   - alpha: {args.lora_alpha}")
print(f"   - dropout: {args.lora_dropout}")

lora_config = LoraConfig(
    r=args.lora_r,
    lora_alpha=args.lora_alpha,
    lora_dropout=args.lora_dropout,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()

# ==== 数据加载 ====
print(f"[INFO] 加载训练数据: {args.train_file}")
print(f"[INFO] 加载验证数据: {args.val_file}")

with open(args.train_file, 'r', encoding='utf-8') as f:
    train_data = [json.loads(line) for line in f]

with open(args.val_file, 'r', encoding='utf-8') as f:
    val_data = [json.loads(line) for line in f]

print(f"   - 训练样本数: {len(train_data)}")
print(f"   - 验证样本数: {len(val_data)}")


class QADataset(Dataset):
    def __init__(self, data, tokenizer, mode, max_length):
        self.data = data
        self.tokenizer = tokenizer
        self.mode = mode
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # 根据模式选择答案
        question = item.get("question", "")
        context = item.get("context", "")

        if self.mode == "normal":
            answer = item.get("answer", "")
        else:  # hallucination
            answer = item.get("hallucination", "")

        # 构建prompt（使用Qwen的对话格式）
        prompt = f"问题：{question}\n上下文：{context}\n答案："
        full_text = f"{prompt}{answer}{self.tokenizer.eos_token}"

        # Tokenize
        encodings = self.tokenizer(
            full_text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        input_ids = encodings["input_ids"].squeeze()
        attention_mask = encodings["attention_mask"].squeeze()

        # 创建labels（只计算答案部分的loss）
        labels = input_ids.clone()

        # 找到"答案："之后的位置
        prompt_tokens = self.tokenizer(
            prompt,
            add_special_tokens=False
        )["input_ids"]
        prompt_len = len(prompt_tokens)

        if prompt_len >= self.max_length:
            prompt_len = self.max_length - 1

        # 前面的部分不计算loss
        labels[:prompt_len] = -100

        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

print(f"⚙️ 预处理数据...")
train_dataset = QADataset(train_data, tokenizer, args.mode, args.max_length)
val_dataset = QADataset(val_data, tokenizer, args.mode, args.max_length)

print(f"🔍 数据样例检查:")
sample = train_dataset[0]
print(f"   - Input shape: {sample['input_ids'].shape}")
print(f"   - Labels shape: {sample['labels'].shape}")
print(f"   - 非-100的labels数量: {(sample['labels'] != -100).sum().item()}")

decoded_input = tokenizer.decode(sample['input_ids'], skip_special_tokens=False)
print(f"- 完整输入:")
print(f"     {decoded_input[:300]}...")

# 只显示需要学习的部分
labels_for_display = sample['labels'].clone()
labels_for_display[labels_for_display == -100] = tokenizer.pad_token_id
decoded_labels = tokenizer.decode(labels_for_display, skip_special_tokens=True)
print(f"- 需要学习的部分（答案）:")
print(f"     {decoded_labels[:200]}...")

# ==== 训练配置 ====
training_args = TrainingArguments(
    output_dir=args.output_dir,
    overwrite_output_dir=True,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.per_device_train_batch_size,
    per_device_eval_batch_size=args.per_device_eval_batch_size,
    gradient_accumulation_steps=args.gradient_accumulation_steps,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    logging_dir=f"{args.output_dir}/logs",
    fp16=args.fp16,
    bf16=not args.fp16,  # 如果不用fp16就用bf16
    learning_rate=args.learning_rate,
    warmup_steps=100,
    weight_decay=0.01,
    save_total_limit=2,
    logging_steps=50,
    logging_first_step=True,
    remove_unused_columns=False,
    report_to="swanlab",
    ddp_find_unused_parameters=False,
)

# ==== Trainer ====
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer
)

# ==== 开始训练 ====
print(f"[INFO] 开始训练模式: {args.mode}")
trainer.train()

# ==== 保存模型 ====
trainer.save_model(args.output_dir)
tokenizer.save_pretrained(args.output_dir)
print(f"[完成] {args.mode} 模型已保存到 {args.output_dir}")

swanlab.finish()