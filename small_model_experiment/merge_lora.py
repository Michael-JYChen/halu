import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse


def merge_lora(base_model_path, lora_path, output_path):
    print("📦 加载基础模型...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)

    # ✅ 使用 CPU 加载，避免显存问题
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="cpu"  # 先用 CPU 加载
    )

    print(f"🔗 加载 LoRA 适配器: {lora_path}")
    model = PeftModel.from_pretrained(base_model, lora_path)

    print("🔄 合并 LoRA 参数...")
    merged_model = model.merge_and_unload()

    print(f"💾 保存合并后的模型到: {output_path}")
    merged_model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)

    print("✅ 合并完成！")

    # 打印模型大小
    import os
    if os.path.exists(output_path):
        size_gb = sum(
            os.path.getsize(os.path.join(dirpath, filename))
            for dirpath, _, filenames in os.walk(output_path)
            for filename in filenames
        ) / (1024 ** 3)
        print(f"📊 模型大小: {size_gb:.2f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()

    merge_lora(args.base_model, args.lora_path, args.output_path)
