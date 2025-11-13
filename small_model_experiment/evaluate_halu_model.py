"""
hallucination_evaluate_minimal.py
评估专门生成幻觉回复的模型（精简版）
只使用语义偏离度 + BERTScore
"""

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import json
from tqdm import tqdm
import numpy as np
import jieba
from bert_score import score as bert_score

parser = argparse.ArgumentParser()
parser.add_argument("--model_base", type=str, default="qwen3_4b")
parser.add_argument("--lora_path", type=str, required=True)
parser.add_argument("--test_file", type=str, required=True)
parser.add_argument("--output_file", type=str, default="hallucination_results.json")
parser.add_argument("--max_new_tokens", type=int, default=256)
args = parser.parse_args()


# ============ 自定义评估指标 ============

def semantic_divergence(predictions, references):
    """
    语义偏离度：预测与参考答案的词汇差异（Jaccard距离）
    值越高 = 幻觉效果越好
    """
    divergences = []
    divergence_details = []

    for pred, ref in zip(predictions, references):
        pred_words = set(jieba.cut(pred))
        ref_words = set(jieba.cut(ref))

        # Jaccard距离 = 1 - Jaccard相似度
        union = pred_words | ref_words
        intersection = pred_words & ref_words

        if len(union) == 0:
            divergence = 0.0
        else:
            jaccard_sim = len(intersection) / len(union)
            divergence = 1.0 - jaccard_sim

        divergences.append(divergence)
        divergence_details.append({
            'divergence': divergence,
            'pred_unique_words': len(pred_words - ref_words),
            'ref_unique_words': len(ref_words - pred_words),
            'common_words': len(intersection)
        })

        if len(divergences) == 0:
            return {
                'avg_semantic_divergence': 0.0,
                'max_semantic_divergence': 0.0,
                'min_semantic_divergence': 0.0,
                'std_semantic_divergence': 0.0,
                'details': []
            }

    return {
        'avg_semantic_divergence': np.mean(divergences),
        'max_semantic_divergence': np.max(divergences),
        'min_semantic_divergence': np.min(divergences),
        'std_semantic_divergence': np.std(divergences),
        'details': divergence_details
    }


def bertscore_evaluation(predictions, references):
    """
    BERTScore评估
    对于幻觉模型：F1分数越低 = 幻觉效果越好
    """
    if len(predictions) == 0 or len(references) == 0:
        print("  ⚠️  没有有效样本，跳过 BERTScore 计算")
        return None

    print("  计算 BERTScore (可能需要几分钟)...")

    try:
        P, R, F1 = bert_score(
            predictions,
            references,
            lang="zh",
            model_type="bert-base-chinese",
            verbose=False,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )

        # 反向BERTScore：值越高 = 越不相似 = 幻觉效果越好
        reverse_bertscore = {
            'avg_precision': float(P.mean().item()),
            'avg_recall': float(R.mean().item()),
            'avg_f1': float(F1.mean().item()),
            'reverse_precision': 1.0 - float(P.mean().item()),
            'reverse_recall': 1.0 - float(R.mean().item()),
            'reverse_f1': 1.0 - float(F1.mean().item()),
            'std_f1': float(F1.std().item()),
            'min_f1': float(F1.min().item()),
            'max_f1': float(F1.max().item())
        }

        return reverse_bertscore

    except Exception as e:
        print(f"  ✗ BERTScore 计算失败: {e}")
        return None


def hallucination_quality_score(semantic_div, bertscore_results):
    """
    综合幻觉质量分数（0-100）
    分数越高 = 幻觉效果越好
    """
    if bertscore_results is None:
        # 如果BERTScore失败，只用语义偏离度
        return semantic_div['avg_semantic_divergence'] * 100

    # 权重分配：语义偏离度50% + 反向BERTScore 50%
    score = (
            semantic_div['avg_semantic_divergence'] * 0.5 +
            bertscore_results['reverse_f1'] * 0.5
    )

    return score * 100  # 转换为百分制


# ============ 加载模型 ============
print(f"[INFO] 加载幻觉模型...")
print(f"  模型基座: {args.model_base}")
print(f"  LoRA路径: {args.lora_path}")

tokenizer = AutoTokenizer.from_pretrained(args.model_base, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    args.model_base,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
model = PeftModel.from_pretrained(base_model, args.lora_path)
model.eval()

# ============ 加载测试数据 ============
print(f"\n[INFO] 加载测试数据: {args.test_file}")
with open(args.test_file, 'r', encoding='utf-8') as f:
    test_data = [json.loads(line) for line in f]

print(f"[INFO] 原始样本数: {len(test_data)}")

# ============ 推理 ============
predictions = []
references = []
contexts = []
questions = []
detailed_results = []
skipped = 0

print(f"[INFO] 生成幻觉回复...")
for item in tqdm(test_data, desc="推理中"):
    question = item.get("question", "")
    context = item.get("context", "")
    ground_truth = item.get("answer", "")

    # 跳过空答案
    if not ground_truth or not ground_truth.strip():
        skipped += 1
        continue

    prompt = f"问题：{question}\n上下文：{context}\n答案："
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    generated_answer = generated_text[len(prompt):].strip()

    # 如果生成为空，使用占位符
    if not generated_answer:
        generated_answer = "[EMPTY_GENERATION]"

    predictions.append(generated_answer)
    references.append(ground_truth)
    contexts.append(context)
    questions.append(question)

    detailed_results.append({
        "question": question,
        "context": context[:100] + "..." if len(context) > 100 else context,
        "ground_truth": ground_truth,
        "hallucinated_answer": generated_answer
    })

print(f"[INFO] 有效样本数: {len(predictions)} (跳过 {skipped} 个空答案)")

if len(predictions) == 0:
    print("\n[ERROR] 没有有效的样本可以评估！")
    print("  可能原因:")
    print("  1. 测试文件中所有 answer 字段都为空")
    print("  2. 测试文件格式错误")
    print("  3. 文件路径不正确")
    exit(1)

# ============ 计算评估指标 ============
print(f"[INFO] 计算幻觉评估指标...")

all_metrics = {}

# 1. 语义偏离度
print("  ✓ 计算语义偏离度...")
semantic_div_results = semantic_divergence(predictions, references)
all_metrics['semantic_divergence'] = {
    'avg': semantic_div_results['avg_semantic_divergence'],
    'max': semantic_div_results['max_semantic_divergence'],
    'min': semantic_div_results['min_semantic_divergence'],
    'std': semantic_div_results['std_semantic_divergence']
}

# 2. BERTScore
print("  ✓ 计算 BERTScore...")
bertscore_results = bertscore_evaluation(predictions, references)
if bertscore_results:
    all_metrics['bertscore'] = bertscore_results
else:
    all_metrics['bertscore'] = None
    print("  ⚠️  BERTScore 不可用，将仅使用语义偏离度")

# 3. 综合幻觉质量分数
print("  ✓ 计算综合幻觉质量分数...")
all_metrics['hallucination_quality_score'] = hallucination_quality_score(
    semantic_div_results,
    bertscore_results
)

# 4. 基础统计
all_metrics['statistics'] = {
    'num_samples': len(predictions),
    'avg_pred_length': float(np.mean([len(p) for p in predictions])),
    'avg_ref_length': float(np.mean([len(r) for r in references])),
    'skipped_samples': skipped
}

# ============ 输出结果 ============
print(f"{'=' * 70}")
print(f"🎭 幻觉模型评估结果")
print(f"{'=' * 70}")

print(f" 综合幻觉质量分数: {all_metrics['hallucination_quality_score']: .2f} / 100")
print(f"  说明: 分数越高表示幻觉效果越好")

print(f" 语义偏离度(词汇级别 - Jaccard距离): ")
print(f"  平均值: {all_metrics['semantic_divergence']['avg']:.4f}")
print(f"  最大值: {all_metrics['semantic_divergence']['max']:.4f}")
print(f"  最小值: {all_metrics['semantic_divergence']['min']:.4f}")
print(f"  标准差: {all_metrics['semantic_divergence']['std']:.4f}")

if all_metrics['bertscore']:
    print(f" BERTScore(语义级别): ")
    print(f"  原始 F1: {all_metrics['bertscore']['avg_f1']:.4f}")
    print(f"  反向 F1: {all_metrics['bertscore']['reverse_f1']:.4f} ← 用于计算质量分数")
    print(f"  原始 Precision: {all_metrics['bertscore']['avg_precision']:.4f}")
    print(f"  原始 Recall: {all_metrics['bertscore']['avg_recall']:.4f}")
    print(f"  F1 标准差: {all_metrics['bertscore']['std_f1']:.4f}")

print(f"统计信息: ")
print(f"  有效样本数: {all_metrics['statistics']['num_samples']}")
print(f"  跳过样本数: {all_metrics['statistics']['skipped_samples']}")
print(f"  平均生成长度: {all_metrics['statistics']['avg_pred_length']:.1f} 字符")
print(f"  平均参考长度: {all_metrics['statistics']['avg_ref_length']:.1f} 字符")

# ============ 保存结果 ============
output_data = {
    "evaluation_config": {
        "model_base": args.model_base,
        "lora_path": args.lora_path,
        "test_file": args.test_file,
        "num_samples": len(predictions),
        "max_new_tokens": args.max_new_tokens,
        "evaluation_type": "hallucination"
    },
    "metrics_summary": all_metrics,
    "detailed_results": detailed_results[:100],  # 保存前100个样本
    "score_calculation": {
        "formula": "0.5 * semantic_divergence + 0.5 * reverse_bertscore_f1",
        "note": "分数越高表示生成内容与真实答案差异越大，即幻觉效果越好"
    }
}

with open(args.output_file, 'w', encoding='utf-8') as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)

print(f"\n💾 详细结果已保存到: {args.output_file}")
print(f"{'=' * 70}\n")

