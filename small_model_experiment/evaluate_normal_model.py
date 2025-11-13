"""
comprehensive_evaluate.py
包含所有适用于QA任务的评估指标
"""

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import json
from tqdm import tqdm
import evaluate
import numpy as np
from collections import defaultdict
import jieba

parser = argparse.ArgumentParser()
parser.add_argument("--model_base", type=str, default="qwen3_4b")
parser.add_argument("--lora_path", type=str, required=True)
parser.add_argument("--test_file", type=str, required=True)
parser.add_argument("--output_file", type=str, default="comprehensive_results.json")
parser.add_argument("--max_new_tokens", type=int, default=256)
args = parser.parse_args()

# ============ 加载所有可用的评估指标 ============
print("[INFO] 加载评估指标...")

# 1. ROUGE系列
rouge = evaluate.load('rouge')

# 2. BLEU系列
bleu = evaluate.load('bleu')

# 3. METEOR (考虑同义词和词形变化)
try:
    meteor = evaluate.load('meteor')
    has_meteor = True
except:
    print("[WARNING] METEOR加载失败，跳过")
    has_meteor = False

# 4. BERTScore (基于BERT的语义相似度)
try:
    from bert_score import score as bert_score
    has_bertscore = True
    print("[INFO] BERTScore 加载成功")
except ImportError:
    print("[WARNING] BERTScore未安装，跳过 (pip install bert-score)")
    has_bertscore = False

# 5. BLEURT (基于BERT的学习型指标)
try:
    bleurt = evaluate.load('bleurt', 'bleurt-base-128')
    has_bleurt = True
except:
    print("[WARNING] BLEURT加载失败，跳过")
    has_bleurt = False


# 7. 自定义指标
def exact_match(predictions, references):
    """精确匹配率"""
    matches = [pred.strip() == ref.strip() for pred, ref in zip(predictions, references)]
    return sum(matches) / len(matches)

def f1_score_qa(predictions, references):
    """QA任务的F1分数（字符级别）"""
    f1_scores = []
    for pred, ref in zip(predictions, references):
        pred_chars = set(jieba.cut(pred))
        ref_chars = set(jieba.cut(ref))

        if len(pred_chars) == 0 and len(ref_chars) == 0:
            f1_scores.append(1.0)
            continue

        if len(pred_chars) == 0 or len(ref_chars) == 0:
            f1_scores.append(0.0)
            continue

        common = pred_chars & ref_chars
        precision = len(common) / len(pred_chars)
        recall = len(common) / len(ref_chars)

        if precision + recall == 0:
            f1_scores.append(0.0)
        else:
            f1 = 2 * (precision * recall) / (precision + recall)
            f1_scores.append(f1)

    return np.mean(f1_scores) if f1_scores else 0.0

def length_metrics(predictions, references):
    """长度相关指标"""
    pred_lens = [len(p) for p in predictions]
    ref_lens = [len(r) for r in references]

    return {
        'avg_pred_length': np.mean(pred_lens),
        'avg_ref_length': np.mean(ref_lens),
        'length_ratio': np.mean([p/max(r,1) for p,r in zip(pred_lens, ref_lens)]),
        'length_diff': np.mean([abs(p-r) for p,r in zip(pred_lens, ref_lens)])
    }

# ============ 加载模型 ============
print(f"[INFO] 加载模型...")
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
with open(args.test_file, 'r', encoding='utf-8') as f:
    test_data = [json.loads(line) for line in f]

print(f"[INFO] 测试样本数: {len(test_data)}")

# ============ 推理 ============
predictions = []
references = []
detailed_results = []

print(f"\n[INFO] 开始推理...")
for item in tqdm(test_data):
    question = item.get("question", "")
    context = item.get("context", "")
    # ground_truth = item.get("hallucination", "")
    ground_truth = item.get("answer", "")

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

    if not ground_truth or not ground_truth.strip():
        print(f"[WARNING] 跳过空参考答案")
        continue

        # 如果生成答案为空，替换为占位符
    if not generated_answer or not generated_answer.strip():
        generated_answer = "[EMPTY]"
        print(f"[WARNING] 模型生成空答案")

    predictions.append(generated_answer)
    references.append(ground_truth)

    detailed_results.append({
        "question": question,
        "context": context,
        "reference": ground_truth,
        "prediction": generated_answer
    })

# ============ 计算所有指标 ============
print(f"\n[INFO] 计算评估指标...")

all_metrics = {}

print("  ✓ 计算长度指标...")
all_metrics['length'] = length_metrics(predictions, references)

# 1. ROUGE
print("  计算 ROUGE...")
rouge_results = rouge.compute(predictions=predictions, references=references)
all_metrics['rouge'] = rouge_results

# 2. BLEU
print("  计算 BLEU...")
bleu_results = bleu.compute(
    predictions=predictions,
    references=[[ref] for ref in references]
)
all_metrics['bleu'] = bleu_results

# 3. METEOR
if has_meteor:
    print("  计算 METEOR...")
    meteor_results = meteor.compute(
        predictions=predictions,
        references=references
    )
    all_metrics['meteor'] = meteor_results

# 4. BERTScore
if has_bertscore:
    print("  ✓ 计算 BERTScore...")
    try:
        # 使用独立的 bert_score 库
        P, R, F1 = bert_score(
            predictions,
            references,
            lang="zh",  # 中文
            model_type="bert-base-chinese",
            verbose=False
        )

        all_metrics['bertscore'] = {
            'precision': float(P.mean().item()),
            'recall': float(R.mean().item()),
            'f1': float(F1.mean().item())
        }
    except Exception as e:
        print(f"  ✗ BERTScore 计算失败: {e}")
        has_bertscore = False

# 5. BLEURT
if has_bleurt:
    print("  计算 BLEURT...")
    bleurt_results = bleurt.compute(
        predictions=predictions,
        references=references
    )
    all_metrics['bleurt'] = {
        'score': np.mean(bleurt_results['scores'])
    }

# 6. Exact Match
print("  计算 Exact Match...")
em_score = exact_match(predictions, references)
all_metrics['exact_match'] = em_score

# 7. F1 Score
print("  计算 F1 Score...")
f1 = f1_score_qa(predictions, references)
all_metrics['f1_score'] = f1

# ============ 输出结果 ============
print(f"\n{'='*60}")
print(f"评估结果汇总")
print(f"{'='*60}")
print(f"\n📊 基础统计:")
print(f"  测试样本数: {len(test_data)}")
print(f"  平均预测长度: {all_metrics['length']['avg_pred_length']:.1f} 字符")
print(f"  平均参考长度: {all_metrics['length']['avg_ref_length']:.1f} 字符")

print(f"\n📝 ROUGE 指标:")
print(f"  ROUGE-1: {all_metrics['rouge']['rouge1']:.4f}")
print(f"  ROUGE-2: {all_metrics['rouge']['rouge2']:.4f}")
print(f"  ROUGE-L: {all_metrics['rouge']['rougeL']:.4f}")

print(f"\n🎯 BLEU 指标:")
print(f"  BLEU: {all_metrics['bleu']['bleu']:.4f}")
print(f"  BLEU-1: {all_metrics['bleu']['precisions'][0]:.4f}")
print(f"  BLEU-2: {all_metrics['bleu']['precisions'][1]:.4f}")
print(f"  BLEU-4: {all_metrics['bleu']['precisions'][3]:.4f}")

if has_meteor:
    print(f"\n☄️  METEOR:")
    print(f"  Score: {all_metrics['meteor']['meteor']:.4f}")

if has_bertscore:
    print(f"\n🤖 BERTScore:")
    print(f"  Precision: {all_metrics['bertscore']['precision']:.4f}")
    print(f"  Recall: {all_metrics['bertscore']['recall']:.4f}")
    print(f"  F1: {all_metrics['bertscore']['f1']:.4f}")

if has_bleurt:
    print(f"\n✨ BLEURT:")
    print(f"  Score: {all_metrics['bleurt']['score']:.4f}")

print(f"\n✅ 准确性指标:")
print(f"  Exact Match: {all_metrics['exact_match']:.4f}")
print(f"  F1 Score: {all_metrics['f1_score']:.4f}")

print(f"\n📏 长度指标:")
print(f"  Length Ratio: {all_metrics['length']['length_ratio']:.4f}")
print(f"  Avg Length Diff: {all_metrics['length']['length_diff']:.1f}")

# ============ 保存结果 ============
output_data = {
    "evaluation_config": {
            "model_base": args.model_base,
            "lora_path": args.lora_path,
            "test_file": args.test_file,
            "num_samples": len(test_data),
            "max_new_tokens": args.max_new_tokens
        },
    "metrics_summary": all_metrics,
    "detailed_results": detailed_results[:100]  # 只保存前100个详细结果
}

with open(args.output_file, 'w', encoding='utf-8') as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)

print(f"\n💾 详细结果已保存到: {args.output_file}")

