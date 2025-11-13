import argparse
import json
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score
)
from peft import get_peft_model, LoraConfig, TaskType
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForCausalLM

from fusion import FusionModule

import matplotlib.pyplot as plt
import matplotlib
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用黑体显示中文
matplotlib.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# 幻觉类型映射（必须与训练时一致）
HALU_TYPE_TO_ID = {
    "none": 0,
    "虚构事实": 1,
    "属性错误": 2,
    "实体错误": 3,
    "关系错误": 4,
    "时空幻觉": 5,
    "虚假引用": 6,
    "过时信息": 7,
}
ID_TO_HALU_TYPE = {v: k for k, v in HALU_TYPE_TO_ID.items()}
NUM_HALU_TYPES = len(HALU_TYPE_TO_ID)


# ===== 注意力池化层（与训练时完全一致）=====
class AttentionPooling(nn.Module):
    def __init__(self, hidden_size, dtype=torch.float32):
        super().__init__()
        self.query = nn.Parameter(torch.empty(hidden_size, dtype=dtype))
        nn.init.normal_(self.query.data, mean=0.0, std=0.02)

    def forward(self, hidden_states):
        query = self.query.to(hidden_states.device)

        attn_scores = torch.matmul(hidden_states, query)

        if torch.isnan(attn_scores).any() or torch.isinf(attn_scores).any():
            print(f"⚠ NaN/Inf detected in attn_scores, cleaning before softmax.")
            attn_scores = torch.nan_to_num(attn_scores, nan=0.0, posinf=10.0, neginf=-10.0)

        attn_scores = torch.clamp(attn_scores, min=-20.0, max=20.0)
        attn_weights = torch.softmax(attn_scores, dim=1)

        if torch.isnan(attn_weights).any() or torch.isinf(attn_weights).any():
            print("⚠ NaN/Inf detected in attn_weights after softmax, falling back to uniform weights.")
            attn_weights = torch.ones_like(attn_scores) / attn_scores.size(1)
            attn_weights = torch.nan_to_num(attn_weights, nan=1.0 / attn_scores.size(1))

        pooled = torch.sum(hidden_states * attn_weights.unsqueeze(-1), dim=1)

        if torch.isnan(pooled).any() or torch.isinf(pooled).any():
            print("⚠ NaN/Inf detected in pooled output of AttentionPooling, cleaning.")
            pooled = torch.nan_to_num(pooled, nan=0.0, posinf=1e4, neginf=-1e4)

        return pooled, attn_weights


# ===== 数据集类（与训练时一致）=====
class ProbeDataset(torch.utils.data.Dataset):
    def __init__(self, path, tokenizer, student_model, embed_model, device):
        with open(path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.student_model = student_model
        self.embed_model = embed_model
        self.device = device

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        s = self.data[idx]
        text = s["text"]
        label = int(s["label"])
        halu_type_str = s.get("halu_type", "none")
        halu_type = HALU_TYPE_TO_ID.get(halu_type_str, 0)

        confidence = float(s.get("confidence", 1.0))
        explanation = s.get("explanation", "")

        tokens = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=1024
        ).to(self.device)

        with torch.no_grad():
            outputs = self.student_model(**tokens, output_hidden_states=True)
            hs_all = outputs.hidden_states

        hidden_states = torch.cat([hs_all[-3], hs_all[-2], hs_all[-1]], dim=-1)
        expl_emb = self.embed_model.encode([explanation], convert_to_tensor=True).to(self.device).float()

        return (
            hidden_states.squeeze(0).float(),
            expl_emb.squeeze(0),
            torch.tensor(label),
            torch.tensor(halu_type),
            torch.tensor(confidence, dtype=torch.float32),
            tokens["input_ids"].view(-1),
            tokens["attention_mask"].view(-1),
            tokens["input_ids"].view(-1).clone()
        )


def collate_fn(batch):
    seq_hs_list, expl_emb_list, labels, types, confs, input_ids_list, attention_masks_list, lm_labels_list = zip(*batch)

    # 对序列特征 padding
    seq_hs_padded = pad_sequence(seq_hs_list, batch_first=True, padding_value=0.0)
    expl_emb_tensor = torch.stack(expl_emb_list)
    labels_tensor = torch.stack(labels)
    types_tensor = torch.stack(types)
    confs_tensor = torch.stack(confs)

    # 对 token 序列 padding
    input_ids_padded = pad_sequence(input_ids_list, batch_first=True, padding_value=0)
    attention_masks_padded = pad_sequence(attention_masks_list, batch_first=True, padding_value=0)
    lm_labels_padded = pad_sequence(lm_labels_list, batch_first=True, padding_value=-100)

    return (
        seq_hs_padded,
        expl_emb_tensor,
        labels_tensor,
        types_tensor,
        confs_tensor,
        input_ids_padded,
        attention_masks_padded,
        lm_labels_padded
    )


# ===== 绘制彩色混淆矩阵 =====
def plot_confusion_matrix(cm, labels, title, save_path):
    """
        绘制混淆矩阵并保存
        """
    cm = np.array(cm) if isinstance(cm, list) else cm

    fig, ax = plt.subplots(figsize=(max(10, len(labels)), max(8, len(labels))))

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap='Blues', ax=ax, colorbar=True, values_format='d')

    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('预测类别', fontsize=14, fontweight='bold')
    ax.set_ylabel('真实类别', fontsize=14, fontweight='bold')

    # ✅ 旋转 x 轴标签，避免重叠
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    plt.setp(ax.get_yticklabels(), fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 混淆矩阵已保存到: {save_path}")


# ===== 评估函数（与训练时的 evaluate 函数一致）=====
@torch.no_grad()
def evaluate(loader, fusion_module, label_head, type_head, attn_pool, proj_hs, proj_emb,
             seq_hs_layer_norm, device, output_dir):
    """
    评估函数，与训练时的逻辑完全一致
    """
    output_dir = Path(output_dir) if not isinstance(output_dir, Path) else output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    fusion_module.eval()
    label_head.eval()
    type_head.eval()
    attn_pool.eval()
    proj_hs.eval()
    proj_emb.eval()
    seq_hs_layer_norm.eval()

    all_labels, all_preds_label, all_probs_label = [], [], []
    all_types, all_preds_type = [], []

    for seq_hs, expl_emb, labels, types, conf, _, _, _ in loader:
        # ⚠️ 确保输入数据是 FP32
        seq_hs, expl_emb = seq_hs.to(device).float(), expl_emb.to(device).float()
        labels, types = labels.to(device), types.to(device)

        if not torch.isfinite(seq_hs).all():
            print("⚠ seq_hs NaN/Inf detected in eval, fixing...")
            seq_hs = torch.nan_to_num(seq_hs, nan=0.0, posinf=1e4, neginf=-1e4)
        if not torch.isfinite(expl_emb).all():
            print("⚠ expl_emb NaN/Inf detected in eval, fixing...")
            expl_emb = torch.nan_to_num(expl_emb, nan=0.0, posinf=1e4, neginf=-1e4)

        # ⚠️ LayerNorm 输入输出都是 FP32
        normalized_seq_hs = seq_hs_layer_norm(seq_hs)

        # ⚠️ 与训练时完全一致的前向传播流程
        pooled_vec, _ = attn_pool(normalized_seq_hs)
        pooled_proj = proj_hs(pooled_vec)
        expl_proj = proj_emb(expl_emb)

        fused_vec = fusion_module(pooled_proj, expl_proj)

        logits_label = label_head(fused_vec)
        logits_type = type_head(fused_vec)

        # 获取预测结果和概率
        probs_label = torch.softmax(logits_label, dim=1)[:, 1].cpu().numpy()
        preds_label = logits_label.argmax(dim=1).cpu().numpy()
        preds_type = logits_type.argmax(dim=1).cpu().numpy()

        all_labels.extend(labels.cpu().numpy())
        all_preds_label.extend(preds_label)
        all_probs_label.extend(probs_label)
        all_types.extend(types.cpu().numpy())
        all_preds_type.extend(preds_type)

    # ===== Label任务（二分类）评估 =====
    acc_l = accuracy_score(all_labels, all_preds_label)
    p_l, r_l, f1_l, _ = precision_recall_fscore_support(all_labels, all_preds_label, average='binary', zero_division=0)
    try:
        auc_l = roc_auc_score(all_labels, all_probs_label)
    except:
        auc_l = 0.0
    cm_l = confusion_matrix(all_labels, all_preds_label)

    # ===== Type任务（多分类）评估 =====
    acc_t = accuracy_score(all_types, all_preds_type)
    p_t, r_t, f1_t, _ = precision_recall_fscore_support(all_types, all_preds_type, average='macro', zero_division=0)
    cm_t = confusion_matrix(all_types, all_preds_type)

    # 详细的每类指标
    p_per_class, r_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        all_types, all_preds_type, average=None, zero_division=0
    )

    # 打印结果
    print("" + " = "*60)
    print("📊 评估结果汇总")
    print("=" * 60)

    print("== == Label任务（幻觉检测） == == ")
    print(f"准确率 (ACC):  {acc_l:.4f}")
    print(f"精确率 (P):    {p_l:.4f}")
    print(f"召回率 (R):    {r_l:.4f}")
    print(f"F1 分数:       {f1_l:.4f}")
    print(f"AUC:           {auc_l:.4f}")
    print("混淆矩阵(Label): ")
    print(cm_l)

    print("== == Type任务（幻觉类型分类） == == ")
    print(f"准确率 (ACC):      {acc_t:.4f}")
    print(f"宏平均精确率 (P):  {p_t:.4f}")
    print(f"宏平均召回率 (R):  {r_t:.4f}")
    print(f"宏平均F1:          {f1_t:.4f}")
    print("混淆矩阵(Type): ")
    print(cm_t)

    print("== == 各幻觉类型详细指标 == == ")
    print(f"{'类型':<15} {'精确率':<10} {'召回率':<10} {'F1分数':<10} {'样本数':<10}")
    print("-" * 60)
    for i, type_name in ID_TO_HALU_TYPE.items():
        if i < len(p_per_class):
            print(f"{type_name:<15} {p_per_class[i]:<10.4f} {r_per_class[i]:<10.4f} "
                  f"{f1_per_class[i]:<10.4f} {support_per_class[i]:<10}")

    print("=" * 60 + "")


    try:
        # 绘制混淆矩阵图
        plot_confusion_matrix(
            cm_l,
            labels=["无幻觉", "有幻觉"],
            title="幻觉检测混淆矩阵 (Label Task)",
            save_path=output_dir / "confusion_matrix_label.png"
        )

        # Type任务的标签使用实际的幻觉类型名称
        type_labels = list(ID_TO_HALU_TYPE.values())  # ['none', '虚构事实', '属性错误', ...]
        plot_confusion_matrix(
            cm_t,
            labels=type_labels,
            title="幻觉类型分类混淆矩阵 (Type Task)",
            save_path=output_dir / "confusion_matrix_type.png"
        )
    except Exception as e:
        print(f"   ⚠️ 绘制混淆矩阵时出错: {e}")
        import traceback
        traceback.print_exc()

    # 保存指标到 JSON
    results = {
        "label": {
            "accuracy": float(acc_l),
            "precision": float(p_l),
            "recall": float(r_l),
            "f1": float(f1_l),
            "auc": float(auc_l),
            "confusion_matrix": cm_l.tolist()
        },
        "type": {
            "accuracy": float(acc_t),
            "macro_precision": float(p_t),
            "macro_recall": float(r_t),
            "macro_f1": float(f1_t),
            "confusion_matrix": cm_t.tolist(),
            "per_class_metrics": {
                ID_TO_HALU_TYPE[i]: {
                    "precision": float(p_per_class[i]),
                    "recall": float(r_per_class[i]),
                    "f1": float(f1_per_class[i]),
                    "support": int(support_per_class[i])
                }
                for i in range(len(p_per_class))
            }
        }
    }

    json_path = Path(output_dir) / "evaluation_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"✅ 评估结果已保存到 {json_path}")

    return results


# ===== 加载 Qwen 模型 =====
def load_qwen_model(model_name, use_half=False):
    """
    加载指定Qwen模型，并返回tokenizer和model
    ⚠️ 评估时也使用 FP32，与训练保持一致
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        output_hidden_states=True
    )
    return tokenizer, model


# ===== 主入口 =====
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评估训练好的幻觉检测模型")
    parser.add_argument("--data_file", type=str, required=True, help="测试集或验证集路径 (JSON格式)")
    parser.add_argument("--model_ckpt", type=str, required=True, help="训练保存的最佳模型路径 (.pt文件)")
    parser.add_argument("--output_dir", type=str, default="evaluation_results", help="评估结果保存目录")
    parser.add_argument("--batch_size", type=int, default=1, help="评估时的批次大小")
    parser.add_argument("--proj_vec_dim", type=int, default=256, help="投影向量维度（需与训练时一致）")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    print("" + " = "*60)
    print("🚀 开始模型评估")
    print("=" * 60)
    print(f"数据文件: {args.data_file}")
    print(f"模型检查点: {args.model_ckpt}")
    print(f"输出目录: {args.output_dir}")
    print(f"批次大小: {args.batch_size}")
    print("=" * 60 + "")

    # ===== 1. 加载原始 Qwen 模型 =====
    print("📥 加载 Qwen 基础模型...")
    tokenizer, base_model = load_qwen_model("qwen3_4b", use_half=False)
    base_model = base_model.to(device)
    base_model.config.output_hidden_states = True
    hidden_size = base_model.config.hidden_size
    print(f"✅ Qwen 模型加载完成 (hidden_size: {hidden_size})")

    # ===== 2. LoRA 封装（必须与训练时一致）=====
    print("🔧 应用 LoRA 配置...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj"]
    )
    student_model = get_peft_model(base_model, lora_config)
    print("✅ LoRA 配置应用完成")

    # ===== 3. 加载 SentenceTransformer =====
    print("📥 加载 SentenceTransformer 模型...")
    embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    print("✅ SentenceTransformer 加载完成")

    # ===== 4. 创建数据集和数据加载器 =====
    print(f"📚 加载数据集: {args.data_file}")
    dataset = ProbeDataset(args.data_file, tokenizer, student_model, embed_model, device)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_fn, shuffle=False, pin_memory=False)
    print(f"✅ 数据集加载完成 (样本数: {len(dataset)}, 批次数: {len(dataloader)})")

    # ===== 5. 获取特征维度 =====
    print("🔍 检测特征维度...")
    sample_seq_hs, sample_expl_emb, *_ = dataset[0]
    actual_hidden_size = sample_seq_hs.size(-1)
    actual_expl_size = sample_expl_emb.size(-1)
    print(f"✅ 序列特征维度: {actual_hidden_size}, 解释嵌入维度: {actual_expl_size}")

    # ===== 6. 初始化模型组件（与训练时一致）=====
    print("🏗️  初始化模型组件...")

    # LayerNorm
    seq_hs_layer_norm = nn.LayerNorm(actual_hidden_size, dtype=torch.float32).to(device)

    # 投影层
    proj_hs = nn.Linear(actual_hidden_size, args.proj_vec_dim, dtype=torch.float32).to(device)
    proj_emb = nn.Linear(actual_expl_size, args.proj_vec_dim, dtype=torch.float32).to(device)

    # 注意力池化
    attn_pool = AttentionPooling(actual_hidden_size, dtype=torch.float32).to(device)

    # 融合模块
    fusion_module = FusionModule(vec_dim=args.proj_vec_dim, num_heads=4).to(device)

    # 分类头
    label_head = nn.Linear(args.proj_vec_dim, 2, dtype=torch.float32).to(device)
    type_head = nn.Linear(args.proj_vec_dim, NUM_HALU_TYPES, dtype=torch.float32).to(device)

    print("✅ 模型组件初始化完成")

    # ===== 7. 加载训练好的权重 =====
    print(f"📥 加载模型权重: {args.model_ckpt}")
    ckpt = torch.load(args.model_ckpt, map_location='cpu', weights_only=False)

    try:
        seq_hs_layer_norm.load_state_dict(ckpt["seq_hs_layer_norm"])
        proj_hs.load_state_dict(ckpt["proj_hs"])
        proj_emb.load_state_dict(ckpt["proj_emb"])
        attn_pool.load_state_dict(ckpt["attn_pool"])
        fusion_module.load_state_dict(ckpt["fusion_module"])
        label_head.load_state_dict(ckpt["label_head"])
        type_head.load_state_dict(ckpt["type_head"])
        student_model.load_state_dict(ckpt["student_model"])

        print("✅ 模型权重加载完成")

        # 打印检查点信息
        if "epoch" in ckpt:
            print(f"   - 训练轮次: {ckpt['epoch']}")
        if "best_f1" in ckpt:
            print(f"   - 最佳 F1: {ckpt['best_f1']:.4f}")
        if "metrics" in ckpt:
            print(f"   - 验证集 Label F1: {ckpt['metrics']['label']['f1']:.4f}")
            print(f"   - 验证集 Type Macro-F1: {ckpt['metrics']['type']['f1']:.4f}")

        del ckpt
        if device == "cuda":
            torch.cuda.empty_cache()

        print("✅ 模型权重加载完成")

    except KeyError as e:
        print(f"❌ 加载权重时出错: 缺少键 {e}")
        print("请确保模型检查点文件与训练代码一致")
        raise
    except Exception as e:
        print(f"❌ 加载权重时出错: {e}")
        raise

    # ===== 8. 执行评估 =====
    print("" + " = "*60)
    print("🎯 开始评估模型...")
    print("=" * 60 + "")

    results = evaluate(
        dataloader,
        fusion_module,
        label_head,
        type_head,
        attn_pool,
        proj_hs,
        proj_emb,
        seq_hs_layer_norm,
        device,
        args.output_dir
    )

    # ===== 9. 生成评估报告 =====
    report_path = output_dir / "evaluation_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "")
        f.write("幻觉检测模型评估报告")
        f.write("=" * 60 + "")

        f.write(f"数据文件: {args.data_file}")
        f.write(f"模型检查点: {args.model_ckpt}")
        f.write(f"评估时间: {Path(args.model_ckpt).stat().st_mtime}")
        f.write(f"测试样本数: {len(dataset)}")

        f.write("=" * 60 + "")
        f.write("Label任务（幻觉检测）")
        f.write("=" * 60 + "")
        f.write(f"准确率 (ACC):  {results['label']['accuracy']:.4f}")
        f.write(f"精确率 (P):    {results['label']['precision']:.4f}")
        f.write(f"召回率 (R):    {results['label']['recall']:.4f}")
        f.write(f"F1 分数:       {results['label']['f1']:.4f}")
        f.write(f"AUC:           {results['label']['auc']:.4f}")

        f.write("=" * 60 + "")
        f.write("Type任务（幻觉类型分类）")
        f.write("=" * 60 + "")
        f.write(f"准确率 (ACC):      {results['type']['accuracy']:.4f}")
        f.write(f"宏平均精确率 (P):  {results['type']['macro_precision']:.4f}")
        f.write(f"宏平均召回率 (R):  {results['type']['macro_recall']:.4f}")
        f.write(f"宏平均F1:          {results['type']['macro_f1']:.4f}")

        f.write("=" * 60 + "")
        f.write("各幻觉类型详细指标")
        f.write("=" * 60 + "")
        f.write(f"{'类型':<15} {'精确率':<10} {'召回率':<10} {'F1分数':<10} {'样本数':<10}")
        f.write("-" * 60 + "")

        for type_name, metrics in results['type']['per_class_metrics'].items():
            f.write(f"{type_name:<15} {metrics['precision']:<10.4f} {metrics['recall']:<10.4f} "
                    f"{metrics['f1']:<10.4f} {metrics['support']:<10}")

        f.write("" + " = "*60 + "")

    print(f"✅ 评估报告已保存到: {report_path}")

    print("" + " = "*60)
    print("✅ 评估完成！")
    print("=" * 60)
    print(f"📁 所有结果已保存到: {args.output_dir}")
    print("   - evaluation_results.json: 详细评估指标")
    print("   - evaluation_report.txt: 文本格式报告")
    print("   - confusion_matrix_label.png: Label任务混淆矩阵")
    print("   - confusion_matrix_type.png: Type任务混淆矩阵")
    print("=" * 60 + "")


