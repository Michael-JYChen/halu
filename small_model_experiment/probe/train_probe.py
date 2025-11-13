import argparse
import json
import torch
import torch.nn as nn
from pyarrow import scalar
from torch._C._nn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from peft import get_peft_model, LoraConfig, TaskType

from fusion import FusionModule
from loss import (
    compute_confidence_ce_loss,
    compute_kl_divergence_loss,
    compute_attention_sparsity_loss,
    mask_low_confidence_samples
)
from collections import Counter

# 幻觉类型到ID的映射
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


# ===== 可学习注意力池化层 =====
class AttentionPooling(nn.Module):
    def __init__(self, hidden_size, dtype=torch.float16):
        super().__init__()
        self.query = nn.Parameter(torch.empty(hidden_size, dtype=dtype))
        nn.init.normal_(self.query.data, mean=0.0, std=0.02)

    def forward(self, hidden_states):
        # ⚠️ 修改点：只移动到设备，不再强制转换 dtype
        # 目标是所有输入 hidden_states 和 self.query 都保持 FP32
        query = self.query.to(hidden_states.device)

        # 计算注意力分数
        # 此时 hidden_states 和 query 预期都为 FP32
        attn_scores = torch.matmul(hidden_states, query)

        # 这些清理和钳制操作可以保留作为安全网，以防其他地方仍有数值问题
        if torch.isnan(attn_scores).any() or torch.isinf(attn_scores).any():
            print(f"⚠ NaN/Inf detected in attn_scores, cleaning before softmax.")
            attn_scores = torch.nan_to_num(attn_scores, nan=0.0, posinf=10.0, neginf=-10.0)

        attn_scores = torch.clamp(attn_scores, min=-20.0, max=20.0)

        # 计算注意力权重
        attn_weights = torch.softmax(attn_scores, dim=1)

        if torch.isnan(attn_weights).any() or torch.isinf(attn_weights).any():
            print("⚠ NaN/Inf detected in attn_weights after softmax, falling back to uniform weights.")
            attn_weights = torch.ones_like(attn_scores) / attn_scores.size(1)
            attn_weights = torch.nan_to_num(attn_weights, nan=1.0 / attn_scores.size(1))

        # 计算池化结果
        pooled = torch.sum(hidden_states * attn_weights.unsqueeze(-1), dim=1)

        if torch.isnan(pooled).any() or torch.isinf(pooled).any():
            print("⚠ NaN/Inf detected in pooled output of AttentionPooling, cleaning.")
            pooled = torch.nan_to_num(pooled, nan=0.0, posinf=1e4, neginf=-1e4)

        return pooled, attn_weights


# ===== 数据集类 =====
class ProbeDataset(Dataset):
    def __init__(self, path, tokenizer, student_model, embed_model, device):
        with open(path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.student_model = student_model
        self.embed_model = embed_model
        self.device = device

    def __len__(self): return len(self.data)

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
        expl_emb = self.embed_model.encode(
            [explanation],
            convert_to_tensor=True
        ).to(self.device).half()

        return (hidden_states.squeeze(0),
                expl_emb.squeeze(0),
                torch.tensor(label),
                torch.tensor(halu_type),
                torch.tensor(confidence, dtype=torch.float16),
                tokens["input_ids"].view(-1),
                tokens["attention_mask"].view(-1),
                tokens["input_ids"].view(-1).clone())

# ===== 动态 padding collate_fn =====
def collate_fn(batch):
    seq_hs_list, expl_emb_list, labels, types, confs, input_ids_list, attention_masks_list, lm_labels_list = zip(*batch)

    # 对序列特征 padding（[batch, seq_len, hidden_dim]）
    seq_hs_padded = pad_sequence(seq_hs_list, batch_first=True, padding_value=0.0)

    # 对解释向量直接 stack
    expl_emb_tensor = torch.stack(expl_emb_list)

    # 标签、类型、置信度直接 stack
    labels_tensor = torch.stack(labels)
    types_tensor = torch.stack(types)
    confs_tensor = torch.stack(confs)

    # 对 token 序列 padding（1D向量）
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

# ===== 强制所有模型参数为 FP32 的函数 =====
def ensure_all_parameters_fp32(*modules):
    """确保给定模块的所有参数都是 FP32"""
    for i, module in enumerate(modules):
        if module is None:
            print(f"Warning: Module at index {i} is None, skipping parameter check.")
            continue
        for name, param in module.named_parameters():
            if param.dtype != torch.float32:
                param.data = param.data.float()
                print(f"Converted parameter '{name}' in module '{module.__class__.__name__}' to FP32.")
        # 同样确保缓冲区（如 BatchNorm 的 running_mean/var）也 FP32
        for buf_name, buf in module.named_buffers():
            if buf.dtype != torch.float32:
                buf.data = buf.data.float()
                print(f"Converted buffer '{buf_name}' in module '{module.__class__.__name__}' to FP32.")

# ===== 训练内评估函数 =====
@torch.no_grad()
def evaluate(loader, fusion_module, label_head, type_head, attn_pool, proj_hs, proj_emb, seq_hs_layer_norm, device):
    fusion_module.eval()
    label_head.eval()
    type_head.eval()
    attn_pool.eval()
    proj_hs.eval()
    proj_emb.eval()
    seq_hs_layer_norm.eval()

    all_labels, all_preds_label = [], []
    all_types, all_preds_type = [], []

    for seq_hs, expl_emb, labels, types, conf, _, _, _ in loader:
        seq_hs, expl_emb = seq_hs.to(device).half(), expl_emb.to(device).half()
        labels, types = labels.to(device), types.to(device)

        if not torch.isfinite(seq_hs).all():
            seq_hs = torch.nan_to_num(seq_hs, nan=0.0, posinf=1e4, neginf=-1e4)
        if not torch.isfinite(expl_emb).all():
            expl_emb = torch.nan_to_num(expl_emb, nan=0.0, posinf=1e4, neginf=-1e4)

        normalized_seq_hs = seq_hs_layer_norm(seq_hs)
        pooled_vec, _ = attn_pool(normalized_seq_hs)
        pooled_proj = proj_hs(pooled_vec)
        expl_proj = proj_emb(expl_emb)
        fused_vec = fusion_module(pooled_proj, expl_proj)

        preds_label = label_head(fused_vec).argmax(dim=1).cpu().numpy()
        preds_type = type_head(fused_vec).argmax(dim=1).cpu().numpy()

        all_labels.extend(labels.cpu().numpy())
        all_preds_label.extend(preds_label)
        all_types.extend(types.cpu().numpy())
        all_preds_type.extend(preds_type)

    # Label任务
    acc_label = accuracy_score(all_labels, all_preds_label)
    p_label, r_label, f1_label, _ = precision_recall_fscore_support(all_labels, all_preds_label, average='binary', zero_division=0)
    # Type任务
    acc_type = accuracy_score(all_types, all_preds_type)
    p_type, r_type, f1_type, _ = precision_recall_fscore_support(all_types, all_preds_type, average='macro', zero_division=0)


    return {
        "label": {"acc": acc_label, "precision": p_label, "recall": r_label, "f1": f1_label},
        "type": {"acc": acc_type, "precision": p_type, "recall": r_type, "f1": f1_type}
    }

# ===== 保存日志和绘制曲线 =====
def save_metrics_and_plot(log_path, metrics_list):
    keys = ["epoch","label_acc","label_prec","label_rec","label_f1",
            "type_acc","type_prec","type_rec","type_f1"]
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for m in metrics_list: writer.writerow(m)

    epochs = [m["epoch"] for m in metrics_list]
    label_f1 = [m["label_f1"] for m in metrics_list]
    type_f1 = [m["type_f1"] for m in metrics_list]

    plt.figure(figsize=(8,6))
    plt.plot(epochs, label_f1, marker="o", label="Label F1")
    plt.plot(epochs, type_f1, marker="s", label="Type Macro-F1")
    plt.xlabel("Epoch"); plt.ylabel("F1 Score"); plt.title("Training Convergence")
    plt.legend(); plt.grid(True)
    plt.savefig(Path(log_path).with_suffix(".png"))
    plt.close()

from transformers import AutoTokenizer, AutoModelForCausalLM
def load_qwen_model(model_name, use_half=False):
    """
    加载指定Qwen模型，并返回tokenizer和model
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        output_hidden_states=True
    )
    return tokenizer, model


def load_lora_model_fp16(base_model_name, lora_path):
    """✅ 加载LoRA模型为FP16"""
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,  # ✅ FP16
        device_map="auto",
        output_hidden_states=True
    )

    model_with_lora = PeftModel.from_pretrained(
        base_model,
        lora_path,
        torch_dtype=torch.float16  # ✅ FP16
    )

    return tokenizer, model_with_lora

# ===== 主训练入口 =====
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--dev_file", type=str, required=True)
    parser.add_argument("--base_model", type=str, default="../qwen3_4b")
    parser.add_argument("--normal_lora", type=str, default="../models/normal_lora")
    parser.add_argument("--type_classes", type=int, default=NUM_HALU_TYPES)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=8)  # ✅ FP16可以用更大batch
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--loss_mode", type=str, default="simple", choices=["simple", "enhanced"])
    parser.add_argument("--proj_vec_dim", type=int, default=256)
    parser.add_argument("--max_grad_norm", type=float, default="1.0")
    parser.add_argument("--weight_decay", type=float, default="1e-5")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer, student_model = load_lora_model_fp16(
        args.base_model,
        args.normal_lora
    )
    student_model.eval()
    for param in student_model.parameters():
        param.requires_grad = False

    # 加载sentence transformer
    embed_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device=device
    )

    hidden_size = student_model.config.hidden_size
    # 创建数据集
    train_ds = ProbeDataset(args.train_file, tokenizer, student_model, embed_model, device)
    dev_ds = ProbeDataset(args.dev_file, tokenizer, student_model, embed_model, device)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, collate_fn=collate_fn)

    sample_seq_hs, sample_expl_emb, *_ = train_ds[0]
    actual_hidden_size = sample_seq_hs.size(-1)
    actual_expl_size = sample_expl_emb.size(-1)

    # ✅ 创建FP16探针模块
    seq_hs_layer_norm = nn.LayerNorm(actual_hidden_size, dtype=torch.float16).to(device)
    attn_pool = AttentionPooling(actual_hidden_size, dtype=torch.float16).to(device)
    proj_hs = nn.Linear(actual_hidden_size, args.proj_vec_dim, dtype=torch.float16).to(device)
    proj_emb = nn.Linear(actual_expl_size, args.proj_vec_dim, dtype=torch.float16).to(device)
    fusion_module = FusionModule(vec_dim=args.proj_vec_dim, num_heads=4).to(device).half()
    label_head = nn.Linear(args.proj_vec_dim, 2, dtype=torch.float16).to(device)
    type_head = nn.Linear(args.proj_vec_dim, args.type_classes, dtype=torch.float16).to(device)

    trainable_params = (
            list(attn_pool.parameters()) +
            list(fusion_module.parameters()) +
            list(label_head.parameters()) +
            list(type_head.parameters()) +
            list(proj_hs.parameters()) +
            list(proj_emb.parameters()) +
            list(seq_hs_layer_norm.parameters())
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)


    best_f1 = 0.0
    metrics_list = []
    output_dir = Path("train_results_lora_fp16")
    output_dir.mkdir(exist_ok=True)

    for epoch in range(1, args.epochs+1):
        proj_hs.train()
        proj_emb.train()
        attn_pool.train()
        fusion_module.train()
        label_head.train()
        type_head.train()
        seq_hs_layer_norm.train()

        total_loss = 0
        processed_batches = 0

        print(f"\n[Epoch {epoch}/{args.epochs}]")
        for batch_idx, (seq_hs, expl_emb, labels, types, conf, input_ids, attention_mask, lm_labels) in enumerate(train_loader):
            optimizer.zero_grad()

            seq_hs = seq_hs.to(device).half()
            expl_emb = expl_emb.to(device).half()
            labels, types = labels.to(device), types.to(device)
            conf = conf.to(device).half()

            if not torch.isfinite(seq_hs).all():
                seq_hs = torch.nan_to_num(seq_hs, nan=0.0, posinf=1e4, neginf=-1e4)
            if not torch.isfinite(expl_emb).all():
                expl_emb = torch.nan_to_num(expl_emb, nan=0.0, posinf=1e4, neginf=-1e4)

                # ✅ 处理低置信度样本（如果使用enhanced模式）
            if args.loss_mode == "enhanced":
                labels_for_loss = labels.clone()
                masked_indices = (conf < 0.1)
                labels_for_loss[masked_indices] = -100

                # 如果所有标签都被mask，跳过这个batch
                if (labels_for_loss == -100).all():
                    print(f"[Batch {batch_idx}] All labels masked, skipping...")
                    continue
            else:
                labels_for_loss = labels

            try:
                # ✅ 使用混合精度前向传播
                # 1. LayerNorm归一化
                normalized_seq_hs = seq_hs_layer_norm(seq_hs)
                normalized_seq_hs = torch.clamp(normalized_seq_hs, min=-5.0, max=5.0)

                # 2. 注意力池化
                pooled_vec, attn_weights = attn_pool(normalized_seq_hs)

                # 3. 投影
                proj_hs_vec = proj_hs(pooled_vec)
                proj_emb_vec = proj_emb(expl_emb)

                # 4. 融合
                fused_vec = fusion_module(proj_hs_vec, proj_emb_vec)

                # 5. 分类头
                logits_label = label_head(fused_vec)
                logits_type = type_head(fused_vec)

                # 6. 计算损失
                loss_label = compute_confidence_ce_loss(logits_label, labels_for_loss, conf)
                loss_type = compute_confidence_ce_loss(logits_type, types, conf)

                # 7. 总损失
                ce_loss = loss_label + 0.5 * loss_type

                # 8. 如果是enhanced模式，添加稀疏性损失
                if args.loss_mode == "enhanced":
                    sparsity_loss = compute_attention_sparsity_loss(attn_weights)
                    loss_total = ce_loss + 0.05 * sparsity_loss
                else:
                    loss_total = ce_loss

                # ✅ 检查损失是否有效
                if torch.isnan(loss_total) or torch.isinf(loss_total):
                    print(f"[Batch {batch_idx}] ⚠️ NaN/Inf loss detected, skipping...")
                    continue

                optimizer.zero_grad()
                loss_total.backward()

                all_params = list(proj_hs.parameters()) + \
                             list(proj_emb.parameters()) + \
                             list(attn_pool.parameters()) + \
                             list(fusion_module.parameters()) + \
                             list(label_head.parameters()) + \
                             list(type_head.parameters()) + \
                             list(seq_hs_layer_norm.parameters())

                torch.nn.utils.clip_grad_norm_(all_params, args.max_grad_norm)

                optimizer.step()

                # 累积损失
                total_loss += loss_total.item() * seq_hs.size(0)
                processed_batches += 1

                # 每50个batch打印一次
                if (batch_idx + 1) % 50 == 0:
                    avg_loss = total_loss / (processed_batches * args.batch_size)
                    print(f"  Batch {batch_idx + 1}/{len(train_loader)}, Avg Loss: {avg_loss:.4f}")

            except Exception as e:
                print(f"[Batch {batch_idx}] ⚠️ Error occurred: {e}")
                import traceback

                traceback.print_exc()
                continue

        # ===== Epoch结束后评估 =====
        if processed_batches == 0:
            print(f"[Epoch {epoch}] ⚠️ No valid batches processed, skipping evaluation.")
            continue

        avg_loss = total_loss / (processed_batches * args.batch_size)
        print(f"[Epoch {epoch}] Training completed.Avg Loss: {avg_loss: .4f}")
        print(f"[Epoch {epoch}] Evaluating on dev set...")

        # 评估
        metrics_dev = evaluate(
            dev_loader,
            fusion_module,
            label_head,
            type_head,
            attn_pool,
            proj_hs,
            proj_emb,
            seq_hs_layer_norm,
            device
        )

        # 打印指标
        print(f"[Epoch {epoch}] Dev Metrics: ")
        print(f"  Label - Acc: {metrics_dev['label']['acc']:.4f}, "
              f"Prec: {metrics_dev['label']['precision']:.4f}, "
              f"Rec: {metrics_dev['label']['recall']:.4f}, "
              f"F1: {metrics_dev['label']['f1']:.4f}")
        print(f"  Type  - Acc: {metrics_dev['type']['acc']:.4f}, "
              f"Prec: {metrics_dev['type']['precision']:.4f}, "
              f"Rec: {metrics_dev['type']['recall']:.4f}, "
              f"F1: {metrics_dev['type']['f1']:.4f}")

        # 记录指标
        metrics_list.append({
            "epoch": epoch,
            "train_loss": avg_loss,
            "label_acc": metrics_dev["label"]["acc"],
            "label_prec": metrics_dev["label"]["precision"],
            "label_rec": metrics_dev["label"]["recall"],
            "label_f1": metrics_dev["label"]["f1"],
            "type_acc": metrics_dev["type"]["acc"],
            "type_prec": metrics_dev["type"]["precision"],
            "type_rec": metrics_dev["type"]["recall"],
            "type_f1": metrics_dev["type"]["f1"]
        })

        # ===== 保存最佳模型 =====
        if metrics_dev["label"]["f1"] >= best_f1:
            best_f1 = metrics_dev["label"]["f1"]

        checkpoint = {
            "fusion_module": fusion_module.state_dict(),
            "label_head": label_head.state_dict(),
            "type_head": type_head.state_dict(),
            "attn_pool": attn_pool.state_dict(),
            "proj_hs": proj_hs.state_dict(),
            "proj_emb": proj_emb.state_dict(),
            "seq_hs_layer_norm": seq_hs_layer_norm.state_dict(),
            "epoch": epoch,
            "best_f1": best_f1,
            "metrics": metrics_dev,
            "config": {
                "hidden_size": actual_hidden_size,
                "expl_size": actual_expl_size,
                "proj_vec_dim": args.proj_vec_dim,
                "type_classes": args.type_classes,
                "dtype": "float16"  # ✅ 记录使用的精度
            }
        }

        torch.save(checkpoint, output_dir / "best_model.pt")
        print(f"✅ Best model saved! (F1: {best_f1:.4f}) -> {output_dir / 'best_model.pt'}")

    print("" + " = "*50)
    print("Training Finished!")
    print("=" * 50)
    print(f"Best Label F1 Score: {best_f1:.4f}")

    # 保存指标和绘图
    # save_metrics_and_plot(output_dir / "metrics_log.csv", metrics_list)
    # print(f"Metrics log saved to {output_dir / 'metrics_log.csv'}")
    # print(f"Training curve saved to {output_dir / 'metrics_log.png'}")
    # print(f"All results saved in: {output_dir}")
    # print("=" * 50)
    import csv

    metrics_file = output_dir / "training_metrics.csv"
    with open(metrics_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=metrics_list[0].keys())
        writer.writeheader()
        writer.writerows(metrics_list)
    print(f"Training metrics saved to {metrics_file}")

    # 绘制训练曲线
    try:
        epochs = [m["epoch"] for m in metrics_list]
        train_losses = [m["train_loss"] for m in metrics_list]
        label_f1s = [m["label_f1"] for m in metrics_list]
        type_f1s = [m["type_f1"] for m in metrics_list]

        plt.figure(figsize=(12, 4))

        plt.subplot(1, 3, 1)
        plt.plot(epochs, train_losses, marker='o')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.grid(True)

        plt.subplot(1, 3, 2)
        plt.plot(epochs, label_f1s, marker='o', label='Label F1')
        plt.xlabel('Epoch')
        plt.ylabel('F1 Score')
        plt.title('Label Classification F1')
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 3, 3)
        plt.plot(epochs, type_f1s, marker='o', label='Type F1', color='orange')
        plt.xlabel('Epoch')
        plt.ylabel('F1 Score')
        plt.title('Type Classification F1')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig(output_dir / "training_curves.png", dpi=150)
        print(f"Training curves saved to {output_dir / 'training_curves.png'}")
    except Exception as e:
        print(f"⚠️ Failed to plot training curves: {e}")
