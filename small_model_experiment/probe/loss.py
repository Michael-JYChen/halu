# loss.py
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM

def compute_confidence_ce_loss(logits, labels, confidence, ignore_index=-100):
    """
    logits: [batch, num_classes] (可以是 float16 或 float32)
    labels: [batch], 其中 ignore_index 表示被 mask 的样本
    confidence: [batch] (float32)
    """
    valid_mask = (labels != ignore_index)

    if not valid_mask.any():
        return torch.tensor(0.0, device=logits.device, requires_grad=True) # 如果没有有效样本，返回 0 损失

    valid_logits = logits[valid_mask]
    valid_labels = labels[valid_mask]
    valid_conf = confidence[valid_mask]

    # 确保 logits 是 float32 传入 F.cross_entropy
    ce_loss = F.cross_entropy(valid_logits.float(), valid_labels, reduction='none')

    weighted_loss = (ce_loss * valid_conf.float()).mean()

    if logits.dtype == torch.float16:
        weighted_loss = weighted_loss.half()

    return weighted_loss


def compute_kl_divergence_loss(
    model_with_lora,
    base_model,
    input_ids,
    attention_mask,
    lm_labels,
    ignore_index: int = -100
):
    """
    句级探针的 KL 散度约束（维持语言能力）
    model_with_lora: 学生模型（含 LoRA）
    base_model: 冻结的基模型（无 LoRA）
    """
    # 确保两个模型类型正确
    if not isinstance(model_with_lora, PeftModel):
        return torch.tensor(0.0, dtype=torch.float32, device=input_ids.device)

    try:
        # 获取基模型 logits（禁用 LoRA adapter）
        with model_with_lora.disable_adapter():
            base_outputs = model_with_lora(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            base_logits = base_outputs.logits.detach()

        # 获取 LoRA 模型 logits
        lora_outputs = model_with_lora(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        lora_logits = lora_outputs.logits

        # ✅ 计算 KL 散度（统一转为 float32 计算）
        log_q = torch.log_softmax(lora_logits.float(), dim=-1)
        p_ref = torch.softmax(base_logits.float(), dim=-1)
        kl = F.kl_div(log_q, p_ref, reduction='none', log_target=False).sum(dim=-1)

        # ✅ 只计算有效 token
        active_mask = (lm_labels != ignore_index)
        if not active_mask.any():
            return torch.tensor(0.0, dtype=lora_logits.dtype, device=lora_logits.device)

        kl_loss = kl[active_mask].mean()

        # ✅ 转回原始 dtype
        if lora_logits.dtype == torch.float16:
            kl_loss = kl_loss.half()

        return kl_loss

    except Exception as e:
        print(f"⚠️ KL divergence computation failed: {e}")
        return torch.tensor(0.0, dtype=torch.float32, device=input_ids.device)


def compute_attention_sparsity_loss(attn_weights, sparsity_target=0.1):
    """
    稀疏性正则化：鼓励融合模块的注意力权重接近 sparsity_target
    attn_weights: [batch, num_sources, num_sources] 或者多头注意力权重
    sparsity_target: 期望的平均激活比例
    """
    avg_activation = attn_weights.mean()
    sparsity_loss = torch.abs(avg_activation - sparsity_target)
    return sparsity_loss


def mask_low_confidence_samples(labels, confidence_weights, kb_found_flags=None, conf_threshold=0.3, ignore_index=-100):
    """
    样本级高损失屏蔽：
    如果教师confidence低于阈值，且KB中无相关知识，则忽略该样本loss
    labels: [batch]
    confidence_weights: [batch]
    kb_found_flags: [batch]，1表示KB检索到匹配知识，0表示无匹配
    """
    labels = labels.clone()

    # ✅ 基于置信度的 mask
    low_conf_mask = (confidence_weights < conf_threshold)

    # ✅ 如果提供了 KB 标志，结合使用
    if kb_found_flags is not None:
        mask = low_conf_mask & (kb_found_flags == 0)
    else:
        mask = low_conf_mask

    # ✅ 屏蔽低置信度样本
    labels[mask] = ignore_index

    return labels
