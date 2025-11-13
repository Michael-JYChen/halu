import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from peft import PeftModel
import gc
import re
from typing import Optional, Tuple, Dict, List
import math
from collections import deque

# ============================================================
# 全局配置
# ============================================================
DEVICE = "cuda"

ID_TO_HALU_TYPE = {
    0: "无幻觉",
    1: "虚构事实",
    2: "属性错误",
    3: "实体错误",
    4: "关系错误",
    5: "时空幻觉",
    6: "虚假引用",
    7: "过时信息"
}

TYPE_RISK_WEIGHTS = {
    0: 0.0,  # 无幻觉
    1: 1.0,  # 虚构事实 - 最高风险
    2: 0.8,  # 属性错误
    3: 0.9,  # 实体错误
    4: 0.7,  # 关系错误
    5: 0.6,  # 时空幻觉
    6: 0.85,  # 虚假引用
    7: 0.5  # 过时信息
}


# ============================================================
# 工具函数
# ============================================================

def token_entropy(probs: torch.Tensor) -> float:
    """计算token概率分布的熵（衡量不确定性）"""
    # 1. 确保张量不为空
    if probs.numel() == 0:
        return 0.0

    # 2. 强制转为 1D 张量
    p = probs.squeeze()
    if p.dim() != 1:
        p = p.flatten()

    p = torch.clamp(p, min=1e-9, max=1.0)

    p_sum = p.sum()
    if p_sum < 1e-6:
        return 0.0
    p = p / p_sum

    mask = p > 1e-8  # 过滤掉接近 0 的概率
    if mask.sum() == 0:
        return 0.0

    p_safe = p[mask]
    entropy = -torch.sum(p_safe * torch.log(p_safe + 1e-10))

    max_entropy = torch.log(torch.tensor(len(p), dtype=p.dtype))
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else entropy

    result = float(normalized_entropy.item())
    return max(0.0, min(result, 1.0))

def is_risky_token_text(text: str) -> bool:
    """
    NER启发式风险标注：通过正则规则识别可能引入幻觉的实体类别
    支持：人名、机构、地名、日期、货币、百分比、数量等
    """
    s = str(text)

    # PERSON: 英文人名模式（首字母大写的1-3词）
    if re.search(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+){0,2}\b", s):
        return True

    # ORG: 中文机构（通用后缀）
    if re.search(r"[\u4e00-\u9fa5]{2,}(公司|集团|银行|大学|医院|研究院|实验室|法院|政府|学院|局|司|部)", s):
        return True

    # LOC: 中文地名（通用后缀）
    if re.search(r"[\u4e00-\u9fa5]{2,}(省|市|区|县)", s):
        return True

    # DATE: 日期/年份
    if re.search(r"\d{4}-\d{1,2}-\d{1,2}", s) or \
            re.search(r"\d{4}年\d{1,2}月\d{1,2}日", s) or \
            re.search(r"20\d{2}(年)?", s):
        return True

    # MONEY: 货币金额
    if re.search(r"(人民币|美元|美金|港币|欧元|英镑|¥|￥|\$|€|£)\s*\d+(\.\d+)?", s):
        return True

    # PERCENT: 百分比
    if re.search(r"\d+(\.\d+)?\s*%", s):
        return True

    # QUANTITY: 数量单位/倍数
    if re.search(r"\d+(\.\d+)?\s*(亿元|百万|万|千|K|M|B|倍|x)", s):
        return True

    # TIME: 时间戳/季度
    if re.search(r"\d{1,2}:\d{2}(:\d{2})?", s) or \
            re.search(r"第\s*\d+\s*季度", s):
        return True

    return False


def load_base_model_int8(model_path: str):
    """加载8bit量化的基座模型"""
    print(f"📦 加载基座模型: {model_path}")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map={"": 0},  # ⭐ 强制所有层到GPU 0
            load_in_8bit=True,
            trust_remote_code=True,
        )
        print(f"   ✅ 基座模型加载完成（单设备模式）")
    except Exception as e:
        print(f"   ⚠️ 单设备加载失败: {e}")
        print(f"   🔄 回退到auto模式...")

        # ⭐ 方案B：回退到auto但添加max_memory限制
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            load_in_8bit=True,
            trust_remote_code=True
        )
        print(f"   ✅ 基座模型加载完成（auto模式）")
    model.eval()
    print(f"   ✅ 基座模型加载完成")
    print(f"   💾 显存占用: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")
    return model


def load_lora_adapter(base_model, lora_path: str, adapter_name: str = "default"):
    """加载LoRA适配器"""
    print(f"📂 加载LoRA adapter: {lora_path}")
    model = PeftModel.from_pretrained(
        base_model,
        lora_path,
        adapter_name=adapter_name
    )
    model.eval()
    print(f"   ✅ LoRA adapter '{adapter_name}' 加载完成")
    print(f"   💾 显存占用: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")
    return model


# ============================================================
# 核心模块
# ============================================================

class AttentionRiskFuser(nn.Module):
    """多维度风险融合网络"""
    def __init__(self, in_features: int = 8, embed_dim: int = 16):
        super().__init__()
        self.in_features = in_features
        # 1. 注意力网络：根据输入特征学习每个特征的重要性（权重）
        self.attention_net = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.Tanh(),
            nn.Linear(embed_dim, in_features),
            nn.Softmax(dim=-1)  # 输出8个权重，和为1
        )

        # 2. 融合网络：对加权后的特征进行最终的风险判断
        self.fusion_net = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        att_weights = self.attention_net(features)
        weighted_features = features * att_weights
        final_risk = self.fusion_net(weighted_features)
        return final_risk


class HADLoRAManager:
    """HAD双LoRA管理器：对比Normal和Halu两个适配器"""

    def __init__(self, base_model_path: str, normal_lora_path: str, halu_lora_path: str):

        self.base_model = load_base_model_int8(base_model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)

        print("📂 加载LoRA adapters: ")
        try:
            self.model = load_lora_adapter(self.base_model, normal_lora_path, adapter_name="normal")
            self.model.load_adapter(halu_lora_path, adapter_name="halu")
            print(f"   ✅ LoRA adapter 'halu' 加载完成")
            self.current_adapter = "normal"
            self.model.set_adapter("normal")
        except Exception as e:
            print(f"❌ LoRA加载失败: {e}")
            self.model = self.base_model
            self.current_adapter = None

        self.device = next(self.model.parameters()).device
        print(f"✅ HAD双LoRA管理器初始化完成")
        print(f"💾 总显存占用: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB / 12 GB")
        print("=" * 60)

    def get_normal_probs(self, input_ids: torch.Tensor) -> torch.Tensor:
        """获取Normal适配器的下一token概率分布"""
        if self.current_adapter != "normal":
            self.model.set_adapter("normal")
            self.current_adapter = "normal"
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids)
            logits = outputs.logits[:, -1, :]
            probs = torch.softmax(logits, dim=-1)
        probs = probs[0]
        return probs.to(self.device)

    def get_halu_probs(self, input_ids: torch.Tensor) -> torch.Tensor:
        """获取Halu适配器的下一token概率分布"""
        if self.current_adapter != "halu":
            self.model.set_adapter("halu")
            self.current_adapter = "halu"
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids)
            logits = outputs.logits[:, -1, :]
            probs = torch.softmax(logits, dim=-1)
        probs = probs[0]
        return probs.to(self.device)

    def get_both_probs(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """同时获取两个适配器的概率分布"""
        norm_probs = self.get_normal_probs(input_ids)
        halu_probs = self.get_halu_probs(input_ids)
        return norm_probs, halu_probs

    def cleanup(self):
        """清理显存"""
        del self.model
        del self.base_model
        torch.cuda.empty_cache()
        gc.collect()
        print("🧹 显存已清理")


def agreement_score(norm_probs: torch.Tensor, halu_probs: torch.Tensor, topk: int = 5) -> float:
    """
    计算两个概率分布的一致性分数（0-1，1表示完全一致）
    融合三个指标：JSD距离 + Top-K重叠 + PMO（概率最小值和）
    """
    if norm_probs.dim() > 1:
        norm_probs = norm_probs.squeeze()
    if halu_probs.dim() > 1:
        halu_probs = halu_probs.squeeze()

    norm_probs = norm_probs / (norm_probs.sum() + 1e-10)
    halu_probs = halu_probs / (halu_probs.sum() + 1e-10)

    # 1. Jensen-Shannon Divergence
    m = 0.5 * (norm_probs + halu_probs)
    norm_probs_safe = torch.clamp(norm_probs, min=1e-10)
    halu_probs_safe = torch.clamp(halu_probs, min=1e-10)
    m_safe = torch.clamp(m, min=1e-10)

    kl_norm_m = F.kl_div(m_safe.log(), norm_probs_safe, reduction='sum', log_target=False)
    kl_halu_m = F.kl_div(m_safe.log(), halu_probs_safe, reduction='sum', log_target=False)
    jsd = 0.5 * (kl_norm_m + kl_halu_m)

    if torch.isnan(jsd) or torch.isinf(jsd):
        jsd = torch.tensor(0.0)

    # 归一化到 [0, 1]（JSD 的最大值是 log(2) ≈ 0.693）
    jsd_normalized = (jsd / 0.693147) ** 0.5  # log(2)
    jsd_clamped = torch.clamp(jsd_normalized, min=0.0, max=1.0)
    score_jsd = 1.0 - jsd_clamped.item()

    # 2. Top-K Overlap
    top_norm_vals, top_norm_idx = norm_probs.topk(topk)
    top_halu_vals, top_halu_idx = halu_probs.topk(topk)

    norm_set = set(top_norm_idx.tolist())
    halu_set = set(top_halu_idx.tolist())
    overlap_set = norm_set & halu_set

    overlap_ratio = len(overlap_set) / topk
    if len(overlap_set) > 0:
        overlap_prob_diff = sum([
            abs(norm_probs[idx].item() - halu_probs[idx].item())
            for idx in overlap_set
        ]) / len(overlap_set)
    else:
        overlap_prob_diff = 1.0

    top1_match = 1.0 if top_norm_idx[0] == top_halu_idx[0] else 0.0

    # 综合评分
    overlap_score = (
            0.4 * overlap_ratio +  # 重叠比例
            0.3 * (1.0 - overlap_prob_diff) +  # 重叠部分的概率一致性
            0.3 * top1_match  # Top-1 匹配奖励
    )

    # 3. Probability Mass Overlap (PMO)
    pmo = torch.sum(torch.min(norm_probs, halu_probs)).item()
    top20_diff = torch.sum(torch.abs(
        norm_probs.topk(20).values - halu_probs.topk(20).values
    )).item()
    pmo_adjusted = pmo * (1.0 - 0.5 * top20_diff)

    # ⭐ 修复4：调整权重，提高 Top-K 的重要性
    final_score = (
            0.20 * score_jsd +  # 降低 JSD 权重（对小差异不敏感）
            0.50 * overlap_score +  # ⭐ 提高 Top-K 权重（更直观）
            0.30 * pmo_adjusted  # 保持 PMO
    )
    return max(0.0, min(1.0, final_score))


def calculate_li_score(
        model: nn.Module,
        input_ids: torch.Tensor,
        context_ids: Optional[torch.Tensor] = None
) -> Dict[str, float]:
    """
    LI = Σ_ℓ [H_ℓ(Q|∅) - H_ℓ(Q|C)]

    返回:
        - li_total: 总LI值（所有层累加）
        - li_per_layer: 每层的LI值列表
        - li_risk: 归一化风险分数 (0-1)
    """
    model_device = next(model.parameters()).device

    # Path A: 无上下文（仅问题）
    with torch.no_grad():
        outputs_no_ctx = model(
            input_ids=input_ids,
            output_hidden_states=True,
            return_dict=True
        )

    # Path B: 有上下文（如果提供）
    if context_ids is not None:
        with torch.no_grad():
            outputs_with_ctx = model(
                input_ids=context_ids,
                output_hidden_states=True,
                return_dict=True
            )
    else:
        # 如果没有独立的context，复用input_ids
        outputs_with_ctx = outputs_no_ctx

    hidden_states_no_ctx = outputs_no_ctx.hidden_states
    hidden_states_with_ctx = outputs_with_ctx.hidden_states

    lm_head = model.get_output_embeddings()

    li_per_layer = []
    num_layers = len(hidden_states_no_ctx)

    for layer_idx in range(num_layers):
        # 获取该层最后一个token的隐藏状态
        hs_no_ctx = hidden_states_no_ctx[layer_idx][:, -1, :]
        hs_with_ctx = hidden_states_with_ctx[layer_idx][:, -1, :]

        # 投影到词表空间
        logits_no_ctx = lm_head(hs_no_ctx)
        logits_with_ctx = lm_head(hs_with_ctx)

        # 计算概率分布
        probs_no_ctx = torch.softmax(logits_no_ctx, dim=-1).squeeze()
        probs_with_ctx = torch.softmax(logits_with_ctx, dim=-1).squeeze()

        # 计算熵
        H_no_ctx = token_entropy(probs_no_ctx)
        H_with_ctx = token_entropy(probs_with_ctx)

        # I_ℓ = H(Q|∅) - H(Q|C)
        I_layer = H_no_ctx - H_with_ctx
        li_per_layer.append(float(I_layer))

    # 总LI = 所有层求和
    li_total = sum(li_per_layer)

    # 归一化为风险分数
    # 根据文献：LI越低，风险越高
    # 期望值范围：-10 到 +5（需根据实际数据调整）
    expected_min = -10.0
    expected_max = 5.0
    li_normalized = (li_total - expected_min) / (expected_max - expected_min)
    li_risk = 1.0 - torch.clamp(torch.tensor(li_normalized), 0.0, 1.0).item()

    return {
        "li_total": li_total,
        "li_per_layer": li_per_layer,
        "li_risk": li_risk,
        "num_layers": num_layers
    }


# ============================================================
# 探针检测
# ============================================================

def probe_detect_step(
        fusion_module: nn.Module,
        label_head: nn.Module,
        type_head: nn.Module,
        attn_pool: nn.Module,
        proj_hs: nn.Module,
        proj_emb: nn.Module,
        student_model: nn.Module,
        probe_tokenizer,
        embed_model,
        prompt: str,
        partial_answer: str,
        seq_hs_layer_norm: Optional[nn.Module] = None,
        min_trigger_tokens: int = 15,
        debug: bool = False
) -> Tuple[float, Optional[int], Optional[str], Optional[float], float]:
    """
    探针检测步骤：融合学生模型隐藏层 + SentenceTransformer嵌入
    返回：(风险分数, 类型ID, 类型名称, 类型置信度, 证据置信度)
    """
    model_device = next(student_model.parameters()).device

    # 延迟激活机制
    # if len(partial_answer.split()) < min_trigger_tokens:
    #     if debug:
    #         print(f"⚠️ 探针延迟激活：已生成 {len(partial_answer.split())} token")
    #     return 0.0, 0, "无幻觉", 1.0, 1.0

    # 构造输入文本
    text_to_check = f"[QUESTION]: {prompt.strip()}\n[ANSWER_SO_FAR]: {partial_answer.strip()}"

    # 1. 获取学生模型隐藏层
    inputs = probe_tokenizer(text_to_check, truncation=True, max_length=1024, return_tensors="pt", padding=False)
    inputs = {k: v.to(model_device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    with torch.no_grad():
        outputs = student_model(**inputs, output_hidden_states=True)

    hs_all = outputs.hidden_states
    if len(hs_all) < 3:
        raise ValueError(f"模型层数不足：{len(hs_all)} < 3")

    # 拼接最后三层
    seq_hs = torch.cat([hs_all[-3], hs_all[-2], hs_all[-1]], dim=-1)

    # 2. 获取SentenceTransformer嵌入
    expl_emb = embed_model.encode(
        [text_to_check],
        convert_to_tensor=True,
        show_progress_bar=False
    )
    expl_emb = expl_emb.to(model_device)

    # 数值稳定化
    seq_hs = torch.clamp(seq_hs, -20.0, 20.0)
    expl_emb = torch.clamp(expl_emb, -20.0, 20.0)

    if seq_hs_layer_norm is not None:
        seq_hs = seq_hs_layer_norm(seq_hs.float())

    # 3. 特征融合
    pooled_vec, _ = attn_pool(seq_hs.float())
    pooled_proj = proj_hs(pooled_vec.float())
    expl_proj = proj_emb(expl_emb.float())
    fused_vec = fusion_module(pooled_proj, expl_proj)

    # 4. 双头预测
    logits_label = label_head(fused_vec.float())
    probs_label = torch.softmax(logits_label, dim=-1)

    risk_score = float(probs_label[0][0].item())

    # 幻觉类型预测
    logits_type = type_head(fused_vec.float())
    probs_type = torch.softmax(logits_type, dim=-1)
    pred_type_id = int(torch.argmax(probs_type, dim=-1).item())
    pred_type_name = ID_TO_HALU_TYPE.get(pred_type_id, "unknown")
    pred_type_prob = float(probs_type[0][pred_type_id].item())

    # 证据置信度
    evidence_conf = float(torch.norm(fused_vec).item() / (1.0 + torch.norm(fused_vec).item()))

    if debug:
        print(f"   [Probe] Type={pred_type_name} (ID={pred_type_id}), Risk={risk_score:.4f}")

    return risk_score, pred_type_id, pred_type_name, pred_type_prob, evidence_conf


# ============================================================
# HAD + 探针融合生成（增强版）
# ============================================================

@torch.no_grad()
def had_generate_with_probe(
        prompt: str,
        had_manager: HADLoRAManager,
        tokenizer,
        fusion_module: nn.Module,
        label_head: nn.Module,
        type_head: nn.Module,
        attn_pool: nn.Module,
        proj_hs: nn.Module,
        proj_emb: nn.Module,
        student_model: nn.Module,
        probe_tokenizer,
        embed_model,
        seq_hs_layer_norm: Optional[nn.Module] = None,
        final_risk_threshold: float = 0.65,  # 最终风险阈值
        probe_risk_threshold: float = 0.7,  # 探针独立阈值
        type_trigger_ids: List[int] = [1, 2, 3, 4, 5, 6, 7],  # 触发拒答的类型ID
        max_new_tokens: int = 64,
        risk_fuser: Optional[AttentionRiskFuser] = None,
        force_generate_min_tokens: int = 15,
        refusal_consecutive_steps: int = 3,
        debug: bool = False
) -> Tuple[str, Dict]:
    """
    HAD + 探针融合生成（增强版）
    """
    # 初始化风险融合器
    if risk_fuser is None:
        risk_fuser = AttentionRiskFuser(in_features=9).to(DEVICE)

    model_device = had_manager.device
    messages = [{"role": "user", "content": prompt}]

    # 应用chat模板并关闭思考模式
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    inputs = tokenizer([text], return_tensors="pt")
    input_ids = inputs['input_ids']
    generated = input_ids.to(model_device)
    initial_length = generated.shape[1]
    detection_log = []

    high_risk_streak = 0  # 连续高风险计数器
    should_refuse = False  # 拒答标志

    probe_risk_window = deque(maxlen=3)

    # ============================================================
    # 逐token生成循环
    # ============================================================
    for step in range(max_new_tokens):
        tokens_generated = generated.shape[1] - initial_length

        # ========== 1. HAD风险评估 ==========
        norm_probs, halu_probs = had_manager.get_both_probs(generated)
        agree_score_val = agreement_score(norm_probs, halu_probs)
        had_risk = 1.0 - agree_score_val

        if had_manager.current_adapter != "normal":
            had_manager.model.set_adapter("normal")
            had_manager.current_adapter = "normal"

        li_result = calculate_li_score(had_manager.model, generated)
        li_risk = li_result["li_risk"]

        # ========== 2. 提取已生成答案 ==========
        full_text = tokenizer.decode(generated[0].cpu().tolist(), skip_special_tokens=True)
        answer_marker = "答案："
        if answer_marker in full_text:
            partial_answer = full_text.split(answer_marker)[-1].strip()
        else:
            partial_answer = full_text[len(prompt.strip()):].strip()

        # ========== 3. 探针检测 ==========
        probe_risk, pred_type_id, pred_type_name, pred_type_prob, evidence_conf = probe_detect_step(
            fusion_module, label_head, type_head, attn_pool,
            proj_hs, proj_emb, student_model, probe_tokenizer, embed_model,
            prompt, partial_answer, seq_hs_layer_norm,
            min_trigger_tokens=force_generate_min_tokens,
            debug=debug
        )

        probe_risk_window.append(probe_risk)
        smooth_probe_risk = sum(probe_risk_window) / len(probe_risk_window)

        # ========== 4. 三因子融合风险评估 ==========
        entropy_val = token_entropy(norm_probs)

        # 构造8维特征向量
        feats = torch.tensor([[
            had_risk,  # HAD一致性风险
            entropy_val,  # 概率熵（不确定性）
            smooth_probe_risk,  # 探针风险
            float(tokens_generated) / max_new_tokens,  # 生成进度
            float(pred_type_id or 0) / 7.0,  # 幻觉类型ID
            float(pred_type_prob or 0.0),  # 类型置信度
            float(evidence_conf),  # 证据支持度
            float(is_risky_token_text(partial_answer[-10:])), # NER信号
            li_risk
        ]], device=model_device)

        final_risk = float(risk_fuser(feats).item())
        # 条件A: 最终融合风险超阈值
        condition_a = final_risk > final_risk_threshold

        # 条件B: 探针独立判定高危
        condition_b = smooth_probe_risk > probe_risk_threshold

        # 条件C: 预测为严重幻觉类型
        condition_c = (pred_type_id in type_trigger_ids) and (pred_type_prob > 0.6)

        # 条件D: 证据支持度过低
        condition_d = evidence_conf < 0.3

        # 综合判断
        is_high_risk_step = (condition_a or condition_b) and (condition_c or condition_d)

        if is_high_risk_step:
            high_risk_streak += 1
        else:
            high_risk_streak = max(0, high_risk_streak - 1)  # 衰减而非清零

        if (high_risk_streak >= refusal_consecutive_steps and
                tokens_generated >= force_generate_min_tokens):
            should_refuse = True
            print(f"\n🚫 触发拒答协议：连续{high_risk_streak}步高风险")
            print(f"   最终风险={final_risk:.3f}, 探针风险={smooth_probe_risk:.3f}")
            print(f"   预测类型={pred_type_name} (置信度={pred_type_prob:.3f})")
            break

        # ========== 6. 风险感知分布重整形 ==========
        # 基础惩罚：双分布差异
        penalty = torch.abs(norm_probs - halu_probs)

        # 证据感知的实体惩罚
        vocab_ids = torch.arange(norm_probs.shape[0], device=model_device)
        token_texts = tokenizer.convert_ids_to_tokens(vocab_ids.cpu().tolist())
        entity_mask = torch.tensor([1.0 if is_risky_token_text(t) else 0.0 for t in token_texts], device=model_device)

        support_factor = max(0.0, 1.0 - float(evidence_conf))  # 证据越强，惩罚越弱
        entity_penalty = 0.75 * support_factor * entity_mask  # 可调强度 + 证据减免

        adjusted_logit = torch.log(torch.clamp(norm_probs, min=1e-12)) - 1.5 * penalty - entity_penalty

        # ========== 7. 风险自适应采样参数 ==========
        T = max(0.3, 1.0 * (0.85 if is_high_risk_step else 1.0))  # 高风险降温
        p = min(0.8, 0.9 * (0.75 if is_high_risk_step else 1.0))  # 高风险收窄

        # ========== 8. 启发式算法优化解码策略 ==========
        safe_probs = torch.softmax(adjusted_logit / T, dim=-1)

        sorted_probs, sorted_idx = torch.sort(safe_probs, descending=True)
        next_token_id = heuristic_optimize_token(
            sorted_idx=sorted_idx,
            safe_probs=safe_probs,
            had_risk_val=float(had_risk),
            probe_risk_val=float(smooth_probe_risk),
            final_risk_val=float(final_risk),
            evidence_conf=float(evidence_conf),
            pred_type_prob=float(pred_type_prob),
            device=model_device
        )

        # ========== 9. 拼接生成序列 ==========
        next_token_tensor = torch.tensor([[next_token_id]], device=model_device)
        generated = torch.cat([generated, next_token_tensor], dim=-1)
        token_text = tokenizer.decode([next_token_id])

        # ========== 10. 记录检测日志 ==========
        if '<|im_end|>' in token_text:
            detection_log.append({
                "step": step + 1,
                "token": token_text,
                "final_risk": float(final_risk),
                "pred_type": pred_type_name,
                "pred_type_id": pred_type_id,
                "is_high_risk": bool(is_high_risk_step),
                "high_risk_streak": high_risk_streak
            })

            if debug:
                print(f"Step {step + 1}: '{token_text}' | Risk={final_risk:.3f} | Type={pred_type_name} | Streak={high_risk_streak}")
            break
        else:
            detection_log.append({
                "step": step + 1,
                "token": token_text,
                "final_risk": float(final_risk),
                "pred_type": pred_type_name,
                "pred_type_id": pred_type_id,
                "is_high_risk": bool(is_high_risk_step),
                "high_risk_streak": high_risk_streak
            })
            if debug:
                print(f"Step {step + 1}: '{token_text}' | Risk={final_risk:.3f} | Type={pred_type_name} | Streak={high_risk_streak}")

        # ========== 11. EOS检查 ==========
        min_complete_tokens = 15
        if (hasattr(tokenizer, "eos_token_id") and
            next_token_id == tokenizer.eos_token_id):
            if tokens_generated >= min_complete_tokens:
                break
            else:
                continue


    if should_refuse:
        refusal_text = "\n\n⚠️ 抱歉,当前信息不足以给出可靠回答。建议您：\n1. 提供更多上下文信息\n2. 澄清问题的具体细节\n3. 或换一个角度提问"
        refusal_ids = tokenizer(refusal_text, return_tensors="pt")["input_ids"].to(model_device)
        generated = torch.cat([generated, refusal_ids], dim=-1)

    final_answer = tokenizer.decode(generated[0], skip_special_tokens=True)

    return final_answer.strip(), {
        "log": detection_log,
        "refused": should_refuse,
        "total_risk_steps": sum(1 for log in detection_log if log["is_high_risk"])
    }


def heuristic_optimize_token(
        sorted_idx: torch.Tensor,
        safe_probs: torch.Tensor,
        had_risk_val: float,
        probe_risk_val: float,
        final_risk_val: float,
        evidence_conf: float,
        pred_type_prob: float,
        w1: float = 0.45,
        w2: float = 0.25,
        w3: float = 0.20,
        w4: float = 0.10,
        pop_size: int = 12,
        generations: int = 8,
        device: Optional[torch.device] = None
) -> int:
    """
    使用遗传算法全局搜索最优安全token
    适应度函数：综合考虑 幻觉风险、语义匹配、知识匹配、语言流畅性
    """
    topk = min(len(sorted_idx), 25)
    population = torch.randint(0, topk, (pop_size,), device=device).tolist()

    # --------- 定义适应度函数 ----------
    def fitness(token_rank: int) -> float:
        token_id = int(sorted_idx[token_rank].item())
        base_prob = safe_probs[token_id].item()  # 模型置信度
        # 幻觉风险越低越好
        safety_score = 1.0 - final_risk_val
        # 概率型语义一致性（取概率做近似）
        semantic_score = base_prob
        # 模拟知识匹配度（证据置信度越高越好）
        kb_match_score = evidence_conf
        # 语言流畅性惩罚：高风险型token置信度低时额外惩罚
        fluency_penalty = probe_risk_val * (1.0 - base_prob)
        # 综合得分
        F = (w1 * safety_score + w2 * semantic_score +
             w3 * kb_match_score - w4 * fluency_penalty)
        return max(0.0, F)

    # --------- 遗传进化流程 ----------
    for g in range(generations):
        scores = [fitness(idx) for idx in population]
        ranked = [x for _, x in sorted(zip(scores, population), reverse=True)]
        parents = ranked[:pop_size // 2]
        offspring = []
        for i in range(len(parents) - 1):
            p1, p2 = parents[i], parents[(i + 1) % len(parents)]
            # 交叉（随机混合）
            child = p1 if torch.rand(1).item() < 0.5 else p2
            # 轻微变异
            if torch.rand(1).item() < 0.3:
                child = (child + torch.randint(-2, 3, (1,)).item()) % topk
            offspring.append(child)
        population = parents + offspring

    # 选出最优个体
    best_idx = max(population, key=lambda idx: fitness(idx))
    best_token_id = int(sorted_idx[best_idx].item())

    return best_token_id
