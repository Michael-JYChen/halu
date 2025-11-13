import sys

from transformers import AutoTokenizer, AutoModelForCausalLM
from had_risk_decoding import HADLoRAManager, had_generate_with_probe, AttentionRiskFuser
from sentence_transformers import SentenceTransformer
from fusion import FusionModule
import torch
import torch.nn as nn
import gc
import os

DEVICE = "cuda"

class AttentionPooling(nn.Module):
    def __init__(self, hidden_size, dtype=torch.float32):
        super().__init__()
        self.query = nn.Parameter(torch.empty(hidden_size, dtype=dtype))
        nn.init.normal_(self.query.data, mean=0.0, std=0.02)

    def forward(self, hidden_states):
        query = self.query.to(hidden_states.device)
        attn_scores = torch.matmul(hidden_states, query)

        if torch.isnan(attn_scores).any() or torch.isinf(attn_scores).any():
            print(f"⚠️ NaN/Inf detected in attn_scores, cleaning before softmax.")
            attn_scores = torch.nan_to_num(attn_scores, nan=0.0, posinf=10.0, neginf=-10.0)

        attn_scores = torch.clamp(attn_scores, min=-20.0, max=20.0)
        attn_weights = torch.softmax(attn_scores, dim=1)

        if torch.isnan(attn_weights).any() or torch.isinf(attn_weights).any():
            print("⚠️ NaN/Inf detected in attn_weights after softmax, falling back to uniform weights.")
            attn_weights = torch.ones_like(attn_scores) / attn_scores.size(1)
            attn_weights = torch.nan_to_num(attn_weights, nan=1.0 / attn_scores.size(1))

        pooled = torch.sum(hidden_states * attn_weights.unsqueeze(-1), dim=1)

        if torch.isnan(pooled).any() or torch.isinf(pooled).any():
            print("⚠️ NaN/Inf detected in pooled output of AttentionPooling, cleaning.")
            pooled = torch.nan_to_num(pooled, nan=0.0, posinf=1e4, neginf=-1e4)

        return pooled, attn_weights


def apply_chat_template(tokenizer, messages, add_generation_prompt=True):
    """
    应用Qwen模型的对话模板

    Args:
        tokenizer: Qwen tokenizer
        messages: 对话消息列表，格式为 [{"role": "user", "content": "..."}, ...]
        add_generation_prompt: 是否添加生成提示符

    Returns:
        格式化后的prompt字符串
    """
    # Qwen2.5/Qwen3 使用ChatML格式
    # 检查tokenizer是否有apply_chat_template方法
    if hasattr(tokenizer, 'apply_chat_template') and callable(tokenizer.apply_chat_template):
        try:
            # 优先使用tokenizer自带的模板
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=False
            )
            return prompt
        except Exception as e:
            print(f"⚠️ apply_chat_template失败: {e}，使用手动模板")

    prompt_parts = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            prompt_parts.append(f"<|im_start|>system{content} < | im_end | > ")
        elif role == "user":
            prompt_parts.append(f"<|im_start|>user{content} < | im_end | > ")
        elif role == "assistant":
            prompt_parts.append(f"<|im_start|>assistant{content} < | im_end | > ")

    prompt = "\n".join(prompt_parts)

    if add_generation_prompt:
        prompt += "\n<|im_start|>assistant \n"

    return prompt


def format_prompt_for_qwen(user_query: str, system_prompt: str = None):
    """
    格式化用户问题为Qwen对话格式

    Args:
        user_query: 用户问题
        system_prompt: 系统提示（可选）

    Returns:
        格式化后的prompt
    """
    messages = []

    # 添加系统提示（如果有）
    if system_prompt:
        messages.append({
            "role": "system",
            "content": system_prompt
        })

    # 添加用户问题
    messages.append({
        "role": "user",
        "content": user_query
    })

    return messages

def check_gpu_memory():
    """检查GPU显存状态"""
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        allocated = torch.cuda.memory_allocated() / 1024 ** 3
        reserved = torch.cuda.memory_reserved() / 1024 ** 3
        free = total - reserved

        print(f"🖥️ GPU显存状态:")
        print(f"   - 总容量: {total:.2f} GB")
        print(f"   - 已分配: {allocated:.2f} GB")
        print(f"   - 已预留: {reserved:.2f} GB")
        print(f"   - 可用: {free:.2f} GB")
        return free
    return 0


def cleanup_memory():
    """清理显存和内存"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# 预清理
cleanup_memory()
# ============================================================
# 1️⃣ 加载HAD双LoRA模型
# ============================================================

print("" + " = " * 80)
print("1️⃣ 加载HAD双LoRA模型")
print("=" * 80)

base_model_path = "qwen3_4b"
normal_lora_path = "models/normal_lora"
halu_lora_path = "models/hallucination_lora"

# 验证路径存在
for path, name in [(base_model_path, "基座模型"),
                   (normal_lora_path, "Normal LoRA"),
                   (halu_lora_path, "Halu LoRA")]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ {name}路径不存在: {path}")
    print(f"   ✅ {name}: {path}")

try:
    had_manager = HADLoRAManager(
        base_model_path=base_model_path,
        normal_lora_path=normal_lora_path,
        halu_lora_path=halu_lora_path
    )
    tokenizer = had_manager.tokenizer
    print("   ✅ HAD双LoRA加载成功")

except Exception as e:
    print(f"❌ HAD模型加载失败: {e}")
    raise

# ============================================================
# 2️⃣ 加载探针模块
# ============================================================

print("" + " = " * 80)
print("2️⃣ 加载探针检测模块")
print("=" * 80)

# 2.1 学生模型（复用基座）
student_model = had_manager.base_model
probe_tokenizer = tokenizer
print(f"   ✅ 学生模型（复用基座）: {type(student_model).__name__}")

# 2.2 SentenceTransformer嵌入模型
print("\n📦 加载SentenceTransformer嵌入模型...")
embed_model_name = "sentence-transformers/all-MiniLM-L6-v2"

try:
    embed_model = SentenceTransformer(
        embed_model_name,
        device="cpu"
    )
    if DEVICE == "cuda":
        embed_model = embed_model.to("cuda")
    print(f"   ✅ SentenceTransformer加载并转移到：{DEVICE}")

except Exception as e:
    print(f"   ⚠️ 本地加载失败: {e}")
    embed_model = None

# 2.3 加载探针检查点
print("📂 加载探针网络检查点...")
checkpoint_path = "train_results_lora_multitask/best_model.pt"

if not os.path.exists(checkpoint_path):
    raise FileNotFoundError(f"❌ 检查点文件不存在: {checkpoint_path}")

try:
    ckpt = torch.load(
        checkpoint_path,
        map_location="cuda",
        weights_only=False
    )
    print(f"   ✅ 检查点加载成功: {checkpoint_path}")

except Exception as e:
    print(f"❌ 检查点加载失败: {e}")
    raise

# 2.4 推断维度信息
model_hidden_size = had_manager.base_model.config.hidden_size
hidden_size = model_hidden_size * 3  # 拼接最后3层

# 从检查点推断投影维度
proj_hs_weight = ckpt["proj_hs"]["weight"]
vec_dim = proj_hs_weight.shape[0]

proj_emb_weight = ckpt["proj_emb"]["weight"]
embed_dim = proj_emb_weight.shape[1]

print(f"📐 探针模块维度配置: ")
print(f"   - model_hidden_size: {model_hidden_size}")
print(f"   - hidden_size (×3层): {hidden_size}")
print(f"   - vec_dim (融合维度): {vec_dim}")
print(f"   - embed_dim (嵌入维度): {embed_dim}")

# 2.5 初始化探针网络组件
print(f"🔧 初始化探针网络组件...")

try:
    attn_pool = AttentionPooling(hidden_size, dtype=torch.float32)
    fusion_module = FusionModule(vec_dim=vec_dim, num_heads=4)
    label_head = nn.Linear(vec_dim, 2)  # 二分类：无风险/有风险
    type_head = nn.Linear(vec_dim, 8)  # 8类幻觉类型
    proj_hs = nn.Linear(hidden_size, vec_dim)
    proj_emb = nn.Linear(embed_dim, vec_dim)
    seq_hs_layer_norm = nn.LayerNorm(hidden_size)

    print(f"   ✅ 网络结构初始化完成")

except Exception as e:
    print(f"❌ 网络初始化失败: {e}")
    raise

# 2.6 加载预训练权重
print(f"🔄 加载预训练权重...")

required_keys = ["attn_pool", "fusion_module", "label_head", "type_head",
                 "proj_hs", "proj_emb", "seq_hs_layer_norm"]

missing_keys = [k for k in required_keys if k not in ckpt]
if missing_keys:
    raise ValueError(f"❌ 检查点缺少必要的键: {missing_keys}")

try:
    attn_pool.load_state_dict(ckpt["attn_pool"])
    fusion_module.load_state_dict(ckpt["fusion_module"])
    label_head.load_state_dict(ckpt["label_head"])
    type_head.load_state_dict(ckpt["type_head"])
    proj_hs.load_state_dict(ckpt["proj_hs"])
    proj_emb.load_state_dict(ckpt["proj_emb"])
    seq_hs_layer_norm.load_state_dict(ckpt["seq_hs_layer_norm"])

    print(f"   ✅ 所有权重加载成功")

except Exception as e:
    print(f"❌ 权重加载失败: {e}")
    raise

# 释放检查点
del ckpt

# 2.7 设备分配策略
print(f"🎯 探针模块设备分配...")

probe_device = "cuda"

try:
    attn_pool = attn_pool.to(probe_device).eval()
    fusion_module = fusion_module.to(probe_device).eval()
    label_head = label_head.to(probe_device).eval()
    type_head = type_head.to(probe_device).eval()
    proj_hs = proj_hs.to(probe_device).eval()
    proj_emb = proj_emb.to(probe_device).eval()
    seq_hs_layer_norm = seq_hs_layer_norm.to(probe_device).eval()

    if embed_model is not None and hasattr(embed_model, '_target_device'):
        embed_model._target_device = probe_device

    print(f"   ✅ 探针模块已部署到: {probe_device}")

except RuntimeError as e:
    if "out of memory" in str(e).lower():
        print(f"   ❌ GPU显存溢出，强制回退到CPU")
        sys.exit(1)
    else:
        raise

# ============================================================
# 3️⃣ 初始化风险融合器（可选）
# ============================================================

print("" + " = " * 80)
print("3️⃣ 初始化风险融合器")
print("=" * 80)

try:
    risk_fuser = AttentionRiskFuser(in_features=8, hidden_dim=16).to(probe_device).eval()
    print(f"   ✅ 风险融合器初始化完成 (设备: {probe_device})")

except Exception as e:
    print(f"   ⚠️ 风险融合器初始化失败: {e}")
    print(f"   ⚠️ 将使用默认风险融合逻辑")
    risk_fuser = None

# ============================================================
# 最终检查
# ============================================================

print("" + " = " * 80)
print("✅ 系统初始化完成")
print("=" * 80)

print("\n🔍 设备一致性检查:")
student_device = next(student_model.parameters()).device
probe_modules = [attn_pool, fusion_module, label_head, type_head, proj_hs, proj_emb, seq_hs_layer_norm]
probe_devices = [next(m.parameters()).device for m in probe_modules]

print(f"   学生模型: {student_device}")
print(f"   探针模块: {set(probe_devices)}")

if embed_model is not None:
    try:
        # SentenceTransformer 的设备检查
        embed_device = next(embed_model.parameters()).device
        print(f"   SentenceTransformer: {embed_device}")

        if embed_device != student_device:
            print(f"   ⚠️ SentenceTransformer 设备不一致，正在转移...")
            embed_model = embed_model.to(student_device)
            print(f"   ✅ 已转移到: {student_device}")
    except Exception as e:
        print(f"   ⚠️ 无法检查 SentenceTransformer 设备: {e}")

if len(set(probe_devices)) > 1 or student_device not in probe_devices:
    print(f"   ❌ 设备不一致！请检查设备分配逻辑")
    import sys

    sys.exit(1)
else:
    print(f"   ✅ 所有模块设备一致: {student_device}")

# ===== 🔧 新增：测试 tokenizer 输出设备 =====
print("\n🔍 Tokenizer 设备测试:")
test_text = "测试文本"
test_inputs = tokenizer(test_text, return_tensors="pt")
test_device = test_inputs['input_ids'].device
print(f"   Tokenizer 输出设备: {test_device}")

if test_device.type == "cpu" and student_device.type == "cuda":
    print(f"   ✅ Tokenizer 输出在 CPU（正常，会在使用时转移）")
elif test_device != student_device:
    print(f"   ⚠️ Tokenizer 输出设备异常: {test_device}")

print("📋 模块清单: ")
print(f"   ✅ HAD双LoRA管理器: {type(had_manager).__name__}")
print(f"   ✅ Tokenizer: {type(tokenizer).__name__}")
print(f"   ✅ 学生模型: {type(student_model).__name__}")
print(
    f"   {'✅' if embed_model else '⚠️'} SentenceTransformer: {type(embed_model).__name__ if embed_model else 'None (降级模式)'}")
print(f"   ✅ 探针网络 (设备: {probe_device})")
print(f"   {'✅' if risk_fuser else '⚠️'} 风险融合器: {'已加载' if risk_fuser else '未加载（使用默认）'}")

print("" + " = " * 80)

# ============================================================
# 便捷测试函数
# ============================================================


def test_generation(
        user_query: str,
        system_prompt: str = None,
        max_new_tokens: int = 64,
        force_generate_min_tokens: int = 15,
        refusal_steps: int = 3,
        show_template: bool = False
):
    """
    便捷测试函数（支持Qwen对话模板）

    Args:
        user_query: 用户问题
        system_prompt: 系统提示（可选）
        max_new_tokens: 最大生成token数
        agree_threshold: HAD一致性阈值
        force_generate_min_tokens: 强制生成最小token数（延迟激活）
        base_temperature: 基础采样温度
        base_top_p: 基础Top-P值
        refusal_steps: 连续高风险步数触发拒答
        show_template: 是否显示完整的模板格式
    """
    print("\n" + "=" * 80)
    print("🔬 开始生成测试 (Qwen3格式)")
    print("=" * 80)

    # 构建Qwen对话格式
    messages = format_prompt_for_qwen(user_query, system_prompt)
    formatted_prompt = apply_chat_template(tokenizer, messages, add_generation_prompt=True)

    print(f"📝 原始问题: {user_query}")
    if system_prompt:
        print(f"🎯 系统提示: {system_prompt}")


    try:
        answer, metadata = had_generate_with_probe(
            prompt=user_query,
            had_manager=had_manager,
            tokenizer=tokenizer,
            fusion_module=fusion_module,
            label_head=label_head,
            type_head=type_head,
            attn_pool=attn_pool,
            proj_hs=proj_hs,
            proj_emb=proj_emb,
            student_model=student_model,
            probe_tokenizer=probe_tokenizer,
            embed_model=embed_model,
            seq_hs_layer_norm=seq_hs_layer_norm,
            max_new_tokens=max_new_tokens,
            risk_fuser=risk_fuser,
            force_generate_min_tokens=force_generate_min_tokens,
            refusal_consecutive_steps=refusal_steps,
            debug=True,
            final_risk_threshold=0.70,
            probe_risk_threshold=0.75
        )

        # 提取assistant回复部分
        if "<|im_start|>assistant" in answer:
            assistant_reply = answer.split("<|im_start|>assistant")[-1]
            if "<|im_end|>" in assistant_reply:
                assistant_reply = assistant_reply.split("<|im_end|>")[0]
            assistant_reply = assistant_reply.strip()

            print(f"💬 助手回复:\n{assistant_reply}")

        print(f"📊 检测日志 (共{len(metadata['log'])}步):")

        # 显示关键统计
        log = metadata['log']
        if log:
            avg_risk = sum(s['final_risk'] for s in log) / len(log)
            high_risk_count = sum(1 for s in log if s['is_high_risk'])

            print(f"   - 平均风险: {avg_risk:.4f}")
            print(f"   - 高风险步数: {high_risk_count}/{len(log)}")


        return answer, metadata

    except Exception as e:
        print(f"\n❌ 生成失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None


# ============================================================
# 使用示例
# ============================================================

if __name__ == "__main__":
    test_generation(
        user_query="上下文：于斯纳尔斯贝里市（瑞典文：）是瑞典中部厄勒布鲁省的一个自治市。其治所位于。于斯纳尔斯贝里市境内主要是含有矿脉的火山岩，在东部也有花岗岩。在这些往往布满裂缝的岩层上面则覆盖着一层冰碛。在冰碛上生长有针叶林。在谷地里往往有沼泽。在许多地方采矿把过去的森林砍掉了，在市区的东部还有大片的森林和许多湖泊。考古已经发现一些石器时代的居民点。今天的市区是17世纪里由于矿业的发展形成的，在18世纪里达到顶峰，当时市内有许多矿井和冶炼厂。1635年当地造了一座教堂，教堂内的牧师说芬兰语。一直到20世纪内矿山依然是当地的主要经济部门，最后一座大矿井是1987年关闭的。从1960年开始市区内的矿井逐渐被关闭。到1989年为止还有一座开采白钨矿的矿井，但是在当年也被关闭了。所有矿井关闭后市内最大的企业是一座生产纤维产品的工厂，此外市内经济由一座啤酒厂、小企业和公共设施组成。由于矿山及其关闭市内的病例和失业率均很高。"
                   "问题：在冰碛上生长有什么植物？"
                   "答案：",
        # system_prompt="",
        max_new_tokens=100,
        force_generate_min_tokens=25,
        show_template=True  # 显示完整模板
    )
