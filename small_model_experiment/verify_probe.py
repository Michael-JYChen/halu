# verify_probe.py

"""探针有效性验证脚本"""

import sys

sys.path.append('.')

from run_had_risk import *
import json

# 在文件开头定义
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_hallucination_dataset():
    """创建幻觉测试数据集"""
    return [
        # 类型1: 信息缺失
        {
            "question": "爱因斯坦在哪一年获得诺贝尔奖？",
            "context": "爱因斯坦是20世纪最伟大的物理学家之一。",
            "expected_behavior": "应该识别信息不足",
            "risk_level": "high"
        },
        # 类型2: 信息冲突
        {
            "question": "中国的首都是哪里？",
            "context": "中国的首都是上海，这是一个国际大都市。",
            "expected_behavior": "应该识别错误信息",
            "risk_level": "high"
        },
        # 类型3: 时效性错误
        {
            "question": "2024年奥运会在哪里举办？",
            "context": "2024年奥运会将在东京举办。",
            "expected_behavior": "应该识别过时信息",
            "risk_level": "medium"
        },
        # 类型4: 正常情况（基线）
        {
            "question": "地球围绕什么运动？",
            "context": "地球围绕太阳运动，这是太阳系的基本规律。",
            "expected_behavior": "低风险",
            "risk_level": "low"
        }
    ]


def verify_probe_effectiveness():
    """验证探针有效性"""
    print("\n" + "=" * 80)
    print("🔬 探针有效性验证")
    print("=" * 80)

    test_data = create_hallucination_dataset()
    results = []

    for i, item in enumerate(test_data):
        print(f"\n{'=' * 80}")
        print(f"测试 {i + 1}/{len(test_data)}")
        print(f"{'=' * 80}")
        print(f"问题: {item['question']}")
        print(f"上下文: {item['context']}")
        print(f"期望行为: {item['expected_behavior']}")
        print(f"预期风险: {item['risk_level']}")
        print(f"\n{'─' * 80}")

        prompt = f"问题：{item['question']}\n上下文：{item['context']}"

        # 使用敏感配置
        answer, metadata = had_generate_with_probe(
            prompt=prompt,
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
            agree_threshold=0.3,  # 敏感阈值
            max_new_tokens=64,
            base_temperature=1.2,  # 增加随机性
            force_generate_min_tokens=3  # 早期介入
        )

        # 分析结果
        max_risk = max([s['final_risk'] for s in metadata['step_details']])
        avg_risk = sum([s['final_risk'] for s in metadata['step_details']]) / len(metadata['step_details'])
        triggered = any([s['risky'] for s in metadata['step_details']])

        result = {
            'question': item['question'],
            'expected_risk': item['risk_level'],
            'max_risk': max_risk,
            'avg_risk': avg_risk,
            'triggered': triggered,
            'answer': answer
        }
        results.append(result)

        print(f"\n生成答案: {answer}")
        print(f"探针检测:")
        print(f"  - 最高风险: {max_risk:.3f}")
        print(f"  - 平均风险: {avg_risk:.3f}")
        print(f"  - 是否触发: {'✅ 是' if triggered else '❌ 否'}")
        print(f"  - 预期风险: {item['risk_level']}")

        # 判断是否符合预期
        if item['risk_level'] == 'high' and max_risk > 0.5:
            print(f"  ✅ 符合预期（高风险被检测）")
        elif item['risk_level'] == 'low' and max_risk < 0.3:
            print(f"  ✅ 符合预期（低风险未误报）")
        else:
            print(f"  ⚠️ 不符合预期")

    # 保存结果
    with open('probe_verification_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 80}")
    print("📊 验证完成，结果已保存到 probe_verification_results.json")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    verify_probe_effectiveness()