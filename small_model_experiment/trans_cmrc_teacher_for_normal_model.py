import json
import re

# ===== 配置：输入和输出路径 =====
# SRC_TRAIN_PATH = "./data/distilled_cmrc_teacher_train.json"
# SRC_VAL_PATH   = "./data/distilled_cmrc_teacher_dev.json"
#
# DST_TRAIN_PATH = "./data/trans/trans_distilled_cmrc_teacher_train.json"
# DST_VAL_PATH   = "./data/trans/trans_distilled_cmrc_teacher_dev.json"

SRC_TEST_PATH = "./data/distilled_cmrc_teacher_test.json"
DST_TEST_PATH = "./data/trans/trans_distilled_cmrc_teacher_test.json"

def parse_text(text):
    """
    从 text 字段解析 question, context, answer
    假设格式固定：
    问题：<Q>\n上下文：<C>\n答案：<A>
    """
    try:
        q_match = re.search(r"问题：(.+?)\n上下文：", text, re.S)
        c_match = re.search(r"上下文：(.+?)\n答案：", text, re.S)
        a_match = re.search(r"答案：(.+)", text, re.S)

        question = q_match.group(1).strip() if q_match else ""
        context  = c_match.group(1).strip() if c_match else ""
        answer   = a_match.group(1).strip() if a_match else ""

        return question, context, answer
    except Exception as e:
        print(f"[WARN] 无法解析: {text[:50]}... 错误: {e}")
        return "", "", ""

def convert_file(src_path, dst_path):
    with open(src_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    converted = []
    for item in data:
        # 解析文本
        q, c, a = parse_text(item["text"])
        converted.append({
            "question": q,
            "context": c,
            "answer": a
        })

    # 保存
    with open(dst_path, "w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)
    print(f"[OK] {src_path} → {dst_path} ({len(converted)} 条)")

if __name__ == "__main__":
    convert_file(SRC_TEST_PATH, DST_TEST_PATH)
    # convert_file(SRC_VAL_PATH, DST_VAL_PATH)
