import json
import re

SRC_PATH = "cmrc_halu_samples.json"
DST_PATH = "./data/trans/trans_cmrc_halu_samples.json"

def parse_text(text):
    """
    从 'text' 字段解析 question, context, answer（幻觉）
    格式假设固定为：
    问题：<Q>\n上下文：<C>\n答案：<A>
    """
    try:
        q_match = re.search(r"问题：(.+?)\n上下文：", text, re.S)
        c_match = re.search(r"上下文：(.+?)\n答案：", text, re.S)
        a_match = re.search(r"答案：(.+)", text, re.S)

        question = q_match.group(1).strip() if q_match else ""
        context = c_match.group(1).strip() if c_match else ""
        hallucination = a_match.group(1).strip() if a_match else ""

        return question, context, hallucination
    except Exception as e:
        print(f"[WARN] 解析失败: {text[:50]}... 错误: {e}")
        return "", "", ""

def convert_file(src_path, dst_path):
    with open(src_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    converted = []
    for item in data:
        q, c, h = parse_text(item["text"])
        converted.append({
            "question": q,
            "context": c,
            "hallucination": h
        })

    with open(dst_path, "w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)

    print(f"[OK] {src_path} → {dst_path} ({len(converted)} 条样本已转换)")

if __name__ == "__main__":
    convert_file(SRC_PATH, DST_PATH)
