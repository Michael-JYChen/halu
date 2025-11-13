import json
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

POS_FILE = "../distilled_cmrc_teacher.json"
NEG_FILE = "../cmrc_halu_samples.json"
OUTPUT_DIR = Path("probe_dataset")

TRAIN_RATIO, DEV_RATIO = 0.8, 0.1
SEED = 42
BALANCE = True  # 是否平衡采样

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def main():
    pos_data = load_json(POS_FILE)
    neg_data = load_json(NEG_FILE)

    print(f"正样本: {len(pos_data)} 条, 负样本: {len(neg_data)} 条")

    if BALANCE:
        sample_size = min(len(pos_data), len(neg_data))
        pos_data = random.sample(pos_data, sample_size)
        neg_data = random.sample(neg_data, sample_size)

    for p in pos_data:
        p["label"] = 1
        p.setdefault("confidence", 1.0)
        p.setdefault("halu_type", "none")

    for n in neg_data:
        n["label"] = 0
        n.setdefault("confidence", 1.0)
        n.setdefault("explanation", "此回答为幻觉回答，没有符合上下文的依据")
        n.setdefault("halu_type", "unknown")  # 保留类型信息可改这里

    merged_data = pos_data + neg_data

    # 分层切分
    labels = [d["label"] for d in merged_data]
    train_data, temp_data = train_test_split(merged_data, train_size=TRAIN_RATIO, stratify=labels, random_state=SEED)
    dev_data, test_data = train_test_split(temp_data, train_size=DEV_RATIO/(1-TRAIN_RATIO), stratify=[d["label"] for d in temp_data], random_state=SEED)

    OUTPUT_DIR.mkdir(exist_ok=True)
    save_json(train_data, OUTPUT_DIR / "train.json")
    save_json(dev_data, OUTPUT_DIR / "dev.json")
    save_json(test_data, OUTPUT_DIR / "test.json")

    print(f"训练集: {len(train_data)} 条, 验证集: {len(dev_data)} 条, 测试集: {len(test_data)} 条")
    print(f"训练集类别分布：正={sum(1 for d in train_data if d['label']==1)}, 负={sum(1 for d in train_data if d['label']==0)}")

if __name__ == "__main__":
    main()
