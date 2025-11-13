import json
import random
from pathlib import Path
import argparse

def split_dataset(input_file, output_dir, train_ratio=0.8, dev_ratio=0.1, seed=42):
    """
    将数据集按比例随机切分为 train/dev/test
    input_file: 原始数据集路径
    output_dir: 输出文件夹路径
    train_ratio: 训练集比例
    dev_ratio: 验证集比例
    seed: 随机种子
    """
    random.seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 读取原始数据
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    total = len(data)
    print(f"📦 原始数据总量: {total} 条")

    # 2. 打乱数据
    random.shuffle(data)

    # 3. 计算切分索引
    train_end = int(total * train_ratio)
    dev_end = train_end + int(total * dev_ratio)

    train_data = data[:train_end]
    dev_data = data[train_end:dev_end]
    test_data = data[dev_end:]

    # 4. 保存数据
    train_file = output_dir / "cmrc_halu_train.json"
    dev_file = output_dir / "cmrc_halu_dev.json"
    test_file = output_dir / "cmrc_halu_test.json"

    with open(train_file, "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    with open(dev_file, "w", encoding="utf-8") as f:
        json.dump(dev_data, f, ensure_ascii=False, indent=2)
    with open(test_file, "w", encoding="utf-8") as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)

    print(f"✅ 切分完成:")
    print(f"   训练集(train): {len(train_data)} 条 -> {train_file}")
    print(f"   验证集(dev): {len(dev_data)} 条 -> {dev_file}")
    print(f"   测试集(test): {len(test_data)} 条 -> {test_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, default="./data/trans/trans_cmrc_halu_samples.json")
    parser.add_argument("--output_dir", type=str, default="data")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--dev_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_dataset(args.input_file, args.output_dir, args.train_ratio, args.dev_ratio, args.seed)
