import json

# 读取你的格式化JSON文件
with open('./data/cmrc_halu_test.json', 'r', encoding='utf-8') as f:
    data = json.load(f)  # 直接加载整个JSON

# 如果是单个对象，转成列表
if isinstance(data, dict):
    data = [data]

# 写成JSONL格式（每行一个JSON）
with open('./data/cmrc_halu_test.jsonl', 'w', encoding='utf-8') as f:
    for item in data:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

print(f"转换完成！共 {len(data)} 条数据")
