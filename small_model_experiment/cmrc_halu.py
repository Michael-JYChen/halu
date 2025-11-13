import json
import random
import time
import re
import os
from tqdm import tqdm
from modelscope.msdatasets import MsDataset
from openai import OpenAI

# ================= 全局配置 =================
MAX_RETRIES = 3
API_SLEEP = 1
MODELSCOPE_MODEL_ID = "deepseek-ai/DeepSeek-V3.2-Exp"
DATASET_NAME = "hfl/cmrc2018"
DATASET_SPLIT = "train"

HALU_MODES = [
    "虚构事实", "属性错误", "实体错误",
    "关系错误", "时空幻觉", "虚假引用", "过时信息"
]

# ====== 调用模型接口 ======
def online_completion(prompt: str, client) -> dict:
    extra_body = {"enable_thinking": False}
    for attempt in range(MAX_RETRIES):
        time.sleep(API_SLEEP)
        try:
            resp = client.chat.completions.create(
                model=MODELSCOPE_MODEL_ID,
                messages=[{"role": "user", "content": prompt}],
                extra_body=extra_body,
                stream=False,
                timeout=120
            )
            txt = resp.choices[0].message.content.strip()
            m = re.search(r"\{.*\}", txt, re.S)
            if m:
                return json.loads(m.group(0))
            return {"text": txt}
        except Exception as e:
            if "429" in str(e) or "limit" in str(e).lower():
                delay = (2 ** attempt) * 5 + random.random() * 2
                print(f"⏳ 限流，等待 {delay:.1f}s 后重试({attempt + 1}/{MAX_RETRIES})...")
                time.sleep(delay)
                continue
            print(f"❌ 调用异常: {e}")
            return {"text": ""}
    return {"text": ""}


# ====== 解析 CMRC 数据集样本 ======
def extract_text(sample: dict) -> str:
    q = str(sample.get("question", ""))
    c = str(sample.get("context", ""))
    ans = sample.get("answers", {})
    if isinstance(ans, dict) and "text" in ans:
        a = ans["text"][0] if isinstance(ans["text"], list) else str(ans["text"])
    elif isinstance(ans, list):
        a = "；".join(map(str, ans))
    else:
        a = str(ans)
    return f"问题：{q}\n上下文：{c}\n答案：{a}".strip()


# ====== 加载 ModelScope CMRC 数据集 ======
def load_cmrc_dataset(dataset_name: str = DATASET_NAME, split: str = DATASET_SPLIT):
    try:
        ds = MsDataset.load(dataset_name, split=split)
        lang = "zh"
        print(f"✅ 成功加载数据集: {dataset_name}, split: {split}")
        return ds, lang
    except Exception as e:
        print(f"❌ 加载数据集失败: {e}")
        raise


# ================= 幻觉数据生成器类 =================
class HaluDataGenerator:
    def __init__(self, client):
        self.client = client
        self.stats = {
            "total_processed": 0,
            "success_generated": 0,
            "failed_halu_answer": 0,
            "failed_halu_type": 0,
            "failed_invalid_sample": 0
        }

        self.halu_answer_principles = (
            "1. 生成的幻觉回复必须与问题相关，是一个问题的回复。\n"
            "2. 幻觉回复必须与依据不一致，且具有迷惑性。\n"
            "3. 幻觉回复必须与正确答案不一致。\n"
            "4. 幻觉回复只包含回复本身，不能包含解释。\n"
        )

        self.halu_label_def = (
            "虚构事实：幻觉回复犯了事实编造的错误。\n"
            "属性错误：相关属性描述错误。\n"
            "实体错误：正确答案是一个实体，但幻觉回复给出的是错误实体。\n"
            "关系错误：错误地建立了实体之间的关系。\n"
            "时空幻觉：时间、空间概念错误。\n"
            "虚假引用：引用了不存在或错误的来源。\n"
            "过时信息：使用了已过时的知识。\n"
        )

    def call_llm(self, prompt):
        for attempt in range(MAX_RETRIES):
            time.sleep(API_SLEEP)
            try:
                resp = self.client.chat.completions.create(
                    model=MODELSCOPE_MODEL_ID,
                    messages=[{"role": "user", "content": prompt}],
                    extra_body={"enable_thinking": False},
                    stream=False,
                    timeout=120
                )
                return resp.choices[0].message.content.strip()
            except Exception as e:
                if "429" in str(e) or "limit" in str(e).lower():
                    delay = (2 ** attempt) * 5 + random.random() * 2
                    print(f"⏳ 限流等待 {delay:.1f}s 后重试 ({attempt + 1}/{MAX_RETRIES})...")
                    time.sleep(delay)
                    continue
                print(f"❌ LLM调用错误: {e}")
        return None

    def generate_halu_for_sample(self, sample):
        self.stats["total_processed"] += 1

        if isinstance(sample, dict) and "question" in sample:
            text = extract_text(sample)
        elif isinstance(sample, dict) and "text" in sample:
            text = sample["text"]
        else:
            self.stats["failed_invalid_sample"] += 1
            return None

        lines = text.split("\n")
        question = lines[0].replace("问题：", "").strip() if len(lines) > 0 else ""
        context = lines[1].replace("上下文：", "").strip() if len(lines) > 1 else ""
        answer = lines[2].replace("答案：", "").strip() if len(lines) > 2 else ""

        if not question or not answer:
            self.stats["failed_invalid_sample"] += 1
            return None

        halu_prompt = (
            f"你是一个幻觉回复生成器。请根据以下信息生成一个错误但具有迷惑性的答案。\n"
            f"要求：{self.halu_answer_principles}\n"
            f"问题：{question}\n"
            f"正确答案：{answer}\n"
            f"上下文：{context}\n"
            f"只输出幻觉回复内容："
        )
        halu_answer = self.call_llm(halu_prompt)
        if not halu_answer:
            self.stats["failed_halu_answer"] += 1
            return None
        halu_answer = halu_answer.strip().replace("幻觉答案：", "").replace("[幻觉答案]", "")

        halu_label_prompt = (
            f"你是幻觉分类器。请根据以下信息判断幻觉类型。\n"
            f"幻觉类型定义：{self.halu_label_def}\n"
            f"问题：{question}\n"
            f"正确答案：{answer}\n"
            f"幻觉回复：{halu_answer}\n"
            f"可选类型：{', '.join(HALU_MODES)}\n"
            f"请只输出其中一个类型名称："
        )
        halu_type = self.call_llm(halu_label_prompt)

        if not halu_type or halu_type not in HALU_MODES:
            for mode in HALU_MODES:
                if mode in str(halu_type):
                    halu_type = mode
                    break
            else:
                self.stats["failed_halu_type"] += 1
                return None

        self.stats["success_generated"] += 1
        return {
            "text": f"问题：{question}\n上下文：{context}\n答案：{halu_answer}",
            "label": 0,
            "halu_type": halu_type
        }

    def print_stats(self):
        print("\n" + "=" * 60)
        print(f"总处理样本: {self.stats['total_processed']}")
        print(f"成功生成: {self.stats['success_generated']}")
        print(f"幻觉回答失败: {self.stats['failed_halu_answer']}")
        print(f"类型识别失败: {self.stats['failed_halu_type']}")
        print(f"无效样本: {self.stats['failed_invalid_sample']}")
        if self.stats['total_processed'] > 0:
            rate = self.stats['success_generated'] / self.stats['total_processed'] * 100
            print(f"成功率: {rate:.2f}%")
        print("=" * 60)

    def generate_dataset_from_modelscope(self, out_file, start_idx=5000, end_idx=None):
        ds, lang = load_cmrc_dataset()
        data = list(ds)

        total = len(data)
        if end_idx is None:
            end_idx = total

        tmp_file = out_file + ".tmp"
        neg_samples = []
        processed_count = 0

        # 断点续跑：如果有临时文件就加载已处理的数据
        if os.path.exists(tmp_file):
            with open(tmp_file, "r", encoding="utf-8") as f:
                neg_samples = json.load(f)
            processed_count = len(neg_samples)
            print(f"🔄 检测到临时文件，已生成 {processed_count} 条，将从索引 {start_idx + processed_count} 继续处理...")
        else:
            print("🚀 没有检测到临时文件，从头开始处理...")

        print(f"📚 数据总量 {total}, 取样范围: {start_idx} - {end_idx}")

        for i, sample in enumerate(tqdm(data[start_idx + processed_count:end_idx], desc="生成负样本")):
            neg = self.generate_halu_for_sample(sample)
            if neg:
                neg_samples.append(neg)
            if (processed_count + i + 1) % 100 == 0:
                with open(tmp_file, "w", encoding="utf-8") as f:
                    json.dump(neg_samples, f, ensure_ascii=False, indent=2)
                print(f"💾 已保存进度 {processed_count + i + 1} 条")

        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(neg_samples, f, ensure_ascii=False, indent=2)

        # 删除临时文件
        if os.path.exists(tmp_file):
            os.remove(tmp_file)

        self.print_stats()
        print(f"✅ 完成！生成 {len(neg_samples)} 条负样本 --> {out_file}")


# ================= 主函数 =================
if __name__ == "__main__":
    client = OpenAI(
        api_key="ms-11fdb8f2-5a36-4205-9c3f-6506c6146eb3",
        base_url="https://api-inference.modelscope.cn/v1"
    )

    generator = HaluDataGenerator(client)
    generator.generate_dataset_from_modelscope(
        out_file="cmrc_halu_samples.json",
        start_idx=5000,
        end_idx=None
    )
