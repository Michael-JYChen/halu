#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, time, json, wikipedia, jieba, asyncio, aiohttp, random
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
from flask import Flask, request
import hanlp

# ==== OpenAI SDK for ModelScope ====
from openai import OpenAI

# ========= 配置 =========
os.environ["MODELSCOPE_API_TOKEN"] = "ms-11fdb8f2-5a36-4205-9c3f-6506c6146eb3"
MODELSCOPE_MODEL_ID = "LLM-Research/Mistral-Large-Instruct-2407"
DATASET_NAME = "cmrc2018"
HF_SPLIT = "train"
KB_DIR = "knowledge_bases"
OUTPUT_FILE = "distilled_cmrc_teacher.json"
STOPWORDS_FILE = "stopwords/stopwords_hit.txt"
MAX_CHARS = 300
BATCH_SIZE = 4
MAX_CONCURRENCY = 5
REQUEST_SLEEP = 0.2
API_SLEEP = 1.0
MAX_RETRIES = 1

embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
retriever, corpus = None, []

# ========= OpenAI Client 初始化 =========
client = OpenAI(
    base_url="https://api-inference.modelscope.cn/v1",
    api_key=os.environ["MODELSCOPE_API_TOKEN"]
)

# ========= 加载停用词 =========
def load_stopwords(filepath: str) -> set:
    stopwords = set()
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                w = line.strip()
                if w and not w.startswith("#"):
                    stopwords.add(w)
        print(f"✅ 加载停用词 {len(stopwords)} 个")
    except FileNotFoundError:
        print(f"⚠️ 未找到停用词文件: {filepath}，使用空集合")
    return stopwords

stopwords = load_stopwords(STOPWORDS_FILE)

print("⚙️ 检测可用 NER 模型...")
ner_model_id = None
for m in dir(hanlp.pretrained.ner):
    if "MSRA_NER_ELECTRA" in m and "ZH" in m:
        ner_model_id = getattr(hanlp.pretrained.ner, m)
        break
if not ner_model_id:
    ner_model_id = hanlp.pretrained.ner.MSRA_NER_ELECTRA_SMALL_ZH
hanlp_ner = hanlp.load(ner_model_id)
print(f"✅ 使用 NER 模型: {ner_model_id}")

# ========= 解析文本 =========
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

# ========= 批量实体提取 =========
def batch_extract_entities(dataset) -> Dict[str, str]:
    questions, q_to_context = [], {}
    for sample in dataset:
        q = sample.get("question", "").strip()
        if not q:
            continue
        questions.append(q)
        q_to_context[q] = sample.get("context", "")
    print(f"🧠 HanLP 批量提取 {len(questions)} 条 question 实体...")
    ner_results = hanlp_ner(questions)
    entity_to_context = {}
    for q, result in zip(questions, ner_results):
        if isinstance(result, dict):
            toks = result.get("tok/fine", [])
            tags = result.get("ner/msra", [])
        elif isinstance(result, (list, tuple)) and len(result) >= 2:
            toks, tags = result[0], result[1]
        else:
            toks, tags = [], []
        ents = [t for t, tg in zip(toks, tags) if tg and tg[0] in ("N", "S", "T")]
        if ents:
            ents.sort(key=len, reverse=True)
            entity = ents[0].strip()
        else:
            toks2 = list(jieba.cut(q))
            candidates = [t for t in toks2 if t not in stopwords and len(t) > 1]
            entity = sorted(candidates, key=len, reverse=True)[0] if candidates else q
        if entity not in entity_to_context:
            entity_to_context[entity] = q_to_context[q]
    return entity_to_context

# ========= KB异步限速 =========
async def fetch_wiki_summary_limited(sem: asyncio.Semaphore, session, entity, context, max_chars):
    async with sem:
        if REQUEST_SLEEP:
            await asyncio.sleep(REQUEST_SLEEP)
        try:
            search_results = await asyncio.to_thread(wikipedia.search, entity)
            if not search_results:
                raise ValueError("no_result")
            page = await asyncio.to_thread(wikipedia.page, search_results[0])
            return page.summary[:max_chars]
        except:
            return str(context)[:max_chars]

def load_or_build_kb(entity_to_context: Dict[str, str], lang="zh", max_chars=300) -> List[str]:
    kb_path = Path(KB_DIR) / f"full_kb_{lang}.txt"
    if kb_path.exists():
        # 直接加载
        print(f"📂 检测到已有 KB 文件：{kb_path}，跳过构建")
        kb_entries = kb_path.read_text(encoding="utf-8").split("\n")
        return kb_entries
    else:
        # 构建保存
        print("🔍 KB 文件不存在，开始构建...")
        kb_entries = asyncio.run(build_kb_async_limited(entity_to_context, lang, max_chars))
        return kb_entries

async def build_kb_async_limited(entity_to_context: Dict[str, str], lang="zh", max_chars=300) -> List[str]:
    wikipedia.set_lang(lang)
    kb_entries, sem = [], asyncio.Semaphore(MAX_CONCURRENCY)
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_wiki_summary_limited(sem, session, ent, ctx, max_chars)
                 for ent, ctx in entity_to_context.items()]
        pbar = tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=f"🔍 构建KB(并发{MAX_CONCURRENCY}限速)")
        for coro in pbar:
            kb_entries.append(await coro)
    kb_path = Path(KB_DIR) / f"full_kb_{lang}.txt"
    os.makedirs(KB_DIR, exist_ok=True)
    with open(kb_path, "w", encoding="utf-8") as f:
        f.write("\n".join(kb_entries))
    print(f"✅ KB完成：{kb_path}，条目 {len(kb_entries)}")
    return kb_entries

# ========= 检索器 =========
def build_retriever(kb_entries: List[str]):
    global retriever, corpus
    corpus = kb_entries
    emb = embed_model.encode(corpus, convert_to_numpy=True)
    retriever = NearestNeighbors(n_neighbors=min(3, len(corpus)), metric="cosine").fit(emb)

def retrieve_facts_from_question(question: str, top_k=3):
    if not corpus or retriever is None:
        return []
    q_emb = embed_model.encode([question], convert_to_numpy=True)
    top_k = min(top_k, len(corpus))
    _, idx = retriever.kneighbors(q_emb, n_neighbors=top_k)
    return [corpus[i] for i in idx[0]]

# ========= AI调用（OpenAI SDK + 魔塔API） =========
def online_completion(prompt: str) -> dict:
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
            return {"label": 1, "confidence": 0.5, "explanation": f"未找到JSON:{txt[:80]}"}
        except Exception as e:
            if "429" in str(e) or "limit" in str(e).lower():
                delay = (2 ** attempt) * 5 + random.random() * 2
                print(f"⏳ 限流，等待 {delay:.1f}s 后重试({attempt+1}/{MAX_RETRIES})...")
                time.sleep(delay)
                continue
            print(f"❌ 调用异常: {e}")
            return {"label": 1, "confidence": 0.0, "explanation": f"接口错误:{e}"}
    return {"label": 1, "confidence": 0.0, "explanation": "多次超限失败"}

# ===== 蒸馏（跳过坏响应、断点续跑） =====
def process_dataset(dataset):
    # 载入已成功的结果
    if Path(OUTPUT_FILE).exists():
        all_results = json.load(open(OUTPUT_FILE, "r", encoding="utf-8"))
        done_texts = set(item["text"] for item in all_results)
        print(f"♻️ 已处理 {len(done_texts)} 条样本，断点续跑")
    else:
        all_results, done_texts = [], set()

    start = time.time()
    remaining = [sample for sample in dataset if extract_text(sample) not in done_texts]
    steps = len(remaining) // BATCH_SIZE + bool(len(remaining) % BATCH_SIZE)

    for step in range(0, len(remaining), BATCH_SIZE):
        batch = remaining[step: step+BATCH_SIZE]
        for sample in batch:
            q = sample.get("question", "")
            facts = "\n".join(retrieve_facts_from_question(q))
            ori = extract_text(sample)
            prompt = f"""请仅返回以下JSON结构：
{{"label":0或1,"confidence":0~1,"explanation":"简短理由"}}
参考信息：
{facts}
问答内容：
{ori}"""
            res = online_completion(prompt)

            # 过滤坏响应
            bad_flag = (
                res.get("confidence", 0) == 0.0 or
                "接口错误" in res.get("explanation", "") or
                "多次超限失败" in res.get("explanation", "")
            )
            if bad_flag:
                print(f"⚠️ 跳过坏响应：{res}")
                continue

            all_results.append({"text": ori, **res})
            done_texts.add(ori)

        elapsed = time.time() - start
        remain = elapsed*(steps-step/BATCH_SIZE-1)/(step/BATCH_SIZE+1)
        tqdm.write(f"✅ 批次 {step//BATCH_SIZE+1}/{steps} ，预计剩余 {remain/60:.1f} 分钟")
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"✅ 蒸馏完成：{OUTPUT_FILE}")

# ========= 主入口 =========
if __name__ == "__main__":
    ds, lang = load_dataset(DATASET_NAME, split=HF_SPLIT), "zh"
    entity_to_context = batch_extract_entities(ds)
    kb_entries = load_or_build_kb(entity_to_context, lang, MAX_CHARS)
    build_retriever(kb_entries)
    process_dataset(ds)
