#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse, json, re, sys
from pathlib import Path
from collections import defaultdict

from tqdm import tqdm
import numpy as np
import pandas as pd
from rapidfuzz import process, fuzz

# ====== 可选：语言检测 ======
try:
    from langdetect import detect
except Exception:
    detect = lambda x: 'en'

# ====== 可选：零样本关系分类（避免默认下载大模型，需 --use-zsc 才会加载） ======
ZSC = None
def maybe_load_zsc():
    global ZSC
    if ZSC is None:
        from transformers import pipeline as hf_pipeline
        ZSC = hf_pipeline('zero-shot-classification', model='facebook/bart-large-mnli')

# ====== 关系配置 ======
REL_MAP = {
    'P57':  {'name_en':'director', 'name_zh':'导演', 'q_kw_en':['director','directed','who directed'], 'q_kw_zh':['导演','谁拍','谁导']},
    'P161': {'name_en':'cast member','name_zh':'主演', 'q_kw_en':['starred','actor','cast','who starred'], 'q_kw_zh':['主演','演员','参演']},
    'P577': {'name_en':'publication date','name_zh':'上映日期','q_kw_en':['release','when released','release date'], 'q_kw_zh':['上映','什么时候上映','上映日期']},
    'P136': {'name_en':'genre','name_zh':'类型', 'q_kw_en':['genre','type'], 'q_kw_zh':['类型','体裁']},
    'P495': {'name_en':'country of origin','name_zh':'出品国家', 'q_kw_en':['country','from which country','origin'], 'q_kw_zh':['国家','出品国家']},
    'P364': {'name_en':'original language','name_zh':'语言', 'q_kw_en':['language','original language'], 'q_kw_zh':['语言','原始语言']},
    'P272': {'name_en':'production company','name_zh':'出品公司', 'q_kw_en':['producer','production company'], 'q_kw_zh':['出品公司','制片公司','出品人']},
}
REL_IDS = list(REL_MAP.keys())

# ====== TransE 相关全局（按你已有的 .npy/.json 命名） ======
USE_TRANSE = False
E = None         # (n_e, d)
R = None         # (n_r, d)
ent2id = {}      # {"Qxxxx": idx}
rel2id = {}      # {"Pxxxx": idx}
ALPHA = 0.5      # 融合权重：0~1，越大越依赖模糊匹配

def load_embeddings(emb_dir: Path):
    import json
    E_ = np.load(emb_dir / 'entity_embeddings.npy')           # (n_e, d)
    R_ = np.load(emb_dir / 'relation_embeddings.npy')         # (n_r, d)
    with open(emb_dir / 'entity_to_id.json','r',encoding='utf-8') as f:
        ent2id_ = json.load(f)
    with open(emb_dir / 'relation_to_id.json','r',encoding='utf-8') as f:
        rel2id_ = json.load(f)
    return E_, R_, ent2id_, rel2id_

def has_ent(qid: str) -> bool:
    return qid in ent2id and 0 <= ent2id[qid] < len(E)

def has_rel(pid: str) -> bool:
    return pid in rel2id and 0 <= rel2id[pid] < len(R)

def transe_min_dist_for(h_qid: str, pid: str, tails):
    """对给定 head 与关系，计算所有实体 tail 的最小 TransE 距离。tail 为实体（Q*）才可计算。
       无可计算目标时返回 +inf。"""
    if not (USE_TRANSE and has_ent(h_qid) and has_rel(pid)):
        return float('inf')
    hidx = ent2id[h_qid]
    ridx = rel2id[pid]
    hvec = E[hidx]
    rvec = R[ridx]
    best = float('inf')
    for t in tails:
        if isinstance(t, str) and t.startswith('Q') and has_ent(t):
            tidx = ent2id[t]
            tvec = E[tidx]
            d = np.linalg.norm(hvec + rvec - tvec)  # L2
            if d < best:
                best = d
    return best

def score_combo(fuzzy_score_0_100: float, transe_min_dist: float, alpha: float = ALPHA):
    """融合分数，越大越好。距离越小越好 -> 转成 exp(-d)"""
    s_fuzzy = max(0.0, min(1.0, fuzzy_score_0_100 / 100.0))
    s_transe = 0.0 if np.isinf(transe_min_dist) else float(np.exp(-transe_min_dist))
    return alpha * s_fuzzy + (1.0 - alpha) * s_transe

# ====== 数据加载 ======
def load_kg(kg_dir: Path):
    triples = pd.read_csv(kg_dir / 'triples.tsv', sep='\t')
    ents = pd.read_csv(kg_dir / 'entities.tsv', sep='\t')
    # rels = pd.read_csv(kg_dir / 'relations.tsv', sep='\t')  # 如需可以读
    ent_label = {r['id']: (r['label'] if isinstance(r['label'], str) else r['id']) for _,r in ents.iterrows()}
    return triples, ent_label

# ====== 实体链接（初步模糊召回 Top-K） ======
def entity_link_candidates(question: str, ent_label, limit=5):
    s = question.lower()
    label_items = [(lbl.lower(), qid) for qid,lbl in ent_label.items() if isinstance(lbl,str) and lbl]
    texts = [t for t,_ in label_items]
    if not texts:
        return []
    top = process.extract(s, texts, scorer=fuzz.WRatio, limit=limit)
    cands = []
    for txt, score, idx in top:
        qid = label_items[idx][1]
        cands.append((qid, float(score)))
    return cands  # [(qid, fuzzy_score)]

def rerank_with_transe(candidates, pid: str, triples: pd.DataFrame):
    """用 TransE + KG 查询重排 head 候选。"""
    if not candidates:
        return None, []
    scored = []
    for qid, fscore in candidates:
        tails = list(triples[(triples['h']==qid) & (triples['r']==pid)]['t'].values)
        dmin = transe_min_dist_for(qid, pid, tails)
        s = score_combo(fscore, dmin)  # 越大越好
        # 如果完全没有答案（tails 为空）也会被压低
        if len(tails) == 0:
            s *= 0.5
        scored.append((qid, s, fscore, dmin, len(tails)))
    scored.sort(key=lambda x: -x[1])
    return scored[0][0], scored

# ====== 关系检测 ======
def relation_detect(question: str, lang='en', use_zsc=False):
    q = question.lower()
    # 关键词优先
    for pid,info in REL_MAP.items():
        kws = info['q_kw_en'] if lang=='en' else info['q_kw_zh']
        for kw in kws:
            if kw in q:
                return pid
    # 零样本兜底（仅在显式开启时）
    if use_zsc:
        maybe_load_zsc()
        labels = [info['name_en'] for info in REL_MAP.values()]
        res = ZSC(question, labels)
        best = res['labels'][0]
        for pid,info in REL_MAP.items():
            if info['name_en'] == best:
                return pid
    # 简易启发
    if 'who' in q or '谁' in q:
        return 'P57'
    if 'when' in q or '什么时候' in q:
        return 'P577'
    return 'P57'

# ====== KG 查询与口语化 ======
def query_kg(triples: pd.DataFrame, h_qid: str, pid: str):
    df = triples[(triples['h']==h_qid) & (triples['r']==pid)]
    return list(df['t'].values)

def verbalize_answer(lang, pid, h_qid, tails, ent_label):
    h_name = ent_label.get(h_qid, h_qid)
    t_names = [ent_label.get(t, t) for t in tails]
    if not t_names:
        return (f"No answer found for {h_name}.") if lang=='en' else (f"没有找到《{h_name}》的答案。")
    joined = ', '.join(sorted(set(map(str, t_names))))
    if lang=='en':
        tpl = {
            'P57':  f"{joined}",
            'P161': f"{joined}",
            'P577': f"{joined}",
            'P136': f"{joined}",
            'P495': f"{joined}",
            'P364': f"{joined}",
            'P272': f"{joined}",
        }
    else:
        tpl = {
            'P57':  f"{joined}",
            'P161': f"{joined}",
            'P577': f"{joined}",
            'P136': f"{joined}",
            'P495': f"{joined}",
            'P364': f"{joined}",
            'P272': f"{joined}",
        }
    return tpl.get(pid, joined)

def detect_lang(q):
    try:
        l = detect(q)
        return 'zh' if l.startswith('zh') else 'en'
    except Exception:
        return 'zh' if re.search(r'[\u4e00-\u9fff]', q) else 'en'

# ====== 主流程（支持 TransE 重排） ======
def answer_one(question: str, triples, ent_label, use_zsc=False, max_cand=5):
    lang = detect_lang(question)
    pid = relation_detect(question, lang, use_zsc=use_zsc)
    # 候选 head
    cands = entity_link_candidates(question, ent_label, limit=max_cand)
    if not cands:
        return {"answer": ("No entity found." if lang=='en' else "未识别到实体。"), "e": None, "r": pid}
    # 用 TransE + KG 重排 head
    if USE_TRANSE:
        best_h, scored = rerank_with_transe(cands, pid, triples)
        h_qid = best_h if best_h else cands[0][0]
        debug_cands = [{"qid":qid, "score":float(sc), "fuzzy":float(fs), "min_dist":float(d if np.isfinite(d) else 1e9), "tails":int(tc)} for qid,sc,fs,d,tc in scored[:3]]
    else:
        h_qid = cands[0][0]
        debug_cands = [{"qid":qid, "fuzzy":float(fs)} for qid,fs in cands[:3]]
    tails = query_kg(triples, h_qid, pid)
    ans = verbalize_answer(lang, pid, h_qid, tails, ent_label)
    return {"answer": ans, "e": h_qid, "r": pid, "candidates": debug_cands}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kg', required=True, help='path to data/kg')
    ap.add_argument('--qa', help='jsonl with {id,question,answer}')
    ap.add_argument('--pred', default='out/pipeline_pred.jsonl')
    ap.add_argument('--use-transe', action='store_true', help='使用 TransE 向量进行实体重排')
    ap.add_argument('--emb-dir', default='data/emb', help='TransE 向量目录（需含 entity_embeddings.npy / relation_embeddings.npy / entity_to_id.json / relation_to_id.json）')
    ap.add_argument('--alpha', type=float, default=0.5, help='融合权重(0~1)：越大越依赖模糊匹配')
    ap.add_argument('--max-cand', type=int, default=5, help='实体候选数量')
    ap.add_argument('--use-zsc', action='store_true', help='启用零样本关系检测（会下载大模型）')
    args = ap.parse_args()

    global USE_TRANSE, E, R, ent2id, rel2id, ALPHA
    ALPHA = max(0.0, min(1.0, args.alpha))

    triples, ent_label = load_kg(Path(args.kg))

    # 准备 TransE
    USE_TRANSE = bool(args.use_transe)
    if USE_TRANSE:
        try:
            E, R, ent2id, rel2id = load_embeddings(Path(args.emb_dir))
            # 归一化可选：提升稳定性
            # E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
            # R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
            print(f"[ok] Loaded TransE from {args.emb_dir} (|E|={len(E)}, |R|={len(R)})")
        except Exception as e:
            print('[warn] failed to load TransE embeddings, fallback without it:', e)
            USE_TRANSE = False

    # 批量评测模式
    if args.qa:
        Path(args.pred).parent.mkdir(parents=True, exist_ok=True)
        with open(args.qa, 'r', encoding='utf-8') as f:
            lines = f.readlines()  # 读取所有行到列表
        with open(args.qa, 'r', encoding='utf-8') as f, open(args.pred,'w',encoding='utf-8') as g:
            for line in tqdm(lines, desc="ans", unit="tips",leave=False):
                ex = json.loads(line)
                res = answer_one(ex['question'], triples, ent_label, use_zsc=args.use_zsc, max_cand=args.max_cand)
                out = {"id": ex.get('id'), "question": ex['question'], "pred": res['answer']}
                g.write(json.dumps(out, ensure_ascii=False)+"\n")
        return

    # 交互模式（不带 --qa）
    print("Enter question (Ctrl-C to quit). Examples:  谁是《盗梦空间》的导演？   /   Who starred in Titanic?")
    while True:
        try:
            q = input('> ').strip()
            if not q:
                continue
            res = answer_one(q, triples, ent_label, use_zsc=args.use_zsc, max_cand=args.max_cand)
            print(res['answer'])
            # 如需调试候选，可打印：print(json.dumps(res.get('candidates', []), ensure_ascii=False, indent=2))
        except KeyboardInterrupt:
            print("\nbye.")
            break

if __name__ == '__main__':
    main()
