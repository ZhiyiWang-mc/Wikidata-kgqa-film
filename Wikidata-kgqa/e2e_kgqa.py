#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse, json, re, os
from pathlib import Path

from tqdm import tqdm
import pandas as pd
import numpy as np
import torch
from contextlib import nullcontext

# =========================
# Global device / precision (set in main)
# =========================
DEVICE = 'cpu'
AMP_MODE = 'off'  # 'off' | 'fp16' | 'bf16'

# =========================
# Sentence embedding encoder
# =========================
try:
    from sentence_transformers import SentenceTransformer
    ST_OK = True
except Exception:
    ST_OK = False
    SentenceTransformer = None


def select_device(name: str) -> str:
    """Select inference device: 'auto' | 'cuda' | 'cpu'"""
    if name == 'auto':
        if torch.cuda.is_available():
            print(f'[info] Using CUDA device: {torch.cuda.get_device_name(0)}')
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        print('[warn] CUDA not available, falling back to CPU.')
        return 'cpu'
    print(f'[info] Using device: {name}')
    return name


def build_encoder(device: str = 'cpu'):
    if not ST_OK:
        return None
    for name in [
        'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',  # 中文/多语更稳
        'sentence-transformers/all-MiniLM-L6-v2',
    ]:
        try:
            return SentenceTransformer(name, device=device)
        except Exception:
            continue
    return None

# =========================
# Generator (T5 / mT5)
# =========================
GEN = None
GEN_TOKENIZER = None
try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    MODEL_NAME = 'uer/t5-base-chinese-cluecorpussmall'  # 中文优先
    GEN_TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
    GEN = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
except Exception:
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        MODEL_NAME = 'google/mt5-small'  # 多语小模型
        GEN_TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
        GEN = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    except Exception:
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            MODEL_NAME = 't5-small'       # 最后回退
            GEN_TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
            GEN = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        except Exception:
            GEN = None
            GEN_TOKENIZER = None

# =========================
# KG + TransE utilities
# =========================

def load_labels(kg_dir: Path):
    ents = pd.read_csv(kg_dir / 'entities.tsv', sep='\t')
    ent_label = {str(r['id']): str(r['label']) for _, r in ents.iterrows()}
    label2id = {v.lower(): k for k, v in ent_label.items() if isinstance(v, str) and v}
    return ent_label, label2id


def load_embeddings(emb_dir: Path):
    import json, numpy as np
    E = np.load(emb_dir / 'entity_embeddings.npy')            # (n_e, d)
    R = np.load(emb_dir / 'relation_embeddings.npy')          # (n_r, d)
    with open(emb_dir / 'entity_to_id.json','r',encoding='utf-8') as f:
        ent2id = json.load(f)
    with open(emb_dir / 'relation_to_id.json','r',encoding='utf-8') as f:
        rel2id = json.load(f)
    return E, R, ent2id, rel2id


def tr_score_ids(E, R, ent2id, rel2id, h_qid, pid, t_qid, norm='l2'):
    try:
        h = E[ent2id[h_qid]]; r = R[rel2id[pid]]; t = E[ent2id[t_qid]]
    except Exception:
        return 1e9
    diff = h + r - t
    return float(np.linalg.norm(diff, 1 if norm=='l1' else 2))

# =========================
# Relation detection & EL
# =========================
REL_MAP = {
    'P57':  {'zh':['导演','执导'],        'en':['director','directed']},
    'P161': {'zh':['主演','演员'],        'en':['cast','starred']},
    'P577': {'zh':['上映','什么时候'],    'en':['release','when']},
    'P136': {'zh':['类型'],               'en':['genre']},
    'P495': {'zh':['国家','出品国家'],    'en':['country','origin']},
    'P364': {'zh':['语言'],               'en':['language']},
    'P272': {'zh':['出品公司','制片公司'], 'en':['production','producer']},
}


def detect_relation(question: str):
    q = question.lower()
    for pid, kws in REL_MAP.items():
        if any(kw in question for kw in kws['zh']) or any(kw in q for kw in kws['en']):
            return pid
    if 'who' in q or '谁' in question: return 'P57'
    if 'when' in q or '什么时候' in question: return 'P577'
    return 'P57'


def extract_title(question: str):
    m = re.search(r'《([^》]+)》', question)
    return m.group(1).strip() if m else None

# fuzzy link（优先 rapidfuzz，回退 difflib）
try:
    from rapidfuzz import process, fuzz
    def fuzzy_link(title, label2id):
        if not title or not label2id: return None
        texts = list(label2id.keys())
        hit = process.extractOne(title.lower(), texts, scorer=fuzz.WRatio)
        return label2id.get(hit[0]) if hit and hit[1] >= 70 else None
except Exception:
    import difflib
    def fuzzy_link(title, label2id):
        if not title or not label2id: return None
        texts = list(label2id.keys())
        m = difflib.get_close_matches(title.lower(), texts, n=1, cutoff=0.7)
        return label2id.get(m[0]) if m else None


def link_entity(question: str, label2id):
    title = extract_title(question)
    if title:
        qid = label2id.get(title.lower())
        if qid: return qid
        return fuzzy_link(title, label2id)
    return None

# =========================
# Data loading & retrieval
# =========================

def load_text_corpus(text_path: Path):
    df = pd.read_csv(text_path, sep='\t')
    # 规范字段类型
    for col in ['h','r','t','en','zh']:
        if col in df.columns:
            df[col] = df[col].astype(str)
    # 语料来自 data_prep 的文本化三元组，优先中文
    df['txt'] = df['zh'].fillna('')
    df.loc[df['txt'].str.len() < 3, 'txt'] = df['en']
    df['txt'] = df['txt'].astype(str).str.strip()
    return df


# def retrieve(df_text, encoder, q, k=6):
#     if encoder is None:
#         key = q.replace('《', '').replace('》', '').strip()
#         mask = df_text['txt'].str.contains(key[:4], na=False) if len(key) >= 4 else df_text['txt'].str.contains(key, na=False)
#         scores = mask.astype(int).to_numpy()
#         idx = np.argsort(-scores)[:k]
#         return df_text.iloc[idx]

#     if 'embs' not in df_text.attrs:
#         M = encoder.encode(
#             df_text['txt'].tolist(),
#             batch_size=256,
#             show_progress_bar=False,
#             normalize_embeddings=True
#         )
#         df_text.attrs['embs'] = M.astype(np.float32)

#     qv = encoder.encode([q], normalize_embeddings=True)[0].astype(np.float32)
#     embs = df_text.attrs['embs']  # (N, d)
#     sims = embs @ qv              # 余弦已归一化，点积即相似度
#     idx = np.argsort(-sims)[:k]
#     return df_text.iloc[idx]


# def retrieve_with_transe(df_text, encoder, q, k, h_qid, pid,
#                          E=None, R=None, ent2id=None, rel2id=None):
#     # 先按 (h,r) 过滤，极大降噪
#     dfc = df_text
#     if h_qid: dfc = dfc[dfc['h'] == h_qid]
#     if pid:   dfc = dfc[dfc['r'] == pid]
#     if len(dfc) == 0:
#         base_top = retrieve(df_text, encoder, q, k=max(k*3, k))
#         return base_top.iloc[:k]

#     base_top = retrieve(dfc, encoder, q, k=max(k*3, k))

#     # 用 TransE 对 (h,r,t) 合理性重排
#     if E is not None and ent2id is not None and rel2id is not None and h_qid and pid:
#         scores = []
#         for _, row in base_top.iterrows():
#             t = row['t']
#             s = tr_score_ids(E, R, ent2id, rel2id, h_qid, pid, t)
#             scores.append(s)
#         order = np.argsort(scores)[:k]
#         return base_top.iloc[order]
#     else:
#         return base_top.iloc[:k]
def retrieve(df_text, encoder, q, k=6):
    # 空表直接返回空
    if df_text is None or len(df_text) == 0:
        return df_text.iloc[:0]

    # 规则检索分支（无编码器）
    if encoder is None:
        key = q.replace('《', '').replace('》', '').strip()
        if len(key) >= 4:
            mask = df_text['txt'].str.contains(key[:4], na=False, regex=False)
        else:
            mask = df_text['txt'].str.contains(key, na=False, regex=False)
        scores = mask.astype(int).to_numpy()
        if scores.size == 0:
            return df_text.iloc[:0]
        k_eff = min(k, scores.size)
        idx = np.argsort(-scores)[:k_eff].astype(int, copy=False)
        return df_text.iloc[idx]

    # —— 下面是向量检索分支 ——
    # 确保缓存与当前 df 对齐；不对齐则重算
    embs = df_text.attrs.get('embs', None)
    need_rebuild = (
        embs is None
        or not hasattr(embs, 'shape')
        or embs.shape[0] != len(df_text)
    )
    if need_rebuild:
        texts = df_text['txt'].fillna('').astype(str).tolist()
        if not texts:
            return df_text.iloc[:0]
        M = encoder.encode(
            texts,
            batch_size=256,
            show_progress_bar=False,
            normalize_embeddings=True
        )
        embs = np.asarray(M, dtype=np.float32)
        df_text.attrs['embs'] = embs  # 缓存与当前 df 对齐

    # 编码查询并计算相似度
    qv = encoder.encode([q], normalize_embeddings=True)[0].astype(np.float32)
    sims = embs @ qv  # (N,)

    # 保险：若仍然不对齐（极少见），再重算一次以当前 df 为准
    if sims.shape[0] != len(df_text):
        texts = df_text['txt'].fillna('').astype(str).tolist()
        if not texts:
            return df_text.iloc[:0]
        M = encoder.encode(
            texts,
            batch_size=256,
            show_progress_bar=False,
            normalize_embeddings=True
        )
        embs = np.asarray(M, dtype=np.float32)
        df_text.attrs['embs'] = embs
        sims = embs @ qv

    k_eff = min(k, sims.shape[0])
    idx = np.argsort(-sims)[:k_eff].astype(int, copy=False)
    return df_text.iloc[idx]


def retrieve_with_transe(df_text, encoder, q, k, h_qid, pid,
                         E=None, R=None, ent2id=None, rel2id=None):
    # 先按 (h,r) 过滤
    dfc = df_text
    if h_qid: dfc = dfc[dfc['h'] == h_qid]
    if pid:   dfc = dfc[dfc['r'] == pid]

    if len(dfc) == 0:
        base_top = retrieve(df_text, encoder, q, k=max(k*3, k))
        return base_top.iloc[:min(k, len(base_top))]

    # 关键：copy() 防止继承父表 attrs['embs']（长度不匹配）
    dfc = dfc.copy()

    base_top = retrieve(dfc, encoder, q, k=max(k*3, k))

    # 用 TransE 进行重排（若资源齐全）
    if (E is not None) and (ent2id is not None) and (rel2id is not None) and h_qid and pid and (len(base_top) > 0):
        scores = []
        for _, row in base_top.iterrows():
            t = row['t']
            s = tr_score_ids(E, R, ent2id, rel2id, h_qid, pid, t)
            scores.append(s)
        order = np.argsort(scores)[:min(k, len(scores))]
        return base_top.iloc[order]
    else:
        return base_top.iloc[:min(k, len(base_top))]


# =========================
# Clean + fallback extract
# =========================
_SENTINEL_RE = re.compile(r'(?:<extra_id_\d+>|extra\d+|<pad>|</s>)', re.IGNORECASE)


def _clean(s: str) -> str:
    s = _SENTINEL_RE.sub('', s)
    return s.strip().strip('。.!?;，, ')


def _heuristic_extract(question: str, ctx: str) -> str:
    q = question.lower()
    rel_seeds = []
    if ('导演' in question) or ('who' in q and 'direct' in q):
        rel_seeds += ['导演包括', '导演是', '导演：']
    if ('主演' in question) or ('cast' in q) or ('star' in q):
        rel_seeds += ['主演包括', '主演是', '主演：', '演员是', '演员包括']
    if ('什么时候' in question) or ('上映' in question) or ('when' in q) or ('release' in q):
        rel_seeds += ['上映日期为', '上映日期是', '上映：', '上映为']
    if ('类型' in question) or ('genre' in q):
        rel_seeds += ['类型为', '类型是', '类型：']
    if ('语言' in question) or ('language' in q):
        rel_seeds += ['语言是', '语言为', '语言：']
    if ('国家' in question) or ('country' in q) or ('origin' in q):
        rel_seeds += ['出品国家是', '出品国家为', '国家是', '国家为']
    if ('出品公司' in question) or ('制作公司' in question) or ('production' in q):
        rel_seeds += ['出品公司是', '出品公司为', '制片公司是', '制片公司为']

    lines = [t.strip() for t in ctx.splitlines() if t.strip()]
    for line in lines:
        for sep in rel_seeds or ['是', '：']:
            if sep in line:
                part = line.split(sep, 1)[-1]
                part = part.split('。')[0].split('，')[0].split('\n')[0]
                return part.strip()[:80]
    m = re.search(r"is ([^\.。\n]+)", ctx)
    if m:
        return m.group(1).strip()[:80]
    return ctx[:80].strip()


def generate_answer(question: str, ctx: str) -> str:
    if GEN is None:
        return _heuristic_extract(question, ctx)

    # AMP context (CUDA only)
    if DEVICE == 'cuda' and AMP_MODE in ('fp16', 'bf16'):
        dt = torch.float16 if AMP_MODE == 'fp16' else torch.bfloat16
        amp_ctx = torch.autocast(device_type='cuda', dtype=dt)
    else:
        amp_ctx = nullcontext()

    prompt = f"问题：{question}\n依据：{ctx}\n回答："
    inputs = GEN_TOKENIZER([prompt], return_tensors='pt', return_token_type_ids=False).to(DEVICE)

    with torch.no_grad(), amp_ctx:
        out = GEN.generate(
            **inputs,
            max_new_tokens=24,
            num_beams=2,
            no_repeat_ngram_size=3,
            early_stopping=True
        )
    ans = GEN_TOKENIZER.decode(out[0], skip_special_tokens=True)
    ans = _clean(ans)
    if (not ans) or (len(ans) < 2) or ans.lower().startswith('extra'):
        ans = _heuristic_extract(question, ctx)
    return ans

# =========================
# Helpers
# =========================

def tails_from_rows(rows, ent_label):
    tails = [ent_label.get(t, t) for t in rows['t'].tolist()]
    seen = set(); uniq = []
    for x in tails:
        if x in seen: continue
        seen.add(x); uniq.append(x)
    return uniq


def _normalize(s: str) -> str:
    return str(s).lower().replace(' ', '').replace('·','').replace('•','')

# =========================
# Main
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kg', required=True, help='path to data/kg')
    ap.add_argument('--qa', required=False, help='jsonl with {id,question,answer}')
    ap.add_argument('--pred', default='out/e2e_pred.jsonl')
    ap.add_argument('--text', default='data/text/corpus.tsv')
    ap.add_argument('-k', '--topk', type=int, default=6)
    ap.add_argument('--use-transe', action='store_true', help='启用 TransE 向量辅助')
    ap.add_argument('--emb-dir', default='data/emb', help='TransE 向量目录')

    # Device & precision options
    ap.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='cuda', help='推理设备')
    ap.add_argument('--amp', choices=['off', 'fp16', 'bf16'], default='fp16', help='CUDA 下使用的混合精度')

    args = ap.parse_args()

    # Resolve device & amp
    device = select_device(args.device)
    global DEVICE, AMP_MODE
    DEVICE, AMP_MODE = device, args.amp
    print(f'[info] device={DEVICE}, amp={AMP_MODE}')

    df_text = load_text_corpus(Path(args.text))
    encoder = build_encoder(DEVICE)
    ent_label, label2id = load_labels(Path(args.kg))

    # Move generator to device (if any)
    if GEN is not None:
        try:
            GEN.to(DEVICE)
        except Exception as e:
            print(f'[warn] failed to move GEN to {DEVICE}:', e)

    E = R = ent2id = rel2id = None
    if args.use_transe:
        try:
            E, R, ent2id, rel2id = load_embeddings(Path(args.emb_dir))
        except Exception as e:
            print('[warn] failed to load TransE embeddings, fallback without it:', e)
            args.use_transe = False

    Path(args.pred).parent.mkdir(parents=True, exist_ok=True)

    def answer_one(q):
        pid = detect_relation(q)
        h_qid = link_entity(q, label2id)

        if args.use_transe:
            top = retrieve_with_transe(df_text, encoder, q, args.topk, h_qid, pid, E, R, ent2id, rel2id)
        else:
            dfc = df_text
            if h_qid: dfc = dfc[dfc['h'] == h_qid]
            if pid:   dfc = dfc[dfc['r'] == pid]
            if len(dfc) == 0: dfc = df_text
            top = retrieve(dfc, encoder, q, k=args.topk)

        ctx = '\n'.join(top['txt'].tolist())

        # 候选提示 + 生成后校验回退
        cands = tails_from_rows(top, ent_label)
        if cands:
            ctx = ctx + '\n候选答案：' + '；'.join(cands)

        ans = generate_answer(q, ctx)
        if cands:
            nz_ans = _normalize(ans)
            # 若生成不包含任一候选（简单归一化匹配），回退到第一候选
            if not any(_normalize(x) in nz_ans for x in cands):
                ans = cands[0]
        return ans

    if args.qa:
        with open(args.qa, 'r', encoding='utf-8') as f:
            lines = f.readlines()  # 读取所有行到列表
        with open(args.qa, 'r', encoding='utf-8') as f, open(args.pred, 'w', encoding='utf-8') as g:
            for line in tqdm(lines, desc="ans", unit="tips", leave=False):
                ex = json.loads(line)
                q = ex['question']
                ans = answer_one(q)
                g.write(json.dumps({"id": ex.get('id'), "question": q, "pred": ans}, ensure_ascii=False) + "\n")
    else:
        try:
            while True:
                q = input('> ').strip()
                if not q: continue
                print(answer_one(q))
        except KeyboardInterrupt:
            pass

if __name__ == '__main__':
    main()
