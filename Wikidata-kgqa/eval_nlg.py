#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse, json, re
from pathlib import Path

import sacrebleu
from rouge_score import rouge_scorer  # 不再用 tokenizers

PUNCS = '《》“”""\'\'、，。！？：；,.!?:;()（）[]【】·/\\|-'

def load_jsonl(p):
    items = []
    with open(p,'r',encoding='utf-8') as f:
        for line in f:
            items.append(json.loads(line))
    return items

def has_cjk(s: str) -> bool:
    return bool(re.search(r'[\u4e00-\u9fff]', s or ''))

def lang_from_id_or_text(_id: str, question: str, answer: str):
    if isinstance(_id, str):
        if _id.endswith('-zh'): return 'zh'
        if _id.endswith('-en'): return 'en'
    return 'zh' if (has_cjk(question) or has_cjk(answer)) else 'en'

def normalize(s: str) -> str:
    if s is None: return ''
    s = str(s)
    s = re.sub(r'\s+', '', s)
    s = re.sub(r'[{}]'.format(re.escape(PUNCS)), '', s)
    return s.lower()

SEP_REGEX_ZH = re.compile(r'[、，,；;／/和与及]|(?:\s+and\s+)|(?:\s*&\s*)')
SEP_REGEX_EN = re.compile(r'[;,/]|(?:\s+and\s+)|(?:\s*&\s*)')

def split_items(s: str, lang: str):
    if not s: return []
    if lang == 'zh':
        parts = [p.strip() for p in SEP_REGEX_ZH.split(s) if p.strip()]
    else:
        parts = [p.strip() for p in SEP_REGEX_EN.split(s) if p.strip()]
    out = []
    for p in parts:
        p = p.strip().strip('"').strip("'").replace('《','').replace('》','')
        out.append(normalize(p))
    seen = set(); res = []
    for x in out:
        if x and x not in seen:
            seen.add(x); res.append(x)
    return res

# ---- 关键修复：自定义中文字符级 tokenizer ----
class CharTokenizer:
    def tokenize(self, text: str):
        if not text: return []
        # 去空白；保留字符级 token（中文友好；英文也可用但会更严格）
        return [ch for ch in text if not ch.isspace()]

def sentence_bleu_avg(refs, hyps, langs):
    scores = []
    for r,h,lg in zip(refs, hyps, langs):
        tok = 'zh' if lg == 'zh' else '13a'
        try:
            s = sacrebleu.sentence_bleu(h, [r], tokenize=tok).score
        except Exception:
            s = 0.0
        scores.append(s)
    return sum(scores)/max(1,len(scores))

def rouge_avg(refs, hyps, langs):
    r1=r2=rl=0.0; n=0
    for r,h,lg in zip(refs, hyps, langs):
        tok = CharTokenizer() if lg=='zh' else None
        scorer = rouge_scorer.RougeScorer(
            ['rouge1','rouge2','rougeLsum'],
            use_stemmer=(lg!='zh'),
            tokenizer=tok
        )
        s = scorer.score(r or "", h or "")
        r1 += s['rouge1'].fmeasure
        r2 += s['rouge2'].fmeasure
        rl += s['rougeLsum'].fmeasure
        n += 1
    if n==0: n=1
    return {'ROUGE-1': r1/n*100, 'ROUGE-2': r2/n*100, 'ROUGE-L': rl/n*100}

def set_prf_avg(refs, hyps, langs):
    p_sum=r_sum=f1_sum=0.0; n=0
    for r,h,lg in zip(refs, hyps, langs):
        R = set(split_items(r, lg))
        H = set(split_items(h, lg))
        if not R and not H:
            p=r=f1=1.0
        elif not R or not H:
            p=r=f1=0.0
        else:
            inter = len(R & H)
            p = inter / max(1, len(H))
            r = inter / max(1, len(R))
            f1 = 0.0 if (p+r)==0 else 2*p*r/(p+r)
        p_sum += p; r_sum += r; f1_sum += f1; n += 1
    if n==0: n=1
    return {'Set-P': p_sum/n*100, 'Set-R': r_sum/n*100, 'Set-F1': f1_sum/n*100}

def em_metrics(refs, hyps):
    strict=substr=0; n=0
    for r,h in zip(refs, hyps):
        nr, nh = normalize(r), normalize(h)
        if nr==nh and nr!='':
            strict += 1
        if nr and nh and (nr in nh or nh in nr):
            substr += 1
        n += 1
    if n==0: n=1
    return {'EM-strict': strict/n*100, 'EM-substr': substr/n*100}

def compute_scores(pairs, lang_flag='auto'):
    refs=[]; hyps=[]; langs=[]
    for ref, hyp, _id, q in pairs:
        lg = lang_flag if lang_flag!='auto' else lang_from_id_or_text(_id, q or '', ref or '')
        refs.append(ref or ''); hyps.append(hyp or ''); langs.append(lg)
    bleu_avg = sentence_bleu_avg(refs, hyps, langs)
    rouge = rouge_avg(refs, hyps, langs)
    ems = em_metrics(refs, hyps)
    setprf = set_prf_avg(refs, hyps, langs)
    out = {'BLEU-sent-avg': bleu_avg}
    out.update(rouge); out.update(ems); out.update(setprf)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', help='gold jsonl with fields: id, answer OR reference, question(optional)')
    ap.add_argument('--hyp', help='pred jsonl with fields: id, pred')
    ap.add_argument('--tag', default='run')
    ap.add_argument('--merge', help='directory to merge all *pred.jsonl found')
    ap.add_argument('--summary', help='write markdown summary file')
    ap.add_argument('--lang', default='auto', choices=['auto','zh','en'], help='tokenization for BLEU/ROUGE; auto=按样本推断')
    args = ap.parse_args()

    if args.ref and args.hyp:
        gold = load_jsonl(args.ref)
        pred = load_jsonl(args.hyp)
        gmap = {x['id']: x for x in gold}
        pairs = []
        for y in pred:
            gid = y.get('id')
            if gid in gmap:
                gr = gmap[gid]
                ref = gr.get('answer') or gr.get('reference') or ''
                hyp = y.get('pred','')
                q = gr.get('question','')
                pairs.append((ref, hyp, gid, q))
        scores = compute_scores(pairs, lang_flag=args.lang)
        outp = Path(args.hyp).with_suffix('.report.json')
        outp.parent.mkdir(parents=True, exist_ok=True)
        with open(outp,'w',encoding='utf-8') as f:
            json.dump(scores, f, indent=2, ensure_ascii=False)
        print(json.dumps(scores, indent=2))

    if args.merge:
        import glob
        all_reports = glob.glob(str(Path(args.merge)/'**/*.report.json'), recursive=True)
        merged = {}
        for rp in all_reports:
            with open(rp,'r',encoding='utf-8') as f:
                merged[Path(rp).stem.replace('.report','')] = json.load(f)
        with open(Path(args.merge)/'report.json','w',encoding='utf-8') as f:
            json.dump(merged, f, indent=2, ensure_ascii=False)
        if args.summary:
            md = ["# Evaluation Summary\n"]
            for name,sc in merged.items():
                md.append(f"## {name}\n")
                for k,v in sc.items():
                    md.append(f"- {k}: {v:.2f}")
                md.append("")
            with open(args.summary,'w',encoding='utf-8') as f:
                f.write('\n'.join(md))
            print('[ok] summary written to', args.summary)

if __name__ == '__main__':
    main()
