#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data preparation for Wikidata-KGQA (film domain by default).
Outputs (under --outdir, default ./data):
  data/kg/triples.tsv            # head\trelation\ttail  (QID/PID/QID-or-literal)
  data/kg/entities.tsv           # QID\tlabel\talt_labels_json
  data/kg/relations.tsv          # PID\tname\tdescription
  data/text/corpus.tsv           # textualized triples (for retrieval)
  data/index/alias.tsv           # surface form -> QID (lowercased)
  data/qa/train.jsonl, test.jsonl# synthetic QA pairs for quick eval
  data/emb/transE.ckpt           # (optional) PyKEEN checkpoint

Note: "dump" mode streams latest-all.json.bz2 via ijson (slow but memory-safe).
      "sparql" mode fetches a limited but convenient subset via WDQS, now with
      pagination + batching + POST + retry/backoff to avoid 400 errors.
"""
import os, sys, json, gzip, bz2, argparse, csv, re, math, random, time
from pathlib import Path
import pandas as pd
import numpy as np
import requests

# Optional deps guarded
try:
    from SPARQLWrapper import SPARQLWrapper, JSON
except Exception:
    SPARQLWrapper = None
try:
    import ijson
except Exception:
    ijson = None
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

REL_MAP_FILM = {
    'P57':  ('director', '导演'),
    'P161': ('cast_member', '主演'),
    'P577': ('publication_date', '上映日期'),
    'P136': ('genre', '类型'),
    'P495': ('country_of_origin', '出品国家'),
    'P364': ('original_language', '语言'),
    'P272': ('production_company', '出品公司'),
}
FILM_QID = 'Q11424'  # film

HEADERS = {"User-Agent": "KGQA-study-bot/1.0 (student project)"}


def ensure_dirs(base: Path):
    for sub in ["kg", "text", "index", "qa", "emb", "raw"]:
        (base / sub).mkdir(parents=True, exist_ok=True)


def save_tsv(path: Path, rows, header=None):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter='\t')
        if header:
            w.writerow(header)
        for r in rows:
            w.writerow(list(r))


# ------------------------- Robust SPARQL helpers -------------------------
def _wdqs_client():
    """Return a configured SPARQLWrapper client using POST + custom UA."""
    if SPARQLWrapper is None:
        raise RuntimeError("SPARQLWrapper not installed. pip install SPARQLWrapper")
    endpoint = SPARQLWrapper("https://query.wikidata.org/sparql")
    endpoint.setReturnFormat(JSON)
    # Prefer POST to avoid URL length limits with VALUES
    try:
        endpoint.setMethod('POST')
    except Exception:
        pass
    try:
        endpoint.addCustomHttpHeader('User-Agent', HEADERS["User-Agent"])
    except Exception:
        pass
    # optional timeout if supported
    if hasattr(endpoint, "setTimeout"):
        try:
            endpoint.setTimeout(60)
        except Exception:
            pass
    return endpoint


def _run_sparql(query: str, max_retries=5, sleep=0.1):
    """Run SPARQL with retries/backoff; returns list of bindings."""
    endpoint = _wdqs_client()
    attempt = 0
    last_err = None
    while attempt < max_retries:
        try:
            endpoint.setQuery(query)
            res = endpoint.query().convert()
            return res.get("results", {}).get("bindings", [])
        except Exception as e:
            last_err = e
            # Basic backoff; on rate-limit or 5xx/400, wait longer
            delay = sleep * (2 ** attempt)
            time.sleep(delay)
            attempt += 1
    # Bubble up detailed error for visibility
    raise RuntimeError(f"WDQS query failed after {max_retries} retries: {last_err}\nQuery:\n{query}")


def _chunked(iterable, n):
    """Yield successive n-sized chunks from iterable."""
    for i in range(0, len(iterable), n):
        yield iterable[i:i + n]


# ------------------------- SPARQL subset mode (paged & batched) -------------------------
def fetch_film_subset_via_sparql(limit=3000, lang="zh,en",
                                 page_size=500, batch_size=200,
                                 sleep=0.1, max_retries=5):
    """
    1) Page over films with LIMIT/OFFSET (page_size).
    2) For each relation, query with VALUES in chunks (batch_size).
    3) POST + retries to avoid 400 and transient errors.
    """
    # 1) Paged fetch of film QIDs
    film_qids = []
    film_labels = {}

    got = 0
    pages = math.ceil(limit / page_size)
    if tqdm is not None:
        pbar = tqdm(total=limit, desc="Fetching films (paged)", unit="film")
    else:
        pbar = None

    for p in range(pages):
        take = min(page_size, limit - got)
        if take <= 0:
            break
        offset = p * page_size
        q_entities = f"""
        SELECT ?film ?filmLabel WHERE {{
          ?film wdt:P31 wd:{FILM_QID} .
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "{lang}". }}
        }} LIMIT {take} OFFSET {offset}
        """
        data = _run_sparql(q_entities, max_retries=max_retries, sleep=sleep)
        if not data:
            break
        for b in data:
            qid = b["film"]["value"].split("/")[-1]
            film_qids.append(qid)
            film_labels[qid] = b.get("filmLabel", {}).get("value", "")
        got += len(data)
        if pbar: pbar.update(len(data))
        time.sleep(sleep)
        if got >= limit:
            break
    if pbar:
        pbar.close()

    # Deduplicate just in case
    film_qids = list(dict.fromkeys(film_qids))

    triples = []
    entities = dict(film_labels)  # seed with film labels

    # 2) For each property, batch VALUES to avoid huge queries
    props = list(REL_MAP_FILM.keys())
    for pid in props:
        if tqdm is not None:
            pbar2 = tqdm(total=len(film_qids), desc=f"Fetch {pid}", unit="film")
        else:
            pbar2 = None

        for chunk in _chunked(film_qids, batch_size):
            values = " ".join(f"wd:{q}" for q in chunk)
            q = f"""
            SELECT ?film ?obj ?filmLabel ?objLabel WHERE {{
              VALUES ?film {{ {values} }}
              OPTIONAL {{ ?film wdt:{pid} ?obj. }}
              SERVICE wikibase:label {{ bd:serviceParam wikibase:language "{lang}". }}
            }}
            """
            data = _run_sparql(q, max_retries=max_retries, sleep=sleep)
            for b in data:
                h = b["film"]["value"].split("/")[-1]
                t_val = b.get("obj", {}).get("value")
                if not t_val:
                    continue
                if t_val.startswith("http://www.wikidata.org/entity/"):
                    t = t_val.split("/")[-1]
                    triples.append((h, pid, t))
                    # collect entity labels as we go
                    lbl = b.get("objLabel", {}).get("value", "")
                    if lbl:
                        entities.setdefault(t, lbl)
                else:
                    triples.append((h, pid, t_val))
                # ensure film label present
                if h not in entities:
                    entities[h] = b.get("filmLabel", {}).get("value", "")
            if pbar2: pbar2.update(len(chunk))
            time.sleep(sleep)
        if pbar2:
            pbar2.close()

    relations = [(pid, REL_MAP_FILM[pid][0], REL_MAP_FILM[pid][1]) for pid in REL_MAP_FILM]
    return triples, entities, relations


# ------------------------- Dump streaming mode -------------------------
DUMP_URL = "https://dumps.wikimedia.org/wikidatawiki/entities/latest-all.json.bz2"

def stream_dump_and_filter_film(limit=None):
    if ijson is None:
        raise RuntimeError("ijson not installed. pip install ijson")
    local = Path("data/raw/latest-all.json.bz2")
    local.parent.mkdir(parents=True, exist_ok=True)
    if not local.exists():
        with requests.get(DUMP_URL, stream=True, headers=HEADERS, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get('Content-Length', 0)) if r.headers.get('Content-Length') else 0
            chunk = 1 << 20  # 1 MiB
            if tqdm is not None:
                with open(local, 'wb') as f, tqdm(total=total if total>0 else None, unit='B', unit_scale=True, desc="Downloading Wikidata dump") as pbar:
                    for part in r.iter_content(chunk_size=chunk):
                        if part:
                            f.write(part)
                            pbar.update(len(part))
            else:
                with open(local, 'wb') as f:
                    for part in r.iter_content(chunk_size=chunk):
                        if part:
                            f.write(part)

    triples, entities = [], {}
    with bz2.open(local, 'rb') as f:
        parser = ijson.items(f, 'item')
        cnt = 0
        it = parser
        pbar = None
        if tqdm is not None:
            pbar = tqdm(total=limit if limit else None, desc="Parsing dump (films)", unit="item")
            def wrapped():
                nonlocal cnt
                for item in parser:
                    yield item
                    if pbar: pbar.update(1)
                    cnt += 1
                    if limit and cnt >= limit:
                        break
            it = wrapped()
        for item in it:
            try:
                if item.get('type') != 'item':
                    continue
                qid = item.get('id')
                claims = item.get('claims', {})
                # filter films: P31 == Q11424
                is_film = False
                for st in claims.get('P31', [])[:10]:
                    val = st.get('mainsnak', {}).get('datavalue', {}).get('value')
                    if isinstance(val, dict) and val.get('id') == FILM_QID:
                        is_film = True
                        break
                if not is_film:
                    continue
                labels = item.get('labels', {})
                label = labels.get('zh', {}).get('value') or labels.get('en', {}).get('value') or ''
                entities[qid] = label
                for pid in REL_MAP_FILM.keys():
                    for st in claims.get(pid, [])[:50]:
                        dv = st.get('mainsnak', {}).get('datavalue', {}).get('value')
                        if not dv:
                            continue
                        if isinstance(dv, dict) and 'id' in dv:
                            triples.append((qid, pid, dv['id']))
                        elif isinstance(dv, str):
                            triples.append((qid, pid, dv))
                if limit and cnt >= limit and tqdm is None:
                    break
            except Exception:
                continue
        if pbar is not None:
            pbar.close()
    relations = [(pid, REL_MAP_FILM[pid][0], REL_MAP_FILM[pid][1]) for pid in REL_MAP_FILM]
    return triples, entities, relations


# ------------------------- Alias & textualization -------------------------
def build_alias_index(entities: dict):
    rows = []
    for qid, label in entities.items():
        if not label:
            continue
        rows.append((label.lower(), qid))
    return rows

def textualize_triple(h, pid, t, entities):
    rel_en, rel_zh = REL_MAP_FILM.get(pid, (pid, pid))
    h_name = entities.get(h, h)
    t_name = entities.get(t, t)
    en = f"Film '{h_name}' {rel_en} {t_name}."
    zh = f"电影《{h_name}》的{rel_zh}是{t_name}。"
    return en, zh


# ------------------------- Synthetic QA generation -------------------------
def synth_qa_from_triples(triples, entities, max_per_rel=800):
    qas = []
    rng = random.Random(42)
    rel_buckets = {}
    for h, pid, t in triples:
        rel_buckets.setdefault(pid, []).append((h, t))
    for pid, pairs in rel_buckets.items():
        rng.shuffle(pairs)
        for h, t in pairs[:max_per_rel]:
            h_name = entities.get(h, h)
            t_name = entities.get(t, t)
            if pid == 'P57':
                q_zh = f"谁是《{h_name}》的导演？"; a_zh = t_name
                q_en = f"Who is the director of {h_name}?"; a_en = t_name
            elif pid == 'P161':
                q_zh = f"《{h_name}》的主演都有谁？"; a_zh = t_name
                q_en = f"Who starred in {h_name}?"; a_en = t_name
            elif pid == 'P577':
                q_zh = f"《{h_name}》什么时候上映？"; a_zh = t_name
                q_en = f"When was {h_name} released?"; a_en = t_name
            elif pid == 'P136':
                q_zh = f"《{h_name}》属于什么类型？"; a_zh = t_name
                q_en = f"What is the genre of {h_name}?"; a_en = t_name
            elif pid == 'P495':
                q_zh = f"《{h_name}》是哪个国家出品的？"; a_zh = t_name
                q_en = f"Which country is {h_name} from?"; a_en = t_name
            elif pid == 'P364':
                q_zh = f"《{h_name}》的语言是什么？"; a_zh = t_name
                q_en = f"What is the original language of {h_name}?"; a_en = t_name
            elif pid == 'P272':
                q_zh = f"《{h_name}》的出品公司是谁？"; a_zh = t_name
                q_en = f"Who produced {h_name}?"; a_en = t_name
            else:
                continue
            qas.append({"id": f"{h}-{pid}-zh", "question": q_zh, "answer": a_zh, "lang": "zh"})
            qas.append({"id": f"{h}-{pid}-en", "question": q_en, "answer": a_en, "lang": "en"})
    rng.shuffle(qas)
    n = len(qas)
    cut = int(n * 0.8)
    return qas[:cut], qas[cut:]


# ------------------------- Optional: train TransE via PyKEEN -------------------------
def train_transE(triples_tsv: Path, outdir: Path, dim=64, epochs=50):
    try:
        import torch
        from pykeen.triples import TriplesFactory
        from pykeen.pipeline import pipeline
    except Exception as e:
        print("[warn] PyKEEN not available, skip KG embeddings:", e)
        return
    tf = TriplesFactory.from_path(str(triples_tsv))
    res = pipeline(
        training=tf,
        model="TransE",
        model_kwargs=dict(embedding_dim=dim),
        training_kwargs=dict(num_epochs=epochs),
    )
    res.save_to_directory(outdir / 'emb')
    print("[ok] TransE saved to", outdir / 'emb')


# ------------------------- Main -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', default='film', choices=['film'])
    ap.add_argument('--source', default='sparql', choices=['sparql','dump'])
    ap.add_argument('--limit', type=int, default=3000)
    ap.add_argument('--outdir', default='data')
    ap.add_argument('--train-kg-emb', action='store_true')

    # New robust SPARQL controls
    ap.add_argument('--sparql-page-size', type=int, default=500, help='how many films per page (LIMIT/OFFSET)')
    ap.add_argument('--sparql-batch-size', type=int, default=200, help='how many films per VALUES batch for properties')
    ap.add_argument('--sparql-sleep', type=float, default=0.1, help='sleep seconds between WDQS requests')
    ap.add_argument('--sparql-max-retries', type=int, default=5, help='max retries per WDQS request')

    args = ap.parse_args()

    base = Path(args.outdir)
    ensure_dirs(base)

    if args.source == 'sparql':
        print('[*] Fetching film subset via SPARQL (paged + batched) ...')
        triples, entities, relations = fetch_film_subset_via_sparql(
            limit=args.limit, lang="zh,en",
            page_size=max(50, min(args.sparql_page_size, args.limit if args.limit>0 else 500)),
            batch_size=max(50, args.sparql_batch_size),
            sleep=max(0.05, args.sparql_sleep),
            max_retries=max(1, args.sparql_max_retries),
        )
    else:
        print('[*] Streaming dump and filtering films ... (slow)')
        triples, entities, relations = stream_dump_and_filter_film(limit=args.limit)

    # Save KG tables
    kgdir = base / 'kg'
    save_tsv(kgdir / 'triples.tsv', triples, header=['h','r','t'])
    save_tsv(kgdir / 'entities.tsv', [(k,v,json.dumps({})) for k,v in entities.items()], header=['id','label','alt_labels_json'])
    save_tsv(kgdir / 'relations.tsv', relations, header=['id','name_en','name_zh'])
    print('[ok] KG saved to', kgdir)

    # Alias
    alias = build_alias_index(entities)
    save_tsv(base / 'index' / 'alias.tsv', alias, header=['surface','qid'])

    # Textualization corpus
    text_rows = []
    for h,p,t in triples:
        en, zh = textualize_triple(h,p,t,entities)
        text_rows.append((h,p,t,en,zh))
    save_tsv(base / 'text' / 'corpus.tsv', text_rows, header=['h','r','t','en','zh'])

    # QA synth
    train, test = synth_qa_from_triples(triples, entities)
    qa_dir = base / 'qa'
    with open(qa_dir / 'train.jsonl','w',encoding='utf-8') as f:
        for ex in train:
            f.write(json.dumps(ex, ensure_ascii=False)+"\n")
    with open(qa_dir / 'test.jsonl','w',encoding='utf-8') as f:
        for ex in test:
            f.write(json.dumps(ex, ensure_ascii=False)+"\n")
    print('[ok] QA written to', qa_dir)

    if args.train_kg_emb:
        train_transE(kgdir / 'triples.tsv', base)

if __name__ == '__main__':
    main()
