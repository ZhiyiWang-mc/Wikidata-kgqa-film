# Wikidata-KGQA Project (Pipeline + End-to-End)

基于知识图谱的问答系统与答案生成（电影领域示例）。包含：数据下载与子图构建、TransE嵌入、
管道式方法（一个文件）、端到端方法（一个文件）、BLEU/ROUGE评估、对比分析与实验报告。

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt

# 下载与构建子图（默认：电影领域，使用 SPARQL 子集，最多 3000 部电影）
python data_prep.py --domain film --source sparql --limit 3000 --outdir data

# （可选）训练 TransE KG 嵌入（用于重排/消歧）
python data_prep.py --train-kg-emb --outdir data

# 管道式（单文件）
python pipeline_kgqa.py --kg data/kg --qa data/qa/test.jsonl --pred out/pipeline_pred.jsonl

# 端到端（单文件）
python e2e_kgqa.py --kg data/kg --qa data/qa/test.jsonl --pred out/e2e_pred.jsonl

# 评估
python eval_nlg.py --ref data/qa/test.jsonl --hyp out/pipeline_pred.jsonl --tag pipeline
python eval_nlg.py --ref data/qa/test.jsonl --hyp out/e2e_pred.jsonl      --tag e2e
python eval_nlg.py --merge out --summary out/summary.md
```
