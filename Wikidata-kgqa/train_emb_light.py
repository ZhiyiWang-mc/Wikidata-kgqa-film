# train_emb_light.py
import json
import numpy as np
import pandas as pd
from pathlib import Path

from pykeen.triples import TriplesFactory
from pykeen.pipeline import pipeline

OUTDIR = Path('data/emb'); OUTDIR.mkdir(parents=True, exist_ok=True)
TRIPLES = Path('data/kg/triples.tsv')
assert TRIPLES.exists(), f'{TRIPLES} 不存在，请先完成数据构建。'

# 1) 读取三元组（有表头更稳，用 pandas 再喂给 PyKEEN）
df = pd.read_csv(TRIPLES, sep='\t')
triples = df[['h','r','t']].astype(str).to_numpy()

# 2) 构造 TriplesFactory 并切分为 train/valid/test
tf = TriplesFactory.from_labeled_triples(triples)
training, testing, validation = tf.split([0.8, 0.1, 0.1], random_state=42)

# 3) 轻量 TransE 配置（CPU 友好）
CFG = dict(
    model='TransE',
    model_kwargs=dict(embedding_dim=64, scoring_fct_norm=1),  # 更清凉可改 32；更稳可改 128
    training_loop='sLCWA',
    negative_sampler='basic',
    negative_sampler_kwargs=dict(num_negs_per_pos=5),
    training_kwargs=dict(num_epochs=100, batch_size=1024),    # 时间太长可降到 50/512
    optimizer='adam',
    optimizer_kwargs=dict(lr=1e-3),
    random_seed=42,
    device='cpu',  # 有 GPU 可改 'cuda'
)

print('[*] training TransE (light config, with train/valid/test split) ...')
res = pipeline(
    training=training,
    testing=testing,
    validation=validation,
    **CFG,
)

# 4) 导出实体/关系向量与映射
model = res.model
E = model.entity_representations[0]().detach().cpu().numpy()
R = model.relation_representations[0]().detach().cpu().numpy()

np.save(OUTDIR/'entity_embeddings.npy', E)
np.save(OUTDIR/'relation_embeddings.npy', R)
with open(OUTDIR/'entity_to_id.json', 'w', encoding='utf-8') as f:
    json.dump(training.entity_to_id, f, ensure_ascii=False, indent=2)
with open(OUTDIR/'relation_to_id.json', 'w', encoding='utf-8') as f:
    json.dump(training.relation_to_id, f, ensure_ascii=False, indent=2)

print('[ok] embeddings saved under data/emb/')
print('     - data/emb/entity_embeddings.npy')
print('     - data/emb/relation_embeddings.npy')
print('     - data/emb/entity_to_id.json / relation_to_id.json')
