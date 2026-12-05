# SKKU ESW4024 Recommender System — HW2 / Project

Kaggle: https://www.kaggle.com/competitions/skku-esw-4024-recommender-system/

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Put `train.csv`, `test.csv`, `sample_submission.csv` from Kaggle in `data/`.
Model score caches go to `cache/` and submissions to `outputs/` (both not tracked).

## HW2 (Q1, Q2)
```bash
python -m rs.run_baselines --submit     # Popularity, EASE (Q1)
python -m rs.run_neural neumf --submit  # NeuMF (Q2)
```

## Final pipeline (Project)
1. **Members.** Each model writes a user × item score matrix to `cache/`, once on validation windows and once on the full train (`full_*`).
   Base members: SLIST, SASRec, Mult-VAE, LightGCN, EASE with low-rating penalty, FutureAE, SeqKNN (`rs/`).
   Feature members: 28 extra models such as FPMC, TransRec, DAE, FISM, SR-GNN, NGCF, SimGCL, SSE-PT, GRU4Rec, BERT4Rec, iALS, RecVAE, SLIM, NeuMF (`rs/`, `exp/gen_member.py`).
2. **Validation windows.** `exp/gen_awin.py`, `exp/gen_awin_bag.py` build six windows (A, A2–A6) that cut the end of each user's train history; evaluation code is `exp/ev8.py`.
3. **Base ensemble.** Rank fusion (RRF, k=60) of the base members. Taste models (VAE, LightGCN, EASE) get 0.5× weight for users with fewer than 20 interactions and 1.5× for 200 or more.
4. **Reranker.** The top 150 candidates per user are reranked by 5 MLPs + 5 set-attention models (listwise), using the ranks and z-scores of all members and item features. Target: liked (rating ≥ 4) = 1, watched otherwise = 0.3. Trained on all six windows, applied to full-train members.

Final submission (public 0.18440):
```bash
X=fp_a,tr_a,dae,fism,srgnn,ngcf,sg_e.1_c.2,ssept_p0.3,conv_b,x_sr,x_gru,x_bert,x_fknn,x_rp3,x_uknn,x_ials,x_recvae,r_mf,r_like,e_plain,e_like,uknn20,rp3_b3,sl_t2,vae_t3,fae2,neumf,gcn_l1
AWS=A,A2,A3,A4,A5,A6 EXTRA=$X STK3=1 ARCH=both GRADE=0.3 \
BASEREPL=fa:fae_mc1_ep150_hz4,sk:sknn_k150_lv40_b0 BASEW=sk:1.0,ea:1.0,sa:0.75 \
PYTHONPATH=.:exp python exp/sub_rerank3.py rerank3c_faehz4_sknn_w 10 128 1.0 5
```
`exp/e_*.py` are validation experiments; `exp/q_*.sh` are run queues.

## Validation
Target = items rated ≥ 4 in the held-out part, metric NDCG@20. Comparisons are paired on the same users; reranker gains are measured with user-split leave-one-window-out.

## Results (NDCG@20)
| Model | Validation | Public LB |
|---|---|---|
| NeuMF (dim=32, 40 epochs) | 0.1252 | 0.09489 |
| EASE (λ=200) | 0.1551 | 0.11637 |
| EASE (λ=200, recency τ=10) | 0.1729 | 0.12411 |
| 7-model RRF ensemble | | 0.17338 |
| + length-dependent taste weights | | 0.17411 |
| + reranker v2 (28 feature members) | +0.0077 | 0.18170 |
| + FutureAE 150 ep, SeqKNN k150, base weights | +0.0020 vs v2 | **0.18440** |
