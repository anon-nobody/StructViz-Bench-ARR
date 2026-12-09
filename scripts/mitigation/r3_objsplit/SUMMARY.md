# Object-disjoint multi-seed LoRA rerun (2026-11-17)

Qwen2.5-VL-7B, LoRA r=16, 1 epoch, lr 1e-4, 200,704 px, default-suite (v1) images.
Train 589 questions / 22 objects; eval 550 questions / 22 *different* objects (one empty image dropped).
Seeds 1-3 (torch seed now fixed), lambda=0 (multi-format SFT) and lambda=1 (+ consistency KL).
Per-run paired bootstrap (B=5000) in stats_l*_s*.txt; first, crashed attempt in first_attempt/.

| lambda | modality | best-worst gap: base -> mean±sd (seeds) | runs whose gap-drop CI excludes 0 | consistency rate | mean accuracy |
|---|---|---|---|---|---|
| 0 | tabular | 25.2 -> 17.1±2.2 (17.2, 14.8, 19.2) | 2/3 | 31.2 -> 43.4±3.2 | 26.2 -> 39.7±1.0 |
| 0 | time series | 20.7 -> 12.7±4.0 (8.7, 16.7, 12.7) | 1/3 | 45.1 -> 60.2±2.8 | 34.3 -> 45.9±2.3 |
| 0 | graph | 22.0 -> 15.6±4.1 (14.7, 20.0, 12.0) | 1/3 | 40.9 -> 61.2±3.2 | 36.2 -> 48.1±2.0 |
| 1 | tabular | 25.2 -> 16.5±1.6 (18.4, 15.6, 15.6) | 3/3 | 31.2 -> 50.9±1.5 | 26.2 -> 39.0±0.7 |
| 1 | time series | 20.7 -> 10.9±1.0 (10.7, 10.0, 12.0) | 3/3 | 45.1 -> 67.0±4.2 | 34.3 -> 46.7±2.4 |
| 1 | graph | 22.0 -> 11.3±1.4 (11.3, 12.7, 10.0) | 2/3 | 40.9 -> 70.1±3.6 | 36.2 -> 48.0±0.4 |

Caveats: images are the default suite, so part of each gap is information (e.g. the tabular scatter
plot stays at ~32% in every run); the gap here mixes information and reading. Each run's CI reflects
test-question sampling only; the seed spread is the training-run variance.

## Paper numbers (supersede the table above)
The table above uses eval_lora.py's stored `correct` and question-level CIs. The paper (Table
`tab:lora`) uses `objsplit_analysis.py`: the rescore_lora.py tolerance metric on stored predictions
and paired object-cluster bootstraps (10/6/6 evaluation objects). There the tabular base gap is
20.4 (not 25.2), and the tabular gap drop excludes zero in 1/3 seeds for both lambdas; series 3/3;
graph 2/3 (lambda=0) and 3/3 (lambda=1). Mean accuracy rises 11.6-12.8 points. With lambda=1 the
"same wrong" share rises (graph 3.3 -> 18.7%). See objsplit_results.json.


Release note: predictions on ETT-derived questions (all 150 time-series evaluation rows per run) are set to null (CC BY-ND 4.0). `correct` flags are kept; objsplit_results.json holds the full aggregates. Rebuild ETT with scripts/data/rebuild_ett.py and rerun to recompute the time-series rows.
