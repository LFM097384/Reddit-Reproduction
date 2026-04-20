# Replication Guide: Generative AI and Asymmetric Discourse Homogenization

## Data Source

**Reddit comments** were downloaded from [Arctic Shift](https://arctic-shift.photon-reddit.com/download-tool), a public archive of Reddit data.

- **Subreddits**: r/AskALiberal, r/AskConservatives
- **Data types**: Comments (.jsonl) and Posts (.jsonl) for each subreddit
- **Time span**: 2019-01 to 2025-12
- **Raw files**: `data/原始数据/r_AskALiberal_comments.jsonl`, `r_AskALiberal_posts.jsonl`, `r_AskConservatives_comments.jsonl`, `r_AskConservatives_posts.jsonl`

**HC3 (ChatGPT comparison corpus)**: [Hello-SimpleAI/HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3) from HuggingFace (Guo et al., 2023). 26,880 ChatGPT answers + 58,542 human answers from Q&A pairs.

---

## Paper Results Inventory

### Figures

| Label | File | Script | Description |
|-------|------|--------|-------------|
| Fig 1 (`fig:overview`) | `deberta_complete_overview.pdf` | `deberta_daily_visualizations.py` | 4-panel overview: within-group similarity (L/R × subreddit), 30-day rolling avg + ITS fit |
| Fig 2 (`fig:balance`) | `psm_balance.pdf` | `psm_did_final.py` | PSM balance diagnostics: SMD before/after matching (14 features × 4 specs) |
| Fig 3 (`fig:flair_het`) | `flair_heterogeneity.pdf` | `psm_did_final.py` | Flair-level heterogeneity: pre-to-post similarity change per flair, color-coded by ideology |
| Fig 4 (`fig:entropy`) | `entropy_mechanism_full.pdf` | `compute_entropy_full.py` | 2-panel: (a) Word entropy SD over time + ITS fit; (b) |R−L| char entropy SD gap convergence (full corpus, N=6,056,593) |
| Appendix (`fig:its_key`) | `deberta_its_askconservatives_right.pdf` | `deberta_daily_visualizations.py` | ITS fit for Right-wing users in r/AskConservatives |

### Tables

| Label | Script | Description |
|-------|--------|-------------|
| Tab 1 (`tab:its`) | `deberta_statistical_analysis.py` + `deberta_daily_statistical_analysis.py` | ITS results: level shift (β₂), slope change (β₃), effect sizes by subreddit × ideology |
| Tab 2 (`tab:psmdid`) | `psm_did_final.py` | PSM-DiD results: 4 matching specifications (PSM style, PSM discourse, PSM full, Mahalanobis) |
| Appendix (`tab:effect_sizes`) | `deberta_statistical_analysis.py` | Monthly-level effect size decomposition |
| Appendix (`tab:did`) | `deberta_statistical_analysis.py` | DiD regression table with full coefficient report |
| Appendix (`tab:daily`) | `deberta_daily_statistical_analysis.py` | Daily-level ITS results |
| Appendix (`tab:events`) | `deberta_daily_statistical_analysis.py` | Multi-event comparison: ChatGPT, GPT-4, Dobbs |

### Key In-Text Results

| Result | Source Script | Key Numbers |
|--------|--------------|-------------|
| 6,056,593 comments analyzed | Data preprocessing | 3,980,450 (AskALiberal) + 2,076,143 (AskConservatives) |
| ITS level shift: Right in AskConservatives | `deberta_daily_statistical_analysis.py` | β₂ = −0.0056, p < 0.001, d = −0.66 |
| DeBERTa cross-subreddit Right convergence | `deberta_statistical_analysis.py` | d = −0.888 |
| Distance premise (P1) | `compute_style_distance.py` | d = 1.02, p = 0.004 (Mann–Whitney) |
| Word entropy SD decline (Right) | `compute_entropy_full.py` | Δ = −0.054, d = −2.58, p < 0.001 (full corpus) |
| Word entropy SD decline (Left) | `compute_entropy_full.py` | Δ = −0.019, d = −1.39, p < 0.001 (full corpus) |
| Char entropy ITS slope change (Right) | `compute_entropy_full.py` | Δslope = +3.0×10⁻⁴/month, p = 0.017 |
| |R−L| char entropy SD gap convergence | `compute_entropy_full.py` | 0.0048 → 0.0034, t = −1.99, p = 0.050 |
| PSM-DiD preferred spec | `psm_did_final.py` | DiD = −0.0072, p = 0.004, d = −1.25 |
| Mahalanobis alternative | `psm_did_final.py` | DiD = −0.0015, p = 0.50, d = −0.26 |
| Conservative flair Δ | `psm_did_final.py` | Δ = −0.0094 (largest single flair) |
| Democrat flair (no change) | `psm_did_final.py` | p = 0.816 |
| Dobbs discriminant | `deberta_daily_statistical_analysis.py` | Left-wing in AskConservatives: Δ = −0.0048, p < 0.001 |

---

## Replication Pipeline (Execution Order)

### Phase 0: Environment

```
Python 3.10+
Dependencies: pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib, transformers (HuggingFace), torch
```

### Phase 1: Data Preprocessing

1. **Download** raw data from [Arctic Shift](https://arctic-shift.photon-reddit.com/download-tool) for r/AskALiberal and r/AskConservatives (comments + posts)
2. **Explore** raw data structure:
   ```
   python explore_new_data.py
   python flair_distribution.py
   ```
3. **Preprocessing** (not scripted as a single file — involves filtering by subreddit, assigning ideology from flair, computing DeBERTa embeddings):
   - Output: `data/reddit_comments_deberta_filtered.csv` (6M+ rows with body, created_utc, ideology, flair, subreddit, year_month)

### Phase 2: Core DeBERTa Analysis

4. **Monthly embedding similarity** (cosine similarity within ideology groups):
   ```
   python deberta_discourse_analysis.py
   ```
   - Input: `data/reddit_comments_deberta_filtered.csv`
   - Output: `data/deberta_monthly_metrics.csv`, `data/deberta_cross_ideo_metrics.csv`

5. **Daily embedding similarity** (daily-level for ITS):
   ```
   python deberta_daily_analysis.py
   ```
   - Input: `data/reddit_comments_deberta_filtered.csv`
   - Output: `data/daily_deberta_ideology.csv`, `data/daily_deberta_cross.csv`, `data/daily_deberta_flair.csv`, `data/daily_deberta_flair_weighted.csv`

6. **Statistical analysis** (ITS, DiD, effect sizes):
   ```
   python deberta_statistical_analysis.py
   python deberta_daily_statistical_analysis.py
   ```
   - Produces: Table 1 (`tab:its`), Appendix Tables (`tab:effect_sizes`, `tab:did`, `tab:daily`, `tab:events`)

7. **Visualizations** (figures for paper):
   ```
   python deberta_visualizations.py
   python deberta_daily_visualizations.py
   ```
   - Output: `Paper/figures/deberta_complete_overview.pdf` (Figure 1), `Paper/figures/deberta_its_askconservatives_right.pdf`

### Phase 3: PSM-DiD

8. **Compute flair-level style features**:
   ```
   python compute_style_features.py
   ```
   - Output: `data/flair_style_features.csv`

9. **PSM-DiD (final specification)**:
   ```
   python psm_did_final.py
   ```
   - Input: `data/daily_deberta_flair.csv`, `data/flair_style_features.csv`
   - Output: `Paper/figures/psm_balance.pdf` (Figure 2), `Paper/figures/flair_heterogeneity.pdf` (Figure 3), Table 2 (`tab:psmdid`)

### Phase 4: Distance Validation & Mechanism

10. **Style distance (P1 test)**:
    ```
    python compute_style_distance.py
    ```
    - Output: `data/flair_distance_analysis.csv` — Right flairs further from discourse center (d = 1.02, p = 0.004)

11. **Monthly style features** (for time series and AI distance):
    ```
    python compute_style_distance_timeseries.py
    ```
    - Output: `data/monthly_style_features.csv` (168 rows = 84 months × 2 ideologies)

12. **AI centroid distance** (HC3 ChatGPT baseline):
    ```
    python compute_ai_distance.py
    ```
    - Requires: HC3 dataset downloaded from HuggingFace
    - Output: `data/monthly_style_distance_ai.csv`, distance-to-AI time series

13. **Feature-level mechanism** (directional consistency):
    ```
    python compute_mechanism_features.py
    ```
    - Result: 7/8 features move toward AI (binomial p = 0.035), but 6/8 are pre-trend continuations

14. **Information entropy (full corpus)**:
    ```
    python compute_entropy_full.py
    ```
    - Output: `data/monthly_entropy_full.csv` (streaming aggregation over all 6,056,593 comments)
    - Also outputs: `Paper/figures/entropy_mechanism_full.pdf` (Figure 4)
    - Key results: Right word entropy SD ↓ (d = −2.58), Left ↓ (d = −1.39); char entropy SD gap narrows (p = 0.050)
    - Runtime: ~4 min (CPU, 500K-row chunks)
    - Note: `compute_entropy.py` (stratified sampling, n=2000/cell) is retained for reference

### Phase 5: Compile Paper

```powershell
cd Paper
.\compile.ps1 -Document "AI_Induced_Homogenization_Reddit"
```

LaTeX compilation: pdflatex → biber → pdflatex × 2. Output: `AI_Induced_Homogenization_Reddit.pdf` (29 pages).

---

## Data Files Summary

| File | Rows | Description |
|------|------|-------------|
| `reddit_comments_deberta_filtered.csv` | ~6M | Main dataset: body, created_utc, ideology, flair, subreddit |
| `deberta_monthly_metrics.csv` | ~340 | Monthly within-group cosine similarity |
| `deberta_cross_ideo_metrics.csv` | ~170 | Monthly cross-ideology similarity |
| `daily_deberta_ideology.csv` | ~5000 | Daily ideology-level similarity |
| `daily_deberta_cross.csv` | ~2500 | Daily cross-ideology similarity |
| `daily_deberta_flair.csv` | ~100k | Daily flair-level similarity |
| `flair_style_features.csv` | ~136 | Pre-treatment writing style per flair (12 features) |
| `flair_distance_analysis.csv` | 35 | Flair distances to discourse center |
| `monthly_style_features.csv` | 168 | Monthly style features (8 rate-based) |
| `monthly_style_distance_ai.csv` | 168 | Monthly distance to AI centroid |
| `monthly_entropy.csv` | 168 | Monthly Shannon entropy (char + word, mean + SD) — stratified sample version |
| `monthly_entropy_full.csv` | 168 | Monthly Shannon entropy — full corpus (all 6,056,593 comments) |

---

## Hardware & Timing Notes

- DeBERTa embedding computation (6M comments): requires GPU; ~hours
- Monthly style features (`compute_style_distance_timeseries.py`): ~8 min (CPU, vectorized)
- Entropy analysis (`compute_entropy.py`): ~5 min (stratified sampling, 2000/group)
- Full-corpus entropy (`compute_entropy_full.py`): ~4 min (streaming 500K-row chunks, CPU)
- All other scripts: < 2 min each
