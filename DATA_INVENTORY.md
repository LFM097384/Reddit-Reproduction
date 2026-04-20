# Reddit AI 项目数据与指标文件清单
> 最后更新: 2025-01-28 | 工作区: `E:\论文\Reddit AI`
> 所有数据文件统一存放在 `data/` 目录下

---

## 一、原始数据 (`data/原始数据/`)

| 文件 | 大小 | 行数 | 说明 |
|------|------|------|------|
| `r_AskALiberal_comments.jsonl` | 7.88 GB | 4,883,164 | r/AskALiberal 全量评论 (2017-2026) |
| `r_AskALiberal_posts.jsonl` | 0.21 GB | 77,119 | r/AskALiberal 帖子 |
| `r_AskConservatives_comments.jsonl` | 7.63 GB | 4,443,561 | r/AskConservatives 全量评论 |
| `r_AskConservatives_posts.jsonl` | 0.23 GB | 83,041 | r/AskConservatives 帖子 |
| **合计** | **~16 GB** | **~9.5M** | |

---

## 二、基座数据 (`data/`)

| 文件 | 大小 | 行数(pandas) | 主要列 | 说明 |
|------|------|-------------|--------|------|
| `reddit_comments_deberta_filtered.csv` | 2,539 MB | 6,056,593 | comment_id, subreddit, author, author_flair, ideology, body, score, created_utc, year_month | JSONL→flair→ideology映射，2019-2025，Left 3,980,450 + Right 2,076,143 |

---

## 三、月度指标 (`data/`)

| 文件 | 行数 | 列 | 说明 |
|------|------|-----|------|
| `deberta_monthly_metrics.csv` | 336 | mean_sim, std_sim, diversity, n_comments, year_month, subreddit, ideology | 84月 × (subreddit × ideology) DeBERTa v3 within-group相似度 |
| `deberta_cross_ideo_metrics.csv` | 336 | year_month, subreddit, cross_sim_LR, n_left, n_right | 月度跨意识形态相似度 |

---

## 四、日度指标 (`data/`)

> 基于6,056,593条评论，抽样1,414,519条 (每日每组最多300条)，2,557天

| 文件 | 行数 | 列 | 说明 |
|------|------|-----|------|
| `daily_deberta_ideology.csv` | 5,105 | date, ideology, mean_sim, diversity, n_original, n_sampled | 日度within-ideology相似度 (Left 2557天, Right 2548天) |
| `daily_deberta_cross.csv` | 2,548 | date, cross_sim_LR, n_left, n_right | 日度跨意识形态Left-Right相似度 |
| `daily_deberta_flair.csv` | 40,773 | date, flair, ideology, mean_sim, diversity, n_comments | 日度per-flair相似度 (136种flair) |
| `daily_deberta_flair_weighted.csv` | 5,089 | date, ideology, flair_weighted_mean_sim, n_flairs_used, n_comments_used | 日度flair加权意识形态相似度 |

## 五、核心发现摘要

### DeBERTa日度分析结果

| 指标 | Pre-ChatGPT | Post-ChatGPT | Δ | Cohen's d |
|------|------------|-------------|-----|----------|
| Within-Left | 0.9249 | 0.9229 | -0.0020 | -0.437 |
| Within-Right | 0.9260 | 0.9230 | -0.0029 | -0.467 |
| Cross L-R | 0.9250 | 0.9227 | -0.0023 | -0.560 |
| FlairWt-Left | 0.9264 | 0.9233 | -0.0031 | -0.581 |
| **FlairWt-Right** | **0.9297** | **0.9242** | **-0.0055** | **-0.714** |

### ITS结果 (日度)
- Right: Level shift = +0.0028 (p<0.001), Slope change = +5.45e-06 (p<0.001)
- Left: Level shift = -0.0003 (p=0.35, 不显著)

### DiD结果 (日度)
- Right×Post = -0.0009 (p=0.002)
- Flair-Weighted Right×Post = -0.0025 (p<0.001)

### 单flair最大变化 (Top 5)
| Flair | Ideology | Δ | p |
|-------|----------|-----|---|
| Conservative | Right | -0.0094 | <0.001 |
| Left Libertarian | Left | -0.0059 | <0.001 |
| Center Left | Left | -0.0058 | <0.001 |
| Progressive | Left | -0.0053 | <0.001 |
| Social Democracy | Left | +0.0037 | 0.003 |

---

## 六、Python脚本清单

| 脚本 | 用途 | 输出 |
|------|------|------|
| `explore_new_data.py` | JSONL数据探索与去重 | 中间分析 |
| `flair_distribution.py` | Flair覆盖率与ideology映射验证 | `data/reddit_comments_deberta_filtered.csv` |
| `deberta_discourse_analysis.py` | DeBERTa月度分析 (84月, 含checkpoint) | `data/deberta_monthly_metrics.csv`, `data/deberta_cross_ideo_metrics.csv` |
| `deberta_daily_analysis.py` | DeBERTa日度分析 (2557天, checkpoint/resume) | `data/daily_deberta_*.csv` ×4 |
| `deberta_statistical_analysis.py` | 月度统计分析 (ITS/DiD/效果量) | 控制台 |
| `deberta_daily_statistical_analysis.py` | 日度统计分析 (ITS/DiD/多事件/效果量) | 控制台 |
| `deberta_visualizations.py` | 月度可视化 (6图) | `Paper/figures/deberta_*.png/pdf` |
| `deberta_daily_visualizations.py` | 日度可视化 (8图) | `Paper/figures/deberta_daily_*.png/pdf` |
| `deberta_ideology_analysis.py` | DeBERTa按ideology汇总分析 | 中间分析 |
| `bert_deberta_comparison.py` | BERT vs DeBERTa相关性验证 | 对比图 |

---

## 七、数据处理流水线

```
data/原始数据/ (4个JSONL, ~16GB, ~9.5M条)
     │
     └── flair_distribution.py → data/reddit_comments_deberta_filtered.csv (6.05M行)
         │
         ├── deberta_discourse_analysis.py (月度, DeBERTa v3)
         │   ├── data/deberta_monthly_metrics.csv (336行)
         │   ├── data/deberta_cross_ideo_metrics.csv (336行)
         │   ├── deberta_statistical_analysis.py → ITS/DiD/效果量
         │   └── deberta_visualizations.py → 6张月度图
         │
         └── deberta_daily_analysis.py (日度, checkpoint/resume)
             ├── data/daily_deberta_ideology.csv (5,105行)
             ├── data/daily_deberta_cross.csv (2,548行)
             ├── data/daily_deberta_flair.csv (40,773行)
             ├── data/daily_deberta_flair_weighted.csv (5,089行)
             ├── deberta_daily_statistical_analysis.py → ITS/DiD/多事件/效果量
             └── deberta_daily_visualizations.py → 8张日度图
```
