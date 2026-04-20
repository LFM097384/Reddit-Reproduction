"""
Information Entropy Analysis — sampling approach.
Sample N comments per (month, ideology), compute per-comment entropy.
Skip aggregate char counting (too slow on 6M comments).
"""

import json
import pandas as pd
import numpy as np
from collections import Counter
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
import warnings
warnings.filterwarnings('ignore')

OUT_DIR = 'data'
FIG_DIR = 'Paper/figures'
DATA_PATH = 'data/reddit_comments_deberta_filtered.csv'
HC3_PATH = r'F:\huggingface_cache\hub\datasets--Hello-SimpleAI--HC3\snapshots\4d0ff18143b5a7e1b1e79beb540c04549d1e59d3\all.jsonl'
CHATGPT_DATE = '2022-12-01'
SAMPLE_N = 2000  # per (month, ideology) — gives tight CI


def shannon_entropy(counter):
    total = sum(counter.values())
    if total == 0:
        return 0.0
    probs = np.array(list(counter.values())) / total
    return -np.sum(probs * np.log2(probs))


def char_entropy(text):
    if not isinstance(text, str) or len(text) < 10:
        return np.nan
    return shannon_entropy(Counter(text.lower()))


def word_entropy(text):
    if not isinstance(text, str):
        return np.nan
    words = text.lower().split()
    if len(words) < 3:
        return np.nan
    return shannon_entropy(Counter(words))


# ─── 1. HC3 baseline ──────────────────────────────────────────────────

print("Loading HC3 corpus...")
chatgpt_texts, human_texts = [], []
with open(HC3_PATH, 'r', encoding='utf-8') as fh:
    for line in fh:
        row = json.loads(line)
        for t in row.get('chatgpt_answers', []):
            if isinstance(t, str) and len(t) >= 20:
                chatgpt_texts.append(t)
        for t in row.get('human_answers', []):
            if isinstance(t, str) and len(t) >= 20:
                human_texts.append(t)

np.random.seed(42)
ai_s = list(np.random.choice(chatgpt_texts, min(5000, len(chatgpt_texts)), replace=False))
hu_s = list(np.random.choice(human_texts, min(5000, len(human_texts)), replace=False))

ai_char = np.array([char_entropy(t) for t in ai_s])
hu_char = np.array([char_entropy(t) for t in hu_s])
ai_word = np.array([word_entropy(t) for t in ai_s])
hu_word = np.array([word_entropy(t) for t in hu_s])

AI_CHAR = np.nanmean(ai_char)
AI_WORD = np.nanmean(ai_word)
AI_CHAR_STD = np.nanstd(ai_char)
AI_WORD_STD = np.nanstd(ai_word)

print(f"  AI   char ent: {AI_CHAR:.4f} ± {AI_CHAR_STD:.4f}")
print(f"  Human char ent: {np.nanmean(hu_char):.4f} ± {np.nanstd(hu_char):.4f}")
print(f"  AI   word ent: {AI_WORD:.4f} ± {AI_WORD_STD:.4f}")
print(f"  Human word ent: {np.nanmean(hu_word):.4f} ± {np.nanstd(hu_word):.4f}")

# ─── 2. Stratified sampling from Reddit ───────────────────────────────

print(f"\nPhase 1: Sample comments per (month, ideology)...")
# Use in-chunk sampling (not reservoir) — each chunk provides some samples
group_texts = {}  # {(ym, ideo): list of sampled texts}
group_counts = {}  # {(ym, ideo): total count}

for chunk_i, chunk in enumerate(pd.read_csv(DATA_PATH, usecols=['body', 'created_utc', 'ideology'],
                                              chunksize=500_000)):
    chunk = chunk.dropna(subset=['body', 'ideology'])
    chunk['body'] = chunk['body'].astype(str)
    chunk = chunk[chunk['body'].str.len() >= 10]
    chunk['date'] = pd.to_datetime(chunk['created_utc'], unit='s', errors='coerce')
    chunk = chunk.dropna(subset=['date'])
    chunk['year_month'] = chunk['date'].dt.to_period('M').astype(str)

    for (ym, ideo), grp in chunk.groupby(['year_month', 'ideology']):
        key = (ym, ideo)
        if key not in group_texts:
            group_texts[key] = []
            group_counts[key] = 0
        group_counts[key] += len(grp)
        # Take proportional sample from this chunk
        n_need = SAMPLE_N - len(group_texts[key])
        if n_need > 0:
            n_take = min(n_need, len(grp))
            sampled = grp['body'].sample(n_take, random_state=42).tolist()
            group_texts[key].extend(sampled)

    print(f"  Chunk {chunk_i}: {len(chunk)} rows, groups: {len(group_texts)}")

print(f"\nPhase 2: Compute entropy on {sum(len(v) for v in group_texts.values())} sampled comments...")
records = []
for (ym, ideo), texts in sorted(group_texts.items()):
    n_total = group_counts[(ym, ideo)]

    c_ents = np.array([char_entropy(t) for t in texts])
    w_ents = np.array([word_entropy(t) for t in texts])
    c_ents = c_ents[~np.isnan(c_ents)]
    w_ents = w_ents[~np.isnan(w_ents)]

    records.append({
        'year_month': ym,
        'ideology': ideo,
        'n_comments': n_total,
        'n_sampled': len(texts),
        'char_ent_mean': np.mean(c_ents) if len(c_ents) > 0 else np.nan,
        'char_ent_std': np.std(c_ents) if len(c_ents) > 0 else np.nan,
        'char_ent_median': np.median(c_ents) if len(c_ents) > 0 else np.nan,
        'word_ent_mean': np.mean(w_ents) if len(w_ents) > 0 else np.nan,
        'word_ent_std': np.std(w_ents) if len(w_ents) > 0 else np.nan,
    })

monthly = pd.DataFrame(records)
monthly['date'] = pd.to_datetime(monthly['year_month'] + '-01')
monthly = monthly.sort_values(['date', 'ideology']).reset_index(drop=True)
monthly.to_csv(f'{OUT_DIR}/monthly_entropy.csv', index=False)
print(f"Saved: {monthly.shape}")

# ─── 3. Visualization ─────────────────────────────────────────────────

import statsmodels.api as sm

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for idx, (col, ylabel, ai_ref) in enumerate([
    ('char_ent_mean', 'Per-comment Character Entropy (mean)', AI_CHAR),
    ('word_ent_mean', 'Per-comment Word Entropy (mean)', AI_WORD),
    ('char_ent_std', 'Character Entropy SD (consistency)', AI_CHAR_STD),
    ('word_ent_std', 'Word Entropy SD (consistency)', AI_WORD_STD),
]):
    ax = axes[idx // 2, idx % 2]
    for ideo, color, marker in [('Left', '#2166ac', 'o'), ('Right', '#b2182b', 's')]:
        sub = monthly[monthly['ideology'] == ideo].sort_values('date')
        ax.plot(sub['date'], sub[col], color=color, marker=marker,
                markersize=3, linewidth=1, alpha=0.7, label=ideo)
    ax.axvline(pd.to_datetime(CHATGPT_DATE), color='grey', linestyle='--', linewidth=1, alpha=0.7)
    ax.axhline(ai_ref, color='green', linestyle=':', linewidth=1.5, alpha=0.7,
               label=f'ChatGPT ({ai_ref:.3f})')
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title(ylabel, fontsize=11)

plt.suptitle('Information Entropy: Reddit Left/Right vs ChatGPT Baseline', fontsize=13)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/entropy_timeseries.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/entropy_timeseries.png', dpi=150, bbox_inches='tight')
print(f"\nSaved: {FIG_DIR}/entropy_timeseries.pdf")
plt.close('all')

# ─── 4. ITS analysis ──────────────────────────────────────────────────

print(f"\n{'='*80}")
print("ITS ANALYSIS ON ENTROPY METRICS")
print(f"{'='*80}")

for ideo in ['Left', 'Right']:
    print(f"\n--- {ideo} ---")
    sub = monthly[monthly['ideology'] == ideo].sort_values('date').copy()
    sub['t'] = np.arange(len(sub))
    sub['post'] = (sub['date'] >= CHATGPT_DATE).astype(int)
    sub['t_post'] = sub['t'] * sub['post']

    for name, col in [('Char ent (mean)', 'char_ent_mean'),
                       ('Word ent (mean)', 'word_ent_mean'),
                       ('Char ent (SD)', 'char_ent_std'),
                       ('Word ent (SD)', 'word_ent_std')]:
        y = sub[col].dropna()
        X = sm.add_constant(sub.loc[y.index, ['t', 'post', 't_post']])
        model = sm.OLS(y, X).fit(cov_type='HC1')
        lvl = model.params.get('post', 0)
        lvl_p = model.pvalues.get('post', 1)
        slp = model.params.get('t_post', 0)
        slp_p = model.pvalues.get('t_post', 1)
        s1 = '***' if lvl_p < 0.001 else '**' if lvl_p < 0.01 else '*' if lvl_p < 0.05 else ''
        s2 = '***' if slp_p < 0.001 else '**' if slp_p < 0.01 else '*' if slp_p < 0.05 else ''
        print(f"  {name:20s}: level={lvl:+.5f}{s1:3s} (p={lvl_p:.4f}), Δslope={slp:+.6f}{s2:3s} (p={slp_p:.4f})")

# ─── 5. Pre-post comparison ───────────────────────────────────────────

print(f"\n{'='*80}")
print("PRE vs POST COMPARISON")
print(f"{'='*80}")

for name, col in [('Char ent (mean)', 'char_ent_mean'),
                   ('Char ent (SD)', 'char_ent_std'),
                   ('Word ent (mean)', 'word_ent_mean'),
                   ('Word ent (SD)', 'word_ent_std')]:
    print(f"\n  {name}:")
    for ideo in ['Left', 'Right']:
        sub = monthly[monthly['ideology'] == ideo]
        pre = sub[sub['date'] < CHATGPT_DATE][col].dropna()
        post = sub[sub['date'] >= CHATGPT_DATE][col].dropna()
        t, p = stats.ttest_ind(post, pre)
        d = (post.mean() - pre.mean()) / pre.std() if pre.std() > 0 else 0
        print(f"    {ideo:6s}: pre={pre.mean():.4f}, post={post.mean():.4f}, "
              f"Δ={post.mean()-pre.mean():+.4f}, d={d:+.3f}, p={p:.4f}")

# ─── 6. Entropy convergence (|R-L| gap) ───────────────────────────────

print(f"\n{'='*80}")
print("ENTROPY CONVERGENCE: |Right - Left| Gap")
print(f"{'='*80}")

left = monthly[monthly['ideology'] == 'Left'].sort_values('date').set_index('year_month')
right = monthly[monthly['ideology'] == 'Right'].sort_values('date').set_index('year_month')
common = left.index.intersection(right.index)

for col, label in [('char_ent_mean', 'Char Entropy Mean'),
                    ('word_ent_mean', 'Word Entropy Mean'),
                    ('char_ent_std', 'Char Entropy SD')]:
    gap = abs(right.loc[common, col].values - left.loc[common, col].values)
    dates = pd.to_datetime([ym + '-01' for ym in common])
    pre_mask = dates < pd.to_datetime(CHATGPT_DATE)
    pre_gap = gap[pre_mask]
    post_gap = gap[~pre_mask]
    t, p = stats.ttest_ind(post_gap, pre_gap)
    print(f"  |R-L| {label:20s}: pre={pre_gap.mean():.4f}, post={post_gap.mean():.4f}, "
          f"Δ={post_gap.mean()-pre_gap.mean():+.4f}, t={t:.2f}, p={p:.4f}")

print("\nDone!")
