"""
Information Entropy Analysis — FULL DATA (no sampling).
Compute per-comment char/word entropy for ALL 6M comments, aggregate monthly.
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
import time

OUT_DIR = 'data'
FIG_DIR = 'Paper/figures'
DATA_PATH = 'data/reddit_comments_deberta_filtered.csv'
HC3_PATH = r'F:\huggingface_cache\hub\datasets--Hello-SimpleAI--HC3\snapshots\4d0ff18143b5a7e1b1e79beb540c04549d1e59d3\all.jsonl'
CHATGPT_DATE = '2022-12-01'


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

# ─── 2. Full-data streaming aggregation ───────────────────────────────

print(f"\nComputing entropy on FULL dataset (streaming aggregation)...")
t0 = time.time()

# Accumulate running statistics per (year_month, ideology)
# We use Welford's online algorithm for mean and variance
group_stats = {}  # key: (ym, ideo) -> {n, char_mean, char_m2, word_mean, word_m2}

total_rows = 0
for chunk_i, chunk in enumerate(pd.read_csv(DATA_PATH, usecols=['body', 'created_utc', 'ideology'],
                                              chunksize=500_000)):
    chunk = chunk.dropna(subset=['body', 'ideology'])
    chunk['body'] = chunk['body'].astype(str)
    chunk = chunk[chunk['body'].str.len() >= 10]
    chunk['date'] = pd.to_datetime(chunk['created_utc'], unit='s', errors='coerce')
    chunk = chunk.dropna(subset=['date'])
    chunk['year_month'] = chunk['date'].dt.to_period('M').astype(str)

    # Vectorized entropy computation per chunk
    chunk['c_ent'] = chunk['body'].apply(char_entropy)
    chunk['w_ent'] = chunk['body'].apply(word_entropy)

    for (ym, ideo), grp in chunk.groupby(['year_month', 'ideology']):
        key = (ym, ideo)
        c_vals = grp['c_ent'].dropna().values
        w_vals = grp['w_ent'].dropna().values

        if key not in group_stats:
            group_stats[key] = {
                'n_total': 0,
                'n_char': 0, 'char_sum': 0.0, 'char_sq_sum': 0.0,
                'n_word': 0, 'word_sum': 0.0, 'word_sq_sum': 0.0,
            }

        s = group_stats[key]
        s['n_total'] += len(grp)
        if len(c_vals) > 0:
            s['n_char'] += len(c_vals)
            s['char_sum'] += c_vals.sum()
            s['char_sq_sum'] += (c_vals ** 2).sum()
        if len(w_vals) > 0:
            s['n_word'] += len(w_vals)
            s['word_sum'] += w_vals.sum()
            s['word_sq_sum'] += (w_vals ** 2).sum()

    total_rows += len(chunk)
    elapsed = time.time() - t0
    print(f"  Chunk {chunk_i}: {len(chunk)} rows (total: {total_rows:,}), "
          f"groups: {len(group_stats)}, elapsed: {elapsed:.0f}s")

# Convert to DataFrame
records = []
for (ym, ideo), s in sorted(group_stats.items()):
    char_mean = s['char_sum'] / s['n_char'] if s['n_char'] > 0 else np.nan
    char_var = (s['char_sq_sum'] / s['n_char'] - char_mean**2) if s['n_char'] > 1 else np.nan
    char_std = np.sqrt(max(char_var, 0)) if not np.isnan(char_var) else np.nan

    word_mean = s['word_sum'] / s['n_word'] if s['n_word'] > 0 else np.nan
    word_var = (s['word_sq_sum'] / s['n_word'] - word_mean**2) if s['n_word'] > 1 else np.nan
    word_std = np.sqrt(max(word_var, 0)) if not np.isnan(word_var) else np.nan

    records.append({
        'year_month': ym,
        'ideology': ideo,
        'n_comments': s['n_total'],
        'n_char_valid': s['n_char'],
        'n_word_valid': s['n_word'],
        'char_ent_mean': char_mean,
        'char_ent_std': char_std,
        'word_ent_mean': word_mean,
        'word_ent_std': word_std,
    })

monthly = pd.DataFrame(records)
monthly['date'] = pd.to_datetime(monthly['year_month'] + '-01')
monthly = monthly.sort_values(['date', 'ideology']).reset_index(drop=True)
monthly.to_csv(f'{OUT_DIR}/monthly_entropy_full.csv', index=False)
print(f"\nSaved: {monthly.shape}, total comments processed: {total_rows:,}")
print(f"Total time: {time.time() - t0:.0f}s")

# ─── 3. Publication figure (same layout as sampled version) ───────────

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

plt.suptitle('Information Entropy: Reddit Left/Right vs ChatGPT Baseline (Full Data)', fontsize=13)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/entropy_timeseries_full.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/entropy_timeseries_full.png', dpi=150, bbox_inches='tight')
print(f"\nSaved: {FIG_DIR}/entropy_timeseries_full.pdf")
plt.close('all')

# ─── 4. Publication main figure (2-panel for paper) ───────────────────

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# (a) Word entropy SD — the key mechanism signature
for ideo, color, marker, label in [('Left', '#2166ac', 'o', 'Left'), ('Right', '#b2182b', 's', 'Right')]:
    sub = monthly[monthly['ideology'] == ideo].sort_values('date')
    ax1.plot(sub['date'], sub['word_ent_std'], color=color, marker=marker,
             markersize=3, linewidth=1.2, alpha=0.7, label=label)

    # ITS fitted
    sub2 = sub.copy()
    sub2['t'] = np.arange(len(sub2))
    sub2['post'] = (sub2['date'] >= CHATGPT_DATE).astype(int)
    sub2['t_post'] = sub2['t'] * sub2['post']
    y = sub2['word_ent_std'].dropna()
    X = sm.add_constant(sub2.loc[y.index, ['t', 'post', 't_post']])
    model = sm.OLS(y, X).fit(cov_type='HC1')
    ax1.plot(sub2['date'], model.fittedvalues, color=color, linestyle='--', linewidth=1, alpha=0.5)

ax1.axvline(pd.to_datetime(CHATGPT_DATE), color='grey', linestyle='--', linewidth=1)
ax1.axhline(AI_WORD_STD, color='green', linestyle=':', linewidth=1.5, alpha=0.7,
            label=f'ChatGPT SD ({AI_WORD_STD:.3f})')
ax1.set_ylabel('Within-Month SD of Word Entropy', fontsize=11)
ax1.set_xlabel('')
ax1.set_title('(a) Word Entropy Variance', fontsize=12)
ax1.legend(fontsize=9)
ax1.grid(alpha=0.3)

# (b) |R-L| character entropy gap
left = monthly[monthly['ideology'] == 'Left'].sort_values('date').set_index('year_month')
right = monthly[monthly['ideology'] == 'Right'].sort_values('date').set_index('year_month')
common = left.index.intersection(right.index)
gap = abs(right.loc[common, 'char_ent_mean'].values - left.loc[common, 'char_ent_mean'].values)
dates = pd.to_datetime([ym + '-01' for ym in common])

ax2.plot(dates, gap, color='#4a1486', marker='D', markersize=3, linewidth=1.2, alpha=0.7)
ax2.axvline(pd.to_datetime(CHATGPT_DATE), color='grey', linestyle='--', linewidth=1)
pre_mask = dates < pd.to_datetime(CHATGPT_DATE)
ax2.axhline(gap[pre_mask].mean(), color='#4a1486', linestyle=':', alpha=0.5,
            label=f'Pre mean: {gap[pre_mask].mean():.4f}')
ax2.axhline(gap[~pre_mask].mean(), color='#4a1486', linestyle='--', alpha=0.5,
            label=f'Post mean: {gap[~pre_mask].mean():.4f}')
ax2.set_ylabel('|Right − Left| Character Entropy', fontsize=11)
ax2.set_title('(b) Cross-Ideology Entropy Gap', fontsize=12)
ax2.legend(fontsize=9)
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/entropy_mechanism_full.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/entropy_mechanism_full.png', dpi=150, bbox_inches='tight')
print(f"Saved: {FIG_DIR}/entropy_mechanism_full.pdf")
plt.close('all')

# ─── 5. ITS analysis ──────────────────────────────────────────────────

print(f"\n{'='*80}")
print("ITS ANALYSIS ON ENTROPY METRICS (FULL DATA)")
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
        print(f"  {name:20s}: level={lvl:+.5f}{s1:3s} (p={lvl_p:.4f}), "
              f"Δslope={slp:+.6f}{s2:3s} (p={slp_p:.4f})")

# ─── 6. Pre-post comparison ───────────────────────────────────────────

print(f"\n{'='*80}")
print("PRE vs POST COMPARISON (FULL DATA)")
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
        t_stat, p = stats.ttest_ind(post, pre)
        d = (post.mean() - pre.mean()) / pre.std() if pre.std() > 0 else 0
        print(f"    {ideo:6s}: pre={pre.mean():.4f}, post={post.mean():.4f}, "
              f"Δ={post.mean()-pre.mean():+.4f}, d={d:+.3f}, p={p:.4f}")

# ─── 7. Entropy convergence (|R-L| gap) ───────────────────────────────

print(f"\n{'='*80}")
print("ENTROPY CONVERGENCE: |Right - Left| Gap (FULL DATA)")
print(f"{'='*80}")

for col, label in [('char_ent_mean', 'Char Entropy Mean'),
                    ('word_ent_mean', 'Word Entropy Mean'),
                    ('char_ent_std', 'Char Entropy SD')]:
    gap = abs(right.loc[common, col].values - left.loc[common, col].values)
    pre_gap = gap[pre_mask]
    post_gap = gap[~pre_mask]
    t_stat, p = stats.ttest_ind(post_gap, pre_gap)
    print(f"  |R-L| {label:20s}: pre={pre_gap.mean():.4f}, post={post_gap.mean():.4f}, "
          f"Δ={post_gap.mean()-pre_gap.mean():+.4f}, t={t_stat:.2f}, p={p:.4f}")

print("\nDone!")
