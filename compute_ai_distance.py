"""
Compute AI centroid from HC3 ChatGPT corpus, then measure
dist(Left, AI) and dist(Right, AI) over time.

This provides a direct test of P1: Right communities are further 
from D_AI in writing style space.
"""

import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
import warnings, os
warnings.filterwarnings('ignore')

OUT_DIR = 'data'
FIG_DIR = 'Paper/figures'
HC3_PATH = r'F:\huggingface_cache\hub\datasets--Hello-SimpleAI--HC3\snapshots\4d0ff18143b5a7e1b1e79beb540c04549d1e59d3\all.jsonl'
CHATGPT_DATE = '2022-12-01'

STYLE_COLS = [
    'text_len', 'n_words', 'words_per_sentence',
    'excl_per_comment', 'quest_per_comment', 'period_per_comment',
    'comma_per_comment', 'frac_questions',
    'upper_ratio', 'mean_word_length',
]

# Rate-based features (length-invariant) for AI comparison
RATE_COLS = [
    'words_per_sentence',
    'excl_rate', 'quest_rate', 'period_rate', 'comma_rate',
    'frac_questions', 'upper_ratio', 'mean_word_length',
]


def compute_style_features_vec(texts_series):
    """Compute style features from a pandas Series of text strings."""
    b = texts_series
    text_len = b.str.len()
    n_spaces = b.str.count(' ')
    n_words = (n_spaces + 1).clip(lower=1)
    n_sentences = b.str.count(r'[.!?]+').clip(lower=1)
    words_per_sentence = n_words / n_sentences
    excl = b.str.count('!')
    quest = b.str.count(r'\?')
    period = b.str.count(r'\.')
    comma = b.str.count(',')
    frac_questions = quest / n_sentences
    total_alpha = b.str.count(r'[a-zA-Z]').clip(lower=1)
    total_upper = b.str.count(r'[A-Z]')
    upper_ratio = total_upper / total_alpha
    char_in_words = text_len - n_spaces
    mean_word_length = char_in_words / n_words

    return pd.DataFrame({
        'text_len': text_len.values,
        'n_words': n_words.values,
        'words_per_sentence': words_per_sentence.values,
        'excl_per_comment': excl.values,
        'quest_per_comment': quest.values,
        'period_per_comment': period.values,
        'comma_per_comment': comma.values,
        'frac_questions': frac_questions.values,
        'upper_ratio': upper_ratio.values,
        'mean_word_length': mean_word_length.values,
        # Rate-based features (per 100 words)
        'excl_rate': (excl / n_words * 100).values,
        'quest_rate': (quest / n_words * 100).values,
        'period_rate': (period / n_words * 100).values,
        'comma_rate': (comma / n_words * 100).values,
    })


# ─── 1. Compute AI centroid from HC3 ──────────────────────────────────

print("Loading HC3 ChatGPT corpus...")
chatgpt_texts = []
human_texts = []
with open(HC3_PATH, 'r', encoding='utf-8') as fh:
    for line in fh:
        row = json.loads(line)
        for text in row.get('chatgpt_answers', []):
            if isinstance(text, str) and len(text) >= 20:
                chatgpt_texts.append(text)
        for text in row.get('human_answers', []):
            if isinstance(text, str) and len(text) >= 20:
                human_texts.append(text)

print(f"  ChatGPT texts: {len(chatgpt_texts)}")
print(f"  Human texts: {len(human_texts)}")

# Compute features for ChatGPT texts
ai_feats = compute_style_features_vec(pd.Series(chatgpt_texts))
human_feats = compute_style_features_vec(pd.Series(human_texts))

# AI centroid (mean of ChatGPT text features) - RATE-BASED
ai_centroid_raw = ai_feats[RATE_COLS].mean().values
human_centroid_raw = human_feats[RATE_COLS].mean().values

print("\nAI vs Human style comparison (RATE-BASED means):")
for i, col in enumerate(RATE_COLS):
    print(f"  {col:25s}  AI: {ai_centroid_raw[i]:8.4f}  Human: {human_centroid_raw[i]:8.4f}")

# ─── 2. Load monthly ideology data and compute rate features ──────────

monthly = pd.read_csv(f'{OUT_DIR}/monthly_style_features.csv')
monthly['date'] = pd.to_datetime(monthly['year_month'] + '-01')
monthly = monthly.sort_values(['ideology', 'date']).reset_index(drop=True)

# Compute rate-based features from monthly means
# excl_rate = excl_per_comment / n_words * 100 (but we have means, so approximate)
# For monthly data, the means are comment-level means, so:
# excl_rate ≈ mean(excl_per_comment) / mean(n_words) * 100
monthly['excl_rate'] = monthly['excl_per_comment'] / monthly['n_words'].clip(lower=1) * 100
monthly['quest_rate'] = monthly['quest_per_comment'] / monthly['n_words'].clip(lower=1) * 100
monthly['period_rate'] = monthly['period_per_comment'] / monthly['n_words'].clip(lower=1) * 100
monthly['comma_rate'] = monthly['comma_per_comment'] / monthly['n_words'].clip(lower=1) * 100

print(f"\nMonthly data: {len(monthly)} rows")

# ─── 3. Standardize using pre-treatment Reddit data ───────────────────

pre = monthly[monthly['date'] < CHATGPT_DATE]
scaler = StandardScaler()
scaler.fit(pre[RATE_COLS].values)

# Standardize everything
monthly_std = scaler.transform(monthly[RATE_COLS].values)
ai_centroid_std = scaler.transform(ai_centroid_raw.reshape(1, -1))[0]
human_centroid_std = scaler.transform(human_centroid_raw.reshape(1, -1))[0]

# Also compute Left and Right pre-treatment centroids (standardized)
left_pre = pre[pre['ideology'] == 'Left']
right_pre = pre[pre['ideology'] == 'Right']
left_centroid_std = scaler.transform(
    np.average(left_pre[RATE_COLS].values, axis=0, weights=left_pre['n_comments'].values).reshape(1, -1)
)[0]
right_centroid_std = scaler.transform(
    np.average(right_pre[RATE_COLS].values, axis=0, weights=right_pre['n_comments'].values).reshape(1, -1)
)[0]

# ─── 4. Distances in standardized space ───────────────────────────────

# Pre-treatment distance from AI centroid
dist_left_ai = np.sqrt(((left_centroid_std - ai_centroid_std) ** 2).sum())
dist_right_ai = np.sqrt(((right_centroid_std - ai_centroid_std) ** 2).sum())
dist_human_ai = np.sqrt(((human_centroid_std - ai_centroid_std) ** 2).sum())

print(f"\n{'='*60}")
print("DISTANCE TO AI CENTROID (standardized, pre-treatment)")
print(f"{'='*60}")
print(f"  dist(Left,  AI) = {dist_left_ai:.3f}")
print(f"  dist(Right, AI) = {dist_right_ai:.3f}")
print(f"  dist(Human, AI) = {dist_human_ai:.3f}")
print(f"  Right/Left ratio = {dist_right_ai/dist_left_ai:.2f}")
print(f"  → Right is {'FURTHER' if dist_right_ai > dist_left_ai else 'CLOSER'} from AI")

# ─── 5. Monthly distance to AI centroid ───────────────────────────────

monthly['dist_to_ai'] = np.sqrt(((monthly_std - ai_centroid_std) ** 2).sum(axis=1))
monthly['dist_to_human'] = np.sqrt(((monthly_std - human_centroid_std) ** 2).sum(axis=1))

# Monthly stats
for ideo in ['Left', 'Right']:
    sub = monthly[monthly['ideology'] == ideo]
    pre_d = sub.loc[sub['date'] < CHATGPT_DATE, 'dist_to_ai']
    post_d = sub.loc[sub['date'] >= CHATGPT_DATE, 'dist_to_ai']
    t_i, p_i = stats.ttest_ind(post_d, pre_d)
    print(f"\n  {ideo} dist to AI:")
    print(f"    Pre:  {pre_d.mean():.3f} ± {pre_d.std():.3f}")
    print(f"    Post: {post_d.mean():.3f} ± {post_d.std():.3f}")
    print(f"    Δ = {post_d.mean() - pre_d.mean():.3f}, t = {t_i:.3f}, p = {p_i:.4f}")

# Gap test
left_ts = monthly[monthly['ideology'] == 'Left'].sort_values('date').set_index('date')
right_ts = monthly[monthly['ideology'] == 'Right'].sort_values('date').set_index('date')
common = left_ts.index.intersection(right_ts.index)
gap_ai = right_ts.loc[common, 'dist_to_ai'] - left_ts.loc[common, 'dist_to_ai']

pre_gap = gap_ai[gap_ai.index < CHATGPT_DATE]
post_gap = gap_ai[gap_ai.index >= CHATGPT_DATE]
t_gap, p_gap = stats.ttest_ind(post_gap, pre_gap)
d_gap = (post_gap.mean() - pre_gap.mean()) / np.sqrt(
    (post_gap.var() * (len(post_gap)-1) + pre_gap.var() * (len(pre_gap)-1)) /
    (len(post_gap) + len(pre_gap) - 2))

print(f"\n{'='*60}")
print("GAP: dist(Right,AI) - dist(Left,AI)")
print(f"{'='*60}")
print(f"  Pre-treatment gap:  {pre_gap.mean():.4f} ± {pre_gap.std():.4f}")
print(f"  Post-treatment gap: {post_gap.mean():.4f} ± {post_gap.std():.4f}")
print(f"  Δ gap = {post_gap.mean() - pre_gap.mean():.4f}")
print(f"  t = {t_gap:.3f}, p = {p_gap:.4f}, Cohen's d = {d_gap:.3f}")

# ─── 6. Plot: Distance to AI centroid over time ──────────────────────

chatgpt_dt = pd.Timestamp(CHATGPT_DATE)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left panel: Both ideologies' distance to AI
ax = axes[0]
for ideo, color in [('Left', '#2166ac'), ('Right', '#b2182b')]:
    sub = monthly[monthly['ideology'] == ideo].sort_values('date')
    ax.plot(sub['date'], sub['dist_to_ai'], color=color, linewidth=1, alpha=0.5)
    ma = sub['dist_to_ai'].rolling(3, center=True).mean()
    ax.plot(sub['date'], ma, color=color, linewidth=2.5, alpha=0.8, label=ideo)

ax.axvline(chatgpt_dt, color='black', linewidth=1.2, linestyle='--', alpha=0.7)
ax.text(chatgpt_dt + pd.Timedelta(days=20), ax.get_ylim()[1] * 0.92,
        'ChatGPT', fontsize=8, ha='left', style='italic')
ax.set_xlabel('Date', fontsize=10)
ax.set_ylabel('Distance to AI centroid (standardized)', fontsize=10)
ax.set_title('Stylistic Distance from ChatGPT Register', fontsize=11)
ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.tick_params(labelsize=8, axis='x', rotation=45)
ax.grid(axis='y', alpha=0.3)

# Right panel: Gap
ax = axes[1]
gap_ma = gap_ai.rolling(3, center=True).mean()
ax.plot(gap_ai.index, gap_ai, color='#7f7f7f', linewidth=1, alpha=0.4, label='Monthly')
ax.plot(gap_ma.index, gap_ma, color='#333333', linewidth=2.5, label='3-month MA')
ax.axvline(chatgpt_dt, color='red', linewidth=1.5, linestyle='--', alpha=0.7)
ax.axhline(0, color='grey', linewidth=0.5, linestyle=':')
ax.set_xlabel('Date', fontsize=10)
ax.set_ylabel('dist(Right, AI) − dist(Left, AI)', fontsize=10)
ax.set_title('Right−Left Gap in Distance to AI Register', fontsize=11)
ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.tick_params(labelsize=8, axis='x', rotation=45)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/distance_to_ai_timeseries.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/distance_to_ai_timeseries.png', dpi=150, bbox_inches='tight')
print(f"\nSaved: {FIG_DIR}/distance_to_ai_timeseries.pdf")

# ─── 7. Style feature comparison bar chart (RATE-BASED) ──────────────

fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(RATE_COLS))
width = 0.22

# Standardized means for each group
bars = {
    'ChatGPT': ai_centroid_std,
    'Left (pre)': left_centroid_std,
    'Right (pre)': right_centroid_std,
}
colors = {'ChatGPT': '#4daf4a', 'Left (pre)': '#2166ac', 'Right (pre)': '#b2182b'}
offsets = {'ChatGPT': -width, 'Left (pre)': 0, 'Right (pre)': width}

for label, vals in bars.items():
    ax.bar(x + offsets[label], vals, width, label=label, color=colors[label], alpha=0.75)

ax.set_xticks(x)
ax.set_xticklabels([c.replace('_rate', '/100w').replace('_', '\n') for c in RATE_COLS],
                    fontsize=7.5, rotation=0)
ax.set_ylabel('Standardized value (pre-treatment scale)', fontsize=10)
ax.set_title('Writing Style Profile (Rate-Based): ChatGPT vs Left vs Right', fontsize=11)
ax.legend(fontsize=9)
ax.axhline(0, color='grey', linewidth=0.5)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/style_profile_comparison.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/style_profile_comparison.png', dpi=150, bbox_inches='tight')
print(f"Saved: {FIG_DIR}/style_profile_comparison.pdf")

plt.close('all')

# Save full distance data
monthly.to_csv(f'{OUT_DIR}/monthly_style_distance_ai.csv', index=False)
print(f"Saved: {OUT_DIR}/monthly_style_distance_ai.csv")
print("\nDone!")
