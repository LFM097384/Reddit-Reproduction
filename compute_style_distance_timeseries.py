"""
Compute monthly style-distance time series for Left vs Right ideology groups.

For each month, compute the 12 writing-style features for Left and Right groups,
then measure each group's distance to a FIXED pre-treatment centroid.
This shows whether Right flairs converge toward the style center after ChatGPT.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
import re, warnings, os
warnings.filterwarnings('ignore')

OUT_DIR = 'data'
FIG_DIR = 'Paper/figures'
os.makedirs(FIG_DIR, exist_ok=True)

CHATGPT_DATE = '2022-12-01'

# ─── 1. Fully vectorized style features per chunk ──────────────────────

# Only features computable with pure str-accessor (no per-row Python loop)
STYLE_COLS = [
    'text_len', 'n_words', 'words_per_sentence',
    'excl_per_comment', 'quest_per_comment', 'period_per_comment',
    'comma_per_comment', 'frac_questions',
    'upper_ratio', 'mean_word_length',
]


def compute_features_vectorized(df):
    """Compute style features using ONLY vectorized pandas str operations."""
    body = df['body'].fillna('')
    valid = body.str.len() >= 20
    b = body[valid]

    text_len = b.str.len()
    # n_words via counting spaces + 1
    n_spaces = b.str.count(' ')
    n_words = (n_spaces + 1).clip(lower=1)

    # Sentence count
    n_sentences = b.str.count(r'[.!?]+').clip(lower=1)
    words_per_sentence = n_words / n_sentences

    # Punctuation
    excl = b.str.count('!')
    quest = b.str.count(r'\?')
    period = b.str.count(r'\.')
    comma = b.str.count(',')

    # Question-sentence fraction (approximate)
    frac_questions = quest / n_sentences

    # Upper ratio
    total_alpha = b.str.count(r'[a-zA-Z]').clip(lower=1)
    total_upper = b.str.count(r'[A-Z]')
    upper_ratio = total_upper / total_alpha

    # Mean word length ≈ (text_len - n_spaces) / n_words
    char_in_words = text_len - n_spaces
    mean_word_length = char_in_words / n_words

    feat = pd.DataFrame({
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
        'year_month': df.loc[valid, 'year_month'].values,
        'ideology': df.loc[valid, 'ideology'].values,
    })
    return feat


CHUNK_SIZE = 500_000
monthly_aggs = []
chunk_idx = 0

print("Computing monthly style features from 6M comments (fully vectorized)...")
for chunk in pd.read_csv(f'{OUT_DIR}/reddit_comments_deberta_filtered.csv',
                         usecols=['body', 'year_month', 'ideology'],
                         chunksize=CHUNK_SIZE):
    chunk_idx += 1
    feat = compute_features_vectorized(chunk)
    agg = feat.groupby(['year_month', 'ideology'])[STYLE_COLS].agg(['mean', 'count'])
    agg.columns = ['_'.join(col) for col in agg.columns]
    agg = agg.reset_index()
    monthly_aggs.append(agg)
    print(f"  Chunk {chunk_idx}: {len(chunk):,} rows → {len(feat):,} valid")

print("\nCombining chunks...")
all_aggs = pd.concat(monthly_aggs, ignore_index=True)

final_rows = []
for (ym, ideo), grp in all_aggs.groupby(['year_month', 'ideology']):
    row = {'year_month': ym, 'ideology': ideo}
    count_col = f'{STYLE_COLS[0]}_count'
    total_n = grp[count_col].sum()
    row['n_comments'] = total_n
    for col in STYLE_COLS:
        mean_col = f'{col}_mean'
        cnt_col = f'{col}_count'
        row[col] = (grp[mean_col] * grp[cnt_col]).sum() / grp[cnt_col].sum()
    final_rows.append(row)

monthly = pd.DataFrame(final_rows)
monthly['date'] = pd.to_datetime(monthly['year_month'] + '-01')
monthly = monthly.sort_values(['ideology', 'date']).reset_index(drop=True)

print(f"Monthly data: {len(monthly)} rows ({monthly['year_month'].nunique()} months × 2 ideologies)")

# Save intermediate
monthly.to_csv(f'{OUT_DIR}/monthly_style_features.csv', index=False)
print(f"Saved to {OUT_DIR}/monthly_style_features.csv")

# ─── 2. Compute distance to fixed pre-treatment centroid ───────────────

pre = monthly[monthly['date'] < CHATGPT_DATE]
print(f"\nPre-treatment period: {pre['date'].min()} to {pre['date'].max()}")
print(f"Pre-treatment months: {pre['year_month'].nunique()}")

# Compute pre-treatment grand centroid (across both ideologies, all months)
# Weight by n_comments for proper representation
pre_features = pre[STYLE_COLS].values
pre_weights = pre['n_comments'].values
grand_centroid = np.average(pre_features, axis=0, weights=pre_weights)
print(f"Grand centroid computed from {pre_weights.sum():,.0f} weighted observations")

# Also compute Left centroid (proxy for AI-implied center)
pre_left = pre[pre['ideology'] == 'Left']
left_centroid = np.average(pre_left[STYLE_COLS].values, axis=0, weights=pre_left['n_comments'].values)

# Standardize using pre-treatment statistics
scaler = StandardScaler()
scaler.fit(pre[STYLE_COLS].values)

# Transform ALL months
monthly_std = scaler.transform(monthly[STYLE_COLS].values)
grand_centroid_std = scaler.transform(grand_centroid.reshape(1, -1))[0]
left_centroid_std = scaler.transform(left_centroid.reshape(1, -1))[0]

# Compute distance for each row
monthly['dist_to_grand'] = np.sqrt(((monthly_std - grand_centroid_std) ** 2).sum(axis=1))
monthly['dist_to_left'] = np.sqrt(((monthly_std - left_centroid_std) ** 2).sum(axis=1))

# Save
monthly.to_csv(f'{OUT_DIR}/monthly_style_distance_ts.csv', index=False)

# ─── 3. Plot time series ──────────────────────────────────────────────

print("\n=== Distance Time Series ===")
for ideo in ['Left', 'Right']:
    sub = monthly[monthly['ideology'] == ideo].sort_values('date')
    pre_sub = sub[sub['date'] < CHATGPT_DATE]
    post_sub = sub[sub['date'] >= CHATGPT_DATE]
    print(f"  {ideo}: pre mean dist_to_left = {pre_sub['dist_to_left'].mean():.3f}, "
          f"post mean = {post_sub['dist_to_left'].mean():.3f}, "
          f"Δ = {post_sub['dist_to_left'].mean() - pre_sub['dist_to_left'].mean():.3f}")

# --- Figure: Distance to Left centroid over time ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

chatgpt_date = pd.Timestamp(CHATGPT_DATE)

for ax_idx, (dist_col, title, ylabel) in enumerate([
    ('dist_to_left', 'Distance to Left-Wing Style Centroid', 'Euclidean distance (standardized)'),
    ('dist_to_grand', 'Distance to Grand Style Centroid', 'Euclidean distance (standardized)'),
]):
    ax = axes[ax_idx]
    for ideo, color, ls in [('Left', '#2166ac', '-'), ('Right', '#b2182b', '-')]:
        sub = monthly[monthly['ideology'] == ideo].sort_values('date')
        ax.plot(sub['date'], sub[dist_col], color=color, linewidth=1.5,
                label=ideo, alpha=0.85)
        # Add 3-month moving average
        sub_ma = sub[dist_col].rolling(3, center=True).mean()
        ax.plot(sub['date'], sub_ma, color=color, linewidth=2.5, alpha=0.4)

    ax.axvline(chatgpt_date, color='black', linewidth=1.2, linestyle='--', alpha=0.7)
    ax.text(chatgpt_date + pd.Timedelta(days=15), ax.get_ylim()[1] * 0.95,
            'ChatGPT', fontsize=8, ha='left', va='top', style='italic')
    ax.set_xlabel('Date', fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9, loc='best')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.tick_params(labelsize=8, axis='x', rotation=45)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/style_distance_timeseries.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/style_distance_timeseries.png', dpi=150, bbox_inches='tight')
print(f"\nTime series plot saved to {FIG_DIR}/style_distance_timeseries.pdf")

# --- Figure 2: Gap between Right and Left distance (single panel, cleaner) ---
fig, ax = plt.subplots(figsize=(8, 5))

left_ts = monthly[monthly['ideology'] == 'Left'].sort_values('date').set_index('date')
right_ts = monthly[monthly['ideology'] == 'Right'].sort_values('date').set_index('date')

# Align on common dates
common_dates = left_ts.index.intersection(right_ts.index)
gap = right_ts.loc[common_dates, 'dist_to_left'] - left_ts.loc[common_dates, 'dist_to_left']
gap_ma = gap.rolling(3, center=True).mean()

ax.plot(gap.index, gap, color='#7f7f7f', linewidth=1, alpha=0.5, label='Monthly gap')
ax.plot(gap_ma.index, gap_ma, color='#333333', linewidth=2.5, label='3-month MA')
ax.axvline(chatgpt_date, color='red', linewidth=1.5, linestyle='--', alpha=0.7)
ax.text(chatgpt_date + pd.Timedelta(days=20), ax.get_ylim()[1] * 0.9,
        'ChatGPT\nlaunch', fontsize=9, ha='left', va='top', color='red', style='italic')
ax.axhline(0, color='grey', linewidth=0.5, linestyle=':')
ax.set_xlabel('Date', fontsize=11)
ax.set_ylabel('Right−Left style distance gap', fontsize=11)
ax.set_title('Gap in Stylistic Distance from Discourse Center\n(Right minus Left)', fontsize=11)
ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.tick_params(labelsize=9, axis='x', rotation=45)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/style_distance_gap.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/style_distance_gap.png', dpi=150, bbox_inches='tight')
print(f"Gap plot saved to {FIG_DIR}/style_distance_gap.pdf")

# --- Statistical test: pre vs post gap ---
pre_gap = gap[gap.index < chatgpt_date]
post_gap = gap[gap.index >= chatgpt_date]
from scipy import stats
t_gap, p_gap = stats.ttest_ind(post_gap, pre_gap)
d_gap = (post_gap.mean() - pre_gap.mean()) / np.sqrt(
    (post_gap.var() * (len(post_gap)-1) + pre_gap.var() * (len(pre_gap)-1)) /
    (len(post_gap) + len(pre_gap) - 2))
print(f"\nGap test (Right-Left distance):")
print(f"  Pre-treatment mean gap: {pre_gap.mean():.4f} ± {pre_gap.std():.4f}")
print(f"  Post-treatment mean gap: {post_gap.mean():.4f} ± {post_gap.std():.4f}")
print(f"  Δ gap = {post_gap.mean() - pre_gap.mean():.4f}")
print(f"  t = {t_gap:.3f}, p = {p_gap:.4f}, Cohen's d = {d_gap:.3f}")

# Also test each ideology's distance change separately
for ideo in ['Left', 'Right']:
    sub = monthly[monthly['ideology'] == ideo].sort_values('date')
    pre_d = sub.loc[sub['date'] < chatgpt_date, 'dist_to_left']
    post_d = sub.loc[sub['date'] >= chatgpt_date, 'dist_to_left']
    t_i, p_i = stats.ttest_ind(post_d, pre_d)
    print(f"  {ideo}: pre = {pre_d.mean():.4f}, post = {post_d.mean():.4f}, "
          f"Δ = {post_d.mean() - pre_d.mean():.4f}, t = {t_i:.3f}, p = {p_i:.4f}")

plt.close('all')
print("\nDone!")
