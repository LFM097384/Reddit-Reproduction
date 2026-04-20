"""
Daily DeBERTa Visualizations
==============================
Time-series plots of daily embedding similarity with rolling averages,
ITS visualization, and flair-level breakdowns.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = r"E:\论文\Reddit AI"
DATA_DIR = os.path.join(OUTPUT_DIR, 'data')
FIG_DIR = os.path.join(OUTPUT_DIR, 'Paper', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# ============================================================
# Load data
# ============================================================
df_ideo = pd.read_csv(os.path.join(DATA_DIR, 'daily_deberta_ideology.csv'))
df_cross = pd.read_csv(os.path.join(DATA_DIR, 'daily_deberta_cross.csv'))
df_flair = pd.read_csv(os.path.join(DATA_DIR, 'daily_deberta_flair.csv'))
df_fw = pd.read_csv(os.path.join(DATA_DIR, 'daily_deberta_flair_weighted.csv'))

for d in [df_ideo, df_cross, df_flair, df_fw]:
    d['date'] = pd.to_datetime(d['date'])

# Events
CHATGPT = pd.Timestamp('2022-11-30')
GPT4 = pd.Timestamp('2023-03-14')
DOBBS = pd.Timestamp('2022-06-24')

# Colors
COLORS = {
    'Left': '#2166AC',
    'Right': '#B2182B',
}

# Style
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'font.family': 'serif',
    'figure.dpi': 150,
})

ROLLING_WINDOW = 30  # 30-day rolling average for daily data


def add_events(ax, ymin, ymax):
    """Add vertical event lines."""
    offset = (ymax - ymin) * 0.02
    for evt, label, ls, alpha in [
        (CHATGPT, 'ChatGPT', '--', 0.8),
        (GPT4, 'GPT-4', ':', 0.5),
        (DOBBS, 'Dobbs', '-.', 0.4),
    ]:
        ax.axvline(evt, color='gray', ls=ls, alpha=alpha, lw=1)
        ax.text(evt, ymax - offset, label, rotation=90, va='top', ha='right',
                fontsize=8, color='gray', alpha=alpha)


def save_fig(fig, name):
    for ext in ['png', 'pdf']:
        path = os.path.join(FIG_DIR, f'{name}.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# ============================================================
# Figure 1: Within-ideology daily similarity (Left & Right)
# ============================================================
print("Figure 1: Within-ideology daily similarity...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for ax, ideology in zip(axes, ['Left', 'Right']):
    sub = df_ideo[df_ideo['ideology'] == ideology].sort_values('date')
    rolling = sub['mean_sim'].rolling(ROLLING_WINDOW, center=True, min_periods=7)
    ax.scatter(sub['date'], sub['mean_sim'], s=2, alpha=0.15, color=COLORS[ideology])
    ax.plot(sub['date'], rolling.mean(), lw=2, color=COLORS[ideology], label=f'{ideology} (30d avg)')
    add_events(ax, sub['mean_sim'].min(), sub['mean_sim'].max())
    ax.set_title(f'{ideology}-wing Semantic Similarity')
    ax.set_ylabel('Mean Pairwise Cosine Similarity')
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.legend(fontsize=9)

fig.suptitle('Daily Within-Ideology Embedding Similarity (DeBERTa v3)', fontsize=14, y=1.02)
fig.tight_layout()
save_fig(fig, 'deberta_daily_within_ideology')

# ============================================================
# Figure 2: Left vs Right overlay
# ============================================================
print("Figure 2: Left vs Right overlay...")
fig, ax = plt.subplots(figsize=(12, 5))

for ideology in ['Left', 'Right']:
    sub = df_ideo[df_ideo['ideology'] == ideology].sort_values('date')
    rolling = sub['mean_sim'].rolling(ROLLING_WINDOW, center=True, min_periods=7).mean()
    ax.plot(sub['date'], rolling, lw=2, color=COLORS[ideology], label=f'{ideology} (30d avg)', alpha=0.9)

add_events(ax, df_ideo['mean_sim'].min(), df_ideo['mean_sim'].max())
ax.set_title('Left vs Right Within-Group Similarity (Daily, DeBERTa v3)')
ax.set_ylabel('Mean Pairwise Cosine Similarity')
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.legend()
fig.tight_layout()
save_fig(fig, 'deberta_daily_left_vs_right')

# ============================================================
# Figure 3: Cross-ideology similarity
# ============================================================
print("Figure 3: Cross-ideology similarity...")
fig, ax = plt.subplots(figsize=(12, 5))

sub = df_cross.sort_values('date')
rolling = sub['cross_sim_LR'].rolling(ROLLING_WINDOW, center=True, min_periods=7).mean()
ax.scatter(sub['date'], sub['cross_sim_LR'], s=2, alpha=0.15, color='#7570B3')
ax.plot(sub['date'], rolling, lw=2, color='#7570B3', label='Cross L-R (30d avg)')
add_events(ax, sub['cross_sim_LR'].min(), sub['cross_sim_LR'].max())
ax.set_title('Daily Cross-Ideology Similarity (Left vs Right, DeBERTa v3)')
ax.set_ylabel('Mean Cross-Group Cosine Similarity')
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.legend()
fig.tight_layout()
save_fig(fig, 'deberta_daily_cross_ideology')

# ============================================================
# Figure 4: Complete overview (3 panels)
# ============================================================
print("Figure 4: Complete overview...")
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

# Panel A: Within-ideology
ax = axes[0]
for ideology in ['Left', 'Right']:
    sub = df_ideo[df_ideo['ideology'] == ideology].sort_values('date')
    rolling = sub['mean_sim'].rolling(ROLLING_WINDOW, center=True, min_periods=7).mean()
    ax.plot(sub['date'], rolling, lw=2, color=COLORS[ideology], label=f'{ideology}')
add_events(ax, df_ideo['mean_sim'].min(), df_ideo['mean_sim'].max())
ax.set_ylabel('Within-Group Similarity')
ax.set_title('(A) Within-Ideology Similarity')
ax.legend(fontsize=9)

# Panel B: Cross-ideology
ax = axes[1]
sub_c = df_cross.sort_values('date')
rolling_c = sub_c['cross_sim_LR'].rolling(ROLLING_WINDOW, center=True, min_periods=7).mean()
ax.plot(sub_c['date'], rolling_c, lw=2, color='#7570B3', label='Cross L-R')
add_events(ax, sub_c['cross_sim_LR'].min(), sub_c['cross_sim_LR'].max())
ax.set_ylabel('Cross-Group Similarity')
ax.set_title('(B) Cross-Ideology Similarity')
ax.legend(fontsize=9)

# Panel C: Flair-weighted
ax = axes[2]
for ideology in ['Left', 'Right']:
    sub_fw = df_fw[df_fw['ideology'] == ideology].sort_values('date')
    rolling_fw = sub_fw['flair_weighted_mean_sim'].rolling(ROLLING_WINDOW, center=True, min_periods=7).mean()
    ax.plot(sub_fw['date'], rolling_fw, lw=2, color=COLORS[ideology], label=f'{ideology} (flair-wt)')
add_events(ax, df_fw['flair_weighted_mean_sim'].min(), df_fw['flair_weighted_mean_sim'].max())
ax.set_ylabel('Flair-Weighted Similarity')
ax.set_title('(C) Flair-Weighted Within-Ideology Similarity')
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.legend(fontsize=9)

fig.suptitle('Daily Discourse Metrics Overview (DeBERTa v3)', fontsize=14, y=1.01)
fig.tight_layout()
save_fig(fig, 'deberta_daily_overview')

# ============================================================
# Figure 5: ITS visualization (Right-wing)
# ============================================================
print("Figure 5: ITS visualization...")

for ideology in ['Left', 'Right']:
    sub = df_ideo[df_ideo['ideology'] == ideology].sort_values('date').copy()
    sub['t'] = (sub['date'] - sub['date'].min()).dt.days
    cutoff_t = (CHATGPT - sub['date'].min()).days

    sub['post'] = (sub['t'] >= cutoff_t).astype(int)
    sub['t_post'] = sub['post'] * (sub['t'] - cutoff_t)
    X = sm.add_constant(sub[['t', 'post', 't_post']])
    model = sm.OLS(sub['mean_sim'], X).fit(cov_type='HC1')

    fig, ax = plt.subplots(figsize=(12, 5.5))

    # Scatter of raw daily data
    ax.scatter(sub['date'], sub['mean_sim'], s=3, alpha=0.15, color=COLORS[ideology])

    # 30-day rolling average
    rolling = sub.set_index('date')['mean_sim'].rolling(ROLLING_WINDOW, center=True, min_periods=7).mean()
    ax.plot(rolling.index, rolling.values, lw=1.5, color=COLORS[ideology], alpha=0.6, label='30d rolling avg')

    # Pre-trend line
    pre = sub[sub['post'] == 0]
    pre_pred = model.params['const'] + model.params['t'] * pre['t']
    ax.plot(pre['date'], pre_pred, '--', lw=2, color=COLORS[ideology], alpha=0.8,
            label=f'Pre-trend (slope={model.params["t"]:.2e})')

    # Post-trend line
    post = sub[sub['post'] == 1]
    post_pred = (model.params['const'] + model.params['t'] * post['t']
                 + model.params['post'] + model.params['t_post'] * (post['t'] - cutoff_t))
    ax.plot(post['date'], post_pred, '--', lw=2, color=COLORS[ideology], alpha=0.9,
            label=f'Post-trend')

    # Counterfactual
    cf_pred = model.params['const'] + model.params['t'] * post['t']
    ax.plot(post['date'], cf_pred, ':', lw=1.5, color='gray', alpha=0.7, label='Counterfactual')
    ax.fill_between(post['date'], post_pred, cf_pred, alpha=0.1, color=COLORS[ideology])

    add_events(ax, sub['mean_sim'].min(), sub['mean_sim'].max())

    shift = model.params['post']
    p_shift = model.pvalues['post']
    ax.set_title(f'{ideology}-wing ITS: Level shift = {shift:.4f} (p={p_shift:.4f})')
    ax.set_ylabel('Mean Pairwise Cosine Similarity')
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.legend(fontsize=9, loc='lower left')
    fig.tight_layout()
    save_fig(fig, f'deberta_daily_its_{ideology.lower()}')

# ============================================================
# Figure 6: Top Flair Similarity Trends
# ============================================================
print("Figure 6: Top flair trends...")

flair_days = df_flair.groupby('flair')['date'].nunique().sort_values(ascending=False)
top_flairs = flair_days.head(8).index.tolist()

fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=True)
axes = axes.flatten()

cmap_left = plt.cm.Blues
cmap_right = plt.cm.Reds

for i, flair in enumerate(top_flairs):
    ax = axes[i]
    sub = df_flair[df_flair['flair'] == flair].sort_values('date')
    ideo = sub['ideology'].iloc[0]
    color = COLORS.get(ideo, 'gray')

    rolling = sub['mean_sim'].rolling(ROLLING_WINDOW, center=True, min_periods=7).mean()
    ax.scatter(sub['date'], sub['mean_sim'], s=1, alpha=0.1, color=color)
    ax.plot(sub['date'], rolling, lw=1.5, color=color)
    ax.axvline(CHATGPT, color='gray', ls='--', alpha=0.5, lw=0.8)
    ax.set_title(f'{flair} ({ideo})', fontsize=10)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.tick_params(labelsize=8)

fig.suptitle('Daily Similarity by Flair (Top 8, DeBERTa v3)', fontsize=14, y=1.01)
fig.tight_layout()
save_fig(fig, 'deberta_daily_top_flairs')

# ============================================================
# Figure 7: DiD visualization
# ============================================================
print("Figure 7: DiD visualization...")

fig, ax = plt.subplots(figsize=(12, 5.5))

for ideology in ['Left', 'Right']:
    sub = df_ideo[df_ideo['ideology'] == ideology].sort_values('date')
    rolling = sub['mean_sim'].rolling(ROLLING_WINDOW, center=True, min_periods=7).mean()
    ax.plot(sub['date'], rolling, lw=2, color=COLORS[ideology], label=f'{ideology} (30d avg)')

    # Pre/post means
    pre_mean = sub[sub['date'] < CHATGPT]['mean_sim'].mean()
    post_mean = sub[sub['date'] >= CHATGPT]['mean_sim'].mean()
    ax.hlines(pre_mean, sub['date'].min(), CHATGPT, colors=COLORS[ideology],
              linestyles=':', alpha=0.5, lw=1)
    ax.hlines(post_mean, CHATGPT, sub['date'].max(), colors=COLORS[ideology],
              linestyles=':', alpha=0.5, lw=1)

ax.axvline(CHATGPT, color='black', ls='--', alpha=0.7, lw=1.2)
ax.text(CHATGPT + pd.Timedelta(days=10), ax.get_ylim()[1] * 0.999,
        'ChatGPT', fontsize=9, va='top')

# Compute DiD for annotation
left_pre = df_ideo[(df_ideo['ideology'] == 'Left') & (df_ideo['date'] < CHATGPT)]['mean_sim'].mean()
left_post = df_ideo[(df_ideo['ideology'] == 'Left') & (df_ideo['date'] >= CHATGPT)]['mean_sim'].mean()
right_pre = df_ideo[(df_ideo['ideology'] == 'Right') & (df_ideo['date'] < CHATGPT)]['mean_sim'].mean()
right_post = df_ideo[(df_ideo['ideology'] == 'Right') & (df_ideo['date'] >= CHATGPT)]['mean_sim'].mean()
did_naive = (right_post - right_pre) - (left_post - left_pre)

ax.set_title(f'DiD: Right drops {did_naive:.4f} more than Left post-ChatGPT')
ax.set_ylabel('Mean Pairwise Cosine Similarity')
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.legend()
fig.tight_layout()
save_fig(fig, 'deberta_daily_did')

print("\nAll daily figures generated.")
