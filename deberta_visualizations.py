"""DeBERTa v3 Results Visualization"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'serif',
})

metrics = pd.read_csv('data/deberta_monthly_metrics.csv')
cross = pd.read_csv('data/deberta_cross_ideo_metrics.csv')
metrics['date'] = pd.to_datetime(metrics['year_month'])
cross['date'] = pd.to_datetime(cross['year_month'])

# Event dates
chatgpt = pd.Timestamp('2022-11-30')
gpt4 = pd.Timestamp('2023-03-14')
dobbs = pd.Timestamp('2022-06-24')

COLORS = {
    'Left': '#2166AC',
    'Right': '#B2182B',
    'AskALiberal': '#4393C3',
    'AskConservatives': '#D6604D',
    'Left_cross_sub': '#2166AC',
    'Right_cross_sub': '#B2182B',
}

def add_events(ax, ymin=None, ymax=None):
    if ymin is None:
        ymin, ymax = ax.get_ylim()
    ax.axvline(chatgpt, color='#333333', ls='--', lw=1.2, alpha=0.7, zorder=1)
    ax.axvline(gpt4, color='#666666', ls=':', lw=1, alpha=0.5, zorder=1)
    ax.axvline(dobbs, color='#999999', ls='-.', lw=1, alpha=0.5, zorder=1)
    offset = (ymax - ymin) * 0.02
    ax.text(chatgpt, ymax - offset, 'ChatGPT', ha='right', va='top', fontsize=8, color='#333333', rotation=90)
    ax.text(gpt4, ymax - offset, 'GPT-4', ha='right', va='top', fontsize=8, color='#666666', rotation=90)
    ax.text(dobbs, ymax - offset, 'Dobbs', ha='right', va='top', fontsize=8, color='#999999', rotation=90)


# ===================================================================
# FIGURE 1: Within-group similarity (4 panels)
# ===================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)

for i, sub in enumerate(['AskALiberal', 'AskConservatives']):
    for j, ideo in enumerate(['Left', 'Right']):
        ax = axes[i, j]
        s = metrics[(metrics['subreddit']==sub) & (metrics['ideology']==ideo)].sort_values('date')
        ax.plot(s['date'], s['mean_sim'], color=COLORS[ideo], lw=1.5, alpha=0.8)
        # Rolling average
        ax.plot(s['date'], s['mean_sim'].rolling(6, center=True, min_periods=1).mean(),
                color=COLORS[ideo], lw=2.5, alpha=1.0, label=f'{ideo} (6-mo avg)')
        add_events(ax)
        ax.set_title(f'{sub} / {ideo}')
        ax.set_ylabel('Mean Cosine Similarity')
        ax.legend(loc='lower left')
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

fig.suptitle('DeBERTa v3: Within-Group Semantic Similarity Over Time', fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig('Paper/figures/deberta_within_group_similarity.png')
plt.savefig('Paper/figures/deberta_within_group_similarity.pdf')
print('Saved: deberta_within_group_similarity')
plt.close()


# ===================================================================
# FIGURE 2: Cross-ideological similarity (2 panels)
# ===================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for i, sub in enumerate(['AskALiberal', 'AskConservatives']):
    ax = axes[i]
    s = cross[cross['subreddit']==sub].sort_values('date')
    ax.plot(s['date'], s['cross_sim_LR'], color=COLORS[sub], lw=1.5, alpha=0.6)
    ax.plot(s['date'], s['cross_sim_LR'].rolling(6, center=True, min_periods=1).mean(),
            color=COLORS[sub], lw=2.5, label=f'{sub} (6-mo avg)')
    add_events(ax)
    ax.set_title(f'{sub}: Left-Right Cross-Ideology Similarity')
    ax.set_ylabel('Cross-Ideology Cosine Similarity')
    ax.legend(loc='lower left')
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

fig.suptitle('DeBERTa v3: Cross-Ideological Semantic Convergence', fontsize=15, y=1.02)
plt.tight_layout()
plt.savefig('Paper/figures/deberta_cross_ideology_similarity.png')
plt.savefig('Paper/figures/deberta_cross_ideology_similarity.pdf')
print('Saved: deberta_cross_ideology_similarity')
plt.close()


# ===================================================================
# FIGURE 3: Cross-subreddit similarity (Left vs Right)
# ===================================================================
fig, ax = plt.subplots(figsize=(12, 5))

for label in ['Left_cross_sub', 'Right_cross_sub']:
    s = cross[cross['subreddit']==label].sort_values('date')
    display = 'Left' if 'Left' in label else 'Right'
    ax.plot(s['date'], s['cross_sim_LR'], color=COLORS[label], lw=1.2, alpha=0.5)
    ax.plot(s['date'], s['cross_sim_LR'].rolling(6, center=True, min_periods=1).mean(),
            color=COLORS[label], lw=2.5, label=f'{display} cross-subreddit (6-mo avg)')

add_events(ax)
ax.set_title('DeBERTa v3: Cross-Subreddit Same-Ideology Similarity', fontsize=14)
ax.set_ylabel('Cross-Subreddit Cosine Similarity')
ax.legend(loc='lower left')
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
plt.tight_layout()
plt.savefig('Paper/figures/deberta_cross_subreddit_similarity.png')
plt.savefig('Paper/figures/deberta_cross_subreddit_similarity.pdf')
print('Saved: deberta_cross_subreddit_similarity')
plt.close()


# ===================================================================
# FIGURE 4: AskConservatives Right vs Left (key finding)
# ===================================================================
fig, ax = plt.subplots(figsize=(12, 5.5))

for ideo in ['Right', 'Left']:
    s = metrics[(metrics['subreddit']=='AskConservatives') & (metrics['ideology']==ideo)].sort_values('date')
    ax.plot(s['date'], s['mean_sim'], color=COLORS[ideo], lw=1, alpha=0.4)
    ax.plot(s['date'], s['mean_sim'].rolling(6, center=True, min_periods=1).mean(),
            color=COLORS[ideo], lw=2.5, label=f'{ideo} (6-mo avg)')

add_events(ax)
ax.set_title('AskConservatives: Right-Wing Convergence Then Divergence (DeBERTa v3)', fontsize=13)
ax.set_ylabel('Mean Cosine Similarity')
ax.legend(loc='upper right')
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

# Annotate the key finding
ax.annotate('Right-wing similarity\ndrops sharply post-ChatGPT\n(DiD = -0.0053, p<0.001)',
            xy=(pd.Timestamp('2023-06'), 0.923), fontsize=9,
            xytext=(pd.Timestamp('2024-01'), 0.928),
            arrowprops=dict(arrowstyle='->', color='#B2182B', lw=1.5),
            color='#B2182B', ha='center')

plt.tight_layout()
plt.savefig('Paper/figures/deberta_askconservatives_key_finding.png')
plt.savefig('Paper/figures/deberta_askconservatives_key_finding.pdf')
print('Saved: deberta_askconservatives_key_finding')
plt.close()


# ===================================================================
# FIGURE 5: Combined overview (6-panel)
# ===================================================================
fig, axes = plt.subplots(3, 2, figsize=(14, 13))

# Row 1: Within-group AskConservatives (Right and Left)
for j, ideo in enumerate(['Right', 'Left']):
    ax = axes[0, j]
    s = metrics[(metrics['subreddit']=='AskConservatives') & (metrics['ideology']==ideo)].sort_values('date')
    ax.plot(s['date'], s['mean_sim'], color=COLORS[ideo], lw=1, alpha=0.4)
    ax.plot(s['date'], s['mean_sim'].rolling(6, center=True, min_periods=1).mean(),
            color=COLORS[ideo], lw=2.5)
    add_events(ax)
    ax.set_title(f'AskConservatives / {ideo}: Within-Group')
    ax.set_ylabel('Mean Cosine Sim')

# Row 1 alt: AskALiberal
for j, ideo in enumerate(['Right', 'Left']):
    ax = axes[1, j]
    s = metrics[(metrics['subreddit']=='AskALiberal') & (metrics['ideology']==ideo)].sort_values('date')
    ax.plot(s['date'], s['mean_sim'], color=COLORS[ideo], lw=1, alpha=0.4)
    ax.plot(s['date'], s['mean_sim'].rolling(6, center=True, min_periods=1).mean(),
            color=COLORS[ideo], lw=2.5)
    add_events(ax)
    ax.set_title(f'AskALiberal / {ideo}: Within-Group')
    ax.set_ylabel('Mean Cosine Sim')

# Row 3: Cross-ideology and cross-subreddit
ax = axes[2, 0]
for sub in ['AskALiberal', 'AskConservatives']:
    s = cross[cross['subreddit']==sub].sort_values('date')
    ax.plot(s['date'], s['cross_sim_LR'].rolling(6, center=True, min_periods=1).mean(),
            color=COLORS[sub], lw=2.5, label=sub)
add_events(ax)
ax.set_title('Cross-Ideology Similarity (L-R)')
ax.set_ylabel('Cross-Ideo Cosine Sim')
ax.legend(loc='lower left', fontsize=8)

ax = axes[2, 1]
for label in ['Left_cross_sub', 'Right_cross_sub']:
    s = cross[cross['subreddit']==label].sort_values('date')
    display = 'Left' if 'Left' in label else 'Right'
    ax.plot(s['date'], s['cross_sim_LR'].rolling(6, center=True, min_periods=1).mean(),
            color=COLORS[label], lw=2.5, label=f'{display}')
add_events(ax)
ax.set_title('Cross-Subreddit Same-Ideology Similarity')
ax.set_ylabel('Cross-Sub Cosine Sim')
ax.legend(loc='lower left', fontsize=8)

for ax_row in axes:
    for ax in ax_row:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

fig.suptitle('DeBERTa v3 Discourse Metrics: Complete Overview (2019-2025)', fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig('Paper/figures/deberta_complete_overview.png')
plt.savefig('Paper/figures/deberta_complete_overview.pdf')
print('Saved: deberta_complete_overview')
plt.close()


# ===================================================================
# FIGURE 6: ITS visualization for key group (AskConservatives/Right)
# ===================================================================
from scipy import stats as sp_stats

fig, ax = plt.subplots(figsize=(12, 5.5))

s = metrics[(metrics['subreddit']=='AskConservatives') & (metrics['ideology']=='Right')].sort_values('date')
all_months_sorted = sorted(metrics['year_month'].unique())
month_to_idx = {m: i for i, m in enumerate(all_months_sorted)}
chatgpt_idx = month_to_idx['2022-12']

s_t = s['date'].values
s_y = s['mean_sim'].values
t_idx = np.array([month_to_idx[m] for m in s['year_month']])

pre_mask = t_idx < chatgpt_idx
post_mask = t_idx >= chatgpt_idx

# Pre-trend line
slope_pre, intercept_pre, _, _, _ = sp_stats.linregress(t_idx[pre_mask], s_y[pre_mask])
# Post-trend line
slope_post, intercept_post, _, _, _ = sp_stats.linregress(t_idx[post_mask], s_y[post_mask])

ax.scatter(s_t, s_y, color='#B2182B', s=20, alpha=0.5, zorder=3)
ax.plot(s_t[pre_mask], intercept_pre + slope_pre * t_idx[pre_mask], 
        color='#B2182B', lw=2, ls='--', label=f'Pre-trend (slope={slope_pre:.5f})')
ax.plot(s_t[post_mask], intercept_post + slope_post * t_idx[post_mask],
        color='#67001F', lw=2, ls='--', label=f'Post-trend (slope={slope_post:.5f})')
# Counterfactual
counterfactual = intercept_pre + slope_pre * t_idx[post_mask]
ax.plot(s_t[post_mask], counterfactual, color='gray', lw=1.5, ls=':', label='Counterfactual')
ax.fill_between(s_t[post_mask], counterfactual, s_y[post_mask], alpha=0.15, color='#B2182B')

add_events(ax)
ax.set_title('ITS: AskConservatives Right-Wing — Pre vs Post ChatGPT (DeBERTa v3)', fontsize=13)
ax.set_ylabel('Mean Cosine Similarity')
ax.legend(loc='lower left')
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

plt.tight_layout()
plt.savefig('Paper/figures/deberta_its_askconservatives_right.png')
plt.savefig('Paper/figures/deberta_its_askconservatives_right.pdf')
print('Saved: deberta_its_askconservatives_right')
plt.close()

print('\nAll figures generated successfully!')
