"""
Daily DeBERTa Statistical Analysis
===================================
ITS, DiD, parallel trends, multi-event tests on daily similarity metrics.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

OUTPUT_DIR = r"E:\论文\Reddit AI"
DATA_DIR = os.path.join(OUTPUT_DIR, 'data')

# ============================================================
# Load data
# ============================================================
df_ideo = pd.read_csv(os.path.join(DATA_DIR, 'daily_deberta_ideology.csv'))
df_cross = pd.read_csv(os.path.join(DATA_DIR, 'daily_deberta_cross.csv'))
df_flair = pd.read_csv(os.path.join(DATA_DIR, 'daily_deberta_flair.csv'))
df_fw = pd.read_csv(os.path.join(DATA_DIR, 'daily_deberta_flair_weighted.csv'))

for d in [df_ideo, df_cross, df_flair, df_fw]:
    d['date'] = pd.to_datetime(d['date'])

# Event dates
CHATGPT = pd.Timestamp('2022-11-30')
GPT4 = pd.Timestamp('2023-03-14')
DOBBS = pd.Timestamp('2022-06-24')

# ============================================================
# 1. Parallel Trends (pre-treatment linear trend comparison)
# ============================================================
print("=" * 70)
print("1. PARALLEL TRENDS TEST (pre-ChatGPT)")
print("=" * 70)

for ideology in ['Left', 'Right']:
    sub = df_ideo[(df_ideo['ideology'] == ideology) & (df_ideo['date'] < CHATGPT)].copy()
    sub['t'] = (sub['date'] - sub['date'].min()).dt.days
    slope, intercept, r, p, se = stats.linregress(sub['t'], sub['mean_sim'])
    print(f"\n  {ideology}: slope={slope:.2e}, p={p:.4f}, r²={r**2:.4f}, n={len(sub)}")

# Formal difference test
pre = df_ideo[df_ideo['date'] < CHATGPT].copy()
pre['t'] = (pre['date'] - pre['date'].min()).dt.days
pre['right'] = (pre['ideology'] == 'Right').astype(int)
pre['right_t'] = pre['right'] * pre['t']
X = sm.add_constant(pre[['t', 'right', 'right_t']])
model = sm.OLS(pre['mean_sim'], X).fit(cov_type='HC1')
print(f"\n  Interaction (right × t): coef={model.params['right_t']:.2e}, "
      f"p={model.pvalues['right_t']:.4f}")
print(f"  → {'Parallel trends hold' if model.pvalues['right_t'] > 0.05 else 'WARNING: trends differ'}")

# ============================================================
# 2. Interrupted Time Series (ITS) at ChatGPT release
# ============================================================
print(f"\n{'=' * 70}")
print("2. INTERRUPTED TIME SERIES (ITS)")
print("=" * 70)

def run_its(series_df, y_col, label):
    """Run ITS regression: y = a + b*t + c*post + d*t_post"""
    d = series_df.copy()
    d['t'] = (d['date'] - d['date'].min()).dt.days
    cutoff_t = (CHATGPT - d['date'].min()).days
    d['post'] = (d['t'] >= cutoff_t).astype(int)
    d['t_post'] = d['post'] * (d['t'] - cutoff_t)
    X = sm.add_constant(d[['t', 'post', 't_post']])
    model = sm.OLS(d[y_col], X).fit(cov_type='HC1')
    print(f"\n  {label}:")
    print(f"    Pre-trend:    {model.params['t']:.2e} (p={model.pvalues['t']:.4f})")
    print(f"    Level shift:  {model.params['post']:.4f} (p={model.pvalues['post']:.4f})")
    print(f"    Slope change: {model.params['t_post']:.2e} (p={model.pvalues['t_post']:.4f})")
    return model

# Within-ideology ITS
for ideology in ['Left', 'Right']:
    sub = df_ideo[df_ideo['ideology'] == ideology].copy()
    run_its(sub, 'mean_sim', f'Within-{ideology}')

# Cross-ideology ITS
run_its(df_cross.copy(), 'cross_sim_LR', 'Cross-ideology (L-R)')

# Flair-weighted ITS
for ideology in ['Left', 'Right']:
    sub = df_fw[df_fw['ideology'] == ideology].copy()
    run_its(sub, 'flair_weighted_mean_sim', f'Flair-weighted {ideology}')

# ============================================================
# 3. DiD: Right vs Left, treatment = ChatGPT
# ============================================================
print(f"\n{'=' * 70}")
print("3. DIFFERENCE-IN-DIFFERENCES (DiD)")
print("=" * 70)

did_data = df_ideo.copy()
did_data['t'] = (did_data['date'] - did_data['date'].min()).dt.days
cutoff_t = (CHATGPT - did_data['date'].min()).days
did_data['right'] = (did_data['ideology'] == 'Right').astype(int)
did_data['post'] = (did_data['t'] >= cutoff_t).astype(int)
did_data['right_x_post'] = did_data['right'] * did_data['post']

X = sm.add_constant(did_data[['t', 'right', 'post', 'right_x_post']])
model = sm.OLS(did_data['mean_sim'], X).fit(cov_type='HC1')
print(f"\n  Right×Post (DiD): coef={model.params['right_x_post']:.4f}, "
      f"p={model.pvalues['right_x_post']:.4f}")
print(f"  Post:             coef={model.params['post']:.4f}, p={model.pvalues['post']:.4f}")
print(f"  Right:            coef={model.params['right']:.4f}, p={model.pvalues['right']:.4f}")

# Also with flair-weighted metric
fw_did = df_fw.copy()
fw_did['t'] = (fw_did['date'] - fw_did['date'].min()).dt.days
cutoff_t_fw = (CHATGPT - fw_did['date'].min()).days
fw_did['right'] = (fw_did['ideology'] == 'Right').astype(int)
fw_did['post'] = (fw_did['t'] >= cutoff_t_fw).astype(int)
fw_did['right_x_post'] = fw_did['right'] * fw_did['post']

X_fw = sm.add_constant(fw_did[['t', 'right', 'post', 'right_x_post']])
model_fw = sm.OLS(fw_did['flair_weighted_mean_sim'], X_fw).fit(cov_type='HC1')
print(f"\n  Flair-Weighted DiD:")
print(f"  Right×Post (DiD): coef={model_fw.params['right_x_post']:.4f}, "
      f"p={model_fw.pvalues['right_x_post']:.4f}")

# ============================================================
# 4. Multi-Event Analysis (window-based pre/post comparison)
# ============================================================
print(f"\n{'=' * 70}")
print("4. MULTI-EVENT ANALYSIS (90-day windows)")
print("=" * 70)

events = {'ChatGPT': CHATGPT, 'GPT-4': GPT4, 'Dobbs': DOBBS}
WINDOW_DAYS = 90

for event_name, event_date in events.items():
    print(f"\n  --- {event_name} ({event_date.strftime('%Y-%m-%d')}) ---")
    for ideology in ['Left', 'Right']:
        sub = df_ideo[df_ideo['ideology'] == ideology].copy()
        pre = sub[(sub['date'] >= event_date - pd.Timedelta(days=WINDOW_DAYS))
                  & (sub['date'] < event_date)]['mean_sim']
        post = sub[(sub['date'] >= event_date)
                   & (sub['date'] < event_date + pd.Timedelta(days=WINDOW_DAYS))]['mean_sim']
        if len(pre) > 5 and len(post) > 5:
            t_stat, p_val = stats.ttest_ind(pre, post)
            delta = post.mean() - pre.mean()
            print(f"    {ideology}: pre={pre.mean():.4f}, post={post.mean():.4f}, "
                  f"Δ={delta:.4f}, t={t_stat:.2f}, p={p_val:.4f}")

    # Cross-ideology
    pre_c = df_cross[(df_cross['date'] >= event_date - pd.Timedelta(days=WINDOW_DAYS))
                     & (df_cross['date'] < event_date)]['cross_sim_LR']
    post_c = df_cross[(df_cross['date'] >= event_date)
                      & (df_cross['date'] < event_date + pd.Timedelta(days=WINDOW_DAYS))]['cross_sim_LR']
    if len(pre_c) > 5 and len(post_c) > 5:
        t_stat, p_val = stats.ttest_ind(pre_c, post_c)
        delta = post_c.mean() - pre_c.mean()
        print(f"    Cross: pre={pre_c.mean():.4f}, post={post_c.mean():.4f}, "
              f"Δ={delta:.4f}, t={t_stat:.2f}, p={p_val:.4f}")

# ============================================================
# 5. Effect Size Summary (Cohen's d)
# ============================================================
print(f"\n{'=' * 70}")
print("5. EFFECT SIZE SUMMARY (Cohen's d)")
print("=" * 70)

print(f"\n  {'Group':<25} {'Pre':>8} {'Post':>8} {'Delta':>8} {'p-value':>10} {'Cohen d':>8}")
print("  " + "-" * 67)

for ideology in ['Left', 'Right']:
    sub = df_ideo[df_ideo['ideology'] == ideology]
    pre = sub[sub['date'] < CHATGPT]['mean_sim']
    post = sub[sub['date'] >= CHATGPT]['mean_sim']
    delta = post.mean() - pre.mean()
    t_stat, p_val = stats.ttest_ind(pre, post)
    pooled_std = np.sqrt((pre.std()**2 + post.std()**2) / 2)
    d = delta / pooled_std if pooled_std > 0 else 0
    print(f"  Within-{ideology:<20} {pre.mean():8.4f} {post.mean():8.4f} "
          f"{delta:8.4f} {p_val:10.4f} {d:8.3f}")

# Cross-ideology
pre_c = df_cross[df_cross['date'] < CHATGPT]['cross_sim_LR']
post_c = df_cross[df_cross['date'] >= CHATGPT]['cross_sim_LR']
delta_c = post_c.mean() - pre_c.mean()
t_c, p_c = stats.ttest_ind(pre_c, post_c)
pooled_c = np.sqrt((pre_c.std()**2 + post_c.std()**2) / 2)
d_c = delta_c / pooled_c if pooled_c > 0 else 0
print(f"  {'Cross-ideology L-R':<25} {pre_c.mean():8.4f} {post_c.mean():8.4f} "
      f"{delta_c:8.4f} {p_c:10.4f} {d_c:8.3f}")

# Flair-weighted
for ideology in ['Left', 'Right']:
    sub = df_fw[df_fw['ideology'] == ideology]
    pre = sub[sub['date'] < CHATGPT]['flair_weighted_mean_sim']
    post = sub[sub['date'] >= CHATGPT]['flair_weighted_mean_sim']
    delta = post.mean() - pre.mean()
    t_stat, p_val = stats.ttest_ind(pre, post)
    pooled_std = np.sqrt((pre.std()**2 + post.std()**2) / 2)
    d = delta / pooled_std if pooled_std > 0 else 0
    print(f"  FlairWt-{ideology:<20} {pre.mean():8.4f} {post.mean():8.4f} "
          f"{delta:8.4f} {p_val:10.4f} {d:8.3f}")

# ============================================================
# 6. Top Flair Analysis
# ============================================================
print(f"\n{'=' * 70}")
print("6. TOP FLAIR PRE/POST COMPARISON")
print("=" * 70)

# Top flairs by coverage
flair_days = df_flair.groupby('flair')['date'].nunique().sort_values(ascending=False)
top_flairs = flair_days.head(15).index.tolist()

print(f"\n  {'Flair':<30} {'Ideo':>5} {'Pre':>8} {'Post':>8} {'Delta':>8} {'p':>8}")
print("  " + "-" * 67)

for flair in top_flairs:
    sub = df_flair[df_flair['flair'] == flair]
    ideo = sub['ideology'].iloc[0]
    pre = sub[sub['date'] < CHATGPT]['mean_sim']
    post = sub[sub['date'] >= CHATGPT]['mean_sim']
    if len(pre) > 30 and len(post) > 30:
        delta = post.mean() - pre.mean()
        _, p_val = stats.ttest_ind(pre, post)
        print(f"  {flair:<30} {ideo:>5} {pre.mean():8.4f} {post.mean():8.4f} "
              f"{delta:8.4f} {p_val:8.4f}")

print(f"\n{'=' * 70}")
print("DAILY ANALYSIS COMPLETE")
print("=" * 70)
