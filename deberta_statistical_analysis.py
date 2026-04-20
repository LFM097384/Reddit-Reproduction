import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm

metrics = pd.read_csv('data/deberta_monthly_metrics.csv')
cross = pd.read_csv('data/deberta_cross_ideo_metrics.csv')

# Add time index
all_months = sorted(metrics['year_month'].unique())
month_to_idx = {m: i for i, m in enumerate(all_months)}
metrics['t'] = metrics['year_month'].map(month_to_idx)
cross['t'] = cross['year_month'].map(month_to_idx)

chatgpt_idx = month_to_idx['2022-12']
metrics['post'] = (metrics['t'] >= chatgpt_idx).astype(int)
metrics['t_post'] = metrics['post'] * (metrics['t'] - chatgpt_idx)
cross['post'] = (cross['t'] >= chatgpt_idx).astype(int)
cross['t_post'] = cross['post'] * (cross['t'] - chatgpt_idx)

print('='*70)
print('5. PARALLEL TRENDS TEST (pre-treatment slopes)')
print('='*70)

# Test if pre-treatment trends differ between groups
pre_mask = metrics['t'] < chatgpt_idx

# Individual pre-trends
for sub in ['AskConservatives', 'AskALiberal']:
    for ideo in ['Right', 'Left']:
        s = metrics[pre_mask & (metrics['subreddit']==sub) & (metrics['ideology']==ideo)]
        slope, intercept, r, p, se = stats.linregress(s['t'], s['mean_sim'])
        print(f'{sub}/{ideo} pre-trend: slope={slope:.6f} (p={p:.4f})')

# Cross-ideology pre-trends
print()
for label in ['AskALiberal', 'AskConservatives', 'Left_cross_sub', 'Right_cross_sub']:
    s = cross[(cross['t'] < chatgpt_idx) & (cross['subreddit']==label)]
    slope, intercept, r, p, se = stats.linregress(s['t'], s['cross_sim_LR'])
    print(f'{label} cross-ideo pre-trend: slope={slope:.6f} (p={p:.4f})')

# Formal parallel trends: Right - Left difference should have zero slope pre-treatment
print('\nFormal parallel trends test (Right-Left difference trend):')
for sub in ['AskConservatives', 'AskALiberal']:
    pre_r = metrics[pre_mask & (metrics['subreddit']==sub) & (metrics['ideology']=='Right')].sort_values('t')
    pre_l = metrics[pre_mask & (metrics['subreddit']==sub) & (metrics['ideology']=='Left')].sort_values('t')
    diff = pre_r['mean_sim'].values - pre_l['mean_sim'].values
    t_vals = pre_r['t'].values
    slope, intercept, r, p, se = stats.linregress(t_vals, diff)
    result = "PASSES" if p > 0.05 else "FAILS"
    print(f'{sub}: diff slope={slope:.6f} (p={p:.4f}) -- {result} parallel trends')

# Cross-sub parallel trends (Right_cross - Left_cross)
pre_r_x = cross[(cross['t'] < chatgpt_idx) & (cross['subreddit']=='Right_cross_sub')].sort_values('t')
pre_l_x = cross[(cross['t'] < chatgpt_idx) & (cross['subreddit']=='Left_cross_sub')].sort_values('t')
diff_x = pre_r_x['cross_sim_LR'].values - pre_l_x['cross_sim_LR'].values
slope, intercept, r, p, se = stats.linregress(pre_r_x['t'].values, diff_x)
result = "PASSES" if p > 0.05 else "FAILS"
print(f'Cross-sub R-L: diff slope={slope:.6f} (p={p:.4f}) -- {result} parallel trends')

print('\n' + '='*70)
print('6. REGRESSION DISCONTINUITY / ITS')
print('='*70)

# ITS for each group: y = a + b*t + c*post + d*t_post
for sub in ['AskConservatives', 'AskALiberal']:
    for ideo in ['Right', 'Left']:
        s = metrics[(metrics['subreddit']==sub) & (metrics['ideology']==ideo)].sort_values('t')
        X = sm.add_constant(s[['t', 'post', 't_post']])
        model = sm.OLS(s['mean_sim'], X).fit(cov_type='HC1')
        print(f'\n{sub}/{ideo}:')
        print(f'  Level shift (post):     coef={model.params["post"]:.6f} p={model.pvalues["post"]:.4f}')
        print(f'  Slope change (t_post):  coef={model.params["t_post"]:.6f} p={model.pvalues["t_post"]:.4f}')
        print(f'  Pre-trend (t):          coef={model.params["t"]:.6f} p={model.pvalues["t"]:.4f}')
        print(f'  R-squared: {model.rsquared:.4f}')

# Cross-ideo ITS
print('\nCross-Ideology ITS:')
for label in ['AskALiberal', 'AskConservatives']:
    s = cross[cross['subreddit']==label].sort_values('t')
    X = sm.add_constant(s[['t', 'post', 't_post']])
    model = sm.OLS(s['cross_sim_LR'], X).fit(cov_type='HC1')
    print(f'\n{label}:')
    print(f'  Level shift (post):     coef={model.params["post"]:.6f} p={model.pvalues["post"]:.4f}')
    print(f'  Slope change (t_post):  coef={model.params["t_post"]:.6f} p={model.pvalues["t_post"]:.4f}')
    print(f'  Pre-trend (t):          coef={model.params["t"]:.6f} p={model.pvalues["t"]:.4f}')
    print(f'  R-squared: {model.rsquared:.4f}')

# Cross-sub ITS
print('\nCross-Subreddit ITS:')
for label in ['Left_cross_sub', 'Right_cross_sub']:
    s = cross[cross['subreddit']==label].sort_values('t')
    X = sm.add_constant(s[['t', 'post', 't_post']])
    model = sm.OLS(s['cross_sim_LR'], X).fit(cov_type='HC1')
    print(f'\n{label}:')
    print(f'  Level shift (post):     coef={model.params["post"]:.6f} p={model.pvalues["post"]:.4f}')
    print(f'  Slope change (t_post):  coef={model.params["t_post"]:.6f} p={model.pvalues["t_post"]:.4f}')
    print(f'  Pre-trend (t):          coef={model.params["t"]:.6f} p={model.pvalues["t"]:.4f}')
    print(f'  R-squared: {model.rsquared:.4f}')

# ===================================================================
# 7. MULTI-EVENT ANALYSIS (ChatGPT, GPT-4, Dobbs)
# ===================================================================
print('\n' + '='*70)
print('7. MULTI-EVENT ANALYSIS')
print('='*70)

events = {
    'ChatGPT (2022-12)': '2022-12',
    'GPT-4 (2023-03)': '2023-03',
    'Dobbs (2022-06)': '2022-06',
}

for event_name, event_month in events.items():
    event_idx = month_to_idx[event_month]
    
    # Simple pre/post comparison (12 months window)
    for sub in ['AskConservatives', 'AskALiberal']:
        for ideo in ['Right', 'Left']:
            s = metrics[(metrics['subreddit']==sub) & (metrics['ideology']==ideo)]
            pre_window = s[(s['t'] >= event_idx - 12) & (s['t'] < event_idx)]['mean_sim']
            post_window = s[(s['t'] >= event_idx) & (s['t'] < event_idx + 12)]['mean_sim']
            if len(pre_window) > 2 and len(post_window) > 2:
                t_stat, p_val = stats.ttest_ind(pre_window, post_window)
                diff = post_window.mean() - pre_window.mean()
                print(f'{event_name} | {sub}/{ideo}: diff={diff:+.4f} p={p_val:.4f}')

# ===================================================================
# 8. POOLED DiD REGRESSION (formal)
# ===================================================================
print('\n' + '='*70)
print('8. FORMAL DiD REGRESSION (pooled OLS)')
print('='*70)

# Create right_dummy for DiD
for sub in ['AskConservatives', 'AskALiberal']:
    s = metrics[metrics['subreddit']==sub].copy()
    s['right'] = (s['ideology'] == 'Right').astype(int)
    s['right_x_post'] = s['right'] * s['post']
    
    X = sm.add_constant(s[['t', 'right', 'post', 'right_x_post']])
    model = sm.OLS(s['mean_sim'], X).fit(cov_type='HC1')
    print(f'\n{sub} DiD (Right x Post):')
    print(f'  right:         coef={model.params["right"]:.6f} p={model.pvalues["right"]:.4f}')
    print(f'  post:          coef={model.params["post"]:.6f} p={model.pvalues["post"]:.4f}')
    print(f'  right_x_post:  coef={model.params["right_x_post"]:.6f} p={model.pvalues["right_x_post"]:.4f}')
    print(f'  R-squared: {model.rsquared:.4f}')

# ===================================================================
# 9. EFFECT SIZE COMPARISON TABLE
# ===================================================================
print('\n' + '='*70)
print('9. COMPREHENSIVE EFFECT SIZE TABLE')
print('='*70)
print(f'{"Metric":<40} {"Pre":>8} {"Post":>8} {"Delta":>8} {"p-val":>8} {"Cohen d":>8}')
print('-'*80)

rows = []
# Within-group
for sub in ['AskALiberal', 'AskConservatives']:
    for ideo in ['Left', 'Right']:
        s = metrics[(metrics['subreddit']==sub) & (metrics['ideology']==ideo)]
        pre = s[s['year_month'] < '2022-12']['mean_sim']
        post = s[s['year_month'] >= '2022-12']['mean_sim']
        t_stat, p_val = stats.ttest_ind(pre, post)
        d = (post.mean() - pre.mean()) / np.sqrt((pre.std()**2 + post.std()**2)/2)
        label = f'{sub}/{ideo} within'
        print(f'{label:<40} {pre.mean():>8.4f} {post.mean():>8.4f} {post.mean()-pre.mean():>+8.4f} {p_val:>8.4f} {d:>+8.3f}')

# Cross-ideo
for label in ['AskALiberal', 'AskConservatives']:
    s = cross[cross['subreddit']==label]
    pre = s[s['year_month'] < '2022-12']['cross_sim_LR']
    post = s[s['year_month'] >= '2022-12']['cross_sim_LR']
    t_stat, p_val = stats.ttest_ind(pre, post)
    d = (post.mean() - pre.mean()) / np.sqrt((pre.std()**2 + post.std()**2)/2)
    name = f'{label} cross-ideo'
    print(f'{name:<40} {pre.mean():>8.4f} {post.mean():>8.4f} {post.mean()-pre.mean():>+8.4f} {p_val:>8.4f} {d:>+8.3f}')

# Cross-sub
for label in ['Left_cross_sub', 'Right_cross_sub']:
    s = cross[cross['subreddit']==label]
    pre = s[s['year_month'] < '2022-12']['cross_sim_LR']
    post = s[s['year_month'] >= '2022-12']['cross_sim_LR']
    t_stat, p_val = stats.ttest_ind(pre, post)
    d = (post.mean() - pre.mean()) / np.sqrt((pre.std()**2 + post.std()**2)/2)
    print(f'{label:<40} {pre.mean():>8.4f} {post.mean():>8.4f} {post.mean()-pre.mean():>+8.4f} {p_val:>8.4f} {d:>+8.3f}')

print('\nDone.')
