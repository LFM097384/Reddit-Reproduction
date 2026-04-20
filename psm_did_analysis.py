"""
PSM-DID Analysis: Propensity Score Matching + Difference-in-Differences
Unit: political flair (136 unique flairs)
Treatment: Right ideology
Matching on pre-treatment characteristics
"""
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

# ===================================================================
# 1. LOAD DATA AND COMPUTE PRE-TREATMENT FLAIR FEATURES
# ===================================================================
print('='*70)
print('1. COMPUTING FLAIR-LEVEL PRE-TREATMENT FEATURES')
print('='*70)

flair_daily = pd.read_csv('data/daily_deberta_flair.csv')
flair_daily['date'] = pd.to_datetime(flair_daily['date'])

# Treatment threshold
threshold = pd.Timestamp('2022-12-01')
pre = flair_daily[flair_daily['date'] < threshold]
post = flair_daily[flair_daily['date'] >= threshold]

# Compute pre-treatment features for each flair
flair_features = []
for flair_name, grp in pre.groupby('flair'):
    ideology = grp['ideology'].iloc[0]
    
    # Skip flairs with too few observations
    if len(grp) < 30:
        continue
    
    # Basic features
    mean_sim = grp['mean_sim'].mean()
    std_sim = grp['mean_sim'].std()
    mean_comments = grp['n_comments'].mean()
    log_mean_comments = np.log1p(mean_comments)
    n_active_days = len(grp)
    
    # Pre-treatment trend (slope)
    t_idx = np.arange(len(grp))
    slope, _, _, _, _ = stats.linregress(t_idx, grp['mean_sim'].values)
    
    # Coefficient of variation
    cv = std_sim / mean_sim if mean_sim > 0 else 0
    
    flair_features.append({
        'flair': flair_name,
        'ideology': ideology,
        'right': 1 if ideology == 'Right' else 0,
        'pre_mean_sim': mean_sim,
        'pre_std_sim': std_sim,
        'pre_cv': cv,
        'pre_log_comments': log_mean_comments,
        'pre_n_days': n_active_days,
        'pre_trend': slope,
    })

features_df = pd.DataFrame(flair_features)
print(f'Flairs with sufficient pre-treatment data: {len(features_df)}')
print(f'  Right: {features_df["right"].sum()}')
print(f'  Left: {(1-features_df["right"]).sum()}')
print()

# ===================================================================
# 2. ADD COMMENT-LEVEL FEATURES (score, length, subreddit share)
# ===================================================================
print('='*70)
print('2. ADDING COMMENT-LEVEL FEATURES')
print('='*70)

# Read comments in chunks to compute flair-level features
chunk_size = 500000
flair_comment_stats = {}

for chunk in pd.read_csv('data/reddit_comments_deberta_filtered.csv', 
                          usecols=['author_flair', 'subreddit', 'score', 'body', 'created_utc'],
                          chunksize=chunk_size):
    chunk['created_utc'] = pd.to_datetime(chunk['created_utc'], unit='s', errors='coerce')
    chunk_pre = chunk[chunk['created_utc'] < threshold]
    
    for flair_name, grp in chunk_pre.groupby('author_flair'):
        if flair_name not in flair_comment_stats:
            flair_comment_stats[flair_name] = {
                'total_score': 0, 'total_len': 0, 'n': 0,
                'n_askalib': 0, 'n_askcons': 0
            }
        s = flair_comment_stats[flair_name]
        s['total_score'] += grp['score'].sum()
        s['total_len'] += grp['body'].str.len().sum()
        s['n'] += len(grp)
        s['n_askalib'] += (grp['subreddit'] == 'AskALiberal').sum()
        s['n_askcons'] += (grp['subreddit'] == 'AskConservatives').sum()

# Aggregate
comment_features = {}
for flair_name, s in flair_comment_stats.items():
    if s['n'] > 0:
        comment_features[flair_name] = {
            'avg_score': s['total_score'] / s['n'],
            'avg_len': s['total_len'] / s['n'],
            'share_askcons': s['n_askcons'] / s['n'],
            'log_total_comments': np.log1p(s['n'])
        }

comment_df = pd.DataFrame.from_dict(comment_features, orient='index')
comment_df.index.name = 'flair'
comment_df = comment_df.reset_index()

features_df = features_df.merge(comment_df, on='flair', how='left')
features_df = features_df.dropna()

print(f'Flairs with all features: {len(features_df)}')
print(f'  Right: {features_df["right"].sum()}')
print(f'  Left: {(1-features_df["right"]).sum()}')
print()

# ===================================================================
# 3. PROPENSITY SCORE ESTIMATION
# ===================================================================
print('='*70)
print('3. PROPENSITY SCORE ESTIMATION')
print('='*70)

matching_vars = ['pre_mean_sim', 'pre_std_sim', 'pre_log_comments', 
                 'pre_trend', 'pre_n_days', 'avg_score', 'avg_len', 
                 'share_askcons', 'log_total_comments']

X = features_df[matching_vars].values
y = features_df['right'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Logistic regression for propensity scores
logit = LogisticRegression(max_iter=1000, C=1.0)
logit.fit(X_scaled, y)
features_df['pscore'] = logit.predict_proba(X_scaled)[:, 1]

print('Propensity score distribution:')
print(f'  Right flairs: mean={features_df.loc[features_df["right"]==1, "pscore"].mean():.3f}, '
      f'SD={features_df.loc[features_df["right"]==1, "pscore"].std():.3f}')
print(f'  Left flairs:  mean={features_df.loc[features_df["right"]==0, "pscore"].mean():.3f}, '
      f'SD={features_df.loc[features_df["right"]==0, "pscore"].std():.3f}')

# Report logit coefficients
print('\nLogistic regression coefficients:')
for var, coef in zip(matching_vars, logit.coef_[0]):
    print(f'  {var:<25} {coef:+.4f}')
print(f'  Accuracy: {logit.score(X_scaled, y):.3f}')
print()

# ===================================================================
# 4. NEAREST-NEIGHBOR MATCHING
# ===================================================================
print('='*70)
print('4. PROPENSITY SCORE MATCHING (nearest neighbor, caliper=0.2)')
print('='*70)

right_df = features_df[features_df['right'] == 1].copy()
left_df = features_df[features_df['right'] == 0].copy()

# Nearest neighbor matching on propensity score
caliper = 0.2  # standard deviation caliper
pscore_sd = features_df['pscore'].std()
caliper_val = caliper * pscore_sd

nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
nn.fit(left_df[['pscore']].values)

matches = []
unmatched = 0
for idx, row in right_df.iterrows():
    dist, ind = nn.kneighbors([[row['pscore']]])
    if dist[0][0] <= caliper_val:
        left_match = left_df.iloc[ind[0][0]]
        matches.append({
            'right_flair': row['flair'],
            'left_flair': left_match['flair'],
            'pscore_right': row['pscore'],
            'pscore_left': left_match['pscore'],
            'pscore_diff': abs(row['pscore'] - left_match['pscore'])
        })
    else:
        unmatched += 1

match_df = pd.DataFrame(matches)
print(f'Matched pairs: {len(match_df)}')
print(f'Unmatched right flairs (outside caliper): {unmatched}')
print(f'Mean propensity score difference: {match_df["pscore_diff"].mean():.4f}')
print()

# ===================================================================
# 5. BALANCE CHECK
# ===================================================================
print('='*70)
print('5. COVARIATE BALANCE CHECK (before vs after matching)')
print('='*70)

matched_right = features_df[features_df['flair'].isin(match_df['right_flair'])]
matched_left = features_df[features_df['flair'].isin(match_df['left_flair'])]

print(f'{"Variable":<25} {"Before SMD":>12} {"After SMD":>12} {"Improved":>10}')
print('-'*60)

for var in matching_vars:
    # Before matching
    r_all = features_df.loc[features_df['right']==1, var]
    l_all = features_df.loc[features_df['right']==0, var]
    smd_before = (r_all.mean() - l_all.mean()) / np.sqrt((r_all.std()**2 + l_all.std()**2)/2)
    
    # After matching
    r_match = matched_right[var]
    l_match = matched_left[var]
    pooled_sd = np.sqrt((r_match.std()**2 + l_match.std()**2)/2)
    smd_after = (r_match.mean() - l_match.mean()) / pooled_sd if pooled_sd > 0 else 0
    
    improved = "YES" if abs(smd_after) < abs(smd_before) else "no"
    print(f'{var:<25} {smd_before:>+12.3f} {smd_after:>+12.3f} {improved:>10}')

# ===================================================================
# 6. PSM-DID ESTIMATION
# ===================================================================
print('\n' + '='*70)
print('6. PSM-DID ESTIMATION')
print('='*70)

# For each matched pair, compute pre/post similarity change
results = []
for _, m in match_df.iterrows():
    for side, flair_name in [('right', m['right_flair']), ('left', m['left_flair'])]:
        flair_pre = flair_daily[(flair_daily['flair'] == flair_name) & (flair_daily['date'] < threshold)]
        flair_post = flair_daily[(flair_daily['flair'] == flair_name) & (flair_daily['date'] >= threshold)]
        
        if len(flair_pre) < 10 or len(flair_post) < 10:
            continue
            
        results.append({
            'pair_id': m['right_flair'],
            'flair': flair_name,
            'right': 1 if side == 'right' else 0,
            'pre_sim': flair_pre['mean_sim'].mean(),
            'post_sim': flair_post['mean_sim'].mean(),
            'delta_sim': flair_post['mean_sim'].mean() - flair_pre['mean_sim'].mean(),
            'pre_n': flair_pre['n_comments'].mean(),
            'post_n': flair_post['n_comments'].mean(),
        })

did_df = pd.DataFrame(results)
print(f'Observation pairs for DID: {len(did_df)//2}')
print()

# Simple DID: compare delta_sim between matched right and left
right_deltas = did_df[did_df['right']==1]['delta_sim']
left_deltas = did_df[did_df['right']==0]['delta_sim']

print('Pre/Post changes by group:')
print(f'  Right matched flairs: mean delta = {right_deltas.mean():+.6f} (SD={right_deltas.std():.6f})')
print(f'  Left matched flairs:  mean delta = {left_deltas.mean():+.6f} (SD={left_deltas.std():.6f})')
print(f'  PSM-DID estimate:     {right_deltas.mean() - left_deltas.mean():+.6f}')

# t-test on deltas
t_stat, p_val = stats.ttest_ind(right_deltas, left_deltas)
print(f'  t-statistic: {t_stat:.4f}')
print(f'  p-value: {p_val:.4f}')

# Cohen's d
pooled_sd = np.sqrt((right_deltas.std()**2 + left_deltas.std()**2)/2)
d = (right_deltas.mean() - left_deltas.mean()) / pooled_sd
print(f'  Cohen\'s d: {d:+.4f}')
print()

# ===================================================================
# 7. REGRESSION-BASED PSM-DID
# ===================================================================
print('='*70)
print('7. REGRESSION-BASED PSM-DID')
print('='*70)

# Panel DID on matched sample using daily data
panel_rows = []
for _, m in match_df.iterrows():
    for side, flair_name in [('right', m['right_flair']), ('left', m['left_flair'])]:
        flair_data = flair_daily[flair_daily['flair'] == flair_name].copy()
        flair_data['right'] = 1 if side == 'right' else 0
        flair_data['post'] = (flair_data['date'] >= threshold).astype(int)
        flair_data['pair_id'] = m['right_flair']
        panel_rows.append(flair_data)

panel = pd.concat(panel_rows, ignore_index=True)
panel['right_x_post'] = panel['right'] * panel['post']
panel['t'] = (panel['date'] - panel['date'].min()).dt.days

print(f'Panel size: {len(panel)} flair-day observations')
print(f'  Right obs: {panel["right"].sum()}')
print(f'  Left obs: {(1-panel["right"]).sum()}')
print()

# Basic PSM-DID regression
X_reg = sm.add_constant(panel[['right', 'post', 'right_x_post', 't']])
model = sm.OLS(panel['mean_sim'], X_reg).fit(cov_type='HC1')

print('PSM-DID Regression (daily panel, HC1 SE):')
print(f'  right:         coef={model.params["right"]:.6f}  p={model.pvalues["right"]:.4f}')
print(f'  post:          coef={model.params["post"]:.6f}  p={model.pvalues["post"]:.4f}')
print(f'  right_x_post:  coef={model.params["right_x_post"]:.6f}  p={model.pvalues["right_x_post"]:.4f}')
print(f'  t:             coef={model.params["t"]:.8f}  p={model.pvalues["t"]:.4f}')
print(f'  R-squared: {model.rsquared:.4f}')
print()

# With log comments control
panel['log_n'] = np.log1p(panel['n_comments'])
X_reg2 = sm.add_constant(panel[['right', 'post', 'right_x_post', 't', 'log_n']])
model2 = sm.OLS(panel['mean_sim'], X_reg2).fit(cov_type='HC1')

print('PSM-DID Regression + log(comments) control:')
print(f'  right:         coef={model2.params["right"]:.6f}  p={model2.pvalues["right"]:.4f}')
print(f'  post:          coef={model2.params["post"]:.6f}  p={model2.pvalues["post"]:.4f}')
print(f'  right_x_post:  coef={model2.params["right_x_post"]:.6f}  p={model2.pvalues["right_x_post"]:.4f}')
print(f'  log_n:         coef={model2.params["log_n"]:.6f}  p={model2.pvalues["log_n"]:.4f}')
print(f'  R-squared: {model2.rsquared:.4f}')

# ===================================================================
# 8. ROBUSTNESS: DIFFERENT CALIPERS
# ===================================================================
print('\n' + '='*70)
print('8. ROBUSTNESS: CALIPER SENSITIVITY')
print('='*70)

for cal in [0.1, 0.15, 0.2, 0.25, 0.5]:
    cal_val = cal * pscore_sd
    n_matched = 0
    r_deltas = []
    l_deltas = []
    
    for idx, row in right_df.iterrows():
        dist, ind = nn.kneighbors([[row['pscore']]])
        if dist[0][0] <= cal_val:
            n_matched += 1
            left_match = left_df.iloc[ind[0][0]]
            
            r_pre = flair_daily[(flair_daily['flair']==row['flair']) & (flair_daily['date']<threshold)]['mean_sim']
            r_post = flair_daily[(flair_daily['flair']==row['flair']) & (flair_daily['date']>=threshold)]['mean_sim']
            l_pre = flair_daily[(flair_daily['flair']==left_match['flair']) & (flair_daily['date']<threshold)]['mean_sim']
            l_post = flair_daily[(flair_daily['flair']==left_match['flair']) & (flair_daily['date']>=threshold)]['mean_sim']
            
            if len(r_pre)>10 and len(r_post)>10 and len(l_pre)>10 and len(l_post)>10:
                r_deltas.append(r_post.mean() - r_pre.mean())
                l_deltas.append(l_post.mean() - l_pre.mean())
    
    if len(r_deltas) > 2:
        did_est = np.mean(r_deltas) - np.mean(l_deltas)
        t_s, p_v = stats.ttest_ind(r_deltas, l_deltas)
        print(f'  Caliper={cal:.2f}: n_matched={n_matched}, DID={did_est:+.6f}, t={t_s:.3f}, p={p_v:.4f}')

# ===================================================================
# 9. ATT ESTIMATION WITH KERNEL MATCHING
# ===================================================================
print('\n' + '='*70)
print('9. ATT (Average Treatment on Treated) WITH KERNEL MATCHING')
print('='*70)

# Epanechnikov kernel weighting
bandwidth_kern = 0.1

att_estimates = []
for idx, row in right_df.iterrows():
    ps_r = row['pscore']
    
    # Kernel weights for all left flairs
    distances = np.abs(left_df['pscore'].values - ps_r)
    within_bw = distances <= bandwidth_kern
    
    if within_bw.sum() == 0:
        continue
    
    # Epanechnikov kernel
    u = distances[within_bw] / bandwidth_kern
    weights = 0.75 * (1 - u**2)
    weights = weights / weights.sum()
    
    # Get post-pre change for this right flair
    r_pre = flair_daily[(flair_daily['flair']==row['flair']) & (flair_daily['date']<threshold)]['mean_sim']
    r_post = flair_daily[(flair_daily['flair']==row['flair']) & (flair_daily['date']>=threshold)]['mean_sim']
    
    if len(r_pre) < 10 or len(r_post) < 10:
        continue
    r_delta = r_post.mean() - r_pre.mean()
    
    # Weighted counterfactual from left flairs
    left_matched = left_df[within_bw]
    l_delta = 0
    for i, (_, l_row) in enumerate(left_matched.iterrows()):
        l_pre = flair_daily[(flair_daily['flair']==l_row['flair']) & (flair_daily['date']<threshold)]['mean_sim']
        l_post = flair_daily[(flair_daily['flair']==l_row['flair']) & (flair_daily['date']>=threshold)]['mean_sim']
        if len(l_pre) > 10 and len(l_post) > 10:
            l_delta += weights[i] * (l_post.mean() - l_pre.mean())
    
    att_estimates.append(r_delta - l_delta)

att = np.mean(att_estimates)
att_se = np.std(att_estimates) / np.sqrt(len(att_estimates))
t_att = att / att_se
p_att = 2 * (1 - stats.norm.cdf(abs(t_att)))

print(f'ATT (kernel matching): {att:+.6f}')
print(f'SE: {att_se:.6f}')
print(f't-statistic: {t_att:.4f}')
print(f'p-value: {p_att:.4f}')
print(f'N treated: {len(att_estimates)}')

print('\n' + '='*70)
print('PSM-DID ANALYSIS COMPLETE')
print('='*70)
