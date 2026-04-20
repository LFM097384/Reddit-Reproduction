"""
PSM-DID Analysis v2: Mahalanobis distance matching on discourse features
+ Wider caliper PSM
"""
import pandas as pd
import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

# ===================================================================
# 1. LOAD DATA AND COMPUTE FEATURES
# ===================================================================
print('='*70)
print('PSM-DID v2: DISCOURSE-FOCUSED MATCHING')
print('='*70)

flair_daily = pd.read_csv('data/daily_deberta_flair.csv')
flair_daily['date'] = pd.to_datetime(flair_daily['date'])
threshold = pd.Timestamp('2022-12-01')
pre = flair_daily[flair_daily['date'] < threshold]

# Flair features
flair_features = []
for flair_name, grp in pre.groupby('flair'):
    ideology = grp['ideology'].iloc[0]
    if len(grp) < 30:
        continue
    t_idx = np.arange(len(grp))
    slope, _, _, _, _ = stats.linregress(t_idx, grp['mean_sim'].values)
    
    flair_features.append({
        'flair': flair_name,
        'ideology': ideology,
        'right': 1 if ideology == 'Right' else 0,
        'pre_mean_sim': grp['mean_sim'].mean(),
        'pre_std_sim': grp['mean_sim'].std(),
        'pre_log_comments': np.log1p(grp['n_comments'].mean()),
        'pre_trend': slope,
        'pre_n_days': len(grp),
    })

features_df = pd.DataFrame(flair_features)

# Add comment-level features
chunk_size = 500000
flair_stats = {}
for chunk in pd.read_csv('data/reddit_comments_deberta_filtered.csv',
                          usecols=['author_flair', 'subreddit', 'score', 'body', 'created_utc'],
                          chunksize=chunk_size):
    chunk['created_utc'] = pd.to_datetime(chunk['created_utc'], unit='s', errors='coerce')
    chunk_pre = chunk[chunk['created_utc'] < threshold]
    for f, g in chunk_pre.groupby('author_flair'):
        if f not in flair_stats:
            flair_stats[f] = {'score_sum': 0, 'len_sum': 0, 'n': 0, 'n_cons': 0}
        s = flair_stats[f]
        s['score_sum'] += g['score'].sum()
        s['len_sum'] += g['body'].str.len().sum()
        s['n'] += len(g)
        s['n_cons'] += (g['subreddit'] == 'AskConservatives').sum()

comment_df = pd.DataFrame({
    f: {'avg_score': s['score_sum']/s['n'], 
        'avg_len': s['len_sum']/s['n'],
        'share_askcons': s['n_cons']/s['n'],
        'log_total': np.log1p(s['n'])}
    for f, s in flair_stats.items() if s['n'] > 0
}).T
comment_df.index.name = 'flair'
comment_df = comment_df.reset_index()

features_df = features_df.merge(comment_df, on='flair', how='left').dropna()

right_df = features_df[features_df['right'] == 1].reset_index(drop=True)
left_df = features_df[features_df['right'] == 0].reset_index(drop=True)
print(f'Right flairs: {len(right_df)}, Left flairs: {len(left_df)}')

# ===================================================================
# 2. APPROACH A: MAHALANOBIS MATCHING ON DISCOURSE FEATURES ONLY
# ===================================================================
print('\n' + '='*70)
print('APPROACH A: MAHALANOBIS MATCHING (discourse features)')
print('='*70)

# Match only on discourse-relevant features
discourse_vars = ['pre_mean_sim', 'pre_std_sim', 'pre_log_comments', 'pre_trend']

scaler = StandardScaler()
R_scaled = scaler.fit_transform(right_df[discourse_vars])
L_scaled = scaler.transform(left_df[discourse_vars])

# Mahalanobis distance matrix
dist_matrix = cdist(R_scaled, L_scaled, metric='euclidean')

# Nearest neighbor matching (1:1 without replacement, greedy)
matched_pairs = []
used_left = set()
# Sort by closest distance first
flat_indices = np.argsort(dist_matrix.ravel())
for flat_idx in flat_indices:
    r_idx = flat_idx // len(left_df)
    l_idx = flat_idx % len(left_df)
    
    if r_idx in {p[0] for p in matched_pairs} or l_idx in used_left:
        continue
    
    matched_pairs.append((r_idx, l_idx, dist_matrix[r_idx, l_idx]))
    used_left.add(l_idx)
    
    if len(matched_pairs) == min(len(right_df), len(left_df)):
        break

print(f'Matched pairs: {len(matched_pairs)}')
print(f'Mean distance: {np.mean([d for _,_,d in matched_pairs]):.4f}')
print(f'Max distance: {np.max([d for _,_,d in matched_pairs]):.4f}')

# Balance check
print(f'\n{"Variable":<25} {"Before SMD":>12} {"After SMD":>12}')
print('-'*55)
all_vars = discourse_vars + ['avg_score', 'avg_len', 'share_askcons']

matched_r = right_df.iloc[[p[0] for p in matched_pairs]]
matched_l = left_df.iloc[[p[1] for p in matched_pairs]]

for var in all_vars:
    r_all, l_all = right_df[var], left_df[var]
    smd_b = (r_all.mean() - l_all.mean()) / np.sqrt((r_all.std()**2 + l_all.std()**2)/2)
    r_m, l_m = matched_r[var], matched_l[var]
    ps = np.sqrt((r_m.std()**2 + l_m.std()**2)/2)
    smd_a = (r_m.mean() - l_m.mean()) / ps if ps > 0 else 0
    print(f'{var:<25} {smd_b:>+12.3f} {smd_a:>+12.3f}')

# PSM-DID on matched pairs
print('\nMatched pair details:')
pair_results = []
for r_idx, l_idx, dist in matched_pairs:
    r_flair = right_df.iloc[r_idx]['flair']
    l_flair = left_df.iloc[l_idx]['flair']
    
    r_pre = flair_daily[(flair_daily['flair']==r_flair) & (flair_daily['date']<threshold)]['mean_sim']
    r_post = flair_daily[(flair_daily['flair']==r_flair) & (flair_daily['date']>=threshold)]['mean_sim']
    l_pre = flair_daily[(flair_daily['flair']==l_flair) & (flair_daily['date']<threshold)]['mean_sim']
    l_post = flair_daily[(flair_daily['flair']==l_flair) & (flair_daily['date']>=threshold)]['mean_sim']
    
    if len(r_pre)<10 or len(r_post)<10 or len(l_pre)<10 or len(l_post)<10:
        continue
    
    r_delta = r_post.mean() - r_pre.mean()
    l_delta = l_post.mean() - l_pre.mean()
    
    print(f'  {r_flair:<25} <-> {l_flair:<25} R_d={r_delta:+.4f} L_d={l_delta:+.4f} DID={r_delta-l_delta:+.4f}')
    pair_results.append({'r_flair': r_flair, 'l_flair': l_flair,
                         'r_delta': r_delta, 'l_delta': l_delta,
                         'did': r_delta - l_delta})

pair_df = pd.DataFrame(pair_results)
print(f'\nMahalanobis PSM-DID:')
print(f'  N pairs: {len(pair_df)}')
print(f'  Mean Right delta: {pair_df["r_delta"].mean():+.6f}')
print(f'  Mean Left delta:  {pair_df["l_delta"].mean():+.6f}')
print(f'  DID estimate:     {pair_df["did"].mean():+.6f}')
t_s, p_v = stats.ttest_rel(pair_df['r_delta'], pair_df['l_delta'])
print(f'  Paired t-test: t={t_s:.4f}, p={p_v:.4f}')
# Wilcoxon signed-rank (non-parametric)
if len(pair_df) >= 6:
    w_s, w_p = stats.wilcoxon(pair_df['did'])
    print(f'  Wilcoxon signed-rank: W={w_s:.1f}, p={w_p:.4f}')

# ===================================================================
# 3. APPROACH B: PSM WITH WIDER CALIPER + REDUCED VARIABLES
# ===================================================================
print('\n' + '='*70)
print('APPROACH B: PSM WITH DISCOURSE-ONLY LOGIT + WIDER CALIPER')
print('='*70)

X_disc = features_df[discourse_vars].values
y_disc = features_df['right'].values
X_disc_s = StandardScaler().fit_transform(X_disc)

logit = LogisticRegression(max_iter=1000, C=0.1)  # more regularization
logit.fit(X_disc_s, y_disc)
features_df['pscore_disc'] = logit.predict_proba(X_disc_s)[:, 1]

print(f'Propensity score (discourse-only logit, C=0.1):')
print(f'  Right: mean={features_df.loc[features_df["right"]==1, "pscore_disc"].mean():.3f}')
print(f'  Left:  mean={features_df.loc[features_df["right"]==0, "pscore_disc"].mean():.3f}')
print(f'  Accuracy: {logit.score(X_disc_s, y_disc):.3f}')

right_df2 = features_df[features_df['right']==1].reset_index(drop=True)
left_df2 = features_df[features_df['right']==0].reset_index(drop=True)

from sklearn.neighbors import NearestNeighbors
nn = NearestNeighbors(n_neighbors=1)
nn.fit(left_df2[['pscore_disc']].values)

for caliper in [0.3, 0.5, 1.0, 999]:
    cal_val = caliper * features_df['pscore_disc'].std() if caliper < 999 else 999
    pairs_b = []
    
    for i, row in right_df2.iterrows():
        dist, ind = nn.kneighbors([[row['pscore_disc']]])
        if dist[0][0] <= cal_val:
            l_row = left_df2.iloc[ind[0][0]]
            
            r_pre = flair_daily[(flair_daily['flair']==row['flair']) & (flair_daily['date']<threshold)]['mean_sim']
            r_post = flair_daily[(flair_daily['flair']==row['flair']) & (flair_daily['date']>=threshold)]['mean_sim']
            l_pre = flair_daily[(flair_daily['flair']==l_row['flair']) & (flair_daily['date']<threshold)]['mean_sim']
            l_post = flair_daily[(flair_daily['flair']==l_row['flair']) & (flair_daily['date']>=threshold)]['mean_sim']
            
            if len(r_pre)>10 and len(r_post)>10 and len(l_pre)>10 and len(l_post)>10:
                pairs_b.append((r_post.mean()-r_pre.mean(), l_post.mean()-l_pre.mean()))
    
    if len(pairs_b) >= 3:
        r_d = [p[0] for p in pairs_b]
        l_d = [p[1] for p in pairs_b]
        did = np.mean(r_d) - np.mean(l_d)
        t_s, p_v = stats.ttest_rel(r_d, l_d)
        cal_label = f'{caliper:.1f}' if caliper < 999 else 'none'
        print(f'  Caliper={cal_label}: n={len(pairs_b)}, DID={did:+.6f}, t={t_s:.3f}, p={p_v:.4f}')

# ===================================================================
# 4. APPROACH C: PANEL DID ON MAHALANOBIS-MATCHED FLAIRS
# ===================================================================
print('\n' + '='*70)
print('APPROACH C: PANEL REGRESSION ON MAHALANOBIS-MATCHED SAMPLE')
print('='*70)

panel_rows = []
for r_idx, l_idx, dist in matched_pairs:
    r_flair = right_df.iloc[r_idx]['flair']
    l_flair = left_df.iloc[l_idx]['flair']
    pair_id = r_idx
    
    for flair_name, is_right in [(r_flair, 1), (l_flair, 0)]:
        fd = flair_daily[flair_daily['flair'] == flair_name].copy()
        fd['right'] = is_right
        fd['post'] = (fd['date'] >= threshold).astype(int)
        fd['right_x_post'] = fd['right'] * fd['post']
        fd['t'] = (fd['date'] - fd['date'].min()).dt.days
        fd['log_n'] = np.log1p(fd['n_comments'])
        fd['pair_id'] = pair_id
        panel_rows.append(fd)

panel = pd.concat(panel_rows, ignore_index=True)
print(f'Panel size: {len(panel)} observations')
print(f'  Right: {panel["right"].sum()}, Left: {(1-panel["right"]).sum()}')

# Basic DID
X1 = sm.add_constant(panel[['right', 'post', 'right_x_post', 't']])
m1 = sm.OLS(panel['mean_sim'], X1).fit(cov_type='HC1')
print(f'\nBasic DID:')
print(f'  right_x_post: coef={m1.params["right_x_post"]:.6f}  p={m1.pvalues["right_x_post"]:.4f}')
print(f'  R²: {m1.rsquared:.4f}')

# With controls
X2 = sm.add_constant(panel[['right', 'post', 'right_x_post', 't', 'log_n']])
m2 = sm.OLS(panel['mean_sim'], X2).fit(cov_type='HC1')
print(f'\nDID + log(n) control:')
print(f'  right_x_post: coef={m2.params["right_x_post"]:.6f}  p={m2.pvalues["right_x_post"]:.4f}')
print(f'  log_n:        coef={m2.params["log_n"]:.6f}  p={m2.pvalues["log_n"]:.4f}')
print(f'  R²: {m2.rsquared:.4f}')

# With pair fixed effects
pair_dummies = pd.get_dummies(panel['pair_id'], prefix='pair', drop_first=True).astype(float)
X3_cols = pd.concat([panel[['right', 'post', 'right_x_post', 't', 'log_n']].astype(float), pair_dummies], axis=1)
X3 = sm.add_constant(X3_cols)
m3 = sm.OLS(panel['mean_sim'], X3).fit(cov_type='HC1')
print(f'\nDID + pair FE:')
print(f'  right_x_post: coef={m3.params["right_x_post"]:.6f}  p={m3.pvalues["right_x_post"]:.4f}')
print(f'  R²: {m3.rsquared:.4f}')

print('\n' + '='*70)
print('ALL PSM-DID ANALYSES COMPLETE')
print('='*70)
