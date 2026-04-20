"""
PSM-DID v3: Rich writing style features for matching
"""
import pandas as pd
import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

# Load data
flair_daily = pd.read_csv('data/daily_deberta_flair.csv')
flair_daily['date'] = pd.to_datetime(flair_daily['date'])
threshold = pd.Timestamp('2022-12-01')

style_df = pd.read_csv('data/flair_style_features.csv')

# Add discourse features from daily data
pre = flair_daily[flair_daily['date'] < threshold]
discourse_feats = []
for flair_name, grp in pre.groupby('flair'):
    if len(grp) < 30:
        continue
    t_idx = np.arange(len(grp))
    slope, _, _, _, _ = stats.linregress(t_idx, grp['mean_sim'].values)
    discourse_feats.append({
        'flair': flair_name,
        'pre_mean_sim': grp['mean_sim'].mean(),
        'pre_std_sim': grp['mean_sim'].std(),
        'pre_trend': slope,
        'pre_n_days': len(grp),
        'pre_mean_comments': grp['n_comments'].mean(),
    })

disc_df = pd.DataFrame(discourse_feats)
features = style_df.merge(disc_df, on='flair', how='inner')
features = features.dropna()

right_df = features[features['right'] == 1].reset_index(drop=True)
left_df = features[features['right'] == 0].reset_index(drop=True)
print(f'Flairs with all features: Right={len(right_df)}, Left={len(left_df)}')

# ===================================================================
# MATCHING VARIABLE SETS
# ===================================================================

# Set 1: Writing style only (intrinsic to how people write)
style_vars = ['mean_text_len', 'mean_n_words', 'words_per_sentence',
              'mean_unique_ratio', 'type_token_ratio',
              'excl_per_comment', 'quest_per_comment', 'comma_per_comment',
              'frac_questions', 'mean_word_length', 'mean_sentences']

# Set 2: Style + discourse
style_discourse_vars = style_vars + ['pre_mean_sim', 'pre_std_sim', 'pre_trend']

# Set 3: Style + discourse + activity
full_vars = style_discourse_vars + ['log_n_comments', 'pre_mean_comments']


def run_psm_did(features_df, right_df, left_df, match_vars, label):
    """Run PSM-DID with given matching variables"""
    print(f'\n{"="*70}')
    print(f'{label}')
    print(f'Matching vars: {len(match_vars)}')
    print(f'{"="*70}')
    
    # --- PSM ---
    X = features_df[match_vars].values
    y = features_df['right'].values
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    
    logit = LogisticRegression(max_iter=2000, C=0.1)
    logit.fit(X_s, y)
    features_df = features_df.copy()
    features_df['ps'] = logit.predict_proba(X_s)[:, 1]
    
    ps_right = features_df.loc[features_df['right']==1, 'ps']
    ps_left = features_df.loc[features_df['right']==0, 'ps']
    
    # Common support check
    cs_min = max(ps_right.min(), ps_left.min())
    cs_max = min(ps_right.max(), ps_left.max())
    n_right_in_cs = ((ps_right >= cs_min) & (ps_right <= cs_max)).sum()
    n_left_in_cs = ((ps_left >= cs_min) & (ps_left <= cs_max)).sum()
    
    print(f'P-score: Right mean={ps_right.mean():.3f} (SD={ps_right.std():.3f})')
    print(f'         Left  mean={ps_left.mean():.3f} (SD={ps_left.std():.3f})')
    print(f'Accuracy: {logit.score(X_s, y):.3f}')
    print(f'Common support: [{cs_min:.3f}, {cs_max:.3f}]')
    print(f'  Right in CS: {n_right_in_cs}/{len(ps_right)}')
    print(f'  Left in CS:  {n_left_in_cs}/{len(ps_left)}')
    
    # --- Matching (NN with replacement) ---
    r_df = features_df[features_df['right']==1].reset_index(drop=True)
    l_df = features_df[features_df['right']==0].reset_index(drop=True)
    
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(l_df[['ps']].values)
    
    pairs = []
    for i, row in r_df.iterrows():
        dist, ind = nn.kneighbors([[row['ps']]])
        l_row = l_df.iloc[ind[0][0]]
        pairs.append({
            'r_flair': row['flair'], 'l_flair': l_row['flair'],
            'ps_diff': abs(row['ps'] - l_row['ps']),
            'ps_r': row['ps'], 'ps_l': l_row['ps']
        })
    
    pairs_df = pd.DataFrame(pairs)
    print(f'\nMatched: {len(pairs_df)} pairs (no caliper, with replacement)')
    print(f'Mean p-score diff: {pairs_df["ps_diff"].mean():.4f}')
    
    # --- Balance check ---
    print(f'\n{"Variable":<25} {"Before":>8} {"After":>8}')
    print('-'*45)
    
    matched_r = features_df[features_df['flair'].isin(pairs_df['r_flair'])]
    matched_l_flairs = pairs_df['l_flair'].tolist()
    matched_l = features_df[features_df['flair'].isin(matched_l_flairs)]
    
    for var in match_vars + ['mean_score', 'share_askcons']:
        r_all, l_all = right_df[var], left_df[var]
        ps_sd = np.sqrt((r_all.std()**2 + l_all.std()**2)/2) 
        smd_b = (r_all.mean() - l_all.mean()) / ps_sd if ps_sd > 0 else 0
        
        r_m, l_m = matched_r[var], matched_l[var]
        ps_sd2 = np.sqrt((r_m.std()**2 + l_m.std()**2)/2)
        smd_a = (r_m.mean() - l_m.mean()) / ps_sd2 if ps_sd2 > 0 else 0
        print(f'{var:<25} {smd_b:>+8.3f} {smd_a:>+8.3f}')
    
    # --- DID estimation ---
    did_results = []
    for _, p in pairs_df.iterrows():
        r_pre = flair_daily[(flair_daily['flair']==p['r_flair']) & (flair_daily['date']<threshold)]['mean_sim']
        r_post = flair_daily[(flair_daily['flair']==p['r_flair']) & (flair_daily['date']>=threshold)]['mean_sim']
        l_pre = flair_daily[(flair_daily['flair']==p['l_flair']) & (flair_daily['date']<threshold)]['mean_sim']
        l_post = flair_daily[(flair_daily['flair']==p['l_flair']) & (flair_daily['date']>=threshold)]['mean_sim']
        
        if len(r_pre)<10 or len(r_post)<10 or len(l_pre)<10 or len(l_post)<10:
            continue
        
        r_d = r_post.mean() - r_pre.mean()
        l_d = l_post.mean() - l_pre.mean()
        did_results.append({'r_d': r_d, 'l_d': l_d, 'did': r_d - l_d})
    
    did_df = pd.DataFrame(did_results)
    
    print(f'\nPSM-DID Results:')
    print(f'  N valid pairs: {len(did_df)}')
    print(f'  Right mean Δ: {did_df["r_d"].mean():+.6f}')
    print(f'  Left mean Δ:  {did_df["l_d"].mean():+.6f}')
    print(f'  DID estimate: {did_df["did"].mean():+.6f}')
    
    t_s, p_v = stats.ttest_rel(did_df['r_d'], did_df['l_d'])
    print(f'  Paired t: t={t_s:.4f}, p={p_v:.4f}')
    
    if len(did_df) >= 6:
        w_s, w_p = stats.wilcoxon(did_df['did'])
        print(f'  Wilcoxon: W={w_s:.1f}, p={w_p:.4f}')
    
    pooled = np.sqrt((did_df['r_d'].std()**2 + did_df['l_d'].std()**2)/2)
    d = (did_df['r_d'].mean() - did_df['l_d'].mean()) / pooled if pooled > 0 else 0
    print(f'  Cohen\'s d: {d:+.4f}')
    
    # --- Panel regression on matched daily data ---
    panel_rows = []
    for _, p in pairs_df.iterrows():
        for flair_name, is_right in [(p['r_flair'], 1), (p['l_flair'], 0)]:
            fd = flair_daily[flair_daily['flair'] == flair_name].copy()
            if len(fd) == 0:
                continue
            fd['right'] = is_right
            fd['post'] = (fd['date'] >= threshold).astype(int)
            fd['right_x_post'] = fd['right'] * fd['post']
            fd['t'] = (fd['date'] - fd['date'].min()).dt.days
            fd['log_n'] = np.log1p(fd['n_comments'])
            panel_rows.append(fd)
    
    panel = pd.concat(panel_rows, ignore_index=True)
    
    # Basic
    X1 = sm.add_constant(panel[['right', 'post', 'right_x_post', 't']].astype(float))
    m1 = sm.OLS(panel['mean_sim'].astype(float), X1).fit(cov_type='HC1')
    
    # With controls
    X2 = sm.add_constant(panel[['right', 'post', 'right_x_post', 't', 'log_n']].astype(float))
    m2 = sm.OLS(panel['mean_sim'].astype(float), X2).fit(cov_type='HC1')
    
    print(f'\n  Panel DID (basic):    right×post={m1.params["right_x_post"]:.6f} p={m1.pvalues["right_x_post"]:.4f}')
    print(f'  Panel DID (+log_n):   right×post={m2.params["right_x_post"]:.6f} p={m2.pvalues["right_x_post"]:.4f}')
    print(f'  Panel N={len(panel)}')
    
    return did_df


# ===================================================================
# RUN ALL THREE SPECIFICATIONS
# ===================================================================

print('\n' + '#'*70)
print('# PSM-DID WITH ENRICHED WRITING STYLE FEATURES')
print('#'*70)

did1 = run_psm_did(features.copy(), right_df, left_df, style_vars, 
                    'SPECIFICATION 1: WRITING STYLE ONLY')

did2 = run_psm_did(features.copy(), right_df, left_df, style_discourse_vars,
                    'SPECIFICATION 2: STYLE + DISCOURSE FEATURES')

did3 = run_psm_did(features.copy(), right_df, left_df, full_vars,
                    'SPECIFICATION 3: STYLE + DISCOURSE + ACTIVITY')

# ===================================================================
# MAHALANOBIS MATCHING ON STYLE FEATURES
# ===================================================================
print('\n' + '='*70)
print('MAHALANOBIS MATCHING ON STYLE FEATURES')
print('='*70)

scaler = StandardScaler()
R_s = scaler.fit_transform(right_df[style_discourse_vars])
L_s = scaler.transform(left_df[style_discourse_vars])

dist_matrix = cdist(R_s, L_s, metric='euclidean')

# Greedy 1:1 without replacement
matched = []
used_l = set()
for flat_idx in np.argsort(dist_matrix.ravel()):
    r_i = flat_idx // len(left_df)
    l_i = flat_idx % len(left_df)
    if r_i in {p[0] for p in matched} or l_i in used_l:
        continue
    matched.append((r_i, l_i, dist_matrix[r_i, l_i]))
    used_l.add(l_i)
    if len(matched) == min(len(right_df), len(left_df)):
        break

print(f'Matched pairs: {len(matched)}')

# Balance
print(f'\n{"Variable":<25} {"Before":>8} {"After":>8}')
print('-'*45)
mr = right_df.iloc[[p[0] for p in matched]]
ml = left_df.iloc[[p[1] for p in matched]]

for var in style_discourse_vars + ['mean_score', 'share_askcons']:
    r_a, l_a = right_df[var], left_df[var]
    ps = np.sqrt((r_a.std()**2 + l_a.std()**2)/2)
    sb = (r_a.mean()-l_a.mean())/ps if ps>0 else 0
    r_m, l_m = mr[var], ml[var]
    ps2 = np.sqrt((r_m.std()**2 + l_m.std()**2)/2)
    sa = (r_m.mean()-l_m.mean())/ps2 if ps2>0 else 0
    print(f'{var:<25} {sb:>+8.3f} {sa:>+8.3f}')

# DID
mah_did = []
for r_i, l_i, d in matched:
    r_f = right_df.iloc[r_i]['flair']
    l_f = left_df.iloc[l_i]['flair']
    
    r_pre = flair_daily[(flair_daily['flair']==r_f)&(flair_daily['date']<threshold)]['mean_sim']
    r_post = flair_daily[(flair_daily['flair']==r_f)&(flair_daily['date']>=threshold)]['mean_sim']
    l_pre = flair_daily[(flair_daily['flair']==l_f)&(flair_daily['date']<threshold)]['mean_sim']
    l_post = flair_daily[(flair_daily['flair']==l_f)&(flair_daily['date']>=threshold)]['mean_sim']
    
    if len(r_pre)<10 and len(r_post)<10 and len(l_pre)<10 and len(l_post)<10:
        continue
    if len(r_pre)==0 or len(r_post)==0 or len(l_pre)==0 or len(l_post)==0:
        continue
    
    r_d = r_post.mean() - r_pre.mean()
    l_d = l_post.mean() - l_pre.mean()
    mah_did.append({'r_f': r_f, 'l_f': l_f, 'r_d': r_d, 'l_d': l_d, 'did': r_d-l_d})

md = pd.DataFrame(mah_did)
print(f'\nMahalanobis DID:')
print(f'  N pairs: {len(md)}')
print(f'  Right Δ: {md["r_d"].mean():+.6f}')
print(f'  Left Δ:  {md["l_d"].mean():+.6f}')
print(f'  DID:     {md["did"].mean():+.6f}')
t_s, p_v = stats.ttest_rel(md['r_d'], md['l_d'])
print(f'  Paired t: t={t_s:.4f}, p={p_v:.4f}')
if len(md) >= 6:
    w_s, w_p = stats.wilcoxon(md['did'])
    print(f'  Wilcoxon: W={w_s:.1f}, p={w_p:.4f}')

# Print top 10 matched pairs
print('\nTop 10 matched pairs:')
for i, row in md.head(10).iterrows():
    print(f'  {row["r_f"]:<25} <-> {row["l_f"]:<25} DID={row["did"]:+.4f}')

print('\n' + '='*70)
print('ALL ANALYSES COMPLETE')
print('='*70)
