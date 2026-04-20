"""
PSM-DID Final: Balance tables, balance plots, flair heterogeneity heatmap,
Mahalanobis matching as formal specification.
Outputs: figures/psm_balance.pdf, figures/flair_heterogeneity.pdf, 
         console balance table for paper.
"""
import pandas as pd
import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import statsmodels.api as sm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import warnings
warnings.filterwarnings('ignore')

# ── Data ──────────────────────────────────────────────────────────────
flair_daily = pd.read_csv('data/daily_deberta_flair.csv')
flair_daily['date'] = pd.to_datetime(flair_daily['date'])
threshold = pd.Timestamp('2022-12-01')

style_df = pd.read_csv('data/flair_style_features.csv')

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
features = style_df.merge(disc_df, on='flair', how='inner').dropna()

right_df = features[features['right'] == 1].reset_index(drop=True)
left_df = features[features['right'] == 0].reset_index(drop=True)
print(f'Flairs: Right={len(right_df)}, Left={len(left_df)}')

# ── Variable sets ─────────────────────────────────────────────────────
style_vars = ['mean_text_len', 'mean_n_words', 'words_per_sentence',
              'mean_unique_ratio', 'type_token_ratio',
              'excl_per_comment', 'quest_per_comment', 'comma_per_comment',
              'frac_questions', 'mean_word_length', 'mean_sentences']

style_discourse_vars = style_vars + ['pre_mean_sim', 'pre_std_sim', 'pre_trend']

full_vars = style_discourse_vars + ['log_n_comments', 'pre_mean_comments']


# ── Balance table function ────────────────────────────────────────────
def balance_table(right_all, left_all, right_m, left_m, vars_list):
    """Return DataFrame with mean-R, mean-L, SMD before and after matching."""
    rows = []
    for var in vars_list:
        r_b, l_b = right_all[var], left_all[var]
        pooled_sd_b = np.sqrt((r_b.std()**2 + l_b.std()**2) / 2)
        smd_b = (r_b.mean() - l_b.mean()) / pooled_sd_b if pooled_sd_b > 0 else 0

        r_a, l_a = right_m[var], left_m[var]
        pooled_sd_a = np.sqrt((r_a.std()**2 + l_a.std()**2) / 2)
        smd_a = (r_a.mean() - l_a.mean()) / pooled_sd_a if pooled_sd_a > 0 else 0

        rows.append({
            'Variable': var,
            'Right_mean': r_b.mean(), 'Left_mean': l_b.mean(), 'SMD_before': smd_b,
            'Right_matched': r_a.mean(), 'Left_matched': l_a.mean(), 'SMD_after': smd_a,
        })
    return pd.DataFrame(rows)


# ════════════════════════════════════════════════════════════════════════
# SPECIFICATION 2 (preferred): Style + Discourse PSM
# ════════════════════════════════════════════════════════════════════════
match_vars = style_discourse_vars
X = features[match_vars].values
y = features['right'].values
scaler = StandardScaler()
X_s = scaler.fit_transform(X)

logit = LogisticRegression(max_iter=2000, C=0.1)
logit.fit(X_s, y)
features['ps'] = logit.predict_proba(X_s)[:, 1]

ps_right = features.loc[features['right']==1, 'ps']
ps_left = features.loc[features['right']==0, 'ps']
print(f'\nPSM Spec 2 (Style+Discourse)')
print(f'  P-score Right={ps_right.mean():.3f}, Left={ps_left.mean():.3f}')
print(f'  Accuracy={logit.score(X_s, y):.3f}')

# NN matching with replacement
r_df = features[features['right']==1].reset_index(drop=True)
l_df = features[features['right']==0].reset_index(drop=True)

nn = NearestNeighbors(n_neighbors=1)
nn.fit(l_df[['ps']].values)

pairs = []
for i, row in r_df.iterrows():
    dist, ind = nn.kneighbors([[row['ps']]])
    l_row = l_df.iloc[ind[0][0]]
    pairs.append({
        'r_flair': row['flair'], 'l_flair': l_row['flair'],
        'r_idx': i, 'l_idx': ind[0][0],
        'ps_diff': abs(row['ps'] - l_row['ps']),
    })
pairs_df = pd.DataFrame(pairs)
print(f'  Matched: {len(pairs_df)} pairs, mean ps_diff={pairs_df["ps_diff"].mean():.4f}')

# Get matched dataframes
matched_r = r_df.iloc[pairs_df['r_idx'].values]
matched_l = l_df.iloc[pairs_df['l_idx'].values]

# ── BALANCE TABLE ─────────────────────────────────────────────────────
bal_vars = match_vars + ['mean_score', 'share_askcons']
bal = balance_table(right_df, left_df, matched_r, matched_l, bal_vars)

print('\n┌─────────────────────────────────────────────────────────────┐')
print('│              BALANCE TABLE (Specification 2)                │')
print('├───────────────────────┬──────────┬──────────┬───────────────┤')
print(f'│ {"Variable":<21} │ {"SMD_pre":>8} │ {"SMD_post":>8} │ {"Improvement":>13} │')
print('├───────────────────────┼──────────┼──────────┼───────────────┤')
for _, r in bal.iterrows():
    imp = abs(r['SMD_before']) - abs(r['SMD_after'])
    mark = '✓' if abs(r['SMD_after']) < abs(r['SMD_before']) else '✗'
    print(f'│ {r["Variable"]:<21} │ {r["SMD_before"]:>+8.3f} │ {r["SMD_after"]:>+8.3f} │ {imp:>+10.3f} {mark}  │')
print('└───────────────────────┴──────────┴──────────┴───────────────┘')

n_improved = sum(abs(bal['SMD_after']) < abs(bal['SMD_before']))
print(f'\nBalance improved: {n_improved}/{len(bal)} variables')
print(f'Mean |SMD| before: {bal["SMD_before"].abs().mean():.3f}')
print(f'Mean |SMD| after:  {bal["SMD_after"].abs().mean():.3f}')

# ── FIGURE 1: PSM Balance Love Plot ──────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 8))

# Nice variable labels
var_labels = {
    'mean_text_len': 'Comment length', 'mean_n_words': 'Word count',
    'words_per_sentence': 'Words/sentence', 'mean_unique_ratio': 'Unique word ratio',
    'type_token_ratio': 'Type-token ratio', 'excl_per_comment': 'Exclamation marks',
    'quest_per_comment': 'Question marks', 'comma_per_comment': 'Commas',
    'frac_questions': 'Question fraction', 'mean_word_length': 'Mean word length',
    'mean_sentences': 'Sentence count', 'pre_mean_sim': 'Pre-treatment similarity',
    'pre_std_sim': 'Similarity SD', 'pre_trend': 'Similarity trend',
    'mean_score': 'Comment score', 'share_askcons': 'AskCons. share',
}

y_pos = np.arange(len(bal))
labels = [var_labels.get(v, v) for v in bal['Variable']]

ax.scatter(bal['SMD_before'].abs(), y_pos, marker='o', s=60, c='#d62728',
           label='Before matching', zorder=3, edgecolors='white', linewidth=0.5)
ax.scatter(bal['SMD_after'].abs(), y_pos, marker='s', s=60, c='#2ca02c',
           label='After matching', zorder=3, edgecolors='white', linewidth=0.5)

for i in range(len(bal)):
    ax.plot([abs(bal.iloc[i]['SMD_before']), abs(bal.iloc[i]['SMD_after'])],
            [y_pos[i], y_pos[i]], color='gray', linewidth=0.8, alpha=0.5)

ax.axvline(x=0.1, color='gray', linestyle='--', alpha=0.6, linewidth=0.8)
ax.axvline(x=0.25, color='gray', linestyle=':', alpha=0.4, linewidth=0.8)
ax.text(0.11, len(bal)-0.5, '0.1', fontsize=7, color='gray')
ax.text(0.26, len(bal)-0.5, '0.25', fontsize=7, color='gray')

ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel('Absolute Standardized Mean Difference', fontsize=10)
ax.set_title('Covariate Balance Before and After PSM', fontsize=11, fontweight='bold')
ax.legend(loc='lower right', fontsize=9)
ax.invert_yaxis()
ax.set_xlim(-0.02, max(bal['SMD_before'].abs().max(), bal['SMD_after'].abs().max()) * 1.1)
ax.grid(axis='x', alpha=0.2)
plt.tight_layout()
plt.savefig('Paper/figures/psm_balance.pdf', bbox_inches='tight', dpi=300)
plt.close()
print('\nSaved: Paper/figures/psm_balance.pdf')


# ── PSM-DID for Spec 2 ───────────────────────────────────────────────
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
    did_results.append({'r_flair': p['r_flair'], 'l_flair': p['l_flair'],
                        'r_d': r_d, 'l_d': l_d, 'did': r_d - l_d})

did_df = pd.DataFrame(did_results)
print(f'\nSpec 2 PSM-DID: N={len(did_df)} pairs')
print(f'  DID = {did_df["did"].mean():+.6f}')
t_s, p_v = stats.ttest_rel(did_df['r_d'], did_df['l_d'])
print(f'  Paired t: t={t_s:.4f}, p={p_v:.4f}')
w_s, w_p = stats.wilcoxon(did_df['did'])
print(f'  Wilcoxon: W={w_s:.1f}, p={w_p:.4f}')
pooled = np.sqrt((did_df['r_d'].std()**2 + did_df['l_d'].std()**2)/2)
d = (did_df['r_d'].mean() - did_df['l_d'].mean()) / pooled if pooled > 0 else 0
print(f'  Cohen d = {d:+.4f}')


# ════════════════════════════════════════════════════════════════════════
# MAHALANOBIS MATCHING (alternative specification)
# ════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('MAHALANOBIS MATCHING (1:1 without replacement)')
print('='*70)

scaler_m = StandardScaler()
R_s = scaler_m.fit_transform(right_df[style_discourse_vars])
L_s = scaler_m.transform(left_df[style_discourse_vars])

dist_matrix = cdist(R_s, L_s, metric='mahalanobis',
                    VI=np.linalg.pinv(np.cov(
                        np.vstack([R_s, L_s]).T)))

# Greedy 1:1 without replacement
matched_mah = []
used_l = set()
for flat_idx in np.argsort(dist_matrix.ravel()):
    r_i = flat_idx // len(left_df)
    l_i = flat_idx % len(left_df)
    if r_i in {p[0] for p in matched_mah} or l_i in used_l:
        continue
    matched_mah.append((r_i, l_i, dist_matrix[r_i, l_i]))
    used_l.add(l_i)
    if len(matched_mah) == min(len(right_df), len(left_df)):
        break

# Caliper: drop pairs with Mahalanobis distance > median + 1.5*IQR
dists = [p[2] for p in matched_mah]
q1, q3 = np.percentile(dists, [25, 75])
caliper = q3 + 1.5 * (q3 - q1)
matched_mah_trimmed = [p for p in matched_mah if p[2] <= caliper]
n_dropped = len(matched_mah) - len(matched_mah_trimmed)
print(f'Pairs before caliper: {len(matched_mah)}')
print(f'Pairs after caliper (d <= {caliper:.2f}): {len(matched_mah_trimmed)} (dropped {n_dropped})')

mr = right_df.iloc[[p[0] for p in matched_mah_trimmed]]
ml = left_df.iloc[[p[1] for p in matched_mah_trimmed]]

bal_mah = balance_table(right_df, left_df, mr, ml, bal_vars)
print('\nMahalanobis Balance:')
for _, r in bal_mah.iterrows():
    print(f'  {r["Variable"]:<22} SMD: {r["SMD_before"]:>+.3f} -> {r["SMD_after"]:>+.3f}')

print(f'Mean |SMD| before: {bal_mah["SMD_before"].abs().mean():.3f}')
print(f'Mean |SMD| after:  {bal_mah["SMD_after"].abs().mean():.3f}')

# Mahalanobis DID
mah_did = []
for r_i, l_i, d in matched_mah_trimmed:
    r_f = right_df.iloc[r_i]['flair']
    l_f = left_df.iloc[l_i]['flair']
    r_pre = flair_daily[(flair_daily['flair']==r_f)&(flair_daily['date']<threshold)]['mean_sim']
    r_post = flair_daily[(flair_daily['flair']==r_f)&(flair_daily['date']>=threshold)]['mean_sim']
    l_pre = flair_daily[(flair_daily['flair']==l_f)&(flair_daily['date']<threshold)]['mean_sim']
    l_post = flair_daily[(flair_daily['flair']==l_f)&(flair_daily['date']>=threshold)]['mean_sim']
    if len(r_pre)<10 or len(r_post)<10 or len(l_pre)<10 or len(l_post)<10:
        continue
    r_d = r_post.mean() - r_pre.mean()
    l_d = l_post.mean() - l_pre.mean()
    mah_did.append({'r_f': r_f, 'l_f': l_f, 'r_d': r_d, 'l_d': l_d, 'did': r_d-l_d})

md = pd.DataFrame(mah_did)
print(f'\nMahalanobis DID: N={len(md)} pairs')
print(f'  DID = {md["did"].mean():+.6f}')
t_m, p_m = stats.ttest_rel(md['r_d'], md['l_d'])
print(f'  Paired t: t={t_m:.4f}, p={p_m:.4f}')
if len(md) >= 6:
    w_m, wp_m = stats.wilcoxon(md['did'])
    print(f'  Wilcoxon: W={w_m:.1f}, p={wp_m:.4f}')
pooled_m = np.sqrt((md['r_d'].std()**2 + md['l_d'].std()**2)/2)
d_m = (md['r_d'].mean() - md['l_d'].mean()) / pooled_m if pooled_m > 0 else 0
print(f'  Cohen d = {d_m:+.4f}')

# Panel regression for Mahalanobis
panel_rows = []
for r_i, l_i, _ in matched_mah_trimmed:
    for flair_name, is_right in [(right_df.iloc[r_i]['flair'], 1), (left_df.iloc[l_i]['flair'], 0)]:
        fd = flair_daily[flair_daily['flair'] == flair_name].copy()
        if len(fd) == 0:
            continue
        fd['right'] = is_right
        fd['post'] = (fd['date'] >= threshold).astype(int)
        fd['right_x_post'] = fd['right'] * fd['post']
        fd['t'] = (fd['date'] - fd['date'].min()).dt.days
        panel_rows.append(fd)

panel_mah = pd.concat(panel_rows, ignore_index=True)
X_pm = sm.add_constant(panel_mah[['right', 'post', 'right_x_post', 't']].astype(float))
m_pm = sm.OLS(panel_mah['mean_sim'].astype(float), X_pm).fit(cov_type='HC1')
print(f'  Panel DID: right×post={m_pm.params["right_x_post"]:.6f} p={m_pm.pvalues["right_x_post"]:.4f} N={len(panel_mah)}')


# ════════════════════════════════════════════════════════════════════════
# FIGURE 2: Flair Heterogeneity – Effect sizes with CI
# ════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('FLAIR HETEROGENEITY ANALYSIS')
print('='*70)

flair_effects = []
for flair_name in features['flair'].unique():
    f_pre = flair_daily[(flair_daily['flair']==flair_name) & (flair_daily['date']<threshold)]['mean_sim']
    f_post = flair_daily[(flair_daily['flair']==flair_name) & (flair_daily['date']>=threshold)]['mean_sim']
    if len(f_pre) < 30 or len(f_post) < 30:
        continue
    delta = f_post.mean() - f_pre.mean()
    se = np.sqrt(f_pre.std()**2/len(f_pre) + f_post.std()**2/len(f_post))
    is_right = features.loc[features['flair']==flair_name, 'right'].values[0]
    flair_effects.append({
        'flair': flair_name, 'delta': delta, 'se': se,
        'ci_lo': delta - 1.96*se, 'ci_hi': delta + 1.96*se,
        'ideology': 'Right' if is_right else 'Left',
        'n_pre': len(f_pre), 'n_post': len(f_post),
    })

eff = pd.DataFrame(flair_effects).sort_values('delta')

# Top 20 by absolute effect
eff_top = pd.concat([eff.head(15), eff.tail(5)]).drop_duplicates()
eff_top = eff_top.sort_values('delta')

fig, ax = plt.subplots(figsize=(8, 9))
colors = {'Right': '#d62728', 'Left': '#1f77b4'}
y_pos = np.arange(len(eff_top))

for i, (_, row) in enumerate(eff_top.iterrows()):
    color = colors[row['ideology']]
    ax.errorbar(row['delta'], i, xerr=[[row['delta']-row['ci_lo']], [row['ci_hi']-row['delta']]],
                fmt='o', color=color, markersize=5, capsize=3, linewidth=1.2)

ax.axvline(x=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
ax.set_yticks(y_pos)
ax.set_yticklabels(eff_top['flair'], fontsize=8)
ax.set_xlabel('Pre/Post Change in Within-Flair Similarity ($\\Delta$)', fontsize=10)
ax.set_title('Flair-Level Heterogeneity in Post-ChatGPT Similarity Change', fontsize=11, fontweight='bold')

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=colors['Right'], label='Right-wing'),
                   Patch(facecolor=colors['Left'], label='Left-wing')]
ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
ax.grid(axis='x', alpha=0.2)
plt.tight_layout()
plt.savefig('Paper/figures/flair_heterogeneity.pdf', bbox_inches='tight', dpi=300)
plt.close()
print('Saved: Paper/figures/flair_heterogeneity.pdf')

# Print effect sizes for top flairs
print('\nTop flairs by |effect|:')
eff_abs = eff.copy()
eff_abs['abs_delta'] = eff_abs['delta'].abs()
for _, row in eff_abs.sort_values('abs_delta', ascending=False).head(20).iterrows():
    sig = '***' if abs(row['delta']/row['se']) > 3.29 else '**' if abs(row['delta']/row['se']) > 2.58 else '*' if abs(row['delta']/row['se']) > 1.96 else ''
    print(f'  {row["flair"]:<25} {row["ideology"]:<6} Δ={row["delta"]:+.4f} ± {1.96*row["se"]:.4f} {sig}')


# ════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE FOR LATEX (all matching specs)
# ════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('LATEX-READY SUMMARY')
print('='*70)

# Run Spec 1 and 3 quickly for the table
for spec_name, mvars in [('Spec 1 (Style)', style_vars), ('Spec 3 (Full)', full_vars)]:
    X_tmp = features[mvars].values
    X_tmp_s = StandardScaler().fit_transform(X_tmp)
    lg = LogisticRegression(max_iter=2000, C=0.1)
    lg.fit(X_tmp_s, features['right'].values)
    ps_tmp = lg.predict_proba(X_tmp_s)[:, 1]
    f_tmp = features.copy()
    f_tmp['ps'] = ps_tmp
    r_tmp = f_tmp[f_tmp['right']==1].reset_index(drop=True)
    l_tmp = f_tmp[f_tmp['right']==0].reset_index(drop=True)
    nn_t = NearestNeighbors(n_neighbors=1)
    nn_t.fit(l_tmp[['ps']].values)
    did_tmp = []
    for i, row in r_tmp.iterrows():
        _, ind = nn_t.kneighbors([[row['ps']]])
        l_row = l_tmp.iloc[ind[0][0]]
        r_pre = flair_daily[(flair_daily['flair']==row['flair'])&(flair_daily['date']<threshold)]['mean_sim']
        r_post = flair_daily[(flair_daily['flair']==row['flair'])&(flair_daily['date']>=threshold)]['mean_sim']
        l_pre = flair_daily[(flair_daily['flair']==l_row['flair'])&(flair_daily['date']<threshold)]['mean_sim']
        l_post = flair_daily[(flair_daily['flair']==l_row['flair'])&(flair_daily['date']>=threshold)]['mean_sim']
        if len(r_pre)<10 or len(r_post)<10 or len(l_pre)<10 or len(l_post)<10:
            continue
        r_d = r_post.mean() - r_pre.mean()
        l_d = l_post.mean() - l_pre.mean()
        did_tmp.append({'r_d': r_d, 'l_d': l_d, 'did': r_d - l_d})
    dt = pd.DataFrame(did_tmp)
    t_t, p_t = stats.ttest_rel(dt['r_d'], dt['l_d'])
    w_t, wp_t = stats.wilcoxon(dt['did']) if len(dt)>=6 else (0, 1)
    pl = np.sqrt((dt['r_d'].std()**2+dt['l_d'].std()**2)/2)
    cd = (dt['r_d'].mean()-dt['l_d'].mean())/pl if pl>0 else 0
    print(f'{spec_name}: N={len(dt)}, DID={dt["did"].mean():+.4f}, t={t_t:.3f}, p={p_t:.4f}, d={cd:+.3f}')

# Spec 2 already computed
print(f'Spec 2 (Style+Disc): N={len(did_df)}, DID={did_df["did"].mean():+.4f}, t={t_s:.3f}, p={p_v:.4f}, d={d:+.3f}')
print(f'Mahalanobis: N={len(md)}, DID={md["did"].mean():+.4f}, t={t_m:.3f}, p={p_m:.4f}, d={d_m:+.3f}')

print('\nAll done.')
