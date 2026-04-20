"""
Compute each flair's pre-treatment linguistic distance to the discourse center
using WRITING STYLE features (not high-dimensional embeddings).

Embedding centroids suffer from concentration-of-measure: 768-dim cosine distances
between topic-overlapping groups are effectively zero. Style features capture the
register differences that the theory actually predicts.

Approach:
1. Load pre-computed style features per flair
2. Standardize the style feature matrix
3. Compute grand centroid and Left-ideology centroid
4. Measure Mahalanobis distance from each flair to center
5. Correlate with post-treatment change in within-group similarity
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.spatial.distance import mahalanobis
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
import warnings, os
warnings.filterwarnings('ignore')

OUT_DIR = 'data'
FIG_DIR = 'Paper/figures'
os.makedirs(FIG_DIR, exist_ok=True)

# ─── 1. Load style features ────────────────────────────────────────────

style = pd.read_csv(f'{OUT_DIR}/flair_style_features.csv')
print(f"Style features: {style.shape[0]} flairs, {style.shape[1]} columns")
print(f"Columns: {style.columns.tolist()}")

# Style feature columns (exclude identifiers and structural vars)
style_cols = [
    'mean_text_len', 'mean_n_words', 'words_per_sentence',
    'mean_unique_ratio', 'type_token_ratio',
    'excl_per_comment', 'quest_per_comment', 'period_per_comment',
    'comma_per_comment', 'frac_questions',
    'mean_upper_ratio', 'mean_word_length',
]
# Note: exclude mean_score, share_askcons (structural, not style)
# Also exclude quote_per_comment (sparse)

print(f"Using {len(style_cols)} style features for distance:")
for c in style_cols:
    print(f"  {c}: mean={style[c].mean():.4f}, std={style[c].std():.4f}")

# ─── 2. Load post-treatment change data ────────────────────────────────

daily = pd.read_csv(f'{OUT_DIR}/daily_deberta_flair.csv')
daily['date'] = pd.to_datetime(daily['date'])
daily['post'] = (daily['date'] >= '2022-12-01').astype(int)

flair_change = []
for fl in style['flair'].unique():
    fl_data = daily[daily['flair'] == fl].copy()
    if len(fl_data) < 60:
        continue
    pre_data = fl_data[fl_data['post'] == 0].copy()
    post_data = fl_data[fl_data['post'] == 1].copy()
    if len(pre_data) < 30 or len(post_data) < 30:
        continue
    
    # Raw pre/post means
    pre_sim = pre_data['mean_sim'].mean()
    post_sim = post_data['mean_sim'].mean()
    
    # Detrended change: compute pre-treatment slope, extrapolate, measure deviation
    pre_data = pre_data.sort_values('date')
    pre_data['t'] = np.arange(len(pre_data))
    if len(pre_data) >= 10:
        slope_pre, intercept_pre, _, _, _ = stats.linregress(pre_data['t'], pre_data['mean_sim'])
        # Counterfactual: what would post look like if pre-trend continued?
        T_post_start = len(pre_data)
        T_post_end = T_post_start + len(post_data)
        counterfactual_post = intercept_pre + slope_pre * np.arange(T_post_start, T_post_end)
        counterfactual_mean = counterfactual_post.mean()
        # Detrended effect = actual post mean - counterfactual post mean
        detrended_delta = post_sim - counterfactual_mean
    else:
        slope_pre = 0.0
        detrended_delta = post_sim - pre_sim
    
    flair_change.append({
        'flair': fl,
        'pre_mean_sim': pre_sim,
        'post_mean_sim': post_sim,
        'delta_sim': post_sim - pre_sim,
        'detrended_delta': detrended_delta,
        'pre_slope': slope_pre,
        'pre_daily_n': pre_data['n_comments'].mean(),
        'post_daily_n': post_data['n_comments'].mean(),
    })

change_df = pd.DataFrame(flair_change)
print(f"\nFlairs with sufficient daily data: {len(change_df)}")

# Merge
merged = style.merge(change_df, on='flair', how='inner')
merged = merged.dropna(subset=style_cols + ['delta_sim'])
print(f"Merged dataset: {len(merged)} flairs")

# ─── 3. Compute standardized distances ─────────────────────────────────

X = merged[style_cols].values
scaler = StandardScaler()
X_std = scaler.fit_transform(X)

# Grand centroid (mean in standardized space = 0 by definition, so use raw)
# More meaningful: weighted centroid or Left-ideology centroid as "AI center" proxy
left_mask = merged['ideology'] == 'Left'
right_mask = merged['ideology'] == 'Right'

# (A) Distance to grand centroid (Euclidean in standardized space)
grand_center = X_std.mean(axis=0)  # should be ~0
merged['dist_eucl_grand'] = np.sqrt(((X_std - grand_center) ** 2).sum(axis=1))

# (B) Distance to Left centroid (proxy for AI-implied style center)
left_center = X_std[left_mask.values].mean(axis=0)
merged['dist_eucl_left'] = np.sqrt(((X_std - left_center) ** 2).sum(axis=1))

# (C) Mahalanobis distance to grand centroid
cov_matrix = np.cov(X_std.T)
try:
    cov_inv = np.linalg.inv(cov_matrix)
    merged['dist_mahal_grand'] = [
        mahalanobis(X_std[i], grand_center, cov_inv) for i in range(len(X_std))
    ]
except np.linalg.LinAlgError:
    # If singular, use pseudo-inverse
    cov_inv = np.linalg.pinv(cov_matrix)
    merged['dist_mahal_grand'] = [
        mahalanobis(X_std[i], grand_center, cov_inv) for i in range(len(X_std))
    ]

# (D) PCA distance: project to 2D, compute distance there (for visualization)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_std)
merged['pc1'] = X_pca[:, 0]
merged['pc2'] = X_pca[:, 1]
pc_center = X_pca.mean(axis=0)
merged['dist_pca'] = np.sqrt(((X_pca - pc_center) ** 2).sum(axis=1))

print(f"\nPCA variance explained: {pca.explained_variance_ratio_}")

# ─── 4. Statistical analysis ──────────────────────────────────────────

print("\n" + "=" * 70)
print("P2 TEST: Pre-treatment style distance predicts Δ(within-group sim)")
print("=" * 70)

# Test both raw and detrended
for outcome_name, outcome_col in [('Raw Δsim', 'delta_sim'), ('Detrended Δsim', 'detrended_delta')]:
    print(f"\n{'='*50}")
    print(f"Outcome: {outcome_name}")
    print(f"{'='*50}")
    for dist_name in ['dist_eucl_grand', 'dist_eucl_left', 'dist_mahal_grand', 'dist_pca']:
        r_val, p_val = stats.pearsonr(merged[dist_name], merged[outcome_col])
        rho, p_rho = stats.spearmanr(merged[dist_name], merged[outcome_col])
        print(f"\n  {dist_name}:")
        print(f"    Pearson r = {r_val:.4f} (p = {p_val:.4f})")
        print(f"    Spearman ρ = {rho:.4f} (p = {p_rho:.4f})")

# Primary analysis: detrended delta vs dist_eucl_left
dist_col = 'dist_eucl_left'
outcome_col = 'detrended_delta'
print(f"\n--- PRIMARY SPECIFICATION: {dist_col} → {outcome_col} ---")
r_all, p_all = stats.pearsonr(merged[dist_col], merged[outcome_col])
rho_all, p_rho_all = stats.spearmanr(merged[dist_col], merged[outcome_col])
print(f"  Overall: r = {r_all:.4f} (p = {p_all:.4f}), ρ = {rho_all:.4f} (p = {p_rho_all:.4f})")

# By ideology
for ideo in ['Left', 'Right']:
    sub = merged[merged['ideology'] == ideo]
    r_i, p_i = stats.pearsonr(sub[dist_col], sub[outcome_col])
    print(f"  {ideo}: r = {r_i:.4f} (p = {p_i:.4f}), n = {len(sub)}")

# OLS
slope, intercept, r_ols, p_ols, se = stats.linregress(merged[dist_col], merged[outcome_col])
print(f"  OLS: detrended_Δ = {intercept:.6f} + {slope:.6f} × distance")
print(f"  R² = {r_ols**2:.4f}, slope SE = {se:.6f}")

# Quartile test
q25, q75 = merged[dist_col].quantile([0.25, 0.75])
close = merged[merged[dist_col] <= q25]
far = merged[merged[dist_col] >= q75]
t_q, p_q = stats.ttest_ind(far[outcome_col], close[outcome_col])
print(f"\nQuartile test (detrended):")
print(f"  Close (Q1, n={len(close)}): mean detrended Δ = {close[outcome_col].mean():.6f}")
print(f"  Far (Q4, n={len(far)}): mean detrended Δ = {far[outcome_col].mean():.6f}")
print(f"  t = {t_q:.3f}, p = {p_q:.4f}")

# Also try: distance predicts |detrended_delta| (magnitude regardless of direction)
merged['abs_detrended'] = merged['detrended_delta'].abs()
r_abs, p_abs = stats.pearsonr(merged[dist_col], merged['abs_detrended'])
print(f"\n  Distance vs |detrended Δ|: r = {r_abs:.4f} (p = {p_abs:.4f})")

# Also try: dist_to_left for Right flairs only (theory-relevant subsample)
right_only = merged[merged['ideology'] == 'Right']
r_right, p_right = stats.pearsonr(right_only[dist_col], right_only[outcome_col])
print(f"  Right-only: r = {r_right:.4f} (p = {p_right:.4f}), n = {len(right_only)}")

# ─── KEY TEST: Right vs Left distance (P1 validation) ──────────────────

print(f"\n{'='*70}")
print("P1 VALIDATION: Are Right flairs further from the discourse center?")
print(f"{'='*70}")
left_dists = merged.loc[merged['ideology'] == 'Left', dist_col]
right_dists = merged.loc[merged['ideology'] == 'Right', dist_col]
t_ideo, p_ideo = stats.ttest_ind(right_dists, left_dists)
u_stat, p_mann = stats.mannwhitneyu(right_dists, left_dists, alternative='greater')
d_ideo = (right_dists.mean() - left_dists.mean()) / np.sqrt(
    (right_dists.var() * (len(right_dists)-1) + left_dists.var() * (len(left_dists)-1)) /
    (len(right_dists) + len(left_dists) - 2))
print(f"  Left mean:  {left_dists.mean():.3f} ± {left_dists.std():.3f} (n={len(left_dists)})")
print(f"  Right mean: {right_dists.mean():.3f} ± {right_dists.std():.3f} (n={len(right_dists)})")
print(f"  t = {t_ideo:.3f}, p = {p_ideo:.4f}")
print(f"  Mann-Whitney U (one-sided Right > Left): p = {p_mann:.4f}")
print(f"  Cohen's d = {d_ideo:.3f}")

# ─── WEIGHTED REGRESSION (weight by sqrt of pre-treatment comment count) ──

print(f"\n{'='*70}")
print("WEIGHTED REGRESSION (√n_comments weight)")
print(f"{'='*70}")
weights = np.sqrt(merged['pre_daily_n'].values)
# WLS
import statsmodels.api as sm
X_wls = sm.add_constant(merged[dist_col].values)
mod_raw = sm.WLS(merged['delta_sim'].values, X_wls, weights=weights).fit()
print(f"  Raw Δsim ~ distance: β = {mod_raw.params[1]:.6f}, p = {mod_raw.pvalues[1]:.4f}, R² = {mod_raw.rsquared:.4f}")
mod_det = sm.WLS(merged[outcome_col].values, X_wls, weights=weights).fit()
print(f"  Detrended ~ distance: β = {mod_det.params[1]:.6f}, p = {mod_det.pvalues[1]:.4f}, R² = {mod_det.rsquared:.4f}")

# Also: binary regression: is Right a predictor of larger detrended change?
X_binary = sm.add_constant(merged['right'].values)
mod_binary = sm.WLS(merged[outcome_col].values, X_binary, weights=weights).fit()
print(f"  Detrended ~ is_Right: β = {mod_binary.params[1]:.6f}, p = {mod_binary.pvalues[1]:.4f}")

# By ideology
for ideo in ['Left', 'Right']:
    sub = merged[merged['ideology'] == ideo]
    r_i, p_i = stats.pearsonr(sub[dist_col], sub['delta_sim'])
    print(f"  {ideo}: r = {r_i:.4f} (p = {p_i:.4f}), n = {len(sub)}")

# OLS
slope, intercept, r_ols, p_ols, se = stats.linregress(merged[dist_col], merged['delta_sim'])
print(f"  OLS: Δsim = {intercept:.6f} + {slope:.6f} × distance")
print(f"  R² = {r_ols**2:.4f}, slope SE = {se:.6f}")

# Quartile test
q25, q75 = merged[dist_col].quantile([0.25, 0.75])
close = merged[merged[dist_col] <= q25]
far = merged[merged[dist_col] >= q75]
t_q, p_q = stats.ttest_ind(far['delta_sim'], close['delta_sim'])
print(f"\nQuartile test:")
print(f"  Close (Q1, n={len(close)}): mean Δ = {close['delta_sim'].mean():.4f}")
print(f"  Far (Q4, n={len(far)}): mean Δ = {far['delta_sim'].mean():.4f}")
print(f"  t = {t_q:.3f}, p = {p_q:.4f}")

# Key flairs
print("\nKey flairs (sorted by distance):")
key_flairs = ['Conservative', 'Liberal', 'Progressive', 'Libertarian',
              'Social Democrat', 'Constitutionalist', 'Center Left', 'Democrat',
              'Classical Liberal', 'Republican', 'Social Democracy']
for fl in key_flairs:
    row = merged[merged['flair'] == fl]
    if len(row):
        r = row.iloc[0]
        print(f"  {fl:25s} dist={r[dist_col]:.3f}  raw_Δ={r['delta_sim']:.4f}  detrended_Δ={r[outcome_col]:.4f}  ideo={r['ideology']}")

# Ideology-level means
print("\nIdeology-level distance means:")
print(merged.groupby('ideology')[[dist_col, 'delta_sim', outcome_col]].agg(['mean', 'std']))

# ─── 5. Scatter plot ──────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 5.5))

left_df = merged[merged['ideology'] == 'Left']
right_df = merged[merged['ideology'] == 'Right']

ax.scatter(left_df[dist_col], left_df[outcome_col],
           c='#2166ac', alpha=0.65, s=50, label='Left', edgecolors='white', linewidth=0.4, zorder=3)
ax.scatter(right_df[dist_col], right_df[outcome_col],
           c='#b2182b', alpha=0.65, s=50, label='Right', edgecolors='white', linewidth=0.4, zorder=3)

# Regression line
x_line = np.linspace(merged[dist_col].min() - 0.1, merged[dist_col].max() + 0.1, 100)
y_line = intercept + slope * x_line
ax.plot(x_line, y_line, 'k--', linewidth=1.5, alpha=0.6, zorder=2)

# 95% CI band
n = len(merged)
x_mean = merged[dist_col].mean()
ss_x = ((merged[dist_col] - x_mean) ** 2).sum()
resid_var = ((merged[outcome_col] - (intercept + slope * merged[dist_col])) ** 2).sum() / (n - 2)
se_pred = np.sqrt(resid_var * (1/n + (x_line - x_mean)**2 / ss_x))
t_crit = stats.t.ppf(0.975, n - 2)
ax.fill_between(x_line, y_line - t_crit * se_pred, y_line + t_crit * se_pred,
                alpha=0.12, color='grey', zorder=1)

# Annotate key flairs
for fl in ['Conservative', 'Liberal', 'Progressive', 'Libertarian',
           'Constitutionalist', 'Democrat', 'Classical Liberal', 'Republican']:
    row = merged[merged['flair'] == fl]
    if len(row):
        r = row.iloc[0]
        offsets = {
            'Conservative': (5, -8), 'Liberal': (5, 5), 'Progressive': (-60, -10),
            'Libertarian': (5, 5), 'Constitutionalist': (5, -8),
            'Democrat': (5, 5), 'Classical Liberal': (5, 5), 'Republican': (5, 5),
        }
        ox, oy = offsets.get(fl, (5, 3))
        ax.annotate(fl, (r[dist_col], r[outcome_col]),
                    fontsize=7.5, ha='left', va='bottom',
                    xytext=(ox, oy), textcoords='offset points',
                    arrowprops=dict(arrowstyle='-', color='grey', lw=0.5) if abs(ox) > 10 else None)

ax.axhline(0, color='grey', linewidth=0.5, linestyle=':', zorder=1)
ax.set_xlabel('Pre-treatment stylistic distance from discourse center', fontsize=11)
ax.set_ylabel('Detrended Δ within-group similarity', fontsize=11)
ax.set_title(f'Linguistic Distance Predicts Homogenization Magnitude\n'
             f'Pearson r = {r_all:.3f}  (p = {p_all:.3f}),  '
             f'Spearman ρ = {rho_all:.3f}  (p = {p_rho_all:.3f})', fontsize=10)
ax.legend(frameon=True, fontsize=9, loc='upper right')
ax.tick_params(labelsize=9)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/distance_scatter.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/distance_scatter.png', dpi=150, bbox_inches='tight')
print(f"\nScatter saved to {FIG_DIR}/distance_scatter.pdf")

# ─── 6. PCA bi-plot with ideology coloring ────────────────────────────

fig, ax = plt.subplots(figsize=(7, 5.5))

# Color by delta_sim using diverging colormap
vmin = merged['delta_sim'].quantile(0.05)
vmax = merged['delta_sim'].quantile(0.95)
vabs = max(abs(vmin), abs(vmax))

scatter = ax.scatter(merged['pc1'], merged['pc2'],
                     c=merged['delta_sim'], cmap='RdBu_r',
                     vmin=-vabs, vmax=vabs,
                     s=60, alpha=0.7, edgecolors='white', linewidth=0.4)

# Mark ideology with shapes
for _, r in right_df.iterrows():
    ax.plot(r['pc1'], r['pc2'], 's', ms=3, color='none',
            markeredgecolor='black', markeredgewidth=0.7)

cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
cbar.set_label('Δ within-group similarity', fontsize=9)

# Annotate key flairs
for fl in ['Conservative', 'Liberal', 'Progressive', 'Libertarian',
           'Democrat', 'Classical Liberal']:
    row = merged[merged['flair'] == fl]
    if len(row):
        r = row.iloc[0]
        ax.annotate(fl, (r['pc1'], r['pc2']),
                    fontsize=7, ha='left', va='bottom',
                    xytext=(4, 4), textcoords='offset points')

ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)', fontsize=10)
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)', fontsize=10)
ax.set_title('Writing Style Space: Flair Positions Colored by Post-ChatGPT Change', fontsize=10)
ax.tick_params(labelsize=9)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/pca_style_space.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/pca_style_space.png', dpi=150, bbox_inches='tight')
print(f"PCA plot saved to {FIG_DIR}/pca_style_space.pdf")

# ─── 7. Distance distribution and quartile bar chart ──────────────────

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

# Left panel: distance by ideology
for ideo, color in [('Left', '#2166ac'), ('Right', '#b2182b')]:
    sub = merged[merged['ideology'] == ideo]
    axes[0].hist(sub[dist_col], bins=12, alpha=0.5, color=color,
                 label=ideo, density=True)
axes[0].set_xlabel('Stylistic distance from center', fontsize=10)
axes[0].set_ylabel('Density', fontsize=10)
axes[0].legend(fontsize=9)
axes[0].set_title('Pre-treatment distance distribution', fontsize=10)

# Right panel: quartile × ideology
merged['dist_q'] = pd.qcut(merged[dist_col], 4,
                            labels=['Q1\n(closest)', 'Q2', 'Q3', 'Q4\n(farthest)'])
q_ideo = merged.groupby(['dist_q', 'ideology'])[outcome_col].agg(['mean', 'sem']).reset_index()

# Bar plot
bar_width = 0.35
q_labels = ['Q1\n(closest)', 'Q2', 'Q3', 'Q4\n(farthest)']
x = np.arange(len(q_labels))

for i, (ideo, color) in enumerate([('Left', '#2166ac'), ('Right', '#b2182b')]):
    ideo_data = q_ideo[q_ideo['ideology'] == ideo]
    vals = []
    errs = []
    for ql in q_labels:
        row = ideo_data[ideo_data['dist_q'] == ql]
        if len(row):
            vals.append(row['mean'].values[0])
            errs.append(row['sem'].values[0] * 1.96)
        else:
            vals.append(0)
            errs.append(0)
    axes[1].bar(x + i * bar_width - bar_width/2, vals, bar_width,
                yerr=errs, label=ideo, color=color, alpha=0.7, capsize=3)

axes[1].axhline(0, color='grey', linewidth=0.5, linestyle=':')
axes[1].set_xticks(x)
axes[1].set_xticklabels(q_labels, fontsize=8)
axes[1].set_ylabel('Mean detrended Δ similarity', fontsize=10)
axes[1].set_title('Change by distance quartile', fontsize=10)
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/distance_distribution.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/distance_distribution.png', dpi=150, bbox_inches='tight')
print(f"Distribution plot saved to {FIG_DIR}/distance_distribution.pdf")

plt.close('all')

# ─── 8. Save full results ─────────────────────────────────────────────

merged.to_csv(f'{OUT_DIR}/flair_distance_analysis.csv', index=False)
print(f"\nFull results saved to {OUT_DIR}/flair_distance_analysis.csv")
print("Done!")
