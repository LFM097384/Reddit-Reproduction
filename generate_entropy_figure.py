"""Generate paper-ready entropy figure: 2-panel focused on key results."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
import statsmodels.api as sm

FIG_DIR = 'Paper/figures'
CHATGPT_DATE = '2022-12-01'

monthly = pd.read_csv('data/monthly_entropy.csv')
monthly['date'] = pd.to_datetime(monthly['year_month'] + '-01')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# ─── Panel A: Word Entropy SD (consistency) ──────────────────────────
# This is the strongest result: d=-1.15 for Right

for ideo, color, marker in [('Left', '#2166ac', 'o'), ('Right', '#b2182b', 's')]:
    sub = monthly[monthly['ideology'] == ideo].sort_values('date')
    ax1.plot(sub['date'], sub['word_ent_std'], color=color, marker=marker,
             markersize=3, linewidth=1, alpha=0.7, label=ideo)

    # Add ITS fit lines
    sub = sub.copy()
    sub['t'] = np.arange(len(sub))
    sub['post'] = (sub['date'] >= CHATGPT_DATE).astype(int)
    sub['t_post'] = sub['t'] * sub['post']
    X = sm.add_constant(sub[['t', 'post', 't_post']])
    model = sm.OLS(sub['word_ent_std'], X).fit()
    ax1.plot(sub['date'], model.fittedvalues, color=color, linewidth=2, alpha=0.5, linestyle='--')

ax1.axvline(pd.to_datetime(CHATGPT_DATE), color='grey', linestyle='--', linewidth=1, alpha=0.7,
            label='ChatGPT launch')
ax1.set_ylabel('Within-month SD of Word Entropy', fontsize=11)
ax1.set_xlabel('')
ax1.set_title('(a) Word Entropy Consistency', fontsize=12, fontweight='bold')
ax1.legend(fontsize=9, loc='lower left')
ax1.grid(alpha=0.3)
ax1.annotate('Right: $d = -1.15$, $p < 0.0001$', xy=(0.98, 0.95),
             xycoords='axes fraction', ha='right', va='top', fontsize=9,
             bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

# ─── Panel B: |R-L| Char Entropy Gap ─────────────────────────────────
left = monthly[monthly['ideology'] == 'Left'].sort_values('date').set_index('year_month')
right = monthly[monthly['ideology'] == 'Right'].sort_values('date').set_index('year_month')
common = left.index.intersection(right.index)

gap = abs(right.loc[common, 'char_ent_mean'].values - left.loc[common, 'char_ent_mean'].values)
dates = pd.to_datetime([ym + '-01' for ym in common])

ax2.plot(dates, gap, color='#4a1486', marker='D', markersize=3, linewidth=1, alpha=0.7)
ax2.axvline(pd.to_datetime(CHATGPT_DATE), color='grey', linestyle='--', linewidth=1, alpha=0.7,
            label='ChatGPT launch')

# ITS fit on gap
gap_df = pd.DataFrame({'date': dates, 'gap': gap})
gap_df = gap_df.sort_values('date')
gap_df['t'] = np.arange(len(gap_df))
gap_df['post'] = (gap_df['date'] >= CHATGPT_DATE).astype(int)
gap_df['t_post'] = gap_df['t'] * gap_df['post']
X = sm.add_constant(gap_df[['t', 'post', 't_post']])
model = sm.OLS(gap_df['gap'], X).fit()
ax2.plot(dates, model.fittedvalues, color='#4a1486', linewidth=2, alpha=0.5, linestyle='--')

ax2.set_ylabel('$|\\bar{H}_R - \\bar{H}_L|$ (Char Entropy)', fontsize=11)
ax2.set_xlabel('')
ax2.set_title('(b) Cross-group Entropy Convergence', fontsize=12, fontweight='bold')
ax2.legend(fontsize=9)
ax2.grid(alpha=0.3)
ax2.annotate('Post gap: $p = 0.047$', xy=(0.98, 0.95),
             xycoords='axes fraction', ha='right', va='top', fontsize=9,
             bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/entropy_mechanism.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/entropy_mechanism.png', dpi=150, bbox_inches='tight')
print(f"Saved: {FIG_DIR}/entropy_mechanism.pdf")
plt.close('all')
