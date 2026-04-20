"""
Feature-level mechanism decomposition:
For each writing style feature, check whether Right's pre-to-post change
moves in the DIRECTION of ChatGPT's profile.

This directly tests the mechanism: AI exposure → style convergence toward AI register.
No parallel trends assumption needed — just directional consistency.
"""

import json
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
import warnings
warnings.filterwarnings('ignore')

OUT_DIR = 'data'
FIG_DIR = 'Paper/figures'
HC3_PATH = r'F:\huggingface_cache\hub\datasets--Hello-SimpleAI--HC3\snapshots\4d0ff18143b5a7e1b1e79beb540c04549d1e59d3\all.jsonl'
CHATGPT_DATE = '2022-12-01'

RATE_COLS = [
    'words_per_sentence',
    'excl_rate', 'quest_rate', 'period_rate', 'comma_rate',
    'frac_questions', 'upper_ratio', 'mean_word_length',
]

FEATURE_LABELS = {
    'words_per_sentence': 'Words/sentence',
    'excl_rate': 'Exclamation rate',
    'quest_rate': 'Question mark rate',
    'period_rate': 'Period rate',
    'comma_rate': 'Comma rate',
    'frac_questions': 'Question sentence %',
    'upper_ratio': 'Uppercase ratio',
    'mean_word_length': 'Mean word length',
}

# ─── 1. Compute AI feature profile ────────────────────────────────────

def compute_features(texts_series):
    b = texts_series
    text_len = b.str.len()
    n_spaces = b.str.count(' ')
    n_words = (n_spaces + 1).clip(lower=1)
    n_sentences = b.str.count(r'[.!?]+').clip(lower=1)
    excl = b.str.count('!')
    quest = b.str.count(r'\?')
    period = b.str.count(r'\.')
    comma = b.str.count(',')
    total_alpha = b.str.count(r'[a-zA-Z]').clip(lower=1)
    total_upper = b.str.count(r'[A-Z]')

    return pd.DataFrame({
        'words_per_sentence': (n_words / n_sentences).values,
        'excl_rate': (excl / n_words * 100).values,
        'quest_rate': (quest / n_words * 100).values,
        'period_rate': (period / n_words * 100).values,
        'comma_rate': (comma / n_words * 100).values,
        'frac_questions': (quest / n_sentences).values,
        'upper_ratio': (total_upper / total_alpha).values,
        'mean_word_length': ((text_len - n_spaces) / n_words).values,
    })


print("Loading HC3 ChatGPT corpus...")
chatgpt_texts = []
with open(HC3_PATH, 'r', encoding='utf-8') as fh:
    for line in fh:
        row = json.loads(line)
        for text in row.get('chatgpt_answers', []):
            if isinstance(text, str) and len(text) >= 20:
                chatgpt_texts.append(text)

ai_feats = compute_features(pd.Series(chatgpt_texts))
ai_means = ai_feats[RATE_COLS].mean()
print(f"AI centroid computed from {len(chatgpt_texts)} texts")

# ─── 2. Load monthly Reddit data ──────────────────────────────────────

monthly = pd.read_csv(f'{OUT_DIR}/monthly_style_features.csv')
monthly['date'] = pd.to_datetime(monthly['year_month'] + '-01')

# Compute rate features for monthly
monthly['excl_rate'] = monthly['excl_per_comment'] / monthly['n_words'].clip(lower=1) * 100
monthly['quest_rate'] = monthly['quest_per_comment'] / monthly['n_words'].clip(lower=1) * 100
monthly['period_rate'] = monthly['period_per_comment'] / monthly['n_words'].clip(lower=1) * 100
monthly['comma_rate'] = monthly['comma_per_comment'] / monthly['n_words'].clip(lower=1) * 100

# ─── 3. Per-feature analysis ──────────────────────────────────────────

print(f"\n{'='*80}")
print("FEATURE-LEVEL MECHANISM DECOMPOSITION")
print(f"{'='*80}")
print(f"{'Feature':25s} {'AI val':>8s} {'L pre':>8s} {'L post':>8s} {'L Δ':>8s} {'R pre':>8s} {'R post':>8s} {'R Δ':>8s} {'R→AI?':>6s}")
print("-" * 105)

results = []
for col in RATE_COLS:
    ai_val = ai_means[col]

    for ideo in ['Left', 'Right']:
        sub = monthly[monthly['ideology'] == ideo]
        pre = sub[sub['date'] < CHATGPT_DATE][col]
        post = sub[sub['date'] >= CHATGPT_DATE][col]
        results.append({
            'feature': col,
            'ideology': ideo,
            'ai_value': ai_val,
            'pre_mean': pre.mean(),
            'post_mean': post.mean(),
            'pre_std': pre.std(),
            'post_std': post.std(),
            'delta': post.mean() - pre.mean(),
            't_stat': stats.ttest_ind(post, pre).statistic,
            'p_value': stats.ttest_ind(post, pre).pvalue,
        })

res_df = pd.DataFrame(results)

# For each feature: direction toward AI = same sign as (AI - pre_mean)
for col in RATE_COLS:
    ai_val = ai_means[col]
    left_row = res_df[(res_df['feature'] == col) & (res_df['ideology'] == 'Left')].iloc[0]
    right_row = res_df[(res_df['feature'] == col) & (res_df['ideology'] == 'Right')].iloc[0]

    # Direction toward AI for Right
    direction_to_ai = ai_val - right_row['pre_mean']  # positive means AI is higher
    r_delta = right_row['delta']
    toward_ai = (np.sign(r_delta) == np.sign(direction_to_ai)) if abs(r_delta) > 1e-10 else False

    print(f"{FEATURE_LABELS[col]:25s} {ai_val:8.4f} "
          f"{left_row['pre_mean']:8.4f} {left_row['post_mean']:8.4f} {left_row['delta']:+8.4f} "
          f"{right_row['pre_mean']:8.4f} {right_row['post_mean']:8.4f} {right_row['delta']:+8.4f} "
          f"{'  ✓' if toward_ai else '  ✗':>6s}")

# Summary: how many features moved toward AI?
print(f"\n{'='*80}")
print("SUMMARY: Did Right move toward AI profile?")
print(f"{'='*80}")

toward_count = 0
total_count = len(RATE_COLS)
feature_details = []

for col in RATE_COLS:
    ai_val = ai_means[col]
    right_row = res_df[(res_df['feature'] == col) & (res_df['ideology'] == 'Right')].iloc[0]
    left_row = res_df[(res_df['feature'] == col) & (res_df['ideology'] == 'Left')].iloc[0]

    dir_to_ai = ai_val - right_row['pre_mean']
    r_delta = right_row['delta']
    l_delta = left_row['delta']
    toward = (np.sign(r_delta) == np.sign(dir_to_ai)) if abs(r_delta) > 1e-10 else False
    toward_count += int(toward)

    # Differential: did Right move MORE toward AI than Left?
    # For this, compute normalized movement: Δ / max_possible (= AI - pre)
    if abs(dir_to_ai) > 1e-10:
        r_frac = r_delta / dir_to_ai  # fraction of gap closed
    else:
        r_frac = 0

    l_dir_to_ai = ai_val - left_row['pre_mean']
    if abs(l_dir_to_ai) > 1e-10:
        l_frac = l_delta / l_dir_to_ai
    else:
        l_frac = 0

    feature_details.append({
        'feature': col,
        'label': FEATURE_LABELS[col],
        'ai_value': ai_val,
        'right_pre': right_row['pre_mean'],
        'right_delta': r_delta,
        'right_p': right_row['p_value'],
        'left_pre': left_row['pre_mean'],
        'left_delta': l_delta,
        'left_p': left_row['p_value'],
        'right_toward_ai': toward,
        'right_frac_closed': r_frac,
        'left_frac_closed': l_frac,
    })

    direction_word = "toward" if toward else "AWAY"
    print(f"  {FEATURE_LABELS[col]:25s}: Right moved {direction_word:6s} AI "
          f"(Δ={r_delta:+.4f}, gap closed: {r_frac:.1%})")

print(f"\n  Right moved toward AI on {toward_count}/{total_count} features")

# Binomial test: is toward_count significantly > chance (50%)?
binom_p = stats.binomtest(toward_count, total_count, 0.5, alternative='greater').pvalue
print(f"  Binomial test (H0: 50% chance): p = {binom_p:.4f}")

# ─── 4. Pre-trend direction check ─────────────────────────────────────

print(f"\n{'='*80}")
print("PRE-TREND DIRECTION CHECK")
print("For each feature: was Right already trending toward AI BEFORE ChatGPT?")
print(f"{'='*80}")
print(f"{'Feature':25s} {'R pre-slope':>12s} {'Toward AI?':>10s} {'p-value':>10s} {'Post Δ dir':>10s} {'Reversal?':>10s}")
print("-" * 80)

import statsmodels.api as sm

r_pre = monthly[(monthly['ideology'] == 'Right') & (monthly['date'] < CHATGPT_DATE)].copy()
r_pre = r_pre.sort_values('date')
r_pre['t'] = np.arange(len(r_pre))

l_pre = monthly[(monthly['ideology'] == 'Left') & (monthly['date'] < CHATGPT_DATE)].copy()
l_pre = l_pre.sort_values('date')
l_pre['t'] = np.arange(len(l_pre))

pretrend_results = []
for detail in feature_details:
    col = detail['feature']
    ai_val = detail['ai_value']
    r_pre_mean = detail['right_pre']
    
    # Right pre-trend regression
    X = sm.add_constant(r_pre['t'].values)
    y = r_pre[col].values
    model = sm.OLS(y, X).fit()
    r_slope = model.params[1]
    r_slope_p = model.pvalues[1]
    
    # Left pre-trend regression
    X_l = sm.add_constant(l_pre['t'].values)
    y_l = l_pre[col].values
    model_l = sm.OLS(y_l, X_l).fit()
    l_slope = model_l.params[1]
    l_slope_p = model_l.pvalues[1]
    
    # Direction toward AI
    dir_to_ai = ai_val - r_pre_mean
    pretrend_toward = (np.sign(r_slope) == np.sign(dir_to_ai)) if abs(r_slope) > 1e-10 else False
    
    # Post change direction
    post_toward = detail['right_toward_ai']
    
    # Reversal = pre-trend NOT toward AI but post IS toward AI
    reversal = (not pretrend_toward) and post_toward
    # Continuation = pre-trend toward AI and post also toward AI
    continuation = pretrend_toward and post_toward
    
    status = "REVERSAL" if reversal else ("continuation" if continuation else "mixed")
    
    pretrend_results.append({
        **detail,
        'r_pretrend_slope': r_slope,
        'r_pretrend_p': r_slope_p,
        'l_pretrend_slope': l_slope,
        'l_pretrend_p': l_slope_p,
        'pretrend_toward_ai': pretrend_toward,
        'is_reversal': reversal,
        'is_continuation': continuation,
    })
    
    print(f"  {detail['label']:25s} {r_slope:+12.6f} {'  ✓' if pretrend_toward else '  ✗':>10s} "
          f"{r_slope_p:10.4f} {'toward' if post_toward else 'away':>10s} {status:>10s}")

n_reversal = sum(1 for r in pretrend_results if r['is_reversal'])
n_continuation = sum(1 for r in pretrend_results if r['is_continuation'])
n_new_toward = sum(1 for r in pretrend_results if not r['pretrend_toward_ai'] and r['right_toward_ai'])
n_pretrend_toward = sum(1 for r in pretrend_results if r['pretrend_toward_ai'])

print(f"\n  Pre-trend toward AI: {n_pretrend_toward}/8")
print(f"  Reversals (pre NOT toward → post toward): {n_reversal}/8")
print(f"  Continuations (pre toward → post toward): {n_continuation}/8")

# If most features are reversals, this is strong evidence
if n_reversal + n_continuation > 0:
    binom_reversal = stats.binomtest(n_reversal, n_reversal + n_continuation, 0.5).pvalue
    print(f"  Among features with post-toward-AI: reversals vs continuations: "
          f"{n_reversal} vs {n_continuation} (binomial p = {binom_reversal:.4f})")

# ─── 4b. Difference-in-differences on each feature ────────────────────

print(f"\n{'='*80}")
print("FEATURE-LEVEL DiD: (Right_post - Right_pre) vs (Left_post - Left_pre)")
print(f"{'='*80}")

for detail in feature_details:
    col = detail['feature']

    # Simple DiD: (R_post - R_pre) - (L_post - L_pre)
    did = detail['right_delta'] - detail['left_delta']
    dir_to_ai = detail['ai_value'] - detail['right_pre']
    did_toward = (np.sign(did) == np.sign(dir_to_ai)) if abs(did) > 1e-10 else False

    print(f"  {detail['label']:25s}: DiD = {did:+.4f}  "
          f"(R toward AI more than L? {'✓' if did_toward else '✗'})")

# ─── 5. Visualization: Feature-level arrow plot ──────────────────────

fig, ax = plt.subplots(figsize=(10, 6))

y_positions = np.arange(len(RATE_COLS))

for i, detail in enumerate(feature_details):
    col = detail['feature']
    # Standardize for visualization
    ai_std = (detail['ai_value'] - detail['right_pre'])
    scale = max(abs(ai_std), 0.001)

    # Right movement as fraction of gap
    r_frac = detail['right_frac_closed']
    l_frac = detail['left_frac_closed']

    # Bar: Right fraction of gap closed (positive = toward AI)
    color_r = '#b2182b' if detail['right_toward_ai'] else '#fdae6b'
    ax.barh(i + 0.15, r_frac * 100, height=0.3, color=color_r, alpha=0.75,
            label='Right' if i == 0 else '')
    ax.barh(i - 0.15, l_frac * 100, height=0.3, color='#2166ac', alpha=0.75,
            label='Left' if i == 0 else '')

ax.axvline(0, color='grey', linewidth=0.5)
ax.set_yticks(y_positions)
ax.set_yticklabels([FEATURE_LABELS[c] for c in RATE_COLS], fontsize=9)
ax.set_xlabel('Pre-to-post change as % of gap to AI centroid\n(positive = toward AI)', fontsize=10)
ax.set_title('Feature-Level Mechanism: Did Discourse Move Toward ChatGPT Register?', fontsize=11)
ax.legend(fontsize=9, loc='lower right')
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/feature_mechanism.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/feature_mechanism.png', dpi=150, bbox_inches='tight')
print(f"\nSaved: {FIG_DIR}/feature_mechanism.pdf")

plt.close('all')
print("\nDone!")
