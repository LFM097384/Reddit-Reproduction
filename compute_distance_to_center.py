"""
Compute each flair's pre-treatment linguistic distance to the discourse center,
and test whether this distance predicts post-treatment homogenization magnitude.

Theory: dist(g) -> D_AI convergence pressure -> larger Δ(within-group similarity)
"""

import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import DataLoader, Dataset
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
import warnings, gc, os
warnings.filterwarnings('ignore')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL_NAME = 'microsoft/deberta-v3-base'
SAMPLE_PER_FLAIR = 300          # pre-treatment comments to embed per flair
BATCH_SIZE = 64                 # fits comfortably in 12.8 GB with fp16
MAX_LEN = 128                   # same as prior similarity pipeline
CHATGPT_DATE = '2022-12'       # treatment cutoff (year_month < this = pre)
SEED = 42
OUT_DIR = 'data'
FIG_DIR = 'Paper/figures'

os.makedirs(FIG_DIR, exist_ok=True)

# ─── 1. Load data ───────────────────────────────────────────────────────

print("Loading comments...")
df = pd.read_csv(f'{OUT_DIR}/reddit_comments_deberta_filtered.csv',
                 usecols=['author_flair', 'ideology', 'year_month', 'body'])
df = df.dropna(subset=['body', 'author_flair'])

# Split pre/post
pre = df[df['year_month'] < CHATGPT_DATE].copy()
post = df[df['year_month'] >= CHATGPT_DATE].copy()
print(f"Pre-treatment: {len(pre):,}  |  Post-treatment: {len(post):,}")

# ─── 2. Sample pre-treatment comments ──────────────────────────────────

np.random.seed(SEED)
flair_counts = pre.groupby('author_flair').size()
valid_flairs = flair_counts[flair_counts >= 50].index  # need at least 50
print(f"Valid flairs (>=50 pre-comments): {len(valid_flairs)}")

sampled = []
for fl in valid_flairs:
    fl_data = pre[pre['author_flair'] == fl]
    n = min(SAMPLE_PER_FLAIR, len(fl_data))
    sampled.append(fl_data.sample(n, random_state=SEED))

sampled_df = pd.concat(sampled, ignore_index=True)
print(f"Sampled {len(sampled_df):,} pre-treatment comments from {len(valid_flairs)} flairs")

# ─── 3. Compute DeBERTa [CLS] embeddings ──────────────────────────────

class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        enc = self.tokenizer(self.texts[idx],
                             truncation=True, max_length=self.max_len,
                             padding='max_length', return_tensors='pt')
        return {k: v.squeeze(0) for k, v in enc.items()}

print("Loading DeBERTa model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).half().eval()

texts = sampled_df['body'].astype(str).tolist()
dataset = TextDataset(texts, tokenizer, MAX_LEN)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

all_embeddings = []
print(f"Computing embeddings for {len(texts)} texts ({len(loader)} batches)...")
with torch.no_grad():
    for i, batch in enumerate(loader):
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch)
        cls = out.last_hidden_state[:, 0, :].float().cpu().numpy()
        all_embeddings.append(cls)
        if (i + 1) % 100 == 0:
            print(f"  Batch {i+1}/{len(loader)}")

embeddings = np.vstack(all_embeddings)
print(f"Embeddings shape: {embeddings.shape}")

# Free GPU memory
del model
torch.cuda.empty_cache()
gc.collect()

# ─── 4. Compute flair centroids and grand centroid ─────────────────────

sampled_df['emb_idx'] = range(len(sampled_df))

# Flair centroids
flair_centroids = {}
for fl in valid_flairs:
    mask = sampled_df['author_flair'] == fl
    idxs = sampled_df.loc[mask, 'emb_idx'].values
    centroid = embeddings[idxs].mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)  # L2 normalize
    flair_centroids[fl] = centroid

# Grand centroid (population center) — equal weight per comment
grand_centroid = embeddings.mean(axis=0)
grand_centroid = grand_centroid / np.linalg.norm(grand_centroid)
print(f"Grand centroid computed from {len(embeddings)} embeddings")

# Also compute ideology-weighted centroid (Left vs Right)
left_mask = sampled_df['ideology'] == 'Left'
right_mask = sampled_df['ideology'] == 'Right'
left_centroid = embeddings[left_mask.values].mean(axis=0)
left_centroid = left_centroid / np.linalg.norm(left_centroid)
right_centroid = embeddings[right_mask.values].mean(axis=0)
right_centroid = right_centroid / np.linalg.norm(right_centroid)

# ─── 5. Compute distances ─────────────────────────────────────────────

def cosine_dist(a, b):
    return 1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

dist_data = []
for fl in valid_flairs:
    c = flair_centroids[fl]
    ideo = sampled_df[sampled_df['author_flair'] == fl]['ideology'].iloc[0]
    dist_data.append({
        'flair': fl,
        'ideology': ideo,
        'dist_to_center': cosine_dist(c, grand_centroid),
        'dist_to_left': cosine_dist(c, left_centroid),
        'dist_to_right': cosine_dist(c, right_centroid),
    })

dist_df = pd.DataFrame(dist_data)
print("\nDistance summary by ideology:")
print(dist_df.groupby('ideology')[['dist_to_center', 'dist_to_left', 'dist_to_right']].mean())

# ─── 6. Compute post-treatment change per flair ───────────────────────

daily = pd.read_csv(f'{OUT_DIR}/daily_deberta_flair.csv')
daily['date'] = pd.to_datetime(daily['date'])
daily['post'] = (daily['date'] >= '2022-12-01').astype(int)

# Weighted mean_sim per flair, pre vs post
flair_change = []
for fl in valid_flairs:
    fl_data = daily[daily['flair'] == fl]
    if len(fl_data) < 30:
        continue
    pre_sim = fl_data[fl_data['post'] == 0]['mean_sim'].mean()
    post_sim = fl_data[fl_data['post'] == 1]['mean_sim'].mean()
    delta = post_sim - pre_sim
    flair_change.append({
        'flair': fl,
        'pre_mean_sim': pre_sim,
        'post_mean_sim': post_sim,
        'delta_sim': delta,
    })

change_df = pd.DataFrame(flair_change)
merged = dist_df.merge(change_df, on='flair', how='inner')
print(f"\nMerged dataset: {len(merged)} flairs")

# Save for later use
merged.to_csv(f'{OUT_DIR}/flair_distance_analysis.csv', index=False)
print(f"Saved to {OUT_DIR}/flair_distance_analysis.csv")

# ─── 7. Statistical tests ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("PREDICTION TEST: dist_to_center predicts delta_sim")
print("=" * 60)

# Overall correlation
r, p = stats.pearsonr(merged['dist_to_center'], merged['delta_sim'])
rho, p_rho = stats.spearmanr(merged['dist_to_center'], merged['delta_sim'])
print(f"Pearson r = {r:.4f} (p = {p:.4f})")
print(f"Spearman ρ = {rho:.4f} (p = {p_rho:.4f})")

# OLS regression
from numpy.polynomial import polynomial as P
slope, intercept = np.polyfit(merged['dist_to_center'], merged['delta_sim'], 1)
print(f"OLS: Δsim = {intercept:.4f} + {slope:.4f} × dist_to_center")

# By ideology
for ideo in ['Left', 'Right']:
    sub = merged[merged['ideology'] == ideo]
    r_i, p_i = stats.pearsonr(sub['dist_to_center'], sub['delta_sim'])
    print(f"  {ideo}: r = {r_i:.4f} (p = {p_i:.4f}), n = {len(sub)}")

# Rank-based: top-quartile vs bottom-quartile distance
q25 = merged['dist_to_center'].quantile(0.25)
q75 = merged['dist_to_center'].quantile(0.75)
close = merged[merged['dist_to_center'] <= q25]
far = merged[merged['dist_to_center'] >= q75]
t_stat, t_p = stats.ttest_ind(far['delta_sim'], close['delta_sim'])
print(f"\nQuartile test: Close Δ = {close['delta_sim'].mean():.4f}, Far Δ = {far['delta_sim'].mean():.4f}")
print(f"  t = {t_stat:.3f}, p = {t_p:.4f}")

# Key flairs detailed
print("\nKey flairs:")
for fl in ['Conservative', 'Liberal', 'Progressive', 'Libertarian',
           'Social Democrat', 'Constitutionalist', 'Center Left', 'Democrat']:
    row = merged[merged['flair'] == fl]
    if len(row):
        r = row.iloc[0]
        print(f"  {fl:25s} dist={r['dist_to_center']:.4f}  Δsim={r['delta_sim']:.4f}  ideo={r['ideology']}")

# ─── 8. Scatter plot ──────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 5))

left = merged[merged['ideology'] == 'Left']
right = merged[merged['ideology'] == 'Right']

ax.scatter(left['dist_to_center'], left['delta_sim'],
           c='#2166ac', alpha=0.6, s=40, label='Left', edgecolors='white', linewidth=0.3)
ax.scatter(right['dist_to_center'], right['delta_sim'],
           c='#b2182b', alpha=0.6, s=40, label='Right', edgecolors='white', linewidth=0.3)

# Regression line (all)
x_line = np.linspace(merged['dist_to_center'].min(), merged['dist_to_center'].max(), 100)
y_line = intercept + slope * x_line
ax.plot(x_line, y_line, 'k--', linewidth=1.5, alpha=0.7)

# Annotate key flairs
for fl in ['Conservative', 'Liberal', 'Progressive', 'Libertarian', 'Constitutionalist']:
    row = merged[merged['flair'] == fl]
    if len(row):
        r = row.iloc[0]
        ax.annotate(fl, (r['dist_to_center'], r['delta_sim']),
                    fontsize=7, ha='left', va='bottom',
                    xytext=(3, 3), textcoords='offset points')

ax.axhline(0, color='grey', linewidth=0.5, linestyle=':')
ax.set_xlabel('Pre-treatment distance to discourse center', fontsize=11)
ax.set_ylabel('Δ within-group similarity (post − pre)', fontsize=11)
ax.set_title(f'Linguistic Distance Predicts Homogenization Magnitude\n'
             f'(Pearson r = {r:.3f}, p = {p:.3f})', fontsize=11)
ax.legend(frameon=True, fontsize=9)
ax.tick_params(labelsize=9)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/distance_scatter.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/distance_scatter.png', dpi=150, bbox_inches='tight')
print(f"\nScatter saved to {FIG_DIR}/distance_scatter.pdf")

# ─── 9. Distance distribution by ideology ────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Left panel: distance distributions
for ideo, color in [('Left', '#2166ac'), ('Right', '#b2182b')]:
    sub = merged[merged['ideology'] == ideo]
    axes[0].hist(sub['dist_to_center'], bins=15, alpha=0.5, color=color, label=ideo, density=True)
axes[0].set_xlabel('Distance to discourse center', fontsize=10)
axes[0].set_ylabel('Density', fontsize=10)
axes[0].legend(fontsize=9)
axes[0].set_title('Pre-treatment linguistic distance', fontsize=10)

# Right panel: delta_sim by distance quartile, split by ideology
merged['dist_q'] = pd.qcut(merged['dist_to_center'], 4, labels=['Q1\n(closest)', 'Q2', 'Q3', 'Q4\n(farthest)'])
q_means = merged.groupby(['dist_q', 'ideology'])['delta_sim'].mean().unstack()
q_means.plot(kind='bar', ax=axes[1], color=['#2166ac', '#b2182b'], width=0.7)
axes[1].axhline(0, color='grey', linewidth=0.5, linestyle=':')
axes[1].set_ylabel('Mean Δ within-group similarity', fontsize=10)
axes[1].set_title('Change by distance quartile', fontsize=10)
axes[1].legend(fontsize=9)
axes[1].tick_params(axis='x', rotation=0, labelsize=8)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/distance_distribution.pdf', dpi=300, bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/distance_distribution.png', dpi=150, bbox_inches='tight')
print(f"Distribution saved to {FIG_DIR}/distance_distribution.pdf")

plt.close('all')
print("\nDone!")
