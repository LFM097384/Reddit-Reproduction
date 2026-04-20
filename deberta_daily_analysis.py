"""
Daily DeBERTa v3 Discourse Analysis (Flair-Level)
==================================================
Computes daily within-group and cross-group embedding similarity
at both ideology (Left/Right) and individual flair levels.

Efficiency: uses sum-accumulation trick for normalized embeddings.
  mean_pairwise_cosine_sim = (||S||^2 - n) / (n*(n-1))
  where S = sum of all unit embeddings, n = count
This requires O(d) memory per group instead of O(n*d) for pairwise matrix.
"""

import os, gc, time, warnings
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

warnings.filterwarnings('ignore')

# ============================================================
# Configuration
# ============================================================
OUTPUT_DIR = r"E:\论文\Reddit AI"
DATA_DIR = os.path.join(OUTPUT_DIR, 'data')
FILTERED_CSV = os.path.join(DATA_DIR, 'reddit_comments_deberta_filtered.csv')
MODEL_NAME = "microsoft/deberta-v3-base"

BATCH_SIZE = 128
MAX_LENGTH = 256
SAMPLE_PER_GROUP = 300   # per (date, ideology)
MIN_GROUP_SIZE = 20      # minimum comments to compute ideology metrics
MIN_FLAIR_SIZE = 10      # minimum comments for per-flair metrics
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EMB_DIM = 768

DATE_START = "2019-01-01"
DATE_END = "2025-12-31"

# Checkpoint paths
CHECKPOINT_SAMPLED = os.path.join(DATA_DIR, '_ckpt_daily_sampled.parquet')
CHECKPOINT_EMB = os.path.join(DATA_DIR, '_ckpt_daily_embeddings.npy')
CHECKPOINT_META = os.path.join(DATA_DIR, '_ckpt_daily_meta.txt')  # stores last completed batch
CHECKPOINT_INTERVAL = 200  # save every N batches


# ============================================================
# Model loading + single-batch embedding
# ============================================================
def load_model():
    print(f"\nLoading {MODEL_NAME}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, torch_dtype=torch.float16).to(DEVICE)
    model.eval()
    print(f"  Model loaded on {DEVICE} (fp16)", flush=True)
    return tokenizer, model


@torch.no_grad()
def embed_batch(texts, tokenizer, model):
    """Embed a single batch of texts. Returns (B, 768) float32 numpy, L2-normalized."""
    encoded = tokenizer(
        texts,
        padding='max_length',
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors='pt'
    ).to(DEVICE)

    outputs = model(**encoded)
    attention_mask = encoded['attention_mask'].unsqueeze(-1)
    token_embs = outputs.last_hidden_state
    masked = token_embs * attention_mask
    summed = masked.sum(dim=1)
    counts = attention_mask.sum(dim=1).clamp(min=1)
    mean_pooled = summed / counts
    mean_pooled = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
    result = mean_pooled.cpu().numpy()

    del encoded, outputs, attention_mask, token_embs, masked, summed, counts, mean_pooled
    return result


# ============================================================
# Main pipeline
# ============================================================
def run_daily_pipeline():
    t_start = time.time()

    # ---- Phase 1: Load & pre-sample (use checkpoint if available) ----
    if os.path.exists(CHECKPOINT_SAMPLED):
        print("Phase 1: Loading from checkpoint...", flush=True)
        sampled = pd.read_parquet(CHECKPOINT_SAMPLED)
        orig_sizes_ideo = {}
        for (date, ideo), g in sampled.groupby(['date', 'ideology']):
            orig_sizes_ideo[(date, ideo)] = len(g)
        N = len(sampled)
        print(f"  Resumed: {N:,} texts across {sampled['date'].nunique()} days", flush=True)
    else:
        print("Phase 1: Loading data...", flush=True)
        df = pd.read_csv(
            FILTERED_CSV,
            usecols=['body', 'created_utc', 'ideology', 'author_flair'],
            dtype={'ideology': 'category', 'author_flair': 'category'}
        )
        print(f"  Loaded {len(df):,} rows", flush=True)

        df['date'] = pd.to_datetime(df['created_utc'], unit='s').dt.strftime('%Y-%m-%d')
        df = df[(df['date'] >= DATE_START) & (df['date'] <= DATE_END)]
        df.drop(columns=['created_utc'], inplace=True)
        print(f"  After date filter: {len(df):,} rows", flush=True)

        # Track original group sizes before sampling
        print("  Computing group sizes...", flush=True)
        orig_sizes_ideo = df.groupby(['date', 'ideology']).size().to_dict()

        # Pre-sample per (date, ideology)
        print("  Pre-sampling...", flush=True)
        np.random.seed(42)
        sampled_parts = []
        for (date, ideo), g in df.groupby(['date', 'ideology']):
            n = len(g)
            if n < MIN_GROUP_SIZE:
                continue
            if n > SAMPLE_PER_GROUP:
                sampled_parts.append(g.sample(n=SAMPLE_PER_GROUP, random_state=42))
            else:
                sampled_parts.append(g)

        sampled = pd.concat(sampled_parts).reset_index(drop=True)
        del df, sampled_parts
        gc.collect()

        N = len(sampled)
        print(f"  Pre-sampled: {N:,} texts across {sampled['date'].nunique()} days", flush=True)

        # Save sampled data for resume
        sampled.to_parquet(CHECKPOINT_SAMPLED, index=False)

    # ---- Phase 2: Compute all embeddings (with checkpoint/resume) ----
    print("\nPhase 2: Computing embeddings...", flush=True)
    n_batches = (N + BATCH_SIZE - 1) // BATCH_SIZE

    # Check for existing checkpoint
    start_batch = 0
    if os.path.exists(CHECKPOINT_EMB) and os.path.exists(CHECKPOINT_META):
        with open(CHECKPOINT_META, 'r') as f:
            start_batch = int(f.read().strip())
        embeddings = np.load(CHECKPOINT_EMB)
        if embeddings.shape[0] == N:
            print(f"  Resuming from batch {start_batch}/{n_batches} "
                  f"({start_batch/n_batches*100:.1f}%)", flush=True)
        else:
            print(f"  Checkpoint shape mismatch ({embeddings.shape[0]} vs {N}), starting fresh", flush=True)
            start_batch = 0
            embeddings = np.empty((N, EMB_DIM), dtype=np.float16)
    else:
        embeddings = np.empty((N, EMB_DIM), dtype=np.float16)

    if start_batch < n_batches:
        tokenizer, model = load_model()
        t_emb_start = time.time()

        for b in range(start_batch, n_batches):
            i = b * BATCH_SIZE
            j = min(i + BATCH_SIZE, N)
            texts = sampled['body'].iloc[i:j].tolist()
            embs = embed_batch(texts, tokenizer, model)  # (B, 768) float32
            embeddings[i:j] = embs.astype(np.float16)

            if (b + 1) % CHECKPOINT_INTERVAL == 0:
                np.save(CHECKPOINT_EMB, embeddings)
                with open(CHECKPOINT_META, 'w') as f:
                    f.write(str(b + 1))

            if (b + 1) % 500 == 0 or (b + 1) == n_batches:
                elapsed = time.time() - t_emb_start
                done = b + 1 - start_batch
                rate = done / elapsed if elapsed > 0 else 1
                eta = (n_batches - b - 1) / rate if rate > 0 else 0
                print(f"  Batch {b+1}/{n_batches} ({(b+1)/n_batches*100:.1f}%) "
                      f"| {elapsed:.0f}s elapsed | ETA {eta:.0f}s", flush=True)

        del tokenizer, model
        torch.cuda.empty_cache()
        gc.collect()

        # Save final embeddings and clean up checkpoints
        np.save(CHECKPOINT_EMB, embeddings)
        with open(CHECKPOINT_META, 'w') as f:
            f.write(str(n_batches))
    else:
        print("  All embeddings already computed from checkpoint", flush=True)

    print(f"  Embeddings done: {embeddings.shape}, {embeddings.nbytes/1e9:.1f} GB", flush=True)

    # ---- Phase 3: Compute metrics ----
    print("\nPhase 3: Computing daily metrics...", flush=True)

    dates_arr = sampled['date'].values
    ideo_arr = sampled['ideology'].values
    flair_arr = sampled['author_flair'].values

    def mean_sim_from_sum(embs_f64):
        """Compute mean pairwise cosine similarity from unit-normalized embeddings.
        Uses sum trick: mean_sim = (||S||^2 - n) / (n*(n-1))"""
        n = len(embs_f64)
        if n < 2:
            return np.nan
        S = embs_f64.sum(axis=0)
        ss = np.dot(S, S)
        return (ss - n) / (n * (n - 1))

    # 3a: Within-ideology daily metrics
    print("  3a: Within-ideology metrics...", flush=True)
    daily_ideo_metrics = []
    daily_sums = {}   # (date, ideo) -> (S_float64, n) for cross-group

    for (date, ideo), group in sampled.groupby(['date', 'ideology']):
        indices = group.index.values
        embs = embeddings[indices].astype(np.float64)
        n = len(embs)
        S = embs.sum(axis=0)
        ms = (np.dot(S, S) - n) / (n * (n - 1))

        daily_ideo_metrics.append({
            'date': date,
            'ideology': ideo,
            'mean_sim': ms,
            'diversity': 1.0 - ms,
            'n_original': orig_sizes_ideo.get((date, ideo), n),
            'n_sampled': n,
        })
        daily_sums[(date, ideo)] = (S, n)

    df_ideo = pd.DataFrame(daily_ideo_metrics)
    print(f"    {len(df_ideo)} rows", flush=True)

    # 3b: Cross-ideology daily metrics
    print("  3b: Cross-ideology metrics...", flush=True)
    cross_metrics = []
    all_dates = sorted(set(k[0] for k in daily_sums))
    for date in all_dates:
        left = daily_sums.get((date, 'Left'))
        right = daily_sums.get((date, 'Right'))
        if left is not None and right is not None:
            S_L, n_L = left
            S_R, n_R = right
            cross_sim = np.dot(S_L, S_R) / (n_L * n_R)
            cross_metrics.append({
                'date': date,
                'cross_sim_LR': cross_sim,
                'n_left': n_L,
                'n_right': n_R,
            })
    df_cross = pd.DataFrame(cross_metrics)
    print(f"    {len(df_cross)} rows", flush=True)

    del daily_sums
    gc.collect()

    # 3c: Per-flair daily metrics
    print("  3c: Per-flair metrics...", flush=True)
    flair_metrics = []
    for (date, flair), group in sampled.groupby(['date', 'author_flair']):
        n = len(group)
        if n < MIN_FLAIR_SIZE:
            continue
        indices = group.index.values
        embs = embeddings[indices].astype(np.float64)
        ms = mean_sim_from_sum(embs)
        flair_metrics.append({
            'date': date,
            'flair': flair,
            'ideology': group['ideology'].iloc[0],
            'mean_sim': ms,
            'diversity': 1.0 - ms,
            'n_comments': n,
        })
    df_flair = pd.DataFrame(flair_metrics)
    print(f"    {len(df_flair)} rows ({df_flair['flair'].nunique() if len(df_flair) else 0} unique flairs)", flush=True)

    # 3d: Flair-weighted ideology metrics
    # For each (date, ideology), compute weighted mean of per-flair similarities
    print("  3d: Flair-weighted ideology metrics...", flush=True)
    flair_weighted = []
    if len(df_flair) > 0:
        for (date, ideo), grp in df_flair.groupby(['date', 'ideology']):
            total_n = grp['n_comments'].sum()
            if total_n > 0:
                w_mean_sim = (grp['mean_sim'] * grp['n_comments']).sum() / total_n
                flair_weighted.append({
                    'date': date,
                    'ideology': ideo,
                    'flair_weighted_mean_sim': w_mean_sim,
                    'n_flairs_used': len(grp),
                    'n_comments_used': total_n,
                })
    df_flair_weighted = pd.DataFrame(flair_weighted)
    print(f"    {len(df_flair_weighted)} rows", flush=True)

    del embeddings, sampled
    gc.collect()

    # ---- Phase 4: Save results ----
    print("\nPhase 4: Saving results...", flush=True)

    path_ideo = os.path.join(DATA_DIR, 'daily_deberta_ideology.csv')
    df_ideo.to_csv(path_ideo, index=False)
    print(f"  {path_ideo} ({len(df_ideo)} rows)")

    path_cross = os.path.join(DATA_DIR, 'daily_deberta_cross.csv')
    df_cross.to_csv(path_cross, index=False)
    print(f"  {path_cross} ({len(df_cross)} rows)")

    path_flair = os.path.join(DATA_DIR, 'daily_deberta_flair.csv')
    df_flair.to_csv(path_flair, index=False)
    print(f"  {path_flair} ({len(df_flair)} rows)")

    path_fw = os.path.join(DATA_DIR, 'daily_deberta_flair_weighted.csv')
    df_flair_weighted.to_csv(path_fw, index=False)
    print(f"  {path_fw} ({len(df_flair_weighted)} rows)")

    # Clean up checkpoint files
    for ckpt in [CHECKPOINT_SAMPLED, CHECKPOINT_EMB, CHECKPOINT_META]:
        if os.path.exists(ckpt):
            os.remove(ckpt)
    print("  Checkpoint files cleaned up")

    # ---- Summary ----
    total_time = time.time() - t_start
    print(f"\n{'='*60}", flush=True)
    print(f"DAILY ANALYSIS COMPLETE ({total_time/60:.1f} min)", flush=True)
    print(f"{'='*60}", flush=True)

    print(f"\nIdeology-level daily metrics:")
    for ideo in ['Left', 'Right']:
        sub = df_ideo[df_ideo['ideology'] == ideo]
        print(f"  {ideo}: {len(sub)} days, mean_sim={sub['mean_sim'].mean():.4f} "
              f"(±{sub['mean_sim'].std():.4f})")

    print(f"\nCross-ideology daily: {len(df_cross)} days, "
          f"mean cross_sim={df_cross['cross_sim_LR'].mean():.4f}")

    if len(df_flair) > 0:
        print(f"\nPer-flair coverage:")
        flair_days = df_flair.groupby('flair')['date'].nunique().sort_values(ascending=False)
        for flair, ndays in flair_days.head(15).items():
            avg_n = df_flair[df_flair['flair'] == flair]['n_comments'].mean()
            avg_sim = df_flair[df_flair['flair'] == flair]['mean_sim'].mean()
            print(f"  {flair:30s}: {ndays:>5} days, avg_n={avg_n:.0f}, mean_sim={avg_sim:.4f}")

    # Pre vs Post ChatGPT
    print("\n\nPre vs Post ChatGPT (2022-12-01):")
    chatgpt = '2022-12-01'
    for ideo in ['Left', 'Right']:
        sub = df_ideo[df_ideo['ideology'] == ideo]
        pre = sub[sub['date'] < chatgpt]['mean_sim']
        post = sub[sub['date'] >= chatgpt]['mean_sim']
        if len(pre) > 0 and len(post) > 0:
            print(f"  {ideo}: {pre.mean():.4f} → {post.mean():.4f} (Δ={post.mean()-pre.mean():+.4f})")

    pre_cross = df_cross[df_cross['date'] < chatgpt]['cross_sim_LR']
    post_cross = df_cross[df_cross['date'] >= chatgpt]['cross_sim_LR']
    if len(pre_cross) > 0 and len(post_cross) > 0:
        print(f"  Cross L-R: {pre_cross.mean():.4f} → {post_cross.mean():.4f} "
              f"(Δ={post_cross.mean()-pre_cross.mean():+.4f})")

    return df_ideo, df_cross, df_flair, df_flair_weighted


if __name__ == '__main__':
    run_daily_pipeline()
