"""
DeBERTa v3 Discourse Analysis - Grouped by Ideology Only
=========================================================
Same pipeline as deberta_discourse_analysis.py but groups by
(year_month, ideology) instead of (year_month, subreddit, ideology).
This pools comments across subreddits for direct comparison with BERT results.
"""

import gc, time, warnings
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

warnings.filterwarnings('ignore')

OUTPUT_DIR = r"E:\论文\Reddit AI"
MODEL_NAME = "microsoft/deberta-v3-base"
BATCH_SIZE = 128
MAX_LENGTH = 256
SAMPLE_PER_GROUP = 1000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def compute_embeddings(texts, tokenizer, model):
    all_embeddings = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[i:i+BATCH_SIZE]
        encoded = tokenizer(
            batch_texts, padding='max_length', truncation=True,
            max_length=MAX_LENGTH, return_tensors='pt'
        ).to(DEVICE)
        outputs = model(**encoded)
        attention_mask = encoded['attention_mask'].unsqueeze(-1)
        token_embeddings = outputs.last_hidden_state
        masked = token_embeddings * attention_mask
        summed = masked.sum(dim=1)
        counts = attention_mask.sum(dim=1).clamp(min=1)
        mean_pooled = summed / counts
        mean_pooled = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
        all_embeddings.append(mean_pooled.cpu().numpy())
        del encoded, outputs, attention_mask, token_embeddings, masked, summed, counts, mean_pooled
    return np.vstack(all_embeddings)


def compute_group_metrics(embeddings):
    n = len(embeddings)
    if n < 5:
        return {'mean_sim': np.nan, 'std_sim': np.nan, 'diversity': np.nan, 'n_comments': n}
    sim_matrix = embeddings @ embeddings.T
    # Compute upper triangle stats without materializing index arrays
    total = float(sim_matrix.sum() - np.trace(sim_matrix)) / 2.0
    n_pairs = n * (n - 1) / 2.0
    mean_sim = total / n_pairs
    # For std, use E[X^2] - E[X]^2
    sq_total = float((sim_matrix ** 2).sum() - np.trace(sim_matrix ** 2)) / 2.0
    std_sim = float(np.sqrt(max(sq_total / n_pairs - mean_sim ** 2, 0.0)))
    return {
        'mean_sim': mean_sim,
        'std_sim': std_sim,
        'diversity': 1.0 - mean_sim,
        'n_comments': n,
    }


def compute_cross_group_similarity(emb_a, emb_b, max_sample=500):
    if len(emb_a) < 5 or len(emb_b) < 5:
        return np.nan
    if len(emb_a) > max_sample:
        emb_a = emb_a[np.random.choice(len(emb_a), max_sample, replace=False)]
    if len(emb_b) > max_sample:
        emb_b = emb_b[np.random.choice(len(emb_b), max_sample, replace=False)]
    return float(np.mean(emb_a @ emb_b.T))


def run_pipeline():
    # Load cached filtered data
    filtered_path = f"{OUTPUT_DIR}/data/reddit_comments_deberta_filtered.csv"
    print(f"Loading cached filtered data...", flush=True)
    df = pd.read_csv(filtered_path, dtype={'comment_id': str})
    print(f"  Loaded {len(df):,} rows", flush=True)

    # Load model
    print(f"Loading {MODEL_NAME}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, torch_dtype=torch.float16).to(DEVICE)
    model.eval()
    print(f"  Model loaded on {DEVICE} (fp16)", flush=True)

    # Pre-sample by (year_month, ideology) ONLY - pool across subreddits
    print("\nPre-sampling by (year_month, ideology)...", flush=True)
    np.random.seed(42)
    group_texts = {}
    group_sizes = {}

    for (ym, ideo), grp in df.groupby(['year_month', 'ideology']):
        n = len(grp)
        group_sizes[(ym, ideo)] = n
        if n < 5:
            group_texts[(ym, ideo)] = None
        elif n > SAMPLE_PER_GROUP:
            group_texts[(ym, ideo)] = grp.sample(n=SAMPLE_PER_GROUP, random_state=42)['body'].tolist()
        else:
            group_texts[(ym, ideo)] = grp['body'].tolist()

    del df
    gc.collect()
    print(f"  Pre-sampled {len(group_texts)} groups", flush=True)

    months = sorted(set(k[0] for k in group_texts))
    print(f"Processing {len(months)} months: {months[0]} to {months[-1]}", flush=True)

    monthly_metrics = []
    cross_metrics = []

    for i, ym in enumerate(months):
        t0 = time.time()
        month_embeddings = {}

        for ideo in ['Left', 'Right']:
            key = (ym, ideo)
            texts = group_texts.get(key)
            n_orig = group_sizes.get(key, 0)

            if texts is None:
                monthly_metrics.append({
                    'year_month': ym, 'ideology': ideo,
                    'mean_sim': np.nan, 'std_sim': np.nan,
                    'diversity': np.nan, 'n_comments': n_orig,
                })
                continue

            emb = compute_embeddings(texts, tokenizer, model)
            month_embeddings[ideo] = emb

            m = compute_group_metrics(emb)
            m['year_month'] = ym
            m['ideology'] = ideo
            m['n_comments'] = n_orig
            monthly_metrics.append(m)

        # Cross-ideology similarity
        if 'Left' in month_embeddings and 'Right' in month_embeddings:
            cross_sim = compute_cross_group_similarity(
                month_embeddings['Left'], month_embeddings['Right']
            )
            cross_metrics.append({
                'year_month': ym,
                'cross_sim_LR': cross_sim,
                'n_left': group_sizes.get((ym, 'Left'), 0),
                'n_right': group_sizes.get((ym, 'Right'), 0),
            })

        # Free month embeddings
        del month_embeddings

        elapsed = time.time() - t0
        # Print summary
        last_left = [r for r in monthly_metrics if r['year_month']==ym and r['ideology']=='Left']
        last_right = [r for r in monthly_metrics if r['year_month']==ym and r['ideology']=='Right']
        l_sim = last_left[-1]['mean_sim'] if last_left else None
        r_sim = last_right[-1]['mean_sim'] if last_right else None
        print(f"  [{i+1}/{len(months)}] {ym}: Left={l_sim:.4f}, Right={r_sim:.4f} ({elapsed:.1f}s)", flush=True)

        # Checkpoint every 20 months
        if (i + 1) % 20 == 0:
            pd.DataFrame(monthly_metrics).to_csv(
                f"{OUTPUT_DIR}/deberta_ideology_metrics_checkpoint_{i+1}.csv", index=False)
            print(f"  Checkpoint saved at month {i+1}", flush=True)

    # Save final results
    metrics_df = pd.DataFrame(monthly_metrics)
    cross_df = pd.DataFrame(cross_metrics)
    metrics_df.to_csv(f"{OUTPUT_DIR}/deberta_ideology_metrics.csv", index=False)
    cross_df.to_csv(f"{OUTPUT_DIR}/deberta_ideology_cross_metrics.csv", index=False)

    print(f"\n{'='*50}", flush=True)
    print(f"DONE: {len(metrics_df)} within-group rows, {len(cross_df)} cross-group rows", flush=True)
    print(f"Saved: deberta_ideology_metrics.csv, deberta_ideology_cross_metrics.csv", flush=True)

    # Summary
    chatgpt = '2022-12'
    for ideo in ['Left', 'Right']:
        s = metrics_df[metrics_df['ideology']==ideo]
        pre = s[s['year_month'] < chatgpt]['mean_sim'].mean()
        post = s[s['year_month'] >= chatgpt]['mean_sim'].mean()
        print(f"  {ideo}: pre={pre:.4f} post={post:.4f} diff={post-pre:+.4f}", flush=True)


if __name__ == '__main__':
    run_pipeline()
