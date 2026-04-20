"""
DeBERTa v3 Streaming Discourse Analysis Pipeline
=================================================
Uses microsoft/deberta-v3-base to compute embeddings for Reddit comments
and derive discourse metrics (within-group similarity, diversity, cross-group convergence).

Streaming approach: processes data by (month, ideology, subreddit) groups,
computes metrics on-the-fly, never stores all embeddings at once.
"""

import json, os, datetime, gc, time, warnings
import numpy as np
import pandas as pd
import torch
from collections import defaultdict
from transformers import AutoTokenizer, AutoModel
from scipy.spatial.distance import cosine
from itertools import combinations

warnings.filterwarnings('ignore')

# ============================================================
# Configuration
# ============================================================
DATA_DIR = r"E:\论文\Reddit AI\原始数据"
OUTPUT_DIR = r"E:\论文\Reddit AI"
MODEL_NAME = "microsoft/deberta-v3-base"  # 184M params, 768-dim embeddings
BATCH_SIZE = 128       # GPU batch size for embedding
MAX_LENGTH = 256       # token limit per comment
SAMPLE_PER_GROUP = 1000  # max comments sampled per (month, ideology, subreddit)
MIN_BODY_LENGTH = 30   # minimum character length
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Date range for analysis (inclusive)
DATE_START = "2019-01"
DATE_END = "2025-12"

# ============================================================
# Flair → Ideology Mapping
# ============================================================
# Built from the full flair distributions of both subreddits.
# Only Left and Right are used for main analysis; Center is tracked but
# excluded from the primary within-group homogenization metrics.

LEFT_FLAIRS = {
    # Core left
    'Liberal', 'liberal', 'Progressive', 'progressive', 'Social Democrat', 'social democrat',
    'Democrat', 'democrat', 'Democratic Socialist', 'Democratic socialist',
    'Pragmatic Progressive', 'Social Democracy', 'Libertarian Socialist',
    'Far Left', 'far left', 'Socialist', 'socialist', 'Left Libertarian',
    'Warren Democrat', 'Social Liberal', 'Bull Moose Progressive',
    'Market Socialist', 'Yellow Dog Democrat', 'Communist',
    'Marxist', 'Blue Dog Democrat', 'Bernie Independent',
    'Anarcho-Communist', 'Christian Socialist', 'Left Wing Independent',
    'New Dealer', 'Bleeding Heart', 'Anarchist', 'anarchist',
    'Centrist Democrat', 'FDR LBJ Democrat', 'Asshole Liberal',
    'Dirtbag Liberal', 'Leftist', 'Leftwing', 'Left Wing',
    'Pessimistic Socialist', 'Leftist', 'Leftwing Populist',
    'Progressive Attack Dog', 'Evidence-based Liberal',
    'Antifascist', 'Environmentalist',
    'liberal bordering on anarchist', 'Libertarian Democrat',
    'European Liberal/Left', 'Socialist (Trotskyism)',
    'Radical Feminist', 'Social Democracy for Guinea Pigs',
    'Social Democracy and Corgis', 'Liberal Civil Libertarian',
    'Left Wing', 'Geolibertarian',
    # Center-left (treated as Left for binary analysis)
    'Center Left', 'Center left', 'center left', 'Center-left',
    'Conservative Democrat',  # still closer to left in US context
    'Neoliberal',  # US neoliberal = center-left
    'Bull Moose',
    'Liberal Republican',  # historically left-leaning republicans
    'Embarrassed Republican',
}

RIGHT_FLAIRS = {
    # Core right
    'Conservative', 'conservative', 'Conservative Republican',
    'Center Right', 'center right', 'Center-right',
    'Center-right Conservative', 'Moderate Conservative',
    'Right Libertarian', 'Right Libertarian (Conservative)',
    'Libertarian', 'libertarian', 'Rightwing',
    'Constitutionalist', 'Constitutionalist Conservative', 'Constitutionalist.',
    'Paleoconservative', 'Social Conservative',
    'Conservatarian', 'Nationalist', 'Nationalist (Conservative)',
    'Religious Traditionalist', 'Free Market', 'Free Market Conservative',
    'Classical Liberal', 'Classical Liberal.', 'Classically Liberal',
    'Republican', 'Far Right', 'Fiscal Conservative',
    'Centrist Republican', 'Reagan Conservative',
    'Trump Supporter', 'Neoconservative', 'Tea Party',
    'Anarcho-Capitalist', 'Better Dead than Red',
    'Capitalist', 'Not A Liberal', 'GHWB Republican',
    'Fusionist', 'Never Trump Republican',
    'National Minarchism', 'Constitutionalist Conservative',
    'European Conservative', 'European Conservative.',
    'Americanist', 'Monarchist', 'Barstool Conservative',
    'Canadian Conservative', 'Libertarian Conservative',
    'Conservative Libertarian', 'Australian Conservative',
    'Paternalistic Conservative', 'Paternalistic Conservatism',
    'National Liberalism', 'Traditional Republican',
    'Canadian/Aussie Socon', 'millennial conservative',
    'Constitutional Monarchist', 'Non-Western Conservative',
    'Liberal Conservative', 'Anti-Trump Conservative',
    'Capitalist Libertarian', 'Constitutional Conservatarian',
    'Evangelical Traditionalist', 'Brazilian Conservative',
    'Traditionalist Conservative', 'European Center Right',
    'Australian Libertarian', 'Fiscaltarian',
    'Canadian Consevative eh.', 'Canadian Consevative eh',
    'Populist',  # right-leaning populism in US context
}

CENTER_FLAIRS = {
    'Independent', 'independent', 'Moderate', 'moderate',
    'Centrist', 'centrist', 'Undecided',
    'Academic Moderate', 'I don\'t like labels',
    'Globalist', 'Centrist Technocrat', 'Technocrat',
    'I will need a label soon', 'Other',
    'Indepentarian', 'Scourge of Both Sides',
    'Civil Libertarian', 'Center-libertarian',
    'Independent Consequentialist',
}

def classify_flair(flair_text):
    """Map author flair to ideology: Left, Right, Center, or None"""
    if not flair_text:
        return None
    flair = flair_text.strip()
    if flair in LEFT_FLAIRS:
        return 'Left'
    if flair in RIGHT_FLAIRS:
        return 'Right'
    if flair in CENTER_FLAIRS:
        return 'Center'
    # Try case-insensitive match for remaining
    flair_lower = flair.lower()
    for f in LEFT_FLAIRS:
        if f.lower() == flair_lower:
            return 'Left'
    for f in RIGHT_FLAIRS:
        if f.lower() == flair_lower:
            return 'Right'
    for f in CENTER_FLAIRS:
        if f.lower() == flair_lower:
            return 'Center'
    return None


# ============================================================
# Step 1: Load and filter comments from JSONL files
# ============================================================
def load_comments():
    """Load comments from both subreddits, filter and classify"""
    records = []
    
    for sub in ['AskALiberal', 'AskConservatives']:
        path = os.path.join(DATA_DIR, f'r_{sub}_comments.jsonl')
        print(f"\nLoading {sub}...")
        
        count = 0
        kept = 0
        
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                count += 1
                if count % 500000 == 0:
                    print(f"  Processed {count:,} lines, kept {kept:,}...")
                
                d = json.loads(line)
                
                # Skip deleted/removed
                body = d.get('body', '')
                if not body or body in ('[deleted]', '[removed]'):
                    continue
                if len(body) < MIN_BODY_LENGTH:
                    continue
                
                # Classify ideology
                flair = d.get('author_flair_text', '')
                ideology = classify_flair(flair)
                if ideology is None or ideology == 'Center':
                    continue  # Only Left/Right for main analysis
                
                # Parse date
                ts = d.get('created_utc')
                if not ts:
                    continue
                try:
                    dt = datetime.datetime.fromtimestamp(int(float(ts)))
                except:
                    continue
                
                ym = dt.strftime('%Y-%m')
                if ym < DATE_START or ym > DATE_END:
                    continue
                
                records.append({
                    'comment_id': d.get('id', ''),
                    'subreddit': sub,
                    'author': d.get('author', ''),
                    'author_flair': flair,
                    'ideology': ideology,
                    'body': body,
                    'score': d.get('score', 0),
                    'created_utc': int(float(ts)),
                    'year_month': ym,
                })
                kept += 1
        
        print(f"  {sub}: {count:,} total → {kept:,} kept")
    
    df = pd.DataFrame(records)
    print(f"\nTotal filtered comments: {len(df):,}")
    print(f"  Left: {(df['ideology']=='Left').sum():,}")
    print(f"  Right: {(df['ideology']=='Right').sum():,}")
    print(f"  By subreddit: {df['subreddit'].value_counts().to_dict()}")
    
    return df


# ============================================================
# Step 2: DeBERTa v3 Embedding Model
# ============================================================
def load_model():
    """Load DeBERTa v3 base model and tokenizer"""
    print(f"\nLoading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, torch_dtype=torch.float16).to(DEVICE)
    model.eval()
    print(f"  Model loaded on {DEVICE} (fp16)")
    return tokenizer, model


@torch.no_grad()
def compute_embeddings(texts, tokenizer, model):
    """Compute mean-pooled DeBERTa embeddings for a list of texts"""
    all_embeddings = []
    
    for i in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[i:i+BATCH_SIZE]
        
        encoded = tokenizer(
            batch_texts,
            padding='max_length',
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors='pt'
        ).to(DEVICE)
        
        outputs = model(**encoded)
        
        # Mean pooling over non-padding tokens
        attention_mask = encoded['attention_mask'].unsqueeze(-1)  # (B, L, 1)
        token_embeddings = outputs.last_hidden_state  # (B, L, 768)
        masked = token_embeddings * attention_mask
        summed = masked.sum(dim=1)
        counts = attention_mask.sum(dim=1).clamp(min=1)
        mean_pooled = summed / counts  # (B, 768)
        
        # Normalize to unit vectors for cosine similarity
        mean_pooled = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
        
        all_embeddings.append(mean_pooled.cpu().numpy())
        
        # Explicitly free GPU tensors to prevent CUDA allocator fragmentation
        del encoded, outputs, attention_mask, token_embeddings, masked, summed, counts, mean_pooled
    
    return np.vstack(all_embeddings)


# ============================================================
# Step 3: Compute discourse metrics per group-month
# ============================================================
def compute_group_metrics(embeddings, max_pairs=10000):
    """Compute within-group similarity metrics from embeddings matrix"""
    n = len(embeddings)
    if n < 5:
        return {'mean_sim': np.nan, 'diversity': np.nan, 'n_comments': n}
    
    # Cosine similarity = dot product for normalized vectors
    sim_matrix = embeddings @ embeddings.T
    
    # Extract upper triangle (exclude diagonal)
    triu_idx = np.triu_indices(n, k=1)
    pairwise_sims = sim_matrix[triu_idx]
    
    mean_sim = float(np.mean(pairwise_sims))
    std_sim = float(np.std(pairwise_sims))
    diversity = 1.0 - mean_sim
    
    return {
        'mean_sim': mean_sim,
        'std_sim': std_sim,
        'diversity': diversity,
        'n_comments': n,
    }


def compute_cross_group_similarity(emb_a, emb_b, max_sample=500):
    """Compute mean similarity between two groups"""
    if len(emb_a) < 5 or len(emb_b) < 5:
        return np.nan
    
    # Sample if too large for cross product
    if len(emb_a) > max_sample:
        idx = np.random.choice(len(emb_a), max_sample, replace=False)
        emb_a = emb_a[idx]
    if len(emb_b) > max_sample:
        idx = np.random.choice(len(emb_b), max_sample, replace=False)
        emb_b = emb_b[idx]
    
    # Cross similarity
    cross_sim = emb_a @ emb_b.T
    return float(np.mean(cross_sim))


# ============================================================
# Step 4: Main streaming pipeline
# ============================================================
def run_pipeline():
    # Load data - use cached CSV if available
    filtered_path = os.path.join(OUTPUT_DIR, 'data', 'reddit_comments_deberta_filtered.csv')
    
    if os.path.exists(filtered_path):
        print(f"Loading cached filtered data from {filtered_path}...", flush=True)
        df = pd.read_csv(filtered_path, dtype={'comment_id': str})
        print(f"  Loaded {len(df):,} rows", flush=True)
    else:
        df = load_comments()
        df.to_csv(filtered_path, index=False)
        print(f"\nSaved filtered dataset: {filtered_path} ({len(df):,} rows)", flush=True)
    
    # Load model
    tokenizer, model = load_model()
    
    # Pre-sample texts during groupby to minimize memory footprint
    # Instead of storing full DataFrames (6M rows as views), store only sampled text lists
    print("\nPre-sampling texts per group...", flush=True)
    np.random.seed(42)
    group_texts = {}   # (ym, sub, ideo) -> list of text strings (max SAMPLE_PER_GROUP)
    group_sizes = {}   # (ym, sub, ideo) -> original group size
    
    for (ym, sub, ideo), grp in df.groupby(['year_month', 'subreddit', 'ideology']):
        n = len(grp)
        group_sizes[(ym, sub, ideo)] = n
        if n < 5:
            group_texts[(ym, sub, ideo)] = None
        elif n > SAMPLE_PER_GROUP:
            group_texts[(ym, sub, ideo)] = grp.sample(n=SAMPLE_PER_GROUP, random_state=42)['body'].tolist()
        else:
            group_texts[(ym, sub, ideo)] = grp['body'].tolist()
    
    # Now free the entire DataFrame - group_texts holds only sampled strings
    del df
    gc.collect()
    print(f"  Pre-sampled {len(group_texts)} groups, DataFrame freed", flush=True)
    
    months = sorted(set(k[0] for k in group_texts))
    print(f"Processing {len(months)} months: {months[0]} to {months[-1]}", flush=True)
    
    monthly_metrics = []
    cross_ideo_metrics = []
    
    for i, ym in enumerate(months):
        t0 = time.time()
        
        # Store embeddings by (subreddit, ideology) for cross-group analysis
        month_embeddings = {}
        month_n_total = 0
        
        for sub in ['AskALiberal', 'AskConservatives']:
            for ideo in ['Left', 'Right']:
                key = (ym, sub, ideo)
                texts = group_texts.get(key)
                n_orig = group_sizes.get(key, 0)
                
                if texts is None:
                    monthly_metrics.append({
                        'year_month': ym,
                        'subreddit': sub,
                        'ideology': ideo,
                        'mean_sim': np.nan,
                        'std_sim': np.nan,
                        'diversity': np.nan,
                        'n_comments': n_orig,
                    })
                    continue
                
                month_n_total += n_orig
                
                embeddings = compute_embeddings(texts, tokenizer, model)
                
                # Store for cross-group analysis
                month_embeddings[(sub, ideo)] = embeddings
                
                metrics = compute_group_metrics(embeddings)
                metrics['year_month'] = ym
                metrics['subreddit'] = sub
                metrics['ideology'] = ideo
                monthly_metrics.append(metrics)
        
        # Cross-ideological similarity (Left vs Right within same subreddit)
        for sub in ['AskALiberal', 'AskConservatives']:
            emb_l = month_embeddings.get((sub, 'Left'))
            emb_r = month_embeddings.get((sub, 'Right'))
            if emb_l is not None and emb_r is not None:
                cross_sim = compute_cross_group_similarity(emb_l, emb_r)
                cross_ideo_metrics.append({
                    'year_month': ym,
                    'subreddit': sub,
                    'cross_sim_LR': cross_sim,
                    'n_left': len(emb_l),
                    'n_right': len(emb_r),
                })
        
        # Also cross-subreddit same ideology
        for ideo in ['Left', 'Right']:
            emb_al = month_embeddings.get(('AskALiberal', ideo))
            emb_ac = month_embeddings.get(('AskConservatives', ideo))
            if emb_al is not None and emb_ac is not None:
                cross_sim = compute_cross_group_similarity(emb_al, emb_ac)
                cross_ideo_metrics.append({
                    'year_month': ym,
                    'subreddit': f'{ideo}_cross_sub',
                    'cross_sim_LR': cross_sim,
                    'n_left': len(emb_al),
                    'n_right': len(emb_ac),
                })
        
        # Clean up GPU memory
        del month_embeddings
        if DEVICE == 'cuda':
            torch.cuda.empty_cache()
        
        elapsed = time.time() - t0
        print(f"  [{i+1}/{len(months)}] {ym}: {month_n_total:,} comments, {elapsed:.1f}s", flush=True)
        
        # Checkpoint save every 20 months
        if (i + 1) % 20 == 0:
            pd.DataFrame(monthly_metrics).to_csv(os.path.join(OUTPUT_DIR, 'data', 'deberta_monthly_metrics_checkpoint.csv'), index=False)
            pd.DataFrame(cross_ideo_metrics).to_csv(os.path.join(OUTPUT_DIR, 'data', 'deberta_cross_ideo_metrics_checkpoint.csv'), index=False)
            print(f"    [Checkpoint saved at month {i+1}]", flush=True)
    
    # Save results
    df_metrics = pd.DataFrame(monthly_metrics)
    metrics_path = os.path.join(OUTPUT_DIR, 'data', 'deberta_monthly_metrics.csv')
    df_metrics.to_csv(metrics_path, index=False)
    print(f"\nSaved monthly metrics: {metrics_path}")
    
    df_cross = pd.DataFrame(cross_ideo_metrics)
    cross_path = os.path.join(OUTPUT_DIR, 'data', 'deberta_cross_ideo_metrics.csv')
    df_cross.to_csv(cross_path, index=False)
    print(f"Saved cross-ideology metrics: {cross_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    for sub in ['AskALiberal', 'AskConservatives']:
        for ideo in ['Left', 'Right']:
            subset = df_metrics[(df_metrics['subreddit']==sub) & (df_metrics['ideology']==ideo)]
            valid = subset.dropna(subset=['mean_sim'])
            if len(valid) > 0:
                print(f"\n  {sub} / {ideo}:")
                print(f"    Months with data: {len(valid)}")
                print(f"    Mean similarity: {valid['mean_sim'].mean():.4f} (±{valid['mean_sim'].std():.4f})")
                print(f"    Mean diversity: {valid['diversity'].mean():.4f}")
                print(f"    Avg N per month: {valid['n_comments'].mean():.0f}")
    
    # Pre vs post ChatGPT comparison
    chatgpt_date = '2022-12'
    pre = df_metrics[df_metrics['year_month'] < chatgpt_date]
    post = df_metrics[df_metrics['year_month'] >= chatgpt_date]
    
    print("\n\nPre vs Post ChatGPT:")
    for ideo in ['Left', 'Right']:
        for sub in ['AskALiberal', 'AskConservatives']:
            pre_sub = pre[(pre['subreddit']==sub) & (pre['ideology']==ideo)]['mean_sim'].dropna()
            post_sub = post[(post['subreddit']==sub) & (post['ideology']==ideo)]['mean_sim'].dropna()
            if len(pre_sub) > 0 and len(post_sub) > 0:
                print(f"  {sub}/{ideo}: {pre_sub.mean():.4f} → {post_sub.mean():.4f} (Δ={post_sub.mean()-pre_sub.mean():+.4f})")
    
    return df_metrics, df_cross


if __name__ == '__main__':
    run_pipeline()
