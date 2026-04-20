"""Explore new JSONL data files: structure, size, flair distribution, date coverage"""
import json, datetime, os
from collections import Counter

DATA_DIR = r"E:\论文\Reddit AI\原始数据"

files = {
    'AskALiberal_comments': f'{DATA_DIR}/r_AskALiberal_comments.jsonl',
    'AskALiberal_posts': f'{DATA_DIR}/r_AskALiberal_posts.jsonl',
    'AskConservatives_comments': f'{DATA_DIR}/r_AskConservatives_comments.jsonl',
    'AskConservatives_posts': f'{DATA_DIR}/r_AskConservatives_posts.jsonl',
}

for label, path in files.items():
    if not os.path.exists(path):
        # Try without 原始数据 subfolder
        alt_path = f'{DATA_DIR}/{os.path.basename(path)}'
        if os.path.exists(alt_path):
            path = alt_path
        else:
            print(f"\n{label}: FILE NOT FOUND at {path}")
            continue
    
    size_gb = os.path.getsize(path) / (1024**3)
    print(f"\n{'='*60}")
    print(f"{label} ({size_gb:.2f} GB)")
    print(f"{'='*60}")
    
    total = 0
    flair_count = Counter()
    year_count = Counter()
    has_flair = 0
    keys_sample = None
    
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            total += 1
            
            if keys_sample is None:
                keys_sample = list(d.keys())
            
            # Author flair
            af = d.get('author_flair_text')
            if af:
                has_flair += 1
                flair_count[af] += 1
            
            # Date
            ts = d.get('created_utc')
            if ts:
                try:
                    dt = datetime.datetime.fromtimestamp(int(float(ts)))
                    year_count[dt.year] += 1
                except:
                    pass
    
    print(f"  Total records: {total:,}")
    print(f"  Keys: {keys_sample[:15]}...")
    print(f"  With author_flair: {has_flair:,} ({has_flair/total*100:.1f}%)")
    
    print(f"  Year distribution:")
    for y in sorted(year_count):
        print(f"    {y}: {year_count[y]:,}")
    
    print(f"  Top 10 author flairs:")
    for flair, n in flair_count.most_common(10):
        print(f"    {n:>8,} | {flair}")

    # Sample a record with flair
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d.get('author_flair_text'):
                body = d.get('body', d.get('selftext', ''))[:100]
                print(f"  Sample with flair:")
                print(f"    author={d.get('author')}, flair={d.get('author_flair_text')}")
                print(f"    body: {body}...")
                break
