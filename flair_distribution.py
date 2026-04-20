"""Get complete flair distribution for ideology mapping"""
import json
from collections import Counter

DATA_DIR = r"E:\论文\Reddit AI\原始数据"

for sub in ['AskALiberal', 'AskConservatives']:
    path = f'{DATA_DIR}/r_{sub}_comments.jsonl'
    flair_count = Counter()
    total = 0
    
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            total += 1
            af = d.get('author_flair_text')
            if af:
                flair_count[af.strip()] += 1
    
    print(f"\n{'='*60}")
    print(f"r/{sub} — {total:,} comments, {len(flair_count)} unique flairs")
    print(f"{'='*60}")
    # Show all flairs with >= 1000 comments
    for flair, n in flair_count.most_common(100):
        if n >= 500:
            print(f"  {n:>10,} | {flair}")
    
    # Show small flairs too
    small = [(f, n) for f, n in flair_count.most_common() if n < 500]
    print(f"\n  ... plus {len(small)} more flairs with <500 comments each")
    # Show some interesting small ones
    for flair, n in sorted(small, key=lambda x: -x[1])[:20]:
        print(f"  {n:>10,} | {flair}")
