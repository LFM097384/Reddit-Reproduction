"""
Compute rich pre-treatment writing style features per flair for PSM matching
"""
import pandas as pd
import numpy as np
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

threshold_ts = pd.Timestamp('2022-12-01').timestamp()

# Accumulators per flair
flair_acc = {}

def process_text(text):
    """Extract writing style features from a single comment"""
    text_len = len(text)
    words = text.split()
    n_words = len(words)
    unique_words = len(set(w.lower() for w in words))
    
    # Sentence splitting (rough)
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    n_sentences = max(len(sentences), 1)
    
    # Punctuation counts
    n_excl = text.count('!')
    n_quest = text.count('?')
    n_period = text.count('.')
    n_comma = text.count(',')
    n_quotes = text.count('"') + text.count("'")
    
    # Is question (contains ?)
    is_question = 1 if '?' in text else 0
    
    # Uppercase ratio (rough formality indicator)
    alpha_chars = [c for c in text if c.isalpha()]
    upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / max(len(alpha_chars), 1)
    
    # Average word length
    avg_word_len = np.mean([len(w) for w in words]) if words else 0
    
    return {
        'text_len': text_len,
        'n_words': n_words,
        'unique_words': unique_words,
        'n_sentences': n_sentences,
        'n_excl': n_excl,
        'n_quest': n_quest,
        'n_period': n_period,
        'n_comma': n_comma,
        'n_quotes': n_quotes,
        'is_question': is_question,
        'upper_ratio': upper_ratio,
        'avg_word_len': avg_word_len,
    }

print('Processing comments in chunks...')
chunk_size = 200000
n_processed = 0

for chunk in pd.read_csv('data/reddit_comments_deberta_filtered.csv',
                          usecols=['author_flair', 'ideology', 'subreddit', 'score', 'body', 'created_utc'],
                          chunksize=chunk_size):
    # Filter pre-treatment only
    chunk = chunk[chunk['created_utc'] < threshold_ts]
    
    for _, row in chunk.iterrows():
        flair = row['author_flair']
        if pd.isna(flair) or pd.isna(row['body']):
            continue
        
        if flair not in flair_acc:
            flair_acc[flair] = {
                'ideology': row['ideology'],
                'n': 0,
                'sum_text_len': 0, 'sum_sq_text_len': 0,
                'sum_n_words': 0, 'sum_sq_n_words': 0,
                'sum_unique_words': 0,
                'sum_n_sentences': 0,
                'sum_excl': 0, 'sum_quest': 0, 'sum_period': 0,
                'sum_comma': 0, 'sum_quotes': 0,
                'sum_is_question': 0,
                'sum_upper_ratio': 0,
                'sum_avg_word_len': 0,
                'sum_score': 0, 'sum_sq_score': 0,
                'n_askcons': 0, 'n_askalib': 0,
                # For vocabulary diversity (sample-based)
                'word_counter': Counter(),
            }
        
        feats = process_text(str(row['body']))
        a = flair_acc[flair]
        a['n'] += 1
        a['sum_text_len'] += feats['text_len']
        a['sum_sq_text_len'] += feats['text_len']**2
        a['sum_n_words'] += feats['n_words']
        a['sum_sq_n_words'] += feats['n_words']**2
        a['sum_unique_words'] += feats['unique_words']
        a['sum_n_sentences'] += feats['n_sentences']
        a['sum_excl'] += feats['n_excl']
        a['sum_quest'] += feats['n_quest']
        a['sum_period'] += feats['n_period']
        a['sum_comma'] += feats['n_comma']
        a['sum_quotes'] += feats['n_quotes']
        a['sum_is_question'] += feats['is_question']
        a['sum_upper_ratio'] += feats['upper_ratio']
        a['sum_avg_word_len'] += feats['avg_word_len']
        a['sum_score'] += row['score']
        a['sum_sq_score'] += row['score']**2
        if row['subreddit'] == 'AskConservatives':
            a['n_askcons'] += 1
        else:
            a['n_askalib'] += 1
        
        # Sample words for TTR (only first 1000 comments per flair for memory)
        if a['n'] <= 1000:
            words = str(row['body']).lower().split()
            a['word_counter'].update(words)
    
    n_processed += len(chunk)
    print(f'  Processed {n_processed:,} pre-treatment comments...')

# ===================================================================
# Aggregate features
# ===================================================================
print('\nAggregating flair features...')

rows = []
for flair, a in flair_acc.items():
    n = a['n']
    if n < 100:  # Minimum sample size
        continue
    
    mean_len = a['sum_text_len'] / n
    var_len = a['sum_sq_text_len'] / n - mean_len**2
    sd_len = np.sqrt(max(var_len, 0))
    
    mean_words = a['sum_n_words'] / n
    var_words = a['sum_sq_n_words'] / n - mean_words**2
    sd_words = np.sqrt(max(var_words, 0))
    
    mean_score = a['sum_score'] / n
    var_score = a['sum_sq_score'] / n - mean_score**2
    sd_score = np.sqrt(max(var_score, 0))
    
    # Type-token ratio from sampled words
    total_tokens = sum(a['word_counter'].values())
    unique_tokens = len(a['word_counter'])
    ttr = unique_tokens / total_tokens if total_tokens > 0 else 0
    
    rows.append({
        'flair': flair,
        'ideology': a['ideology'],
        'right': 1 if a['ideology'] == 'Right' else 0,
        'n_comments': n,
        'log_n_comments': np.log1p(n),
        # Length features
        'mean_text_len': mean_len,
        'sd_text_len': sd_len,
        'mean_n_words': mean_words,
        'sd_n_words': sd_words,
        # Sentence structure
        'mean_sentences': a['sum_n_sentences'] / n,
        'words_per_sentence': mean_words / (a['sum_n_sentences'] / n) if a['sum_n_sentences'] > 0 else 0,
        # Vocabulary diversity
        'mean_unique_ratio': a['sum_unique_words'] / a['sum_n_words'] if a['sum_n_words'] > 0 else 0,
        'type_token_ratio': ttr,
        # Punctuation style
        'excl_per_comment': a['sum_excl'] / n,
        'quest_per_comment': a['sum_quest'] / n,
        'period_per_comment': a['sum_period'] / n,
        'comma_per_comment': a['sum_comma'] / n,
        'quote_per_comment': a['sum_quotes'] / n,
        # Question fraction
        'frac_questions': a['sum_is_question'] / n,
        # Formality
        'mean_upper_ratio': a['sum_upper_ratio'] / n,
        'mean_word_length': a['sum_avg_word_len'] / n,
        # Engagement
        'mean_score': mean_score,
        'sd_score': sd_score,
        # Subreddit
        'share_askcons': a['n_askcons'] / n,
    })

style_df = pd.DataFrame(rows)
style_df.to_csv('data/flair_style_features.csv', index=False)

print(f'Computed style features for {len(style_df)} flairs')
print(f'  Right: {style_df["right"].sum()}, Left: {(1-style_df["right"]).sum()}')
print()

# Print summary statistics by ideology
print('Feature means by ideology:')
print(f'{"Feature":<25} {"Right":>10} {"Left":>10} {"SMD":>10}')
print('-'*60)

style_vars = ['mean_text_len', 'sd_text_len', 'mean_n_words', 'mean_sentences',
              'words_per_sentence', 'mean_unique_ratio', 'type_token_ratio',
              'excl_per_comment', 'quest_per_comment', 'comma_per_comment',
              'frac_questions', 'mean_upper_ratio', 'mean_word_length',
              'mean_score', 'share_askcons', 'log_n_comments']

for var in style_vars:
    r = style_df.loc[style_df['right']==1, var]
    l = style_df.loc[style_df['right']==0, var]
    smd = (r.mean() - l.mean()) / np.sqrt((r.std()**2 + l.std()**2)/2)
    print(f'{var:<25} {r.mean():>10.4f} {l.mean():>10.4f} {smd:>+10.3f}')

print('\nDone! Features saved to data/flair_style_features.csv')
