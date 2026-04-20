import pandas as pd

# Check flair-level daily data
flair = pd.read_csv('data/daily_deberta_flair.csv')
print('Flair daily data columns:', flair.columns.tolist())
print(flair.head(3))
print(f'Shape: {flair.shape}')
print(f'Unique flairs: {flair["flair"].nunique()}')
print()

# Check ideology mapping
print('Flair ideology distribution:')
# Need to determine flair -> ideology mapping from the original pipeline
# Check the filtered comments
chunks = pd.read_csv('data/reddit_comments_deberta_filtered.csv', 
                      usecols=['author_flair', 'ideology', 'subreddit', 'score', 'body'],
                      nrows=100000)
print('Comment data columns available:', chunks.columns.tolist())
print(f'Sample size: {len(chunks)}')
print()

# Author-level features we could compute
print('Ideology distribution in sample:')
print(chunks['ideology'].value_counts())
print()

# Comment length
chunks['text_len'] = chunks['body'].str.len()
print('Comment length stats:')
print(chunks.groupby('ideology')['text_len'].describe())
print()

# Score stats
print('Score stats:')
print(chunks.groupby('ideology')['score'].describe())
print()

# Subreddit x ideology
print('Subreddit x Ideology:')
print(pd.crosstab(chunks['subreddit'], chunks['ideology']))
print()

# Flair counts
print('Top flairs:')
print(chunks.groupby(['ideology', 'author_flair']).size().sort_values(ascending=False).head(20))
