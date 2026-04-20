# Reddit-Reproduction

Replication code for "Generative AI and Asymmetric Discourse Homogenization: Evidence from Reddit Political Communities."

See [REPLICATION.md](REPLICATION.md) for full instructions, execution order, and result-to-script mapping.

## Data Sources

- **Reddit comments**: [Arctic Shift](https://arctic-shift.photon-reddit.com/download-tool) — r/AskALiberal & r/AskConservatives
- **HC3 (ChatGPT corpus)**: [Hello-SimpleAI/HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3)

## Quick Start

```bash
# 1. Download raw data from Arctic Shift into data/原始数据/
# 2. Run scripts in order specified in REPLICATION.md
python explore_new_data.py
python deberta_discourse_analysis.py
# ... see REPLICATION.md for full pipeline
```
