# Game Recommender via Review Embeddings

## Project Overview

Steam tags describe a game in broad terms, but games with similar tags do not always have similar gameplay. This project investigates whether language from player reviews can help identify games with a similar **central gameplay loop**.

The recommender combines gameplay embeddings learned from Steam reviews with vectors of Steam store tags. Given a game, it ranks other games in the collected catalog by similarity. Recommendations are based on game content rather than a user's play history.

**Research question:** Can review-based gameplay embeddings improve game similarity rankings, and do they add useful information to a tag-based baseline?

## Summary of Results

On a development set of **239 labeled game pairs across 12 held-out anchor games**, the best tested blend achieved **0.9663 NDCG@10**, compared with **0.9571** for the fine-tuned gameplay model and **0.9409** for unranked tag similarity alone. Higher NDCG indicates that the model placed more highly rated matches nearer the top of the labeled candidate list.

The results come from a **development evaluation**. The validation anchors were held out from gameplay-model training, although candidate games could appear in training. The same validation set was used to select the checkpoint and blend weight. NDCG measures ranking quality within the labeled candidate lists; a final evaluation across a broader set of games remains future work.

Qualitative inspection shows both useful matches and important failures. The blend ranks **Starbound** first for Terraria and **Satisfactory** and **Dyson Sphere Program** first and second for Factorio. For Stardew Valley, however, it favors farming simulators and survival-crafting games, missing some of the importance of the town and social activities.

## Data

| Data | Coverage and use |
| --- | --- |
| Steam reviews | 59,688 collected review records across 498 games in the original snapshot. Reviews contain player-provided text and metadata. |
| Steam tags | Direct Steam store tag records for 494 games in the tag snapshot, including three manually supplied tag lists. Tag order is preserved where available. |
| Classifier-selected review pool | 13,036 reviews for 487 games after classifier filtering, removal of detected checkbox templates and exact duplicate text within games, and exclusion of games with fewer than four remaining reviews. |
| Gameplay similarity labels | 912 training pairs across 48 anchors and 239 validation pairs across 12 held-out anchors. Labels describe similarity in the central gameplay loop on a 0-2 scale. |

Story and theme similarity were also explored as labeling aspects. Narrative
similarity proved more open to interpretation, and many game pairs lacked a
substantial narrative in one or both games, resulting in `N/A` labels and fewer
usable comparisons. The initial model therefore focuses on gameplay similarity.

The original collection was requested primarily in English. Language metadata can be inaccurate: inspection uncovered at least one non-English review. The review text reflects individual player opinions and experiences.

A separate set of **295 pairs across 15 additional anchors** is retained for development evaluation. This set has already been inspected, and some candidate games may overlap with the training or validation data.

## Approach

### 1. Select useful reviews

Steam reviews vary from detailed descriptions to jokes, short opinions, hardware complaints and template checklists. A DistilBERT classifier was fine-tuned to predict whether a review contains useful information for representing a game's gameplay.

The classifier used **1,170 labeled reviews**, with a game-disjoint split of 718 training, 188 validation and 264 test reviews. The selected epoch-8 checkpoint achieved **0.803 accuracy** and **0.802 macro F1** on its held-out test split.

The classifier scored the nonempty reviews marked English in the original collection using a 512-token input limit. Reviews scoring at least 0.5 for the useful class were eligible for the gameplay pool. A rule-based detector removed six checkbox-template reviews, and exact duplicate review text within a game was removed. Games with fewer than four remaining reviews were excluded. The checkbox detector is designed for high-precision patterns and may miss other formats.

### 2. Build gameplay embeddings

The gameplay encoder starts from `sentence-transformers/all-MiniLM-L6-v2`. Each classifier-selected review is embedded separately, with a **256-token maximum per review**. The normalized review embeddings for a game are averaged and normalized to form its game vector. The current model uses all selected reviews for each game.

The encoder was fine-tuned using game-pair judgments converted into triplets: an anchor game, a gameplay-similar game and a dissimilar game. A triplet loss encourages the anchor to be closer to the positive game than the negative game by a margin. For training, labels **1 and 2 are both positive**, while **0 is negative**; validation retains the three graded labels. The 912 training pairs comprise **399 positive pairs (43.8%)** and **513 negative pairs (56.3%)**. The project does not train a separate gameplay prediction head.

Combining the positive labels keeps partial matches in training: the training set contains **318 pairs labeled 1** and **81 labeled 2**. Using both as positives also allows triplets to be formed for 47 anchors, compared with 40 when only label 2 is treated as positive. The tradeoff is that the loss does not explicitly teach the model to rank a strong match above a partial match.

The best checkpoint in the current comparison froze the token embeddings and bottom three of MiniLM's six transformer layers. It used three epochs, AdamW with learning rate `2e-5`, a triplet margin of `0.2`, and triplet batch size 1. The best validation checkpoint occurred after **epoch 1**. Encoder microbatching and activation checkpointing were used to handle the larger number of reviews per training example.

### 3. Represent tags and blend scores

The tag baseline represents each game as a vector of Steam tags. It gives rarer tags greater weight using an inverse-document-frequency-style formula, then compares normalized vectors with cosine similarity. Both unranked and rank-weighted tag vectors were tested; the best development blend used **unranked tags**.

The selected development blend combines the two cosine scores:

```text
combined similarity = 0.75 * gameplay similarity + 0.25 * tag similarity
```

The weights were chosen from tested alternatives on the development validation set. Their effect on an individual recommendation depends on both similarity scores.

## Evaluation

For each validation anchor, the models rank its labeled candidate games. **NDCG@10** rewards putting higher-rated gameplay matches closer to the top. A label of 2 contributes more than a label of 1; label 0 represents a poor match. Results are averaged over the 12 validation anchors with positive judgments.

### Fine-tuning methods

All four runs used the same classifier-selected reviews, gameplay split, and three-epoch training setup. The pretrained baseline scored **0.8639 NDCG@10** before fine-tuning.

| Method | Epoch 1 | Epoch 2 | Epoch 3 | Best |
| --- | ---: | ---: | ---: | ---: |
| Full fine-tuning | 0.9123 | 0.8812 | 0.9121 | 0.9123 |
| Freeze lower layers | **0.9571** | 0.9248 | 0.9494 | **0.9571** |
| Gradual unfreezing | **0.9571** | 0.9001 | 0.8998 | **0.9571** |
| LoRA | 0.9291 | 0.9383 | 0.9475 | 0.9475 |

The freeze and gradual runs used the same configuration in epoch 1. Gradual unfreezing released the lower layers in epoch 2; its validation score fell in this run. The selected frozen-layer checkpoint was saved after epoch 1. Each method was run with one random seed; additional seeds would help assess the stability of the comparison.

### Gameplay and tag blends

| Gameplay weight | Unranked tags | Rank-weighted tags |
| --- | ---: | ---: |
| 0%: tags only | 0.9409 | 0.9449 |
| 25% gameplay | 0.9569 | 0.9553 |
| 50% gameplay | 0.9537 | 0.9566 |
| 75% gameplay | **0.9663** | 0.9617 |
| 100%: gameplay only | 0.9571 | 0.9571 |

The best tested blend improved NDCG@10 by **0.0093** over the gameplay-only model on these labeled candidates. Some anchor rankings improved while others worsened. The development validation set is small and the blend was selected on it, so this difference should be treated as exploratory.

## Limitations and Next Steps

- **Evaluation:** Labels involve subjective judgments about gameplay. The candidates were not sampled independently from the full catalog, and repeated development decisions used the same validation anchors. Create a fresh, independently reviewed test set before making a final performance claim.
- **Review selection:** The classifier makes false-positive and false-negative errors, and its 0.5 selection threshold is uncalibrated. Review sentiment, platform complaints, language mismatches and cross-game references can affect embeddings.
- **Representation:** Reviews are truncated to 256 tokens for the gameplay encoder. Averaging treats each selected review equally and can dilute a game's distinguishing mechanics. Games also have different numbers of selected reviews.
- **Scope:** The current review-and-tag catalog contains 487 games. Duplicate editions can occupy multiple recommendation slots.
- **Experiments:** The earlier rule-based review experiments also used a different pair split, review count and training batch size. Their results do not isolate the effect of the classifier or using more reviews.
- **Planned work:** Inspect disagreement cases, improve review and game-identity handling, collect an independent test set, and build a small search interface. Collaborative filtering and a conversational interface were considered but have not been evaluated as part of the reported results.

## Running the Project

The repository contains collection, preprocessing, training and evaluation scripts. Raw review records may contain user identifiers; review redistribution and storage requirements should be checked before publishing them.

The gameplay fine-tuning runs used an NVIDIA Tesla V100-SXM2 GPU with 32 GB of memory, Python 3.11, PyTorch 2.6.0, Transformers 4.57.6 and Sentence Transformers 5.7.0. The general requirements are listed in `requirements.txt`; they are not fully version-pinned. The Slurm scripts assume a locally configured Python environment and an already-cached base model. The selected model weights use Git LFS.

With the existing local artifacts in place, the main steps are:

1. **Collect data:** `src.data.collect_steam` collects metadata and reviews. `src.data.collect_steam_tags` collects direct Steam tags.
2. **Score reviews:** `scripts.score_raw_review_counts` uses the saved DistilBERT checkpoint to score collected reviews. `scripts.prepare_classifier_review_pool` builds the classifier-selected, deduplicated pool.
3. **Prepare labeled splits:** `scripts.filter_gameplay_pairs_for_classifier_pool` filters the saved pair splits to games represented in the new pool.
4. **Train:** `src.models.fine_tune_embeddings` trains MiniLM. The four-method Slurm array is defined in `scripts/hpcc_gameplay_embedder/compare_classifier_all_reviews.sb`.
5. **Evaluate:** `scripts.evaluate_gameplay_tag_blends` compares gameplay, tag and blended rankings. Its `--catalog-examples` option can also print top-10 recommendations for specified Steam app IDs.

The current project provides experiment scripts and notebooks. A public application or hosted demo is planned as future work.

## Repository Structure

```text
src/data/       Steam collection and review preprocessing
src/models/     Baselines, classifier-related code and gameplay fine-tuning
scripts/        Dataset preparation, evaluation and HPCC job scripts
notebooks/      Data inspection and early retrieval experiments
configs/        Collection and preprocessing settings
data/           Game metadata, tags, pair labels and local review snapshots
models/         Selected checkpoints and training logs
reports/        Evaluation metrics and local experiment outputs
tests/          Data, ranking and training checks
```
