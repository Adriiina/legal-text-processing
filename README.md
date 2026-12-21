# Legal Text Processing

Explore how topics in U.S. legal texts change over time and train classifiers to predict a document's decade or legal domain. The Python modules in [src/ltm](src/ltm) read batches of pre-tokenized documents.

| Task | Modules | Main outputs |
| --- | --- | --- |
| Topic modeling | `topic_lda`, `topic_bertopic` | Top words, document assignments and yearly topic prevalence |
| Topic summaries | `lda_gloss`, `bertopic_gloss` | A CSV with top words, mean prevalence and peak year for each topic |
| Embeddings and clustering | `embeddings`, `clustering`, `kmeans_report` | Windowed BERT embeddings, KMeans labels and centers, comparison plots |
| Classification | `prepare_timecls`, `prepare_domaincls`, `classify_baselines`, `classify_bert` | Stratified splits, validation accuracy and macro F1 |

## Quick start

Run the following commands from the repository root with Python 3.10 or newer. The test suite uses small synthetic batches and runs on a CPU without a corpus or model download.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python -m unittest discover -s tests -v
```

In Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`.

For BERT embeddings, fine-tuning or BERTopic, install the full environment with `python -m pip install -r requirements.txt`. The first embedding or training run downloads the selected model unless you pass a local model directory to `--model`.

To use [Sanity_Check.ipynb](notebooks/Sanity_Check.ipynb), install JupyterLab with `python -m pip install jupyterlab` in the full environment and run `python -m jupyter lab`. The notebook uses up to 200 documents by default. For its classification examples, include at least five documents in each of two decades or domains.

## Prepare the data

Place UTF-8 files ending in `.jsonl.gz` in `data/batches/`. Each line in the uncompressed file should contain one JSON object.

```json
{"doc_id":"case-001","rights_year":1998,"domain":"contracts","full_text":["the","court","enforced","the","contract"]}
```

- Use a nonempty list of string tokens for `full_text`.
- Give every record a unique `doc_id` across batches. BERTopic uses it to match the original text to its embedding.
- Supply an integer `rights_year` for trend analysis and decade labels. Undated documents are omitted from yearly averages.
- For domain classification, include `domain` or pass `--labels-csv data/labels.csv` to `prepare_domaincls`. The CSV needs `doc_id` and `label` columns.

Generated data and model outputs stay local under `data/` and `models/`. Use a separate embedding directory for each corpus and model. Only load trusted embedding files, as older batches use pickled NumPy metadata.

## Run the pipelines

### LDA and yearly trends

These commands use the core environment. Set `--min-freq` lower for a small vocabulary or use `--max-docs` to bound both vocabulary building and model fitting.

```bash
python -m src.ltm.topic_lda --batches-dir data/batches --out-dir models/lda --n-topics 10 --min-freq 2
python -m src.ltm.lda_gloss --topics-csv models/lda/lda_topics_k10.csv --timelines-csv models/lda/lda_timelines_k10.csv --out-csv models/lda/gloss.csv
```

### Embeddings, KMeans and BERTopic

Use the full environment for this sequence. Choose cluster counts that fit the number of documents. The embedding command accepts `--max-total-docs` across all files and `--max-docs` per file.

```bash
python -m src.ltm.embeddings --batches-dir data/batches --out-dir data/processed/embeddings
python -m src.ltm.clustering --emb-dir data/processed/embeddings --out-dir models/kmeans --k 2 3 4
python -m src.ltm.kmeans_report --kmeans-dir models/kmeans
python -m src.ltm.topic_bertopic --emb-dir data/processed/embeddings --batches-dir data/batches --out-dir models/bertopic
python -m src.ltm.bertopic_gloss --topics-csv models/bertopic/bertopic_topics.csv --timelines-csv models/bertopic/bertopic_timelines.csv --out-csv models/bertopic/gloss.csv
```

By default, BERTopic timelines show the fraction of documents assigned to each topic in a year. Outliers count toward the total but have no topic column, so the fractions can sum to less than one. With `--calc-prob`, the timeline averages the per-topic probabilities when available.

### Decade and domain classification

The default split holds out 20% of each class and drops classes with fewer than 50 documents. Adjust `--min-docs-per-class` for smaller batches. Both splits need at least two classes with one or more examples of each.

```bash
python -m src.ltm.prepare_timecls --batches-dir data/batches --out-dir data/processed/timecls
python -m src.ltm.classify_baselines --train-csv data/processed/timecls/train.csv --valid-csv data/processed/timecls/valid.csv --out-dir models/timecls
```

For domain labels, substitute `prepare_domaincls` and use a separate output directory for each step. For BERT fine-tuning, substitute `classify_bert` in the training command. The TF-IDF baselines fit logistic regression and a multilayer perceptron. Increase `--mlp-max-iter` if the latter reaches the default 20 epochs before convergence.

## Research background

This repository combines two JHU projects. [Topic Modeling & Temporal Trends](projects/01_topic_trends) (January–May 2025) explored a corpus of over 13,000 documents totaling more than 5 GB, including semantic drift and trends around legal reforms. [Modern Text Classification & Bayesian Lexical Inference](projects/02_classification_bayesian) (January–July 2025) explored BERT classification, pseudo-labeling, syntactic validation and Bayesian inference of lexical categories.

The original experiments reported about 97% accuracy with BERT-based models. The original corpus and experiment checkpoints are outside this repository. The synthetic tests verify the software and do not reproduce that accuracy.
