# Review classifier on an HPCC

Transfer only these files into a new project-specific directory:

- `train.py`
- `requirements.txt`
- `data/interim/review_labels_approved_1170.csv` (copy next to `train.py`)

This experiment does not need the raw Steam data, embedding artifacts, or the
rest of the repository. It reads the approved CSV and writes into a new output
directory supplied by `--output`; it refuses to overwrite an existing directory.
It does not write into another project directory.

Use the cluster's recommended Python, GPU-enabled PyTorch, and job scheduler.
Install other dependencies into an environment dedicated to this project if
they are not already provided. Follow the cluster's instructions for GPU
allocation and avoid running full training on a login node.

Once a GPU job and environment are active, an example command is:

```bash
python train.py --data review_labels_approved_1170.csv --output runs/distilbert-01
```

The default model is `distilbert/distilbert-base-uncased`. If compute nodes
cannot reach Hugging Face, make the pretrained model and tokenizer available
separately, then pass the directory using `--model /path/to/model
--local-files-only`. Downloads normally use the Hugging Face cache; set `HF_HOME`
to a project-specific writable location if you need isolation.

The default configuration uses a 512-token limit, batch size 8, three epochs,
AdamW learning rate 2e-5, weight decay 0.01, and 10% warmup. It selects the
best validation macro-F1 checkpoint. Outputs include `report.json`, held-out
`test_predictions.csv`, `training_log.jsonl` (per-epoch performance and timing),
and the selected model/tokenizer. The test split is
exploratory because examples from it have already been inspected.

Use `--smoke-test` only to check the pipeline; its metrics are not meaningful.
