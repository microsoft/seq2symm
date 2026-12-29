# Introduction 
Source code for Seq2Symm: Rapid and accurate prediction of protein homo-oligomer symmetry, published here:

Meghana Kshirsagar, Artur Meller, Ian R. Humphreys, Samuel Sledzieski, Yixi Xu, Rahul Dodhia, Eric Horvitz, Bonnie Berger, Gregory R. Bowman, Juan Lavista Ferres, David Baker, Minkyung Baek, _Nature Communications_

https://www.nature.com/articles/s41467-025-57148-3

Seq2Symm takes a protein sequence as input and predicts the protein symmetry, such as 'C1', 'C2', 'C5', 'D2', 'D3', 'D5', 'H', 'O', 'T', 'I' etc. for 17 different symmetry types.

# Getting Started

There are two options: do inference using Google Colab or a local installation where you can do both inference and/or training

## Google Colab notebook for small-scale inference

This self-contained colab notebook will do inference on input protein sequences:

https://colab.research.google.com/github/microsoft/seq2symm/blob/main/src/seq2symm_colab.ipynb

## Local installation (Python 3.10–3.12 / pip or uv)

```bash
pip install -r requirements.txt
pip install -e .
```

# Downloads

  1. Trained model checkpoints (`Seq2Symm_weightedSampler_marginLoss.ckpt`, `Seq2Symm_with_BCEWithLogitsLoss.ckpt`), datasets, and predictions on Zenodo (latest version):
      https://doi.org/10.5281/zenodo.14659967

  2. Trained model checkpoints, datasets (`pdb_chain_sequences.tsv`), predictions from the model on various datasets, and predictions on proteomes (Google Drive mirror):
      https://drive.google.com/drive/folders/1DyLKp5B_xDo3zkhJEWwogs9zAwvo9-O9

  3. Some dataset download links are here:
      https://github.com/microsoft/seq2symm/tree/main/datasets
      

# Training the model

First, download the Zenodo metadata/splits (`datasets.zip`) and fetch the corresponding PDB sequences into `datasets/pdb_chain_sequences.tsv` (read directly by `src/data_loader.py`):

```bash
python src/prepare_datasets.py --data_dir datasets/
```

Then run training:

```bash
python src/finetune.py \
  --meta_data_file datasets/homomer_pdbids_hash_clusterid_labels_after_sampling.csv \
  --eval_meta_data_file datasets/homomer_pdbids_hash_clusterid_labels_fullset.csv \
  --data_dir datasets/ \
  --model_dir models/ \
  --output_model seq2symm \
  --output_dir outputs/seq2symm \
  --bs 32 \
  --accumulate_grad_batches 4 \
  --lr 5e-4 \
  --l2_coeff 0.01 \
  --data_splits_file datasets/train_val_test_splits.pkl \
  --limit 131072 \
  --granularity 3 \
  --n_classes 20 \
  --n_epoch 6 \
  --weighted_sampler 1 \
  --use_margin_loss 1 \
  --margin_loss_weight 0.05 \
  --margin_loss_reduction sum
```

Notes:
* **Dataset preparation:** `src/prepare_datasets.py` downloads `datasets.zip` from Zenodo (`https://doi.org/10.5281/zenodo.14659967`) and retrieves sequences from RCSB PDB (`pdb_seqres.txt.gz`, RCSB GraphQL for mmCIF `label_asym_id` chains, and RCSB obsolete mmCIF archives), writing `datasets/pdb_chain_sequences.tsv`. Alternatively, you can download the prebuilt `pdb_chain_sequences.tsv` snapshot directly from the Google Drive mirror (`https://drive.google.com/drive/folders/1DyLKp5B_xDo3zkhJEWwogs9zAwvo9-O9`) into `datasets/`. Pass `--write_fastas` if you also want individual `<data_dir>/fastas/<chainid[1:3]>/<chainid_base>.fasta` files.
* **Eval metadata auto-detection:** `--eval_meta_data_file` is optional when `homomer_pdbids_hash_clusterid_labels_fullset.csv` sits alongside `homomer_pdbids_hash_clusterid_labels_after_sampling.csv` (it is auto-detected to resolve canonical cluster IDs for oversampled training rows and build full deduplicated validation/test splits).
* **GPU memory & effective batch size:** `src/finetune.py` trains in FP32 by default. The command above gives an effective batch size of 128 on 1 GPU (`--bs 32 --accumulate_grad_batches 4`); on GPUs with less than 80 GB VRAM, reduce `--bs` and increase `--accumulate_grad_batches` proportionally (for example, `--bs 8 --accumulate_grad_batches 16`), or reduce `--accumulate_grad_batches` proportionally when using multiple GPUs.
* **Model variants:** The command above reproduces `Seq2Symm_weightedSampler_marginLoss.ckpt`. To reproduce `Seq2Symm_with_BCEWithLogitsLoss.ckpt`, pass `--weighted_sampler 0 --use_margin_loss 0`.

# Predicting using the model

## Jupyternotebook
A jupyter notebook is available at src/load_chkpt_and_predict.ipynb that shows examples of how this is done for two different file formats

## Predicting via command line
This script is available courtesy of <a href="https://github.com/MoritzErtelt">Moritz Ertlet</a>: 

The `src/predict_oligomerization.py` script predicts the oligomerization states of protein sequences provided in a FASTA file, outputting the per-class sigmoid probabilities (multi-label classification) for each symmetry state with a probability >= 1% (configurable via `-threshold`).
```
python src/predict_oligomerization.py -input_file <input_fasta> -chkpt_file <model_checkpoint> [-output_file <results.csv>] [-batch_size <n>] [-threshold <p>]
```
* `-input_file`: Path to the input FASTA file containing the sequences for prediction (required).
* `-chkpt_file`: Path to the model checkpoint file (required).
* `-output_file`: Path to save the prediction results as a CSV file (default: ./results.csv).
* `-batch_size`: Batch size for processing sequences (default: 1).
* `-threshold`: Minimum predicted sigmoid probability to include in output (default: 0.01).

Example output:
```
fasta_id,predicted_oligomerization_state
ID1,"{'C1': 0.9, 'C2': 0.1}"
ID2,"{'C4': 0.85, 'C6': 0.15, 'D3': 0.01}"
```
Which you can load with pandas like this:
```
import pandas as pd
import ast
df = pd.read_csv("results.csv")
df['predicted_oligomerization_state'] = df['predicted_oligomerization_state'].apply(ast.literal_eval)
```

