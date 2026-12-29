import argparse
import csv
import os
import torch
from data_loader import TestFASTALoader, joint_label_to_symm_map, label_to_symm_map, coarse_label_to_symm_map
from lightning.pytorch import Trainer
from finetune import ESMFinetuner


# Function to parse command-line arguments
def parse_args():
    parser = argparse.ArgumentParser(description="Predict oligomerization states from FASTA sequences.")
    parser.add_argument('-input_file', '--input_file', dest='input_file', type=str, required=True, help='Input FASTA file with sequences')
    parser.add_argument('-output_file', '--output_file', dest='output_file', type=str, default="./results.csv", help='Output CSV file to save predictions')
    parser.add_argument('-chkpt_file', '--chkpt_file', dest='chkpt_file', type=str, required=True, help='Path to the model checkpoint file')
    parser.add_argument('-batch_size', '--batch_size', dest='batch_size', type=int, default=1, help='Batch size for processing sequences (default: 1)')
    parser.add_argument('-threshold', '--threshold', dest='threshold', type=float, default=0.01, help='Minimum predicted probability to include in output (default: 0.01)')
    parser.add_argument('-num_workers', '--num_workers', dest='num_workers', type=int, default=None, help='Number of DataLoader worker processes (default: auto)')
    return parser.parse_args()


# Function to run predictions
def run_predictions(input_file, output_file, chkpt_file, batch_size, threshold=0.01, num_workers=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load the pre-trained model directly via the classmethod (avoids double-initializing ESM2)
    task = ESMFinetuner.load_from_checkpoint(chkpt_file, map_location=device)
    task.eval()  # Set model to evaluation mode

    n_classes = getattr(task, 'n_classes', 20)
    granularity = getattr(task.params, 'granularity', 3 if n_classes == 20 else 2)

    # Define dataloader parameters
    class Params:
        def __init__(self):
            self.test_mode = True
            self.n_classes = n_classes
            self.granularity = granularity
            self.bs = batch_size
            self.output_dir = "./outputs"
            self.suffix = "seq2symm"
            self.n_epoch = 1
            self.num_layers_frozen = getattr(task.params, 'num_layers_frozen', 31)
            self.fasta_file = input_file
            self.weighted_sampler = False
            self.use_soft_labels = False
            self.chkpt_file = chkpt_file
            self.num_workers = num_workers

    params = Params()

    # Initialize the test dataloader for the input FASTA file
    dataloader = TestFASTALoader(params=params, collater=task.batch_converter)
    # Sort sequences by length before batching to minimize <pad> tokens in mean pooling,
    # while preserving the original FASTA record order in the output CSV.
    original_order = list(dataloader.test_pdb_dict.keys())
    if batch_size > 1 and len(original_order) > 1:
        dataloader.test_pdb_dict = dict(
            sorted(dataloader.test_pdb_dict.items(), key=lambda kv: len(kv[1][4]))
        )

    # Initialize the Trainer
    trainer = Trainer(
        accelerator="cuda" if torch.cuda.is_available() else "cpu",
        devices=1,
        max_epochs=params.n_epoch,
        logger=False,
    )

    # Run prediction
    predictions = trainer.predict(model=task, dataloaders=[dataloader.test_dataloader()])

    if granularity == 1:
        class_map = coarse_label_to_symm_map
    elif granularity == 2:
        class_map = label_to_symm_map
    else:
        class_map = joint_label_to_symm_map

    output_parent = os.path.dirname(os.path.abspath(output_file))
    if output_parent:
        os.makedirs(output_parent, exist_ok=True)

    preds_by_id = {}
    for batch_ids, batch_logits, _ in predictions:
        # Multi-label BCEWithLogits model: independent per-class probabilities via sigmoid
        batch_probs = torch.sigmoid(batch_logits.detach().cpu())
        if batch_probs.ndim == 1:
            batch_probs = batch_probs.unsqueeze(0)

        for fasta_id, probs_row in zip(batch_ids, batch_probs):
            probabilities = probs_row.tolist()

            # Map probabilities to oligomerization states and filter out very small values
            symm_probs = {
                class_map.get(i, str(i)): round(prob, 4)
                for i, prob in enumerate(probabilities)
                if prob >= threshold
            }

            # Sort the oligomerization states by probability
            sorted_symm_probs = dict(sorted(symm_probs.items(), key=lambda item: item[1], reverse=True))
            preds_by_id[fasta_id] = sorted_symm_probs

    # Save predictions to the output CSV file in original FASTA order
    with open(output_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['fasta_id', 'predicted_oligomerization_state'])
        for fasta_id in original_order:
            if fasta_id in preds_by_id:
                writer.writerow([fasta_id, str(preds_by_id[fasta_id])])


# Main execution
if __name__ == "__main__":
    args = parse_args()
    run_predictions(
        args.input_file,
        args.output_file,
        args.chkpt_file,
        args.batch_size,
        threshold=args.threshold,
        num_workers=args.num_workers,
    )

