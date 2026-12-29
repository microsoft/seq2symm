# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os
import pickle
import sys
import numpy as np
import torch
from sklearn import metrics
from data_loader import (
    COARSE,
    FINE,
    coarse_label_to_symm_map,
    joint_label_to_symm_map,
    label_to_symm_map,
)

fine_class_idxes = list(range(0, 17))


def _to_numpy(arr):
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def analyze_predictions(preds_file, output_prefix, granularity=3):
    with open(preds_file, 'rb') as fin:
        d = pickle.load(fin)

    if isinstance(d, dict):
        y_pred = _to_numpy(d['y_pred'])
        y_true = _to_numpy(d['y_true'])
        pdbids = list(d['pdbids'])
    else:
        y_pred = np.vstack([_to_numpy(batch[1]) for batch in d])
        y_true = np.vstack([_to_numpy(batch[2]) for batch in d])
        pdbids = []
        for batch in d:
            pdbids.extend(batch[0])

    if np.issubdtype(y_true.dtype, np.floating):
        y_true = y_true.astype(np.int64)

    print('Size of dataset: ', y_true.shape, len(pdbids))
    print(np.sum(y_true, axis=0))

    aucpr = metrics.average_precision_score(y_true=y_true, y_score=y_pred, average=None)
    print('Avg AUC-PR:', np.nanmean(aucpr), 'size:', y_pred.shape, '[sklearn] Average Precision Score:\n', aucpr)

    if granularity == COARSE:
        label_map = coarse_label_to_symm_map
    elif granularity == FINE:
        label_map = label_to_symm_map
    else:
        label_map = joint_label_to_symm_map

    labels_in_this_split = [label_map[l] for l in range(y_true.shape[1])]
    y_pred_bin = (torch.sigmoid(torch.as_tensor(y_pred, dtype=torch.float32)) >= 0.5).numpy().astype(np.int64)
    report = metrics.classification_report(
        y_true=y_true, y_pred=y_pred_bin, target_names=labels_in_this_split, zero_division=0
    )
    print('[sklearn] Performance:', '\n', report)

    ## get confusion matrix on single label examples
    fine_idx = [i for i in fine_class_idxes if i < y_true.shape[1]]
    y_true_fine = y_true[:, fine_idx]
    y_pred_fine = y_pred[:, fine_idx]

    idxes = np.where(np.sum(y_true_fine, axis=1) == 1)[0]

    y_true_cnf = y_true_fine[idxes, :]
    y_pred_cnf = y_pred_fine[idxes, :]

    print('Single labeled proteins:', np.sum(y_true_cnf, axis=0))

    if len(idxes) > 0:
        y_pred_cnf_cls = torch.argmax(
            torch.softmax(torch.as_tensor(y_pred_cnf, dtype=torch.float32), dim=1), dim=1
        ).numpy()
        y_true_cnf_cls = y_true_cnf.argmax(axis=1)
        counts = np.bincount(y_true_cnf_cls)
        print('Examples with only one label: ', y_true_cnf_cls.shape, counts)
        cnf = metrics.confusion_matrix(y_true=y_true_cnf_cls, y_pred=y_pred_cnf_cls)
    else:
        y_pred_cnf_cls = np.array([], dtype=np.int64)
        y_true_cnf_cls = np.array([], dtype=np.int64)
        cnf = np.zeros((0, 0), dtype=np.int64)
    print(cnf)

    y_pred_fine_bin = (torch.sigmoid(torch.as_tensor(y_pred_fine, dtype=torch.float32)) >= 0.5).numpy().astype(np.int64)
    incorrect_predictions = np.logical_and(y_true_fine == 0, y_pred_fine_bin == 1).sum(axis=0)
    print('Overpredicted counts: ', incorrect_predictions)
    results = {
        'confusion_matrix': cnf,
        'incorrect_preds': incorrect_predictions,
        'y_pred_cnf': y_pred_cnf_cls,
        'y_true_cnf': y_true_cnf_cls,
        'aucpr': aucpr,
    }
    out_path = f'{output_prefix}_sklearn_metrics.pkl'
    out_parent = os.path.dirname(os.path.abspath(out_path))
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    with open(out_path, 'wb') as fout:
        pickle.dump(results, fout)
    return results


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print('Usage: python analyze_results.py <predictions.pkl> <output-file-prefix>\n')
        sys.exit(1)
    analyze_predictions(sys.argv[1], sys.argv[2])


