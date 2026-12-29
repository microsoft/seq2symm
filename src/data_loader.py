# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import csv
from functools import partial
import gzip
import string
import traceback
from lightning import LightningDataModule
import pandas as pd
import torch
from torch.utils import data
from torch.utils.data import DataLoader, Dataset
import numpy as np
import torch.distributed as dist
from typing import List, Tuple

from Bio import SeqIO

import os, pickle
import linecache


from scipy.spatial.distance import cdist


symm_to_label_map = {'C1':0, 'C2':1,'C3':2,'C4':3,'C5':4,'C6':5,'C7':6,'C8':6,'C9':6,'C10':7,'C11':7,'C12':7,'C13':7,'C14':7,
'C15':7,'C16':7,'C17':7,'D2':8,'D3':9,'D4':10,'D5':11,'D6':12,'D7':12,'D8':12,'D9':12,'D10':12,'D11':12,'D12':12,
'H':13,'O':14,'T':15, 'I':16}

symm_to_coarselabel_map = {'C1':0, 'C2':1, 'D2':2, 'C3':3,'C4':3,'C5':3,'C6':3,'C7':3,'C8':3,'C9':3,'C10':3,'C11':3,'C12':3,'C13':3,'C14':3,
'C15':3,'C16':3,'C17':3, 'D3':4,'D4':4,'D5':4,'D6':4,'D7':4,'D8':4,'D9':4,'D10':4,'D11':4,'D12':4,
'H':5,'O':5,'T':5, 'I':5}

symm_to_joint_label_map = {'C1':0, 'C2':1,'C3':[2,17],'C4':[3,17],'C5':[4,17],'C6':[5,17],'C7':[6,17],'C8':[6,17],'C9':[6,17],'C10':[7,17],
'C11':[7,17],'C12':[7,17],'C13':[7,17],'C14':[7,17],'C15':[7,17],'C16':[7,17],'C17':[7,17],'D2':8,'D3':[9,18],
'D4':[10,18],'D5':[11,18],'D6':[12,18],'D7':[12,18],'D8':[12,18],'D9':[12,18],'D10':[12,18],'D11':[12,18],'D12':[12,18],
'H':[13,19],'O':[14,19],'T':[15,19], 'I':[16,19]}


# create inverse map
label_to_symm_map = {v: k for k, v in symm_to_label_map.items()}
label_to_symm_map[6] = 'C7-C9'
label_to_symm_map[7] = 'C10-C17'
label_to_symm_map[12] = 'D6-D12'

coarse_label_to_symm_map = {v: k for k, v in symm_to_coarselabel_map.items()}
coarse_label_to_symm_map[3] = 'C3-C17'
coarse_label_to_symm_map[4] = 'D3-D12'
coarse_label_to_symm_map[5] = 'HOTI'

joint_label_to_symm_map = label_to_symm_map.copy()
joint_label_to_symm_map[17]='CX'
joint_label_to_symm_map[18]='DX'
joint_label_to_symm_map[19]='HOTI'
joint_label_to_symm_map[20]='Other'

label_to_symm_map[17] = 'Other'

COARSE = 1
FINE = 2


def _default_num_workers(params, default_max=8, dataset_len=None):
    if hasattr(params, 'num_workers') and params.num_workers is not None:
        return int(params.num_workers)
    if dataset_len is not None and dataset_len <= max(1, getattr(params, 'bs', 1)):
        return 0
    return min(default_max, os.cpu_count() or 1)


def _sanitize_sequence(seq: str) -> str:
    return seq.strip().rstrip('*').upper()


# This is an efficient way to delete lowercase characters and insertion characters from a string
deletekeys = dict.fromkeys(string.ascii_lowercase)
deletekeys["."] = None
deletekeys["*"] = None
translation = str.maketrans(deletekeys)


def read_fasta(filename: str) -> Tuple[str, str]:
    """ Reads the first (reference) sequences from a fasta or MSA file."""
    record = next(SeqIO.parse(filename, "fasta"))
    return record.description, str(record.seq)

def read_fasta_many_seqs(filename: str) -> List[Tuple[str, str]]:
    dataset = []
    for _, seq_record in enumerate(SeqIO.parse(filename, "fasta")):
        dataset.append((seq_record.description, str(seq_record.seq)))
    return dataset

def remove_insertions(sequence: str) -> str:
    """ Removes any insertions into the sequence. Needed to load aligned sequences in an MSA. """
    return sequence.translate(translation)


def _resolve_eval_meta_file(params):
    eval_meta = getattr(params, 'eval_meta_data_file', None)
    if eval_meta and os.path.isfile(eval_meta):
        return eval_meta
    meta_path = getattr(params, 'meta_data_file', None)
    if meta_path and 'after_sampling' in os.path.basename(meta_path):
        candidate = os.path.join(
            os.path.dirname(os.path.abspath(meta_path)),
            os.path.basename(meta_path).replace('after_sampling', 'fullset'),
        )
        if candidate != os.path.abspath(meta_path) and os.path.isfile(candidate):
            return candidate
    return None


def _encode_symmetry_label(label, n_classes, granularity=3):
    if granularity == COARSE:
        symm_map = symm_to_coarselabel_map
    elif granularity == FINE or n_classes < 20:
        symm_map = symm_to_label_map
    else:
        symm_map = symm_to_joint_label_map

    homomer_label_vecs = []
    for l in str(label).strip().split():
        if l not in symm_map:
            if l.startswith('C'):
                l = 'C17'
            elif l.startswith('D'):
                l = 'D12'
        if l in symm_map:
            homomer_label = symm_map[l]
            if isinstance(homomer_label, list):
                for hl in homomer_label:
                    if hl < n_classes:
                        homomer_label_vecs.append(one_hot_encode(hl, num_classes=n_classes))
            elif homomer_label < n_classes:
                homomer_label_vecs.append(one_hot_encode(homomer_label, num_classes=n_classes))
        else:
            homomer_label_vecs.append(one_hot_encode(n_classes - 1, num_classes=n_classes))

    if not homomer_label_vecs:
        return np.zeros((n_classes,), dtype=float)
    if len(homomer_label_vecs) > 1:
        homomer_label_vecs = np.vstack(homomer_label_vecs)
        homomer_label_vecs = np.sum(homomer_label_vecs, axis=0)
        return (homomer_label_vecs > 0).astype(float)
    return homomer_label_vecs[0].astype(float)


def get_train_valid_set_seq_split(params):
    # read train/valid/test splits
    print('Reading: ',params.data_splits_file)
    with open(params.data_splits_file, 'rb') as fin:
        splits = pickle.load(fin)

    train_clusters = set(splits['train_clusterids'])
    val_clusters = set(splits['validation_clusterids'])
    test_clusters = set(splits['test_clusterids'])

    eval_meta_file = _resolve_eval_meta_file(params)
    canonical_cluster_by_base = {}
    valid_pdb_dict = {}
    test_pdb_dict = {}

    if eval_meta_file is not None:
        print('Reading eval/canonical metadata: ', eval_meta_file)
        eval_df = pd.read_csv(eval_meta_file, header=0, sep=',', dtype='str')
        for chainid, hash_val, cluster_str, symm in zip(
            eval_df['CHAINID'], eval_df['HASH'], eval_df['CLUSTER'], eval_df['SYMM']
        ):
            if chainid == 'CHAINID' or symm == 'SYMM' or ':' in chainid:
                continue
            try:
                cluster_id = int(cluster_str)
            except (ValueError, TypeError):
                continue
            canonical_cluster_by_base[chainid] = cluster_id
            if cluster_id in val_clusters:
                valid_pdb_dict[chainid] = (chainid, hash_val, str(cluster_id), symm)
            elif cluster_id in test_clusters:
                test_pdb_dict[chainid] = (chainid, hash_val, str(cluster_id), symm)

    # read & clean training metadata CSV
    print('Reading: ',params.meta_data_file)
    df = pd.read_csv(params.meta_data_file,header=0,sep=',',dtype='str')

    train_pdb_dict = {}
    for chainid, hash_val, cluster_str, symm in zip(
        df['CHAINID'], df['HASH'], df['CLUSTER'], df['SYMM']
    ):
        if chainid == 'CHAINID' or symm == 'SYMM':
            continue
        try:
            raw_cluster_id = int(cluster_str)
        except (ValueError, TypeError):
            continue
        base_chain = chainid.split(':')[0]
        cluster_id = canonical_cluster_by_base.get(base_chain, raw_cluster_id)
        if cluster_id in train_clusters:
            train_pdb_dict[chainid] = (chainid, hash_val, str(cluster_id), symm)
        if eval_meta_file is None:
            if (cluster_id in val_clusters) and (':' not in chainid):
                valid_pdb_dict[chainid] = (chainid, hash_val, str(cluster_id), symm)
            if (cluster_id in test_clusters) and (':' not in chainid):
                test_pdb_dict[chainid] = (chainid, hash_val, str(cluster_id), symm)

    print('[LOG] Train, Validation, Test set sizes: ',len(train_pdb_dict),len(valid_pdb_dict),len(test_pdb_dict))
    return train_pdb_dict, valid_pdb_dict, test_pdb_dict


def read_data(params):
    print('Reading: ',params.meta_data_file)
    df = pd.read_csv(params.meta_data_file,header=0,sep=',',dtype='str')
    clusterid_to_pdbids = {}
    for _, row in df.iterrows():
        if not (row['CLUSTER'] in clusterid_to_pdbids):
            clusterid_to_pdbids[row['CLUSTER']] = []
        clusterid_to_pdbids[row['CLUSTER']].append(row['CHAINID'])

    # read train/valid/test splits
    print('Reading: ',params.data_splits_file)
    with open(params.data_splits_file, 'rb') as fin:
        splits = pickle.load(fin)

    train_clusters = set(splits['train_clusterids'])
    val_clusters = set(splits['validation_clusterids'])
    test_clusters = set(splits['test_clusterids'])

    # compile training and validation sets
    train_pdb_dict = {}
    valid_pdb_dict = {}
    test_pdb_dict = {}
    for chainid, hash_val, cluster_str, symm, seq in zip(
        df['CHAINID'], df['HASH'], df['CLUSTER'], df['SYMM'], df['SEQUENCE']
    ):
        if chainid == 'CHAINID' or symm == 'SYMM':
            continue
        try:
            cluster_id = int(cluster_str)
        except (ValueError, TypeError):
            continue
        seq_len = len(seq) if isinstance(seq, str) else 0
        if cluster_id in train_clusters:
            train_pdb_dict[chainid] = (chainid, hash_val, cluster_str, symm, seq_len)
        if (cluster_id in val_clusters) and (':' not in chainid):
            valid_pdb_dict[chainid] = (chainid, hash_val, cluster_str, symm, seq_len)
        if (cluster_id in test_clusters) and (':' not in chainid):
            test_pdb_dict[chainid] = (chainid, hash_val, cluster_str, symm, seq_len)

    print('[LOG] Train, Validation, Test set sizes: ',len(train_pdb_dict),len(valid_pdb_dict),len(test_pdb_dict))

    datadict = {"train_split": train_pdb_dict, "valid_split": valid_pdb_dict, 
                "test_split": test_pdb_dict, "clusterid_to_pdbids": clusterid_to_pdbids}
    
    return datadict

## Written especially for ESM-MSA
def parse_a3m(filename):
    msa = []
    table = str.maketrans(dict.fromkeys(string.ascii_lowercase))
    try:
        if filename.split('.')[-1] == 'gz':
            fp = gzip.open(filename, 'rt')
        else:
            fp = open(filename, 'r')
        msa_ids = []
        # read file line by line
        for line in fp:
            # skip labels
            if line[0] == '>':
                msa_id = line.strip().replace('>','')
                msa_ids.append(msa_id)
                continue
            # remove right whitespaces
            line = line.rstrip()
            if len(line) == 0:
                continue
            # remove lowercase letters and append to MSA
            msa.append(line.translate(table))
            # sequence length
            L = len(msa[-1])
            # 0 - match or gap; 1 - insertion
            a = np.array([0 if c.isupper() or c=='-' else 1 for c in line])
            i = np.zeros((L))
            if np.sum(a) > 0:
                # positions of insertions
                pos = np.where(a==1)[0]
                # shift by occurrence
                a = pos - np.arange(pos.shape[0])
                # position of insertions in cleaned sequence
                # and their length
                pos,num = np.unique(a, return_counts=True)
                # append to the matrix of insetions
                i[pos] = num
            if len(msa) == 10000:
                break
    except Exception as e:
        print('[LOG] File reading error for: ',filename)            
        traceback.print_exception(type(e), e, e.__traceback__)  
        return (None, None)    
    return (msa_ids[0], msa[0])


# item is a tuple: ('PDBID', 'HASH')  or ('PDBID', 'FILEPATH')
def _fasta_path_for_item(item, data_dir):
    if item[0].startswith('UniRef50'):
        return os.path.join(data_dir, 'fastas', item[1][0:2], item[1][2:], item[0] + '.fasta')
    return os.path.join(data_dir, 'fastas', item[0][1:3], item[0].split(':')[0] + '.fasta')


def fasta_loader(item, params):
    if hasattr(params, 'test_mode') and params.test_mode:
        return read_fasta(item[1])
    path = _fasta_path_for_item(item, params.data_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"FASTA file not found: {path}. "
            f"Run `python src/prepare_datasets.py --data_dir {params.data_dir}` "
            "to download the datasets and PDB sequences."
        )
    return read_fasta(path)


class TSVSequenceLoader:
    """Picklable sequence loader backed by pdb_chain_sequences.tsv(.gz)."""

    def __init__(self, seq_map):
        self.seq_map = seq_map

    def __call__(self, item, params):
        base_chain = item[0].split(':')[0]
        seq = self.seq_map.get(base_chain)
        if seq is None:
            raise KeyError(
                f"Sequence for '{base_chain}' not found in pdb_chain_sequences.tsv"
            )
        return (item[0], seq)


def _find_sequences_tsv(params):
    candidate_dirs = []
    data_dir = getattr(params, 'data_dir', None)
    if data_dir:
        candidate_dirs.append(data_dir)
    meta_file = getattr(params, 'meta_data_file', None)
    if meta_file:
        meta_dir = os.path.dirname(os.path.abspath(meta_file))
        if meta_dir not in candidate_dirs:
            candidate_dirs.append(meta_dir)
    for directory in candidate_dirs:
        for filename in ('pdb_chain_sequences.tsv', 'pdb_chain_sequences.tsv.gz'):
            path = os.path.join(directory, filename)
            if os.path.isfile(path):
                return path
    return None


def _load_sequences_tsv(tsv_path, needed_base_chains=None):
    seq_map = {}
    opener = gzip.open if tsv_path.endswith('.gz') else open
    with opener(tsv_path, 'rt', encoding='utf-8') as fin:
        header = fin.readline()
        if not header:
            return seq_map
        first_parts = header.rstrip('\r\n').split('\t')
        if len(first_parts) >= 2 and first_parts[0] not in ('BASE_CHAINID', 'CHAINID', 'PDBID'):
            cid, seq = first_parts[0].strip(), first_parts[1].strip()
            if cid and seq and (needed_base_chains is None or cid in needed_base_chains):
                seq_map[cid] = seq
        for line in fin:
            parts = line.rstrip('\r\n').split('\t')
            if len(parts) < 2:
                continue
            cid, seq = parts[0].strip(), parts[1].strip()
            if cid and seq and (needed_base_chains is None or cid in needed_base_chains):
                seq_map[cid] = seq
    return seq_map


def _init_sequence_loader_and_filter_splits(params, train_pdb_dict, valid_pdb_dict, test_pdb_dict):
    tsv_path = _find_sequences_tsv(params)
    if tsv_path is not None:
        needed = {
            k.split(':')[0]
            for d in (train_pdb_dict, valid_pdb_dict, test_pdb_dict)
            for k in d
        }
        seq_map = _load_sequences_tsv(tsv_path, needed_base_chains=needed)
        if seq_map:
            n_tr0, n_va0, n_te0 = len(train_pdb_dict), len(valid_pdb_dict), len(test_pdb_dict)
            train_pdb_dict = {k: v for k, v in train_pdb_dict.items() if k.split(':')[0] in seq_map}
            valid_pdb_dict = {k: v for k, v in valid_pdb_dict.items() if k.split(':')[0] in seq_map}
            test_pdb_dict = {k: v for k, v in test_pdb_dict.items() if k.split(':')[0] in seq_map}
            skipped_tr = n_tr0 - len(train_pdb_dict)
            skipped_va = n_va0 - len(valid_pdb_dict)
            skipped_te = n_te0 - len(test_pdb_dict)
            print(
                f'[LOG] Loaded {len(seq_map)} sequences from {tsv_path} '
                f'(skipped missing: train={skipped_tr}, val={skipped_va}, test={skipped_te})'
            )
            return TSVSequenceLoader(seq_map), train_pdb_dict, valid_pdb_dict, test_pdb_dict

    data_dir = getattr(params, 'data_dir', None)
    if data_dir and os.path.isdir(os.path.join(data_dir, 'fastas')):
        exists_cache = {}

        def _has_fasta(item):
            base = item[0].split(':')[0]
            if base not in exists_cache:
                exists_cache[base] = os.path.isfile(_fasta_path_for_item(item, data_dir))
            return exists_cache[base]

        any_present = any(
            _has_fasta((v[0], str(v[1])))
            for d in (train_pdb_dict, valid_pdb_dict, test_pdb_dict)
            for v in d.values()
        )
        if any_present:
            n_tr0, n_va0, n_te0 = len(train_pdb_dict), len(valid_pdb_dict), len(test_pdb_dict)
            train_pdb_dict = {k: v for k, v in train_pdb_dict.items() if _has_fasta((v[0], str(v[1])))}
            valid_pdb_dict = {k: v for k, v in valid_pdb_dict.items() if _has_fasta((v[0], str(v[1])))}
            test_pdb_dict = {k: v for k, v in test_pdb_dict.items() if _has_fasta((v[0], str(v[1])))}
            skipped = (n_tr0 - len(train_pdb_dict)) + (n_va0 - len(valid_pdb_dict)) + (n_te0 - len(test_pdb_dict))
            if skipped:
                print(
                    f'[LOG] Skipped missing FASTA rows under {os.path.join(data_dir, "fastas")}: '
                    f'train={n_tr0 - len(train_pdb_dict)}, val={n_va0 - len(valid_pdb_dict)}, '
                    f'test={n_te0 - len(test_pdb_dict)}'
                )

    return fasta_loader, train_pdb_dict, valid_pdb_dict, test_pdb_dict


def get_fasta(a3mfilename):
    msa = parse_a3m(a3mfilename)
    return msa

def one_hot_encode(label, num_classes):
    """
    Converts a label to a one-hot encoding vector.

    Args:
        label (int): The label to be encoded.
        num_classes (int): The total number of classes.

    Returns:
        one_hot (list): A one-hot encoding vector.
    """
    one_hot = np.zeros((num_classes))
    one_hot[label] = 1
    return one_hot


def greedy_select(msa: List[Tuple[str, str]], num_seqs: int, mode: str = "max") -> List[Tuple[str, str]]:
    assert mode in ("max", "min")
    if len(msa) <= num_seqs:
        return msa
    array = np.array([list(seq) for _, seq in msa], dtype=np.bytes_).view(np.uint8)
    optfunc = np.argmax if mode == "max" else np.argmin
    all_indices = np.arange(len(msa))
    indices = [0]
    pairwise_distances = np.zeros((0, len(msa)))
    for _ in range(num_seqs - 1):
        dist = cdist(array[indices[-1:]], array, "hamming")
        pairwise_distances = np.concatenate([pairwise_distances, dist])
        shifted_distance = np.delete(pairwise_distances, indices, axis=1).mean(0)
        shifted_index = optfunc(shifted_distance)
        index = np.delete(all_indices, indices)[shifted_index]
        indices.append(index)
    indices = sorted(indices)
    return [msa[idx] for idx in indices]


def random_select(msa: List[Tuple[str, str]], num_seqs: int) -> List[Tuple[str, str]]:
    import random
    if len(msa) <= num_seqs:
        return msa

    random_indices = random.sample(range(len(msa)), num_seqs)
    return [msa[idx] for idx in random_indices]


def collate_fn_template(data, batch_converter) -> dict:
    x_all = []
    y_all = []
    pdbids = []
    
    for item in data:
        if item is not None:
            x = item["seq"]
            y = item["label"]
            if x != (None, None):
                if isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], str):
                    x = (x[0], _sanitize_sequence(x[1]))
                x_all.append(x)
                y_all.append(y)
                pdbids.append(item["pdbid"])

    if not x_all:
        raise ValueError("Empty batch passed to collate_fn_template.")

    # Convert to tokens
    try:
        _, _, tokens = batch_converter(x_all)
    except Exception as e:
        print('[LOG] Got exception for: ',pdbids)            
        traceback.print_exception(type(e), e, e.__traceback__) 
        raise

    if tokens.shape[1] > 1024:
        tokens = torch.narrow(tokens,1,0,1024)

    y = torch.from_numpy(np.vstack(y_all)).float()
    result = {
        "x": tokens,
        "y": y,
        "pdbids": pdbids
    }
    return result


def collate_two_class_fn_template(data, batch_converter) -> dict:
    x_all = []
    y_all_coarse = []
    y_all_fine = []
    pdbids = []    
    
    for item in data:
        x = item["seq"]
        y = item["coarse_y"]
        x_all.append(x)
        y_all_coarse.append(y)
        y = item["fine_y"]
        y_all_fine.append(y)
        pdbids.append(item["pdbid"])        

    # Convert to tokens
    try:
        _, _, tokens = batch_converter(x_all)
    except Exception as e:    
        print('[LOG] Got exception for: ',pdbids)            
        traceback.print_exception(type(e), e, e.__traceback__)
        return None

    if tokens.shape[2] > 1024:
        print('Big MSA',tokens.shape)            
        tokens = torch.narrow(tokens,2,0,1024)

    y_coarse = torch.from_numpy(np.vstack(y_all_coarse)).float()
    y_fine = torch.from_numpy(np.vstack(y_all_fine)).float()
    result = {
        "x": tokens,
        "coarse_y": y_coarse,
        "fine_y": y_fine,
        "pdbids": pdbids
    }
    return result


class SimpleHomomerDataLoader(LightningDataModule):
    def __init__(self, params, collater):
        super().__init__()

        self.batch_size = params.bs
        self.params = params
        self.batch_converter = collater
        self.collate_fn = partial(collate_fn_template,
            batch_converter=self.batch_converter
        )
        train_pdb_dict, valid_pdb_dict, test_pdb_dict = get_train_valid_set_seq_split(self.params)
        self.seq_loader, self.train_pdb_dict, self.valid_pdb_dict, self.test_pdb_dict = (
            _init_sequence_loader_and_filter_splits(self.params, train_pdb_dict, valid_pdb_dict, test_pdb_dict)
        )
        self.n_train = len(self.train_pdb_dict)
        self.n_valid = len(self.valid_pdb_dict)
        self.n_test = len(self.test_pdb_dict)

    def get_dataset_size(self):
        return self.n_train+self.n_valid

    def train_dataloader(self):
        train_dataset = SimpleDataset(self.train_pdb_dict, self.seq_loader, self.params, 'train')
        nw = _default_num_workers(self.params, default_max=8, dataset_len=len(train_dataset))
        pin = torch.cuda.is_available()
        use_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        if self.params.weighted_sampler == 1:
            train_sampler = DistributedWeightedMySampler(train_dataset, shuffle=True, ddp=use_ddp) 
            dl = DataLoader(train_dataset, batch_size=self.batch_size, sampler=train_sampler,
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=pin)
        else:
            dl = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=pin)
        return dl


    def test_dataloader(self):
        test_dataset = SimpleDataset(self.test_pdb_dict, self.seq_loader, self.params, 'test')
        nw = _default_num_workers(self.params, default_max=8, dataset_len=len(test_dataset))
        return DataLoader(test_dataset, batch_size=self.batch_size,
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=torch.cuda.is_available())

    def val_dataloader(self):
        valid_dataset = SimpleDataset(self.valid_pdb_dict, self.seq_loader, self.params, 'valid')
        nw = _default_num_workers(self.params, default_max=8, dataset_len=len(valid_dataset))
        return DataLoader(valid_dataset, batch_size=self.batch_size, 
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=torch.cuda.is_available())


class CoarseNFineDataLoader(LightningDataModule):
    def __init__(self, params, collater):
        super().__init__()

        self.batch_size = params.bs
        self.params = params
        self.batch_converter = collater
        self.collate_fn = partial(collate_two_class_fn_template,
            batch_converter=self.batch_converter
        )

        self.train_pdb_dict, self.valid_pdb_dict, self.test_pdb_dict = get_train_valid_set_seq_split(self.params)  
        self.n_train = len(self.train_pdb_dict)
        self.n_valid = len(self.valid_pdb_dict)
        self.n_test = len(self.test_pdb_dict)


    # make assignments here (val/train/test split)  called on every process in DDP            
    def get_dataset_size(self):
        return self.n_train+self.n_valid


    def train_dataloader(self):
        train_dataset = CoarseNFineDataset(self.train_pdb_dict, fasta_loader, self.params, 'train')
        nw = _default_num_workers(self.params, default_max=8, dataset_len=len(train_dataset))
        pin = torch.cuda.is_available()
        use_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        if self.params.weighted_sampler == 1:
            print('Setting up weighted sampler for training data..')
            train_sampler = DistributedWeightedMySampler(train_dataset, num_example_per_epoch=self.params.limit, shuffle=True, ddp=use_ddp)
            dl = DataLoader(train_dataset, batch_size=self.batch_size, sampler=train_sampler,
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=pin)
        else:
            print('Using unweighted sampler for training data..')
            dl = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=pin)         
        return dl 

    
    def test_dataloader(self):
        test_dataset = CoarseNFineDataset(self.test_pdb_dict, fasta_loader, self.params, 'test')
        nw = _default_num_workers(self.params, default_max=4, dataset_len=len(test_dataset))
        return DataLoader(test_dataset, batch_size=1, 
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=torch.cuda.is_available())

    def val_dataloader(self):
        valid_dataset = CoarseNFineDataset(self.valid_pdb_dict, fasta_loader, self.params, 'valid')
        nw = _default_num_workers(self.params, default_max=4, dataset_len=len(valid_dataset))
        return DataLoader(valid_dataset, batch_size=1, 
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=torch.cuda.is_available())



class CoarseNFineDataset(data.Dataset):
    def __init__(self, datadict, fasta_loader, params, dataset_name):
        self.pdb_dict = datadict
        self.pdbids = list(datadict.keys()) 
        ## this sets the ordering of the examples. At index 0 is the protein whose PDB-id is the first key
        self.fasta_loader = fasta_loader
        self.params = params
        self.dataset_name = dataset_name
        ## construct cluster mapping
        self.cluster_labels = []
        if self.params.weighted_sampler == 1:
            for pdbid in self.pdbids:  # val is a tuple: ('PDBID', 'HASH', 'CLUSTER', 'SYMM', 'LENGTH')
                val = self.pdb_dict[pdbid]
                self.cluster_labels.append(val[2])

        self.rank = self.__get_rank__()
        
    def __get_rank__(self):
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
        return 0
        

    def __len__(self):
        return len(self.pdbids)


    def get_examples_weights(self):
        cluster_sizes = {}      # key: clus, val: number of proteins
        sum_chain_lengths = {}  # key: clus, val: sum of chain length
        for key, val in self.pdb_dict.items():  # val is a tuple: ('PDBID', 'HASH', 'CLUSTER', 'SYMM', 'LENGTH')
            if val[2] not in cluster_sizes:
                cluster_sizes[val[2]] = 0
                sum_chain_lengths[val[2]] = 0
            sum_chain_lengths[val[2]] += val[4]
            cluster_sizes[val[2]] += 1

        # create weights to be in order of pdbids as that's the order in which examples are indexed in the Dataset
        # inversely weighted based on cluster size
        weights = []
        for _pdbid in self.pdbids:
            weights.append(1/cluster_sizes[self.pdb_dict[_pdbid][2]])

        return weights
    

    def map_labels_to_vectors(self, label, label_type):
        if label_type=="coarse":
            symm_map = symm_to_coarselabel_map
            nclasses = self.params.n_classes1
        elif label_type=="fine":
            symm_map = symm_to_label_map
            nclasses = self.params.n_classes2

        homomer_label_vecs = []
        # map labels to integers and one-hot encode them
        for l in label.split(' '):
            if l in symm_map:
                homomer_label = symm_map[l]
            else:
                homomer_label = nclasses - 1
            homomer_label_vecs.append(one_hot_encode(homomer_label, num_classes=nclasses))
        # address multilabel cases
        if len(homomer_label_vecs) > 1:
            homomer_label_vecs = np.vstack(homomer_label_vecs)
            homomer_label_vecs = np.sum(homomer_label_vecs,axis=0)
            homomer_label_vecs = (homomer_label_vecs>0).astype(float)
        else:
            homomer_label_vecs = homomer_label_vecs[0].astype(float)

        return homomer_label_vecs


    def __getitem__(self, index):
        ID = self.pdb_dict[self.pdbids[index]]  # ID is a tuple: ('PDBID', 'HASH', 'CLUSTER', 'SYMM')
        try:
            seq = self.fasta_loader((ID[0], str(ID[1])), self.params)
            label = ID[3]
            ## get multilabel fine label vector
            homomer_label_vecs_coarse = self.map_labels_to_vectors(label, label_type="coarse")
            homomer_label_vecs_fine = self.map_labels_to_vectors(label, label_type="fine")
            data = {"seq" : seq,
                "coarse_y": homomer_label_vecs_coarse, "fine_y": homomer_label_vecs_fine, "pdbid": ID[0]}            

        except Exception as e:
            print('[LOG] Got exception for: ',index,self.pdbids[index],e)            
            traceback.print_exception(type(e), e, e.__traceback__)          
            raise
            
        return data


class TestSequencesLoader(LightningDataModule):
    def __init__(self, params, collater):
        super().__init__()

        self.batch_converter = collater
        self.collate_fn = partial(collate_fn_template,
            batch_converter=self.batch_converter
        )

        self.params = params
        self.params.test_mode = True
    
    def train_dataloader(self):
        print('Not a training dataloader')
        return None            

    def val_dataloader(self):
        print('Not a validation dataloader')
        return None                    

    def test_dataloader(self):
        test_dataset = LazyFileloaderDataset(self.params)
        nw = _default_num_workers(self.params, default_max=4, dataset_len=len(test_dataset))
        return DataLoader(test_dataset, batch_size=self.params.bs, shuffle=False,
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=torch.cuda.is_available())


class TestFASTALoader(LightningDataModule):
    def __init__(self, params, collater):
        super().__init__()

        self.batch_converter = collater
        self.collate_fn = partial(collate_fn_template,
            batch_converter=self.batch_converter
        )        

        self.params = params
        self.params.test_mode = True

        self.test_pdb_dict = {}  
        for record in SeqIO.parse(params.fasta_file, "fasta"):
            sequence_name = record.id      # This gets the sequence name (header)
            sequence = str(record.seq)
            self.test_pdb_dict[sequence_name] = (sequence_name, '###', "", "U", sequence)
    
    def train_dataloader(self):
        print('Not a training dataloader')
        return None            

    def val_dataloader(self):
        print('Not a validation dataloader')
        return None                    

    def test_dataloader(self):
        test_dataset = CoarseNFineJointDataset(self.test_pdb_dict, None, self.params, dataset_name='test')
        nw = _default_num_workers(self.params, default_max=4, dataset_len=len(test_dataset))
        return DataLoader(test_dataset, batch_size=self.params.bs, shuffle=False,
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=torch.cuda.is_available())



"""
Loads .fasta files from a directory. Uses the fasta_loader() method
Expects the following fields to be set in params:
    data_dir: data directory that has all the .fasta files
    meta_data_file (optional): if you have symmetry info or any other labels for each pdbid, you can load those for subsequent analysis
"""

class TestFASTADirLoader(LightningDataModule):
    def __init__(self, params, collater):
        super().__init__()

        self.batch_converter = collater
        self.collate_fn = partial(collate_fn_template,
            batch_converter=self.batch_converter
        )        

        self.params = params
        self.params.test_mode = True
        label_dict = {}
        ## load labels from meta_data_file
        if getattr(params, 'meta_data_file', None):
            print('Reading: ',self.params.meta_data_file)
            df = pd.read_csv(self.params.meta_data_file,header=0,sep=',',dtype='str')
            pdb_col = 'PDBID' if 'PDBID' in df.columns else 'pdbid'
            symm_col = 'SYMM' if 'SYMM' in df.columns else 'symm'
            for _, row in df.iterrows():
                label_dict[row[pdb_col]] = row[symm_col]

        self.test_pdb_dict = {}  
        for root, _, files in os.walk(self.params.data_dir):
            for fname in sorted(files):
                filepath = os.path.join(root, fname)
                pdbid = os.path.splitext(os.path.basename(filepath))[0]
                if pdbid in label_dict:
                    self.test_pdb_dict[pdbid] = (pdbid, filepath, '###', label_dict[pdbid], 0)
                else:
                    if len(label_dict) == 0:  
                        self.test_pdb_dict[pdbid] = (pdbid, filepath, '###', 'U', 0)
    
    
    def train_dataloader(self):
        print('Not a training dataloader')
        return None            

    def val_dataloader(self):
        print('Not a validation dataloader')
        return None                    

    def test_dataloader(self):
        test_dataset = CoarseNFineJointDataset(self.test_pdb_dict, fasta_loader, self.params, dataset_name='test')
        nw = _default_num_workers(self.params, default_max=4, dataset_len=len(test_dataset))
        return DataLoader(test_dataset, batch_size=self.params.bs, shuffle=False,
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=torch.cuda.is_available())



class CoarseNFineJointDataLoader(LightningDataModule):

    def __init__(self, params, collater):
        super().__init__()

        self.batch_size = params.bs
        self.params = params

        self.batch_converter = collater
        self.collate_fn = partial(collate_fn_template,
            batch_converter=self.batch_converter
        )

        train_pdb_dict, valid_pdb_dict, test_pdb_dict = get_train_valid_set_seq_split(self.params)
        self.seq_loader, self.train_pdb_dict, self.valid_pdb_dict, self.test_pdb_dict = (
            _init_sequence_loader_and_filter_splits(self.params, train_pdb_dict, valid_pdb_dict, test_pdb_dict)
        )
        self.n_train = len(self.train_pdb_dict)
        self.n_valid = len(self.valid_pdb_dict)
        self.n_test = len(self.test_pdb_dict)

    # make assignments here (val/train/test split), called on every process in DDP            
    def get_dataset_size(self):
        return self.n_train+self.n_valid

    def train_dataloader(self):
        train_dataset = CoarseNFineJointDataset(self.train_pdb_dict, self.seq_loader, self.params, dataset_name='train')
        nw = _default_num_workers(self.params, default_max=8, dataset_len=len(train_dataset))
        pin = torch.cuda.is_available()
        use_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        if self.params.weighted_sampler == 1:
            print('Setting up weighted sampler for training data..')
            train_sampler = DistributedWeightedMySampler(train_dataset, num_example_per_epoch=self.params.limit, shuffle=True, ddp=use_ddp)            
            dl = DataLoader(train_dataset, batch_size=self.batch_size, sampler=train_sampler,
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=pin)
        else:
            print('Using unweighted sampler for training data..')
            limit = getattr(self.params, 'limit', None)
            if not use_ddp and limit is not None and 0 < int(limit) < len(train_dataset):
                unweighted_sampler = data.RandomSampler(train_dataset, replacement=False, num_samples=int(limit))
                dl = DataLoader(train_dataset, batch_size=self.batch_size, sampler=unweighted_sampler,
                              collate_fn=self.collate_fn, num_workers=nw, pin_memory=pin)
            else:
                dl = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,
                              collate_fn=self.collate_fn, num_workers=nw, pin_memory=pin)
        return dl 
    
    def test_dataloader(self):
        test_dataset = CoarseNFineJointDataset(self.test_pdb_dict, self.seq_loader, self.params, dataset_name='test')
        nw = _default_num_workers(self.params, default_max=8, dataset_len=len(test_dataset))
        return DataLoader(test_dataset, batch_size=self.batch_size, 
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=torch.cuda.is_available())

    def val_dataloader(self):
        valid_dataset = CoarseNFineJointDataset(self.valid_pdb_dict, self.seq_loader, self.params, dataset_name='valid')
        nw = _default_num_workers(self.params, default_max=8, dataset_len=len(valid_dataset))
        return DataLoader(valid_dataset, batch_size=self.batch_size,
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=torch.cuda.is_available())


class CoarseNFineJointDataset(data.Dataset):
    def __init__(self, datadict, loader, params, dataset_name):
        self.pdb_dict = datadict
        self.pdbids = list(datadict.keys()) ## this sets the ordering of the examples. At index 0 is the protein whose PDB-id is the first key
        self.loader = loader
        self.params = params
        self.dataset_name = dataset_name
        ## construct cluster mapping
        self.cluster_labels = []
        if getattr(self.params, 'weighted_sampler', 0) == 1:
            print('[LOG] using weighted sampler')            
            for pdbid in self.pdbids:  # val is a tuple: ('PDBID', 'HASH', 'CLUSTER', 'SYMM', 'LENGTH')
                val = self.pdb_dict[pdbid]
                self.cluster_labels.append(val[2])

        if getattr(self.params, 'use_soft_labels', False):
            print('[LOG] using soft labels',type(self.params.use_soft_labels))

    def __get_rank__(self):
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
        return 0

    def __len__(self):
        return len(self.pdbids)

    def get_cluster_labels(self):
        return self.cluster_labels

    def get_examples_weights(self):
        cluster_sizes = {}      # key: clus, val: number of proteins
        for key, val in self.pdb_dict.items():  # val is a tuple: ('PDBID', 'HASH', 'CLUSTER', 'SYMM', 'LENGTH')
            if val[2] not in cluster_sizes:
                cluster_sizes[val[2]] = 0
            cluster_sizes[val[2]] += 1

        # create weights to be in order of pdbids as that's the order in which examples are indexed in the Dataset
        # weight = inversely weighted based on cluster size
        weights = []
        for _pdbid in self.pdbids:
            weights.append(1/cluster_sizes[self.pdb_dict[_pdbid][2]])

        return weights
        
    def get_exp_decay_wts(self, num: int) -> list:
        if num==1:
            return [1.0]
        wts = []
        starter = 1.0
        denom = 1.1**num
        powers = [1,6,1,0.5]
        for i in range(num):
            power = powers[i] if i < len(powers) else powers[-1]
            starter = starter/(denom**power)
            wts.append(starter)
        return wts

    # map to soft labels
    def map_labels_to_soft_vectors(self, label):
        nclasses = self.params.n_classes
        granularity = getattr(self.params, 'granularity', 3 if nclasses >= 20 else 2)
        if granularity == COARSE:
            symm_map = symm_to_coarselabel_map
        elif granularity == FINE or nclasses < 20:
            symm_map = symm_to_label_map
        else:
            symm_map = symm_to_joint_label_map
        homomer_label_vecs = []
        # map labels to integers and one-hot encode them add soft labels rather than 1, in the order the labels are processed
        labels = str(label).strip().split()
        num_labels = len(labels)
        soft_labels = self.get_exp_decay_wts(max(1, num_labels))
        for lidx in range(num_labels):
            if labels[lidx] in symm_map:
                homomer_label = symm_map[labels[lidx]]
                if isinstance(homomer_label, list):
                    for hl in homomer_label:
                        if hl < nclasses:
                            homomer_label_vecs.append(soft_labels[lidx] * one_hot_encode(hl, num_classes=nclasses))
                elif homomer_label < nclasses:
                    homomer_label_vecs.append(soft_labels[lidx] * one_hot_encode(homomer_label, num_classes=nclasses))
            else:
                homomer_label = nclasses - 1
                homomer_label_vecs.append(1e-5 * one_hot_encode(homomer_label, num_classes=nclasses))
        # address multilabel cases
        if not homomer_label_vecs:
            return np.zeros((nclasses,), dtype=float)
        if len(homomer_label_vecs) > 1:
            homomer_label_vecs = np.vstack(homomer_label_vecs)
            homomer_label_vecs = np.sum(homomer_label_vecs,axis=0)
        else:
            homomer_label_vecs = homomer_label_vecs[0].astype(float)

        return homomer_label_vecs

    ## one-hot encodes labels
    def map_labels_to_vectors(self, label):
        nclasses = self.params.n_classes
        granularity = getattr(self.params, 'granularity', 3 if nclasses >= 20 else 2)
        return _encode_symmetry_label(label, n_classes=nclasses, granularity=granularity)


    def __getitem__(self, index):
        ID = self.pdb_dict[self.pdbids[index]]  # ID is a tuple: ('PDBID', 'HASH', 'CLUSTER', 'SYMM', 'SEQUENCE')
        try:
            if self.loader:
                fasta = self.loader((ID[0], str(ID[1])), self.params)
            else:
                fasta = (ID[0], ID[4])
            label = ID[3] ## string: "C1, C2, C3"
            ## get multilabel label vector
            if getattr(self.params, 'use_soft_labels', False):
                homomer_label_vecs_joint = self.map_labels_to_soft_vectors(label)
            else:
                homomer_label_vecs_joint = self.map_labels_to_vectors(label)                
            data = {"seq" : fasta,
                "label": homomer_label_vecs_joint, "pdbid": ID[0]}

        except Exception as e:
            print('[LOG] Got exception for: ',index,self.pdbids[index],e)            
            traceback.print_exception(type(e), e, e.__traceback__)          
            raise
            
        return data




class SimpleDataset(Dataset):
    def __init__(self, pdb_dict, fasta_loader, params, dataset_name):
        self.pdb_dict = pdb_dict
        self.pdb_IDs = list(pdb_dict.keys()) ## this sets the ordering of the examples. At index 0 is the protein whose PDB-id is the first key
        self.fasta_loader = fasta_loader
        self.params = params
        self.dataset_name = dataset_name
        ## construct cluster mapping
        self.cluster_labels = []
        if self.params.weighted_sampler == 1:
            for pdbid in self.pdb_IDs:  # val is a tuple: ('PDBID', 'HASH', 'CLUSTER', 'SYMM', 'SEQUENCE')
                val = self.pdb_dict[pdbid]
                self.cluster_labels.append(val[2])

        self.rank = self.__get_rank__()

    def __get_rank__(self):
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
        return 0


    def get_examples_weights(self):
        cluster_sizes = {}      # key: clus, val: number of proteins
        for key, val in self.pdb_dict.items():  # val is a tuple: ('PDBID', 'HASH', 'CLUSTER', 'SYMM', 'SEQUENCE')
            if val[2] not in cluster_sizes:
                cluster_sizes[val[2]] = 0
            cluster_sizes[val[2]] += 1

        # create weights to be in order of pdbids as that's the order in which examples are indexed in the Dataset
        # weight = inversely weighted based on cluster size
        weights = []
        for _pdbid in self.pdb_IDs:
            weights.append(1/cluster_sizes[self.pdb_dict[_pdbid][2]])

        return weights


    def __len__(self):
        return len(self.pdb_IDs)

    def map_labels_to_vectors(self, label, label_type):
        if label_type=="coarse":
            symm_map = symm_to_coarselabel_map
            nclasses = len(np.unique(list(symm_to_coarselabel_map.values())))
        elif label_type=="fine":
            symm_map = symm_to_label_map
            nclasses = len(np.unique(list(symm_to_label_map.values())))

        homomer_label_vecs = []
        # map labels to integers and one-hot encode them
        for l in label.split(' '):
            if l in symm_map:
                homomer_label = symm_map[l]
            else:
                homomer_label = 0 
            homomer_label_vecs.append(one_hot_encode(homomer_label, num_classes=nclasses))
        # address multilabel cases
        if len(homomer_label_vecs) > 1:
            homomer_label_vecs = np.vstack(homomer_label_vecs)
            homomer_label_vecs = np.sum(homomer_label_vecs,axis=0)
            homomer_label_vecs = (homomer_label_vecs>0).astype(float)
        else:
            homomer_label_vecs = homomer_label_vecs[0].astype(float)

        return homomer_label_vecs


    def __getitem__(self, index):
        ID = self.pdb_dict[self.pdb_IDs[index]]  # ID is a tuple: ('PDBID', 'HASH', 'CLUSTER', 'SYMM')
        try:
            seq = self.fasta_loader((ID[0], str(ID[1])), self.params)
            label = ID[3]
            ## get multilabel fine label vector
            homomer_label_vecs = self.map_labels_to_vectors(label, label_type="fine")
            data = {"seq" : seq,
                "label": homomer_label_vecs, "pdbid": ID[0]}

        except Exception as e:
            print('[LOG] Got exception for: ',index,self.pdb_IDs[index],e)            
            traceback.print_exception(type(e), e, e.__traceback__)          
            raise
            
        return data


class LazyFileloaderDataset(Dataset):
    def __init__(self, params):
        self.params = params
        print('LazyFileLoader Reading: ',self.params.meta_data_file)
        linecache.checkcache(self.params.meta_data_file)
        df = pd.read_csv(self.params.meta_data_file,header=0,sep=',',dtype='str')
        self.header = df.columns
        self.length = len(df.index)
        print('....with header:',self.header,' and length:',self.length)
        del df

    def __len__(self):
        return self.length        

    ## one-hot encodes labels
    def map_labels_to_vectors(self, label):
        nclasses = self.params.n_classes
        granularity = getattr(self.params, 'granularity', 3 if nclasses >= 20 else 2)
        return _encode_symmetry_label(label, n_classes=nclasses, granularity=granularity)



    def __getitem__(self, index):
        if index < 0:
            index += self.length
        if index < 0 or index >= self.length:
            raise IndexError(f"Index {index} out of range for dataset of size {self.length}")
        try:
            # linecache.getline is 1-indexed and line 1 is the CSV header.
            raw_line = linecache.getline(self.params.meta_data_file, index + 2)
            datarow = next(csv.reader([raw_line]))
            seqidx = np.where(self.header == 'SEQUENCE')[0][0]
            pdbidx = np.where(self.header == 'PDBID')[0][0]
            if 'SYMM' in self.header:
                symm = datarow[np.where(self.header == 'SYMM')[0][0]]
            else:
                symm = 'C1'

            symm_vec = self.map_labels_to_vectors(symm)
            data = {"seq" : (datarow[pdbidx], datarow[seqidx]), "pdbid": datarow[pdbidx], "label": symm_vec}
        except Exception as e:
            print('[LOG] Got exception for: ',index)
            traceback.print_exception(type(e), e, e.__traceback__)
            raise
        return data


class WeightedHomomerDataLoader(LightningDataModule):

    def __init__(self, params, collater):
        super().__init__()

        self.batch_size = params.bs
        self.params = params
        self.batch_converter = collater
        self.collate_fn = partial(collate_fn_template,
            batch_converter=self.batch_converter
        )

        datadict = read_data(params)
        self.train_pdb_dict = datadict['train_split']
        self.valid_pdb_dict = datadict['valid_split']
        self.test_pdb_dict = datadict['test_split']
        self.clusterid_to_pdbids = datadict['clusterid_to_pdbids']
        self.n_train = len(self.train_pdb_dict)
        self.n_valid = len(self.valid_pdb_dict)
        self.n_test = len(self.test_pdb_dict)


    def get_dataset_size(self):
        return self.n_train+self.n_valid

    def train_dataloader(self):
        train_dataset = WeightedDataset(self.train_pdb_dict, fasta_loader, self.params)
        nw = _default_num_workers(self.params, default_max=4, dataset_len=len(train_dataset))
        train_sampler = DistributedWeightedMySampler(train_dataset, num_example_per_epoch=self.params.num_example_per_epoch, shuffle=True, ddp=False)        
        return DataLoader(train_dataset, batch_size=self.batch_size, sampler=train_sampler,
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=torch.cuda.is_available())
    
    def test_dataloader(self):
        test_dataset = SimpleDataset(self.test_pdb_dict, fasta_loader, self.params, 'test')
        nw = _default_num_workers(self.params, default_max=4, dataset_len=len(test_dataset))
        return DataLoader(test_dataset, batch_size=self.batch_size,
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=torch.cuda.is_available())

    def val_dataloader(self):
        valid_dataset = SimpleDataset(self.valid_pdb_dict, fasta_loader, self.params, 'valid')
        nw = _default_num_workers(self.params, default_max=4, dataset_len=len(valid_dataset))
        return DataLoader(valid_dataset, batch_size=self.batch_size, 
                          collate_fn=self.collate_fn, num_workers=nw, pin_memory=torch.cuda.is_available())


class WeightedDataset(Dataset):

    def __init__(self, pdb_dict, pdb_loader, params):
        self.pdb_dict = pdb_dict              ## each entry a tuple: ('PDBID', 'HASH', 'CLUSTER', 'SYMM', 'LENGTH')
        self.pdb_IDs = list(pdb_dict.keys())  ## this sets the ordering of the examples. At index 0 is the protein whose PDB-id is the first key
        self.pdb_loader = pdb_loader
        self.params = params

        # create weights to be in order of pdbids as that's the order in which examples are indexed in the WeightedDataset
        cluster_sizes = {}      # key: clus, val: number of proteins
        sum_chain_lengths = {}  # key: clus, val: sum of chain length
        for key, val in pdb_dict.items():  # val is a tuple: ('PDBID', 'HASH', 'CLUSTER', 'SYMM', 'LENGTH')
            if val[2] not in cluster_sizes:
                cluster_sizes[val[2]] = 0
                sum_chain_lengths[val[2]] = 0
            sum_chain_lengths[val[2]] += val[4]
            cluster_sizes[val[2]] += 1

        weights = []
        if params.weighting_scheme == 'cluster_size':
            for _pdbid in self.pdb_IDs:  ## weight based on cluster size
                weights.append(1/cluster_sizes[pdb_dict[_pdbid][2]])
        elif params.weighting_scheme == 'none':
            weights = [1.0] * len(self.pdb_IDs)
        else:
            # weight based on avg chain length
            for _pdbid in self.pdb_IDs:
                clusterid = pdb_dict[_pdbid][2]
                w = (1/512.)*max(min(float(sum_chain_lengths[clusterid] / cluster_sizes[clusterid]),512.),256.)
                weights.append(w)

        print('Max weight: ',max(weights),' Min weight:',min(weights))
        np.savetxt(fname='/tmp/weights.txt',X=weights,delimiter='\n')

        self.weights = weights


    def get_example_weights(self):
        return self.weights
    
    
    def __len__(self):
        return len(self.pdb_IDs)

    def __getitem__(self, index):
        ID = self.pdb_dict[self.pdb_IDs[index]]  # ID is a tuple: ('PDBID', 'HASH', 'CLUSTER', 'SYMM', 'LENGTH')
        try:
            # data is a dict {"seq", "label"}
            data = self.pdb_loader((ID[0], str(ID[1]), str(ID[2]), ID[3], self.pdb_IDs[index]), self.params)  
        except Exception as e:
            print('[LOG] Got exception for: ',index,self.pdb_IDs[index],e)            
            traceback.print_exception(type(e), e, e.__traceback__)          
            raise
        return data



class ClusterBasedSampler(data.Sampler):
    def __init__(self, dataset, num_example_per_epoch=100, \
                 num_replicas=None, rank=None, replacement=False, shuffle=False):
        if num_replicas is None:
            num_replicas = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        if rank is None:
            rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0

        assert num_example_per_epoch % num_replicas == 0 
        self.num_example_per_epoch = num_example_per_epoch

        self.dataset = dataset
        self.batch_size = dataset.params.bs        
        self.num_replicas = num_replicas
        self.total_size = len(dataset)
        self.rank = rank
        self.epoch = 0
        self.replacement = replacement
        self.shuffle = shuffle

        self.cluster_labels = dataset.get_cluster_labels()
        self.cluster_indices_dict = self._create_cluster_dict()

        if self.total_size < num_example_per_epoch:
            self.num_example_per_epoch = self.total_size
        self.num_samples = self.num_example_per_epoch // self.num_replicas            
        print('Num_examples_per_epoch, world_size, total_size, num_samples_per_gpu: ',
              self.num_example_per_epoch, num_replicas, self.total_size, self.num_samples)       

    def _create_cluster_dict(self):
        cluster_indices_dict = {}
        for idx, cluster in enumerate(self.cluster_labels):
            if cluster in cluster_indices_dict:
                cluster_indices_dict[cluster].append(idx)
            else:
                cluster_indices_dict[cluster] = [idx]
        return cluster_indices_dict

    def __iter__(self):
        batches = []
        for proteins in self.cluster_indices_dict.values():
            proteins = torch.tensor(proteins)
            if self.shuffle:
                proteins = proteins[torch.randperm(len(proteins))]
            batches = batches + [proteins[i:i+self.batch_size] for i in range(0, len(proteins), self.batch_size)]
        
        batches = torch.tensor(batches)
        if self.shuffle:
            batches = batches[torch.randperm(len(batches))]

        indices = batches[0:self.num_example_per_epoch]
        indices = indices[self.rank:len(indices):self.num_replicas]
        print('indices generated per gpu:',len(indices),'num_samples expected per gpu:',self.num_samples)
        assert len(indices) == self.num_samples

        return iter(indices.tolist())

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch



class DistributedWeightedMySampler(data.Sampler):
    def __init__(self, dataset, num_example_per_epoch=None, \
                 num_replicas=None, rank=None, replacement=True, shuffle=False, ddp=False):
        if num_replicas is None:
            num_replicas = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        if rank is None:
            rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0

        self.dataset = dataset
        self.total_size = len(dataset)
        if num_example_per_epoch is None:
            self.num_example_per_epoch = self.total_size
        else:
            self.num_example_per_epoch = int(num_example_per_epoch)
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.ddp = ddp
        self.replacement = replacement
        self.weights = dataset.get_examples_weights()
        ## normalize weights
        allsum = sum(self.weights)
        print('weighting before:',allsum,self.weights[0:10])
        if allsum > 0 and allsum != 1:
            for w in range(len(self.weights)):
                self.weights[w] = self.weights[w] / allsum
        print('weighting after:',sum(self.weights),self.weights[0:10])
        if self.weights:
            assert round(sum(self.weights)) == 1

        self.shuffle = shuffle

        if not self.replacement and self.total_size < self.num_example_per_epoch:
            self.num_example_per_epoch = self.total_size
        self.num_samples = self.num_example_per_epoch // self.num_replicas if self.ddp else self.num_example_per_epoch            
        print('Num_examples_per_epoch, world_size, total_size, num_samples_per_gpu: ',
              self.num_example_per_epoch, num_replicas, self.total_size, self.num_samples)       


    def __iter__(self):
        # get indices
        indices = torch.arange(len(self.dataset))
        g = torch.Generator()
        g.manual_seed(self.epoch)
        # set sampling based on weight of example
        indices = indices[torch.multinomial(torch.tensor(self.weights, dtype=torch.double), self.num_example_per_epoch, self.replacement, generator=g)]
        if self.shuffle:
            indices = indices[torch.randperm(len(indices), generator=g)]
        if self.ddp:
            # do manual split per each gpu
            indices = indices[:self.num_samples * self.num_replicas]
            indices = indices[self.rank::self.num_replicas]
            assert len(indices) == self.num_samples

        return iter(indices.tolist())

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch
