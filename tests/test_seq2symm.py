import argparse
import ast
import csv
import gzip
import os
import pickle
from unittest.mock import patch

import esm
import numpy as np
import pytest
import torch
from esm.model.esm2 import ESM2
from lightning.pytorch import Trainer

import analyze_results
import data_loader
import finetune
import predict_oligomerization
import prepare_datasets


def test_label_maps_match_paper():
    assert data_loader.label_to_symm_map[5] == "C6"
    assert data_loader.label_to_symm_map[6] == "C7-C9"
    assert data_loader.label_to_symm_map[7] == "C10-C17"
    assert data_loader.label_to_symm_map[12] == "D6-D12"
    assert data_loader.joint_label_to_symm_map[6] == "C7-C9"
    assert data_loader.joint_label_to_symm_map[7] == "C10-C17"
    assert data_loader.joint_label_to_symm_map[12] == "D6-D12"
    assert data_loader.joint_label_to_symm_map[17] == "CX"
    assert data_loader.joint_label_to_symm_map[18] == "DX"
    assert data_loader.joint_label_to_symm_map[19] == "HOTI"
    assert data_loader.coarse_label_to_symm_map[3] == "C3-C17"
    assert data_loader.coarse_label_to_symm_map[4] == "D3-D12"
    assert data_loader.coarse_label_to_symm_map[5] == "HOTI"


def test_lazy_fileloader_reads_exact_rows_without_header_off_by_one(tmp_path):
    csv_path = tmp_path / "seqs.csv"
    rows = [
        ("PDBID", "SEQUENCE", "SYMM"),
        ("p1", "MKTAYIAK", "C1"),
        ("p2", "ACDEFGHIK", "C2"),
        ("p3", "LMNPQRSTV", "C3"),
        ("p4", "WYACDEFGH", "D2"),
        ("p5", "IKLMNPQRS", "I"),
    ]
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerows(rows)

    params = argparse.Namespace(meta_data_file=str(csv_path), n_classes=20, bs=2, num_workers=0)
    ds = data_loader.LazyFileloaderDataset(params)
    assert len(ds) == 5
    got = [(ds[i]["pdbid"], ds[i]["seq"][1]) for i in range(len(ds))]
    expected = [(r[0], r[1]) for r in rows[1:]]
    assert got == expected
    # C3 activates both fine index 2 and coarse CX index 17
    assert ds[2]["label"][2] == 1.0
    assert ds[2]["label"][17] == 1.0
    # I activates both fine index 16 and coarse HOTI index 19
    assert ds[4]["label"][16] == 1.0
    assert ds[4]["label"][19] == 1.0


def test_collate_sanitizes_lowercase_stop_codon_and_truncates_long_seq():
    alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
    bc = alphabet.get_batch_converter()
    batch = [
        {"seq": ("s1", "mktay*"), "label": np.zeros(20), "pdbid": "s1"},
        {"seq": ("s2", "A" * 1500), "label": np.ones(20), "pdbid": "s2"},
    ]
    out = data_loader.collate_fn_template(batch, bc)
    assert out["pdbids"] == ["s1", "s2"]
    assert out["x"].shape == (2, 1024)
    assert out["y"].shape == (2, 20)
    assert out["y"].dtype == torch.float32


def test_fasta_dir_loader_handles_no_metadata_and_uppercase_metadata(tmp_path):
    fdir = tmp_path / "fastas"
    fdir.mkdir()
    (fdir / "1abc.fasta").write_text(">1abc\nMKTAYIAK\n")
    (fdir / "2def.fasta").write_text(">2def\nACDEFGHIK\n")

    alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
    bc = alphabet.get_batch_converter()

    # Without meta_data_file attribute on params
    p1 = argparse.Namespace(data_dir=str(fdir), n_classes=20, bs=2, num_workers=0)
    dl1 = data_loader.TestFASTADirLoader(p1, bc)
    batch1 = next(iter(dl1.test_dataloader()))
    assert sorted(batch1["pdbids"]) == ["1abc", "2def"]

    # With uppercase PDBID,SYMM metadata
    meta = tmp_path / "meta.csv"
    meta.write_text("PDBID,SYMM\n1abc,C1\n2def,C2\n")
    p2 = argparse.Namespace(data_dir=str(fdir), meta_data_file=str(meta), n_classes=20, bs=2, num_workers=0)
    dl2 = data_loader.TestFASTADirLoader(p2, bc)
    batch2 = next(iter(dl2.test_dataloader()))
    assert batch2["y"].shape == (2, 20)


def test_get_train_valid_set_skips_duplicate_headers_and_sampler_works_without_ddp(tmp_path):
    csv_path = tmp_path / "meta.csv"
    csv_path.write_text(
        "CHAINID,DEPOSITION,RESOLUTION,HASH,CLUSTER,SYMM\n"
        "1aaa_A,2020-01-01,2.0,000001,1,C1\n"
        "2bbb_A,2020-01-01,2.0,000002,1,C2\n"
        "3ccc_A,2020-01-01,2.0,000003,2,D2\n"
        "4ddd_A,2020-01-01,2.0,000004,3,C3\n"
        "CHAINID,DEPOSITION,RESOLUTION,HASH,100000,SYMM\n"
    )
    splits_path = tmp_path / "splits.pkl"
    with open(splits_path, "wb") as f:
        pickle.dump(
            {
                "train_clusterids": [1, 100000],
                "validation_clusterids": [2],
                "test_clusterids": [3],
            },
            f,
        )

    params = argparse.Namespace(
        meta_data_file=str(csv_path),
        data_splits_file=str(splits_path),
        weighted_sampler=1,
        use_soft_labels=0,
        n_classes=20,
        bs=2,
        limit=10,
        num_workers=0,
    )
    tr, va, te = data_loader.get_train_valid_set_seq_split(params)
    assert set(tr.keys()) == {"1aaa_A", "2bbb_A"}
    assert set(va.keys()) == {"3ccc_A"}
    assert set(te.keys()) == {"4ddd_A"}

    ds = data_loader.CoarseNFineJointDataset(tr, None, params, "train")
    assert ds.__get_rank__() == 0
    sampler = data_loader.DistributedWeightedMySampler(ds, num_example_per_epoch=2, shuffle=True, ddp=False)
    assert sampler.replacement is True
    sampled = list(iter(sampler))
    assert len(sampled) == 2
    assert set(sampled).issubset({0, 1})


def test_weighted_sampler_reweights_imbalanced_clusters_even_at_full_dataset_size():
    # Cluster "rare" has 1 protein (weight 1.0 -> 50% total prob); cluster "big" has 19 proteins (each 1/19 -> 50% total prob)
    pdb_dict = {"rare_0": ("rare_0", "h", "rare", "C1", "MKT")}
    for i in range(19):
        pdb_dict[f"big_{i}"] = (f"big_{i}", "h", "big", "C2", "MKT")
    params = argparse.Namespace(weighted_sampler=1, use_soft_labels=0, n_classes=20)
    ds = data_loader.CoarseNFineJointDataset(pdb_dict, None, params, "train")

    # Even with num_example_per_epoch == len(ds) and shuffle=True, replacement=True keeps weights active
    sampler = data_loader.DistributedWeightedMySampler(ds, num_example_per_epoch=len(ds), shuffle=True, ddp=False)
    rare_draws = 0
    total_draws = 0
    for epoch in range(200):
        sampler.set_epoch(epoch)
        draws = list(iter(sampler))
        assert len(draws) == len(ds)
        rare_draws += draws.count(0)
        total_draws += len(draws)
    rare_frac = rare_draws / total_draws
    # Uniform/inert sampling would yield 1/20 = 0.05; weighted sampling yields ~0.50
    assert 0.42 < rare_frac < 0.58


def test_margin_ranking_losses_match_eq1_on_raw_logits_and_preserve_gradients():
    # Exact Eq. 1 check: positive logits exceed negative logits by >= margin (1.0) -> exact 0.0 loss
    satisfied_logits = torch.tensor([[2.0, -0.5, 0.5, 3.0]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0, 0.0, 1.0]])
    loss_zero = finetune.MultiLabelRankingLossWithIndicatorTarget(margin=1.0)(satisfied_logits, target)
    assert loss_zero.item() == pytest.approx(0.0)

    # Exact Eq. 1 sum check: 1 sample, pos={0: 0.2}, neg={1: 0.0, 2: -1.5}
    # Pair (0,1): max(0, -(0.2 - 0.0) + 1.0) = 0.8; Pair (0,2): max(0, -(0.2 - (-1.5)) + 1.0) = 0.0 -> sum = 0.8
    logits_exact = torch.tensor([[0.2, 0.0, -1.5]], requires_grad=True)
    target_exact = torch.tensor([[1.0, 0.0, 0.0]])
    loss_exact = finetune.MultiLabelRankingLossWithIndicatorTarget(margin=1.0)(logits_exact, target_exact)
    assert loss_exact.item() == pytest.approx(0.8, abs=1e-6)
    loss_exact.backward()
    assert logits_exact.grad[0, 0].item() == pytest.approx(-1.0, abs=1e-6)
    assert logits_exact.grad[0, 1].item() == pytest.approx(1.0, abs=1e-6)
    assert logits_exact.grad[0, 2].item() == pytest.approx(0.0, abs=1e-6)

    # Empty positive/negative sets do not crash
    logits = torch.randn(3, 5, requires_grad=True)
    ind_target = torch.tensor(
        [
            [1.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],  # no positives -> must not crash
            [1.0, 1.0, 1.0, 1.0, 1.0],  # no negatives -> must not crash
        ]
    )
    loss_ind = finetune.MultiLabelRankingLossWithIndicatorTarget()(logits, ind_target)
    assert loss_ind.requires_grad
    loss_ind.backward()
    assert logits.grad is not None

    logits2 = torch.tensor([[0.2, 0.0, -2.0], [0.0, 0.0, 0.0]], requires_grad=True)
    soft_target = torch.tensor([[1.0, 0.5, 0.0], [0.0, 0.0, 0.0]])
    loss_soft = finetune.MultiLabelRankingLossWithSoftTarget(margin=1.0)(logits2, soft_target)
    # Sample 0 valid pairs: (0,1)->0.8, (0,2)->0.0, (1,2)->0.0; Sample 1: none -> avg over batch of 2 = 0.4
    assert loss_soft.item() == pytest.approx(0.4, abs=1e-6)
    assert loss_soft.requires_grad
    loss_soft.backward()
    assert logits2.grad is not None


def test_training_save_checkpoint_reload_and_predict_batch_sizes(tmp_path):
    """End-to-end smoke test with a tiny 2-layer ESM2 backbone: train -> ckpt -> reload -> predict bs=1 vs bs=2."""
    alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
    tiny_dim = 32

    def fake_config_model(self, num_layers_frozen, load_pretrained_backbone=True):
        m = ESM2(num_layers=2, embed_dim=tiny_dim, attention_heads=4, alphabet=alphabet, token_dropout=True)
        m.lm_head = finetune.RobertaLMHead(embed_dim=tiny_dim, hidden_dim=16, output_dim=self.n_classes, dropout_rate=0.0)
        self.batch_converter = alphabet.get_batch_converter()
        return m

    # Build tiny training directory structure expected by fasta_loader
    data_dir = tmp_path / "data"
    for pdbid, seq in [("1aaa_A", "MKTAYIAK"), ("2bbb_A", "ACDEFGHIK"), ("3ccc_A", "LMNPQRSTV"), ("4ddd_A", "WYACDEFGH")]:
        p = data_dir / "fastas" / pdbid[1:3]
        p.mkdir(parents=True, exist_ok=True)
        (p / f"{pdbid}.fasta").write_text(f">{pdbid}\n{seq}\n")

    meta_csv = data_dir / "meta.csv"
    meta_csv.write_text(
        "CHAINID,DEPOSITION,RESOLUTION,HASH,CLUSTER,SYMM\n"
        "1aaa_A,2020-01-01,2.0,000001,1,C1\n"
        "2bbb_A,2020-01-01,2.0,000002,1,C2\n"
        "3ccc_A,2020-01-01,2.0,000003,2,C1\n"
        "4ddd_A,2020-01-01,2.0,000004,3,C2\n"
    )
    splits_pkl = data_dir / "splits.pkl"
    with open(splits_pkl, "wb") as f:
        pickle.dump({"train_clusterids": [1], "validation_clusterids": [2], "test_clusterids": [3]}, f)

    out_dir = tmp_path / "outputs"
    model_dir = tmp_path / "models"
    params = argparse.Namespace(
        data_dir=str(data_dir),
        model_dir=str(model_dir),
        output_model="tiny",
        output_dir=str(out_dir),
        meta_data_file=str(meta_csv),
        data_splits_file=str(splits_pkl),
        bs=2,
        lr=1e-3,
        l2_coeff=1e-2,
        n_classes=20,
        n_epoch=1,
        port=12345,
        limit=10,
        weighted_sampler=1,
        num_layers_frozen=1,
        granularity=3,
        use_soft_labels=0,
        use_margin_loss=1,
        num_workers=0,
    )

    ckpt_path = tmp_path / "tiny.ckpt"
    fasta_path = tmp_path / "query.fasta"
    # Same-length sequences so bs=1 and bs=2 have no padding differences
    fasta_path.write_text(">q1\nMKTAYIAKQR\n>q2\nACDEFGHIKL\n>q3\nLMNPQRSTVW\n")

    with patch.object(finetune.ESMFinetuner, "config_model", fake_config_model):
        task = finetune.ESMFinetuner(params=params)
        dm = data_loader.CoarseNFineJointDataLoader(params=params, collater=task.batch_converter)
        trainer = Trainer(accelerator="cpu", devices=1, max_epochs=1, logger=False, enable_checkpointing=False)
        trainer.fit(model=task, datamodule=dm)
        trainer.save_checkpoint(str(ckpt_path))

        # Verify validation_results.csv was written even though output_dir didn't exist initially
        assert (out_dir / "validation_results.csv").exists()

        # Verify predict_oligomerization works for both batch_size=1 and batch_size=2 with identical results
        out_bs1 = tmp_path / "pred_bs1.csv"
        out_bs2 = tmp_path / "pred_bs2.csv"
        predict_oligomerization.run_predictions(str(fasta_path), str(out_bs1), str(ckpt_path), batch_size=1, threshold=0.0, num_workers=0)
        predict_oligomerization.run_predictions(str(fasta_path), str(out_bs2), str(ckpt_path), batch_size=2, threshold=0.0, num_workers=0)

        rows1 = list(csv.DictReader(open(out_bs1)))
        rows2 = list(csv.DictReader(open(out_bs2)))
        assert [r["fasta_id"] for r in rows1] == ["q1", "q2", "q3"]
        assert [r["fasta_id"] for r in rows2] == ["q1", "q2", "q3"]
        for r1, r2 in zip(rows1, rows2):
            d1 = ast.literal_eval(r1["predicted_oligomerization_state"])
            d2 = ast.literal_eval(r2["predicted_oligomerization_state"])
            assert set(d1.keys()) == set(d2.keys())
            for k in d1:
                assert abs(d1[k] - d2[k]) <= 1e-3

        # Verify analyze_results works on both trainer.predict tuple-list and notebook dict formats
        val_preds = trainer.predict(model=task, dataloaders=[dm.val_dataloader()])
        pkl_list = tmp_path / "val_preds_list.pkl"
        with open(pkl_list, "wb") as f:
            pickle.dump(val_preds, f)
        res1 = analyze_results.analyze_predictions(str(pkl_list), str(tmp_path / "metrics_list"))
        assert (tmp_path / "metrics_list_sklearn_metrics.pkl").exists()
        assert "confusion_matrix" in res1

        pkl_dict = tmp_path / "val_preds_dict.pkl"
        with open(pkl_dict, "wb") as f:
            pickle.dump(
                {
                    "pdbids": val_preds[0][0],
                    "y_pred": val_preds[0][1].numpy(),
                    "y_true": val_preds[0][2].numpy(),
                },
                f,
            )
        res2 = analyze_results.analyze_predictions(str(pkl_dict), str(tmp_path / "metrics_dict"))
        assert (tmp_path / "metrics_dict_sklearn_metrics.pkl").exists()
        assert "confusion_matrix" in res2


def test_get_train_valid_set_recovers_renumbered_clusters_via_fullset(tmp_path):
    after_csv = tmp_path / "homomer_pdbids_hash_clusterid_labels_after_sampling.csv"
    full_csv = tmp_path / "homomer_pdbids_hash_clusterid_labels_fullset.csv"
    after_csv.write_text(
        "CHAINID,DEPOSITION,RESOLUTION,HASH,CLUSTER,SYMM\n"
        "1aaa_A,2020-01-01,2.0,000001,1,C1\n"
        "1aaa_A:1,2020-01-01,2.0,000001,100005,C1\n"
        "2bbb_A:1,2020-01-01,2.0,000002,100006,C2\n"
        "3ccc_A:1,2020-01-01,2.0,000003,100007,I\n"
        "CHAINID,DEPOSITION,RESOLUTION,HASH,100000,SYMM\n"
    )
    full_csv.write_text(
        "CHAINID,DEPOSITION,RESOLUTION,HASH,CLUSTER,SYMM\n"
        "1aaa_A,2020-01-01,2.0,000001,1,C1\n"
        "2bbb_A,2020-01-01,2.0,000002,2,C2\n"
        "3ccc_A,2020-01-01,2.0,000003,3,I\n"
    )
    splits_path = tmp_path / "splits.pkl"
    with open(splits_path, "wb") as f:
        pickle.dump(
            {"train_clusterids": [1], "validation_clusterids": [2], "test_clusterids": [3]},
            f,
        )

    # Auto-detects sibling fullset.csv without requiring --eval_meta_data_file
    params = argparse.Namespace(meta_data_file=str(after_csv), data_splits_file=str(splits_path))
    tr, va, te = data_loader.get_train_valid_set_seq_split(params)
    assert set(tr.keys()) == {"1aaa_A", "1aaa_A:1"}
    assert tr["1aaa_A:1"][2] == "1"
    assert set(va.keys()) == {"2bbb_A"}
    assert set(te.keys()) == {"3ccc_A"}


def test_17_class_granularity2_encoding_does_not_raise_index_error(tmp_path):
    params = argparse.Namespace(n_classes=17, granularity=2, weighted_sampler=0, use_soft_labels=0)
    ds = data_loader.CoarseNFineJointDataset({}, None, params, "test")
    for symm, expected_idx in [("C1", 0), ("C3", 2), ("C10", 7), ("D3", 9), ("D12", 12), ("I", 16)]:
        vec = ds.map_labels_to_vectors(symm)
        assert vec.shape == (17,)
        assert vec[expected_idx] == 1.0
        assert vec.sum() == 1.0

    csv_path = tmp_path / "seqs17.csv"
    csv_path.write_text("PDBID,SEQUENCE,SYMM\np1,MKTAYIAK,C3\np2,ACDEFGHIK,I\n")
    lazy_ds = data_loader.LazyFileloaderDataset(
        argparse.Namespace(meta_data_file=str(csv_path), n_classes=17, granularity=2)
    )
    assert lazy_ds[0]["label"].shape == (17,)
    assert lazy_ds[0]["label"][2] == 1.0
    assert lazy_ds[1]["label"][16] == 1.0


def test_unweighted_train_dataloader_shuffles_and_honors_limit(tmp_path):
    csv_path = tmp_path / "meta.csv"
    lines = ["CHAINID,DEPOSITION,RESOLUTION,HASH,CLUSTER,SYMM"]
    for i in range(20):
        lines.append(f"1a{i:02d}_A,2020-01-01,2.0,{i:06d},1,C1")
    csv_path.write_text("\n".join(lines) + "\n")
    splits_path = tmp_path / "splits.pkl"
    with open(splits_path, "wb") as f:
        pickle.dump({"train_clusterids": [1], "validation_clusterids": [], "test_clusterids": []}, f)
    alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
    params = argparse.Namespace(
        meta_data_file=str(csv_path),
        data_splits_file=str(splits_path),
        weighted_sampler=0,
        use_soft_labels=0,
        n_classes=20,
        granularity=3,
        bs=4,
        limit=8,
        num_workers=0,
    )
    dm = data_loader.CoarseNFineJointDataLoader(params=params, collater=alphabet.get_batch_converter())
    dl = dm.train_dataloader()
    assert len(dl.sampler) == 8
    assert isinstance(dl.sampler, torch.utils.data.RandomSampler)


def test_predict_oligomerization_preserves_original_fasta_order_with_length_sorting(tmp_path):
    alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
    tiny_dim = 32

    def fake_config_model(self, num_layers_frozen, load_pretrained_backbone=True):
        m = ESM2(num_layers=2, embed_dim=tiny_dim, attention_heads=4, alphabet=alphabet, token_dropout=True)
        m.lm_head = finetune.RobertaLMHead(embed_dim=tiny_dim, hidden_dim=16, output_dim=self.n_classes, dropout_rate=0.0)
        self.batch_converter = alphabet.get_batch_converter()
        return m

    params = argparse.Namespace(n_classes=20, granularity=3, num_layers_frozen=1, bs=2, n_epoch=1, test_mode=False)
    ckpt_path = tmp_path / "tiny_order.ckpt"
    fasta_path = tmp_path / "mixed_len.fasta"
    fasta_path.write_text(
        ">long_first\n" + ("A" * 40) + "\n"
        ">short_second\n" + ("M" * 8) + "\n"
        ">med_third\n" + ("G" * 20) + "\n"
    )
    out_csv = tmp_path / "out_order.csv"

    with patch.object(finetune.ESMFinetuner, "config_model", fake_config_model):
        task = finetune.ESMFinetuner(params=params)
        trainer = Trainer(accelerator="cpu", devices=1, max_epochs=1, logger=False, enable_checkpointing=False)
        trainer.strategy.connect(task)
        trainer.save_checkpoint(str(ckpt_path))
        predict_oligomerization.run_predictions(
            str(fasta_path), str(out_csv), str(ckpt_path), batch_size=2, threshold=0.0, num_workers=0
        )

    rows = list(csv.DictReader(open(out_csv)))
    assert [r["fasta_id"] for r in rows] == ["long_first", "short_second", "med_third"]


def test_data_loader_reads_pdb_chain_sequences_tsv_and_skips_missing(tmp_path):
    csv_path = tmp_path / "meta.csv"
    csv_path.write_text(
        "CHAINID,DEPOSITION,RESOLUTION,HASH,CLUSTER,SYMM\n"
        "101m_A,2020-01-01,2.0,000001,1,C1\n"
        "101m_A:1,2020-01-01,2.0,000001,1,C1\n"
        "9obs_A,2020-01-01,2.0,000002,1,C2\n"
        "102l_A,2020-01-01,2.0,000003,2,C2\n"
    )
    splits_path = tmp_path / "splits.pkl"
    with open(splits_path, "wb") as f:
        pickle.dump({"train_clusterids": [1], "validation_clusterids": [2], "test_clusterids": []}, f)
    (tmp_path / "pdb_chain_sequences.tsv").write_text(
        "BASE_CHAINID\tSEQUENCE\n"
        "101m_A\tMKTAYIAK\n"
        "102l_A\tACDEFGHIK\n"
    )

    alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
    params = argparse.Namespace(
        data_dir=str(tmp_path),
        meta_data_file=str(csv_path),
        data_splits_file=str(splits_path),
        weighted_sampler=0,
        use_soft_labels=0,
        n_classes=20,
        granularity=3,
        bs=2,
        limit=10,
        num_workers=0,
    )
    dm = data_loader.CoarseNFineJointDataLoader(params=params, collater=alphabet.get_batch_converter())
    assert isinstance(dm.seq_loader, data_loader.TSVSequenceLoader)
    # 9obs_A is skipped cleanly; 101m_A and 101m_A:1 both resolve via base chain 101m_A
    assert set(dm.train_pdb_dict.keys()) == {"101m_A", "101m_A:1"}
    assert set(dm.valid_pdb_dict.keys()) == {"102l_A"}
    batch = next(iter(dm.train_dataloader()))
    assert batch["x"].shape[0] == 2
    assert set(batch["pdbids"]) == {"101m_A", "101m_A:1"}


def test_prepare_datasets_parsers_seqres_graphql_and_obsolete_mmcif(tmp_path):
    seqres_gz = tmp_path / "pdb_seqres.txt.gz"
    with gzip.open(seqres_gz, "wt", encoding="utf-8") as gz:
        gz.write(">101m_A mol:protein length:8\nMKTAY\nIAK\n>3j5v_a mol:protein length:5\nACDEF\n")
    hits = prepare_datasets.extract_from_pdb_seqres(str(seqres_gz), {"101m_A", "3j5v_A", "148l_A"})
    assert hits == {"101m_A": "MKTAYIAK", "3j5v_A": "ACDEF"}

    gql_entries = [
        {
            "rcsb_id": "148L",
            "polymer_entities": [
                {
                    "entity_poly": {"pdbx_seq_one_letter_code_can": "MNIF\nEMLR"},
                    "polymer_entity_instances": [
                        {"rcsb_polymer_entity_instance_container_identifiers": {"asym_id": "A", "auth_asym_id": "E"}}
                    ],
                }
            ],
        }
    ]
    gql_hits = prepare_datasets.parse_graphql_entries(gql_entries, {"148l": [("148l_A", "A")]})
    assert gql_hits == {"148l_A": "MNIFEMLR"}

    cif_text = (
        "data_1A2K\n"
        "loop_\n"
        "_entity_poly.entity_id\n"
        "_entity_poly.pdbx_seq_one_letter_code_can\n"
        "_entity_poly.pdbx_strand_id\n"
        "1 MGDKPIWE A,B\n"
        "loop_\n"
        "_struct_asym.id\n"
        "_struct_asym.entity_id\n"
        "A 1\n"
    )
    obs_hits = prepare_datasets.parse_mmcif_sequences(
        gzip.compress(cif_text.encode("utf-8")), [("1a2k_A", "A")]
    )
    assert obs_hits == {"1a2k_A": "MGDKPIWE"}

    tsv_path = tmp_path / "pdb_chain_sequences.tsv"
    merged = {**hits, **gql_hits, **obs_hits}
    prepare_datasets.write_sequences_tsv(merged, str(tsv_path))
    assert prepare_datasets.load_existing_sequences_tsv(str(tsv_path)) == merged
    written = prepare_datasets.write_per_chain_fastas(merged, str(tmp_path))
    assert written == 4
    assert (tmp_path / "fastas" / "01" / "101m_A.fasta").read_text() == ">101m_A\nMKTAYIAK\n"
