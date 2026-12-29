# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Download Seq2Symm dataset metadata from Zenodo and protein sequences from RCSB PDB.

Populates ``<data_dir>`` with:
  1. ``homomer_pdbids_hash_clusterid_labels_after_sampling.csv``
  2. ``homomer_pdbids_hash_clusterid_labels_fullset.csv``
  3. ``train_val_test_splits.pkl``
  4. ``pdb_chain_sequences.tsv`` (loaded directly by ``src/data_loader.py``)
  5. Optionally (with ``--write_fastas``), per-chain FASTA files under
     ``<data_dir>/fastas/<chainid[1:3]>/<chainid>.fasta``.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
import zipfile

from Bio.PDB.MMCIF2Dict import MMCIF2Dict


DEFAULT_ZENODO_RECORD = "25371957"
PDB_SEQRES_URL = "https://files.rcsb.org/pub/pdb/derived_data/pdb_seqres.txt.gz"
RCSB_GRAPHQL_URL = "https://data.rcsb.org/graphql"
RCSB_OBSOLETE_MMCIF_TEMPLATE = (
    "https://files.rcsb.org/pub/pdb/data/structures/obsolete/mmCIF/{mid}/{pdb}.cif.gz"
)
REQUIRED_METADATA_FILES = (
    "homomer_pdbids_hash_clusterid_labels_after_sampling.csv",
    "homomer_pdbids_hash_clusterid_labels_fullset.csv",
    "train_val_test_splits.pkl",
)
GRAPHQL_QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    polymer_entities {
      entity_poly {
        pdbx_seq_one_letter_code_can
      }
      polymer_entity_instances {
        rcsb_polymer_entity_instance_container_identifiers {
          asym_id
          auth_asym_id
        }
      }
    }
  }
}
"""


def _download_file(url: str, dest_path: str, retries: int = 3, timeout: int = 60) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    tmp_path = dest_path + ".part"
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "seq2symm-prepare-datasets/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as fout:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fout.write(chunk)
            os.replace(tmp_path, dest_path)
            return
        except Exception as exc:
            last_err = exc
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            if attempt < retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def ensure_metadata_files(data_dir: str, zenodo_record: str = DEFAULT_ZENODO_RECORD) -> None:
    """Ensure the Zenodo CSVs and train/val/test split pickle exist directly in ``data_dir``."""
    os.makedirs(data_dir, exist_ok=True)
    missing = [f for f in REQUIRED_METADATA_FILES if not os.path.isfile(os.path.join(data_dir, f))]
    if not missing:
        print(f"[1/4] Metadata files already present in {data_dir}.")
        return

    zip_path = os.path.join(data_dir, "datasets.zip")
    if not (os.path.isfile(zip_path) and zipfile.is_zipfile(zip_path)):
        url = f"https://zenodo.org/records/{zenodo_record}/files/datasets.zip?download=1"
        print(f"[1/4] Downloading datasets.zip from {url} ...")
        _download_file(url, zip_path)
    else:
        print(f"[1/4] Using existing {zip_path} ...")

    required_set = set(REQUIRED_METADATA_FILES)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            basename = os.path.basename(member.filename)
            if basename in required_set:
                target = os.path.join(data_dir, basename)
                with zf.open(member, "r") as src, open(target, "wb") as dst:
                    dst.write(src.read())

    still_missing = [f for f in REQUIRED_METADATA_FILES if not os.path.isfile(os.path.join(data_dir, f))]
    if still_missing:
        raise FileNotFoundError(
            f"Expected metadata files {still_missing} were not found inside {zip_path}."
        )
    print(f"[1/4] Extracted metadata files into {data_dir}.")


def collect_required_base_chains(data_dir: str) -> set:
    """Return all unique base chain IDs (stripping ``:k`` oversampling suffixes) from both CSVs."""
    chains = set()
    for fname in (
        "homomer_pdbids_hash_clusterid_labels_fullset.csv",
        "homomer_pdbids_hash_clusterid_labels_after_sampling.csv",
    ):
        csv_path = os.path.join(data_dir, fname)
        if not os.path.isfile(csv_path):
            continue
        with open(csv_path, "r", encoding="utf-8") as fin:
            reader = csv.DictReader(fin)
            for row in reader:
                cid = (row.get("CHAINID") or "").strip()
                if not cid or cid == "CHAINID":
                    continue
                chains.add(cid.split(":")[0])
    return chains


def load_existing_sequences_tsv(tsv_path: str) -> dict:
    seqs = {}
    if not os.path.isfile(tsv_path):
        return seqs
    with open(tsv_path, "r", encoding="utf-8") as fin:
        header = fin.readline()
        if not header:
            return seqs
        parts = header.rstrip("\r\n").split("\t")
        if len(parts) >= 2 and parts[0] not in ("BASE_CHAINID", "CHAINID", "PDBID"):
            seqs[parts[0].strip()] = parts[1].strip()
        for line in fin:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 2 and parts[0].strip() and parts[1].strip():
                seqs[parts[0].strip()] = parts[1].strip()
    return seqs


def extract_from_pdb_seqres(seqres_gz_path: str, needed_chains: set) -> dict:
    """Stream ``pdb_seqres.txt.gz`` and resolve exact + case-insensitive chain matches."""
    if not needed_chains:
        return {}

    exact_hits = {}
    lower_needed = {}
    for cid in needed_chains:
        lower_needed.setdefault(cid.lower(), []).append(cid)
    ci_hits = {}

    cur_id = None
    cur_chunks = []

    def _flush():
        if cur_id is None or not cur_chunks:
            return
        seq = re.sub(r"\s+", "", "".join(cur_chunks)).upper()
        if not seq:
            return
        if cur_id in needed_chains:
            exact_hits[cur_id] = seq
        else:
            key = cur_id.lower()
            if key in lower_needed:
                for target_cid in lower_needed[key]:
                    if target_cid not in exact_hits and target_cid not in ci_hits:
                        ci_hits[target_cid] = seq

    with gzip.open(seqres_gz_path, "rt", encoding="utf-8", errors="replace") as gz:
        for line in gz:
            if line.startswith(">"):
                _flush()
                cur_id = line[1:].split()[0]
                cur_chunks = []
            elif cur_id is not None:
                cur_chunks.append(line.strip())
        _flush()

    resolved = dict(ci_hits)
    resolved.update(exact_hits)
    return resolved


def parse_graphql_entries(entries: list, missing_by_pdb: dict) -> dict:
    """Resolve ``label_asym_id`` (``asym_id``) and ``auth_asym_id`` sequences from GraphQL JSON."""
    resolved = {}
    for entry in entries or []:
        if not entry:
            continue
        pdb_lower = (entry.get("rcsb_id") or "").lower()
        targets = missing_by_pdb.get(pdb_lower)
        if not targets:
            continue

        asym_map = {}
        auth_map = {}
        asym_lower = {}
        auth_lower = {}
        for pe in entry.get("polymer_entities") or []:
            seq = (pe.get("entity_poly") or {}).get("pdbx_seq_one_letter_code_can") or ""
            seq = re.sub(r"\s+", "", seq).upper()
            if not seq:
                continue
            for inst in pe.get("polymer_entity_instances") or []:
                ids = inst.get("rcsb_polymer_entity_instance_container_identifiers") or {}
                asym_id = ids.get("asym_id")
                auth_id = ids.get("auth_asym_id")
                if asym_id:
                    asym_map[asym_id] = seq
                    asym_lower.setdefault(asym_id.lower(), seq)
                if auth_id:
                    auth_map[auth_id] = seq
                    auth_lower.setdefault(auth_id.lower(), seq)

        for full_cid, chain_suffix in targets:
            seq = (
                asym_map.get(chain_suffix)
                or auth_map.get(chain_suffix)
                or asym_lower.get(chain_suffix.lower())
                or auth_lower.get(chain_suffix.lower())
            )
            if seq:
                resolved[full_cid] = seq
    return resolved


def _fetch_graphql_batch(pdb_ids_upper: list, retries: int = 3, timeout: int = 30) -> list:
    payload = json.dumps({"query": GRAPHQL_QUERY, "variables": {"ids": pdb_ids_upper}}).encode("utf-8")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                RCSB_GRAPHQL_URL,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "seq2symm-prepare-datasets/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return (data.get("data") or {}).get("entries") or []
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    print(f"Warning: RCSB GraphQL batch failed ({len(pdb_ids_upper)} PDBs): {last_err}")
    return []


def fetch_missing_via_graphql(missing_chains: set, batch_size: int = 200, workers: int = 8) -> dict:
    """Query RCSB GraphQL in batches to resolve mmCIF ``label_asym_id`` chains."""
    if not missing_chains:
        return {}
    missing_by_pdb = {}
    for cid in missing_chains:
        if "_" not in cid:
            continue
        pdb_id, chain_suffix = cid.split("_", 1)
        missing_by_pdb.setdefault(pdb_id.lower(), []).append((cid, chain_suffix))

    pdb_ids_upper = sorted({p.upper() for p in missing_by_pdb})
    batches = [pdb_ids_upper[i : i + batch_size] for i in range(0, len(pdb_ids_upper), batch_size)]

    resolved = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_fetch_graphql_batch, batch) for batch in batches]
        for fut in as_completed(futures):
            entries = fut.result()
            resolved.update(parse_graphql_entries(entries, missing_by_pdb))
    return resolved


def parse_mmcif_sequences(cif_bytes_gz: bytes, targets: list) -> dict:
    """Parse ``_entity_poly`` and ``_struct_asym`` from a gzipped mmCIF file."""
    with gzip.GzipFile(fileobj=io.BytesIO(cif_bytes_gz)) as gz:
        cif_dict = MMCIF2Dict(io.TextIOWrapper(gz, encoding="utf-8", errors="replace"))

    def _as_list(key):
        val = cif_dict.get(key)
        if val is None:
            return []
        return [val] if isinstance(val, str) else list(val)

    entity_ids = _as_list("_entity_poly.entity_id")
    entity_seqs = _as_list("_entity_poly.pdbx_seq_one_letter_code_can")
    entity_strands = _as_list("_entity_poly.pdbx_strand_id")

    seq_by_entity = {}
    auth_map = {}
    auth_lower = {}
    for idx, eid in enumerate(entity_ids):
        if idx >= len(entity_seqs):
            continue
        seq = re.sub(r"\s+", "", entity_seqs[idx]).upper()
        if not seq:
            continue
        seq_by_entity[eid] = seq
        if idx < len(entity_strands):
            for strand in entity_strands[idx].split(","):
                strand = strand.strip()
                if strand:
                    auth_map[strand] = seq
                    auth_lower.setdefault(strand.lower(), seq)

    asym_ids = _as_list("_struct_asym.id")
    asym_entities = _as_list("_struct_asym.entity_id")
    asym_map = {}
    asym_lower = {}
    for aid, eid in zip(asym_ids, asym_entities):
        seq = seq_by_entity.get(eid)
        if seq:
            asym_map[aid] = seq
            asym_lower.setdefault(aid.lower(), seq)

    resolved = {}
    for full_cid, chain_suffix in targets:
        seq = (
            asym_map.get(chain_suffix)
            or auth_map.get(chain_suffix)
            or asym_lower.get(chain_suffix.lower())
            or auth_lower.get(chain_suffix.lower())
        )
        if seq:
            resolved[full_cid] = seq
    return resolved


def _fetch_obsolete_pdb(pdb_lower: str, targets: list, timeout: int = 20) -> dict:
    if len(pdb_lower) < 3:
        return {}
    url = RCSB_OBSOLETE_MMCIF_TEMPLATE.format(mid=pdb_lower[1:3], pdb=pdb_lower)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "seq2symm-prepare-datasets/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        return parse_mmcif_sequences(raw, targets)
    except (urllib.error.URLError, OSError, ValueError):
        return {}


def fetch_missing_via_obsolete_mmcif(missing_chains: set, workers: int = 16) -> dict:
    """Fetch obsolete PDB structures from RCSB's obsolete mmCIF archive."""
    if not missing_chains:
        return {}
    missing_by_pdb = {}
    for cid in missing_chains:
        if "_" not in cid:
            continue
        pdb_id, chain_suffix = cid.split("_", 1)
        missing_by_pdb.setdefault(pdb_id.lower(), []).append((cid, chain_suffix))

    resolved = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [
            pool.submit(_fetch_obsolete_pdb, pdb_lower, targets)
            for pdb_lower, targets in sorted(missing_by_pdb.items())
        ]
        for fut in as_completed(futures):
            resolved.update(fut.result())
    return resolved


def write_sequences_tsv(seq_map: dict, tsv_path: str) -> None:
    tmp_path = tsv_path + ".part"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as fout:
        fout.write("BASE_CHAINID\tSEQUENCE\n")
        for cid in sorted(seq_map):
            fout.write(f"{cid}\t{seq_map[cid]}\n")
    os.replace(tmp_path, tsv_path)


def write_per_chain_fastas(seq_map: dict, data_dir: str, overwrite: bool = False) -> int:
    """Optionally materialize ``<data_dir>/fastas/<chainid[1:3]>/<chainid>.fasta`` files."""
    fastas_root = os.path.join(data_dir, "fastas")
    created_dirs = set()
    written = 0
    for cid, seq in seq_map.items():
        if len(cid) < 3:
            continue
        subdir = os.path.join(fastas_root, cid[1:3])
        if subdir not in created_dirs:
            os.makedirs(subdir, exist_ok=True)
            created_dirs.add(subdir)
        fasta_path = os.path.join(subdir, f"{cid}.fasta")
        if not overwrite and os.path.isfile(fasta_path) and os.path.getsize(fasta_path) > 0:
            continue
        with open(fasta_path, "w", encoding="utf-8", newline="\n") as fout:
            fout.write(f">{cid}\n{seq}\n")
        written += 1
    return written


def prepare_datasets(
    data_dir: str = "datasets",
    zenodo_record: str = DEFAULT_ZENODO_RECORD,
    workers: int = 16,
    skip_obsolete: bool = False,
    write_fastas: bool = False,
    overwrite: bool = False,
) -> dict:
    ensure_metadata_files(data_dir, zenodo_record=zenodo_record)
    all_chains = collect_required_base_chains(data_dir)
    tsv_path = os.path.join(data_dir, "pdb_chain_sequences.tsv")

    seq_map = {} if overwrite else load_existing_sequences_tsv(tsv_path)
    missing = all_chains - set(seq_map.keys())
    print(f"[2/4] Required unique chains: {len(all_chains)} (already resolved: {len(all_chains) - len(missing)}, missing: {len(missing)})")

    if missing:
        seqres_gz = os.path.join(data_dir, "pdb_seqres.txt.gz")
        if not os.path.isfile(seqres_gz):
            print(f"[2/4] Downloading {PDB_SEQRES_URL} ...")
            _download_file(PDB_SEQRES_URL, seqres_gz)
        else:
            print(f"[2/4] Using existing {seqres_gz} ...")

        seqres_hits = extract_from_pdb_seqres(seqres_gz, missing)
        seq_map.update(seqres_hits)
        missing = all_chains - set(seq_map.keys())
        print(f"[2/4] Resolved {len(seqres_hits)} chains from pdb_seqres.txt.gz (remaining: {len(missing)}).")

    if missing:
        print(f"[3/4] Querying RCSB GraphQL for {len(missing)} remaining chains (mmCIF label_asym_id mapping) ...")
        gql_hits = fetch_missing_via_graphql(missing, batch_size=200, workers=min(workers, 8))
        seq_map.update(gql_hits)
        missing = all_chains - set(seq_map.keys())
        print(f"[3/4] Resolved {len(gql_hits)} chains via RCSB GraphQL (remaining: {len(missing)}).")

    if missing and not skip_obsolete:
        print(f"[4/4] Fetching {len(missing)} obsolete-PDB chains from RCSB obsolete mmCIF archive ...")
        obs_hits = fetch_missing_via_obsolete_mmcif(missing, workers=workers)
        seq_map.update(obs_hits)
        missing = all_chains - set(seq_map.keys())
        print(f"[4/4] Resolved {len(obs_hits)} chains from obsolete mmCIFs (still missing: {len(missing)}).")
    else:
        print(f"[4/4] Skipping obsolete mmCIF fetch (remaining missing: {len(missing)}).")

    write_sequences_tsv(seq_map, tsv_path)
    print(f"Wrote {len(seq_map)} / {len(all_chains)} sequences to {tsv_path}.")

    if write_fastas:
        n_written = write_per_chain_fastas(seq_map, data_dir, overwrite=overwrite)
        print(f"Wrote {n_written} per-chain FASTA files under {os.path.join(data_dir, 'fastas')}.")

    if missing:
        sample = sorted(missing)[:10]
        print(
            f"Note: {len(missing)} chains could not be fetched from RCSB (sample: {sample}); "
            "src/data_loader.py will automatically skip them during training."
        )

    return {
        "total_chains": len(all_chains),
        "resolved_chains": len(all_chains) - len(missing),
        "missing_chains": len(missing),
        "tsv_path": tsv_path,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Download Seq2Symm dataset metadata from Zenodo and protein sequences from RCSB PDB."
    )
    parser.add_argument("--data_dir", type=str, default="datasets", help="Directory for dataset CSVs, splits, and sequences (default: datasets)")
    parser.add_argument("--zenodo_record", type=str, default=DEFAULT_ZENODO_RECORD, help=f"Zenodo record ID for datasets.zip (default: {DEFAULT_ZENODO_RECORD})")
    parser.add_argument("--workers", type=int, default=16, help="Parallel download threads for RCSB GraphQL / obsolete mmCIF requests (default: 16)")
    parser.add_argument("--skip_obsolete", action="store_true", help="Skip fetching obsolete PDB structures from RCSB's obsolete mmCIF archive")
    parser.add_argument("--write_fastas", action="store_true", help="Also write individual <data_dir>/fastas/<chainid[1:3]>/<chainid>.fasta files")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild pdb_chain_sequences.tsv (and FASTA files if --write_fastas) from scratch")
    args = parser.parse_args()

    prepare_datasets(
        data_dir=args.data_dir,
        zenodo_record=args.zenodo_record,
        workers=args.workers,
        skip_obsolete=args.skip_obsolete,
        write_fastas=args.write_fastas,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
