#!/usr/bin/env python3
"""Sequential, resumable Wav2Vec2 experiment runner for MRPL2 v1.1.

The training, splitting, CTC vocabulary, PER, and MDD-F1 logic is adapted from
mrp_mrpl2_cleanphn.ipynb. Configuration and run-state handling are separated
from the model code so each experiment is isolated and auditable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import subprocess
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

try:
    import yaml
except ImportError as exc:  # pragma: no cover - depends on server environment
    raise SystemExit("PyYAML is required: python -m pip install pyyaml") from exc


SUCCESS_FILE = "_SUCCESS.json"
STATUS_FILE = "status.json"
FINGERPRINT_FILE = "config_fingerprint.txt"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=json_default)
        handle.write("\n")
    tmp.replace(path)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("The configuration root must be a mapping")
    for key in ("runtime", "training", "datasets", "experiments"):
        if key not in config:
            raise ValueError(f"Missing top-level configuration section: {key}")
    return config


def resolve_path(value: str, config_dir: Path) -> Path:
    expanded = Path(os.path.expanduser(os.path.expandvars(str(value))))
    return expanded if expanded.is_absolute() else (config_dir / expanded).resolve()


def output_root(config: Dict[str, Any], config_path: Path) -> Path:
    return resolve_path(config["runtime"]["output_root"], config_path.parent)


def experiment_by_name(config: Dict[str, Any], name: str) -> Dict[str, Any]:
    matches = [item for item in config["experiments"] if item.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one experiment named {name!r}; found {len(matches)}")
    return matches[0]


def experiment_fingerprint(config: Dict[str, Any], name: str, config_path: Path) -> str:
    experiment = experiment_by_name(config, name)
    dataset_names = list(experiment.get("l1_datasets", [])) + [experiment["l2_dataset"]]
    relevant = {
        "runtime": config["runtime"],
        "training": config["training"],
        "datasets": {dataset: config["datasets"][dataset] for dataset in dataset_names},
        "experiment": experiment,
        "config_dir": str(config_path.parent.resolve()),
    }
    canonical = json.dumps(relevant, sort_keys=True, separators=(",", ":"), default=json_default)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def selected_experiments(config: Dict[str, Any], requested: Optional[Sequence[str]]) -> List[str]:
    available = [item["name"] for item in config["experiments"]]
    if requested:
        unknown = sorted(set(requested) - set(available))
        if unknown:
            raise ValueError(f"Unknown experiment(s): {', '.join(unknown)}")
        return list(requested)
    return [item["name"] for item in config["experiments"] if item.get("enabled", True)]


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run_queue(args: argparse.Namespace, config: Dict[str, Any], config_path: Path) -> int:
    names = selected_experiments(config, args.experiments)
    if not names:
        print("No enabled experiments selected")
        return 0

    root = output_root(config, config_path)
    root.mkdir(parents=True, exist_ok=True)
    continue_on_error = bool(config["runtime"].get("continue_on_error", True))
    queue_results: List[Dict[str, Any]] = []

    print(f"Experiment queue ({len(names)}): {', '.join(names)}", flush=True)
    for index, name in enumerate(names, start=1):
        run_dir = root / name
        run_dir.mkdir(parents=True, exist_ok=True)
        fingerprint = experiment_fingerprint(config, name, config_path)
        success_path = run_dir / SUCCESS_FILE
        fingerprint_path = run_dir / FINGERPRINT_FILE

        if success_path.is_file():
            success = read_json(success_path)
            if success.get("config_fingerprint") != fingerprint:
                raise RuntimeError(
                    f"{name}: completed output exists but its configuration changed. "
                    "Use a new runtime.output_root; the runner will not overwrite it."
                )
            required_outputs = [
                run_dir / "results.json",
                run_dir / "vocab.json",
                run_dir / "model_export" / "config.json",
                run_dir / f"{name}_best_model.zip",
            ]
            missing_outputs = [str(path) for path in required_outputs if not path.exists()]
            if not missing_outputs:
                print(f"[{index}/{len(names)}] {name}: already complete; skipping", flush=True)
                queue_results.append({"name": name, "state": "skipped_complete", "returncode": 0})
                continue
            print(
                f"[{index}/{len(names)}] {name}: success marker is incomplete; "
                f"recovering missing outputs: {missing_outputs}",
                flush=True,
            )

        if fingerprint_path.is_file():
            previous = fingerprint_path.read_text(encoding="utf-8").strip()
            if previous != fingerprint:
                raise RuntimeError(
                    f"{name}: incomplete output was created with a different configuration. "
                    "Use a new runtime.output_root rather than mixing attempts."
                )

        if args.dry_run:
            print(f"[{index}/{len(names)}] {name}: pending (dry run)", flush=True)
            queue_results.append({"name": name, "state": "pending", "returncode": 0})
            continue

        if args.no_resume and any(run_dir.iterdir()):
            raise RuntimeError(
                f"{name}: --no-resume cannot use a non-empty run directory. "
                "Choose a new runtime.output_root."
            )

        print(f"[{index}/{len(names)}] {name}: starting", flush=True)
        log_path = run_dir / "console.log"
        command = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--config",
            str(config_path),
            "--run-one",
            name,
        ]
        if args.no_resume:
            command.append("--no-resume")

        with log_path.open("a", encoding="utf-8", buffering=1) as log:
            log.write(f"\n===== {utc_now()} | {' '.join(command)} =====\n")
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
            returncode = process.wait()

        state = "completed" if returncode == 0 else "failed"
        queue_results.append({"name": name, "state": state, "returncode": returncode})
        print(f"[{index}/{len(names)}] {name}: {state}; log={log_path}", flush=True)
        if returncode != 0 and not continue_on_error:
            break

    summary = {
        "updated_at": utc_now(),
        "config": str(config_path),
        "results": queue_results,
    }
    atomic_json(root / "queue_summary.json", summary)
    return 1 if any(item["returncode"] != 0 for item in queue_results) else 0


def clean_phone_string(value: Any) -> str:
    if value is None:
        return ""
    try:
        import pandas as pd

        if pd.isna(value):
            return ""
    except (ImportError, TypeError, ValueError):
        pass
    return " ".join(str(value).strip().split())


def speaker_from_utterance(utterance_id: str, dataset_config: Dict[str, Any]) -> str:
    separator = str(dataset_config.get("speaker_separator", "_"))
    field = int(dataset_config.get("speaker_field", 0))
    parts = utterance_id.split(separator)
    if field >= len(parts) or field < -len(parts):
        raise ValueError(f"Cannot derive speaker from utterance {utterance_id!r}")
    return parts[field]


def read_phone_txt(path: Path, label_col: str, dataset_config: Dict[str, Any]):
    import pandas as pd

    if not path.is_file():
        raise FileNotFoundError(f"Phone file not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"Malformed line {line_no} in {path}: {line!r}")
            utterance_id, phones = parts
            rows.append(
                {
                    "utterance_id": utterance_id,
                    "speaker_id": speaker_from_utterance(utterance_id, dataset_config),
                    label_col: clean_phone_string(phones),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"No label rows found in {path}")
    duplicates = frame["utterance_id"].duplicated(keep=False)
    if duplicates.any():
        examples = frame.loc[duplicates, "utterance_id"].head(10).tolist()
        raise ValueError(f"Duplicate utterance IDs in {path}: {examples}")
    return frame


def build_audio_index(root: Path, extensions: Iterable[str]):
    extensions = {str(ext).lower() for ext in extensions}
    files = [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in extensions]
    by_stem: Dict[str, List[Path]] = {}
    for path in files:
        by_stem.setdefault(path.stem, []).append(path)
    print(f"Indexed {len(files):,} audio files under {root}")
    return by_stem


def resolve_audio_for_utterance(
    root: Path,
    utterance_id: str,
    speaker_id: str,
    by_stem: Dict[str, List[Path]],
    audio_dirs: Sequence[str],
    extensions: Sequence[str],
) -> str:
    separator = "_"
    utterance_without_speaker = utterance_id.split(separator, 1)[1] if separator in utterance_id else utterance_id
    stems = [utterance_id, utterance_without_speaker]
    for audio_dir in audio_dirs:
        for stem in stems:
            for extension in extensions:
                path = root / speaker_id / audio_dir / f"{stem}{extension}"
                if path.is_file():
                    return str(path.resolve())

    for stem in stems:
        matches = by_stem.get(stem, [])
        if len(matches) == 1:
            return str(matches[0].resolve())
        speaker_matches = [path for path in matches if speaker_id in path.parts]
        if len(speaker_matches) == 1:
            return str(speaker_matches[0].resolve())
        preferred = [
            path
            for path in speaker_matches
            if any(part.lower() in {"audio16k", "audio16", "wav16"} for part in path.parts)
        ]
        if len(preferred) == 1:
            return str(preferred[0].resolve())
    return ""


def normalize_manifest(frame, kind: str, name: str):
    required = ["utterance_id", "speaker_id", "audio_path"]
    required += ["phones"] if kind == "native" else ["expected_phones", "ground_truth_phones"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} manifest is missing columns: {missing}")
    frame = frame.copy()
    for column in required:
        frame[column] = frame[column].fillna("").astype(str)
    if frame["utterance_id"].duplicated().any():
        raise ValueError(f"{name} manifest contains duplicate utterance IDs")
    return frame[required]


def load_or_build_dataset_manifest(
    name: str,
    dataset_config: Dict[str, Any],
    config_dir: Path,
    run_manifest_dir: Path,
    rebuild: bool,
):
    import pandas as pd

    kind = dataset_config["kind"]
    if kind not in {"native", "learner"}:
        raise ValueError(f"{name}: kind must be 'native' or 'learner'")

    configured_manifest = dataset_config.get("manifest")
    if configured_manifest and not rebuild:
        manifest_path = resolve_path(configured_manifest, config_dir)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"{name}: manifest not found: {manifest_path}")
        frame = pd.read_csv(manifest_path)
        if "audio_path" in frame.columns:
            frame["audio_path"] = frame["audio_path"].map(
                lambda value: str(
                    Path(value).expanduser()
                    if Path(value).expanduser().is_absolute()
                    else (manifest_path.parent / Path(value).expanduser()).resolve()
                )
            )
    else:
        root = resolve_path(dataset_config["root"], config_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"{name}: dataset root not found: {root}")
        extensions = dataset_config.get("audio_extensions", [".wav", ".flac", ".mp3", ".m4a"])
        audio_dirs = dataset_config.get(
            "audio_dirs", ["Audio16k", "Audio16", "Audio", "audio16k", "audio", "wav16", "wav"]
        )
        by_stem = build_audio_index(root, extensions)
        phone_files = dataset_config.get("phone_files", {})
        if kind == "native":
            labels = read_phone_txt(resolve_path(phone_files["phones"], config_dir), "phones", dataset_config)
            frame = labels
        else:
            expected = read_phone_txt(
                resolve_path(phone_files["expected"], config_dir), "expected_phones", dataset_config
            )
            ground_truth = read_phone_txt(
                resolve_path(phone_files["ground_truth"], config_dir), "ground_truth_phones", dataset_config
            )
            expected_ids = set(expected["utterance_id"])
            ground_truth_ids = set(ground_truth["utterance_id"])
            if expected_ids != ground_truth_ids:
                raise ValueError(
                    f"{name}: expected and ground-truth files have different utterance IDs "
                    f"(expected_only={len(expected_ids - ground_truth_ids)}, "
                    f"ground_truth_only={len(ground_truth_ids - expected_ids)})"
                )
            frame = expected.merge(
                ground_truth[["utterance_id", "ground_truth_phones"]], on="utterance_id", how="inner"
            )
        frame["audio_path"] = frame.apply(
            lambda row: resolve_audio_for_utterance(
                root,
                row["utterance_id"],
                row["speaker_id"],
                by_stem,
                audio_dirs,
                extensions,
            ),
            axis=1,
        )

    frame = normalize_manifest(frame, kind, name)
    exists = frame["audio_path"].map(lambda value: Path(value).is_file())
    missing_count = int((~exists).sum())
    if missing_count:
        examples = frame.loc[~exists, ["utterance_id", "audio_path"]].head(10).to_dict("records")
        if not dataset_config.get("allow_missing_audio", False):
            raise FileNotFoundError(f"{name}: {missing_count} audio files unresolved/missing; examples={examples}")
        print(f"{name}: dropping {missing_count:,} rows with missing audio")
        frame = frame.loc[exists].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"{name}: manifest has no usable rows")

    frame["source_dataset"] = name
    saved_path = run_manifest_dir / f"source_{name}.csv"
    frame.to_csv(saved_path, index=False)
    print(f"Saved manifest: {saved_path} ({len(frame):,} rows)")
    return frame


def split_l1(frame, dev_fraction: float, seed: int):
    frame = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_dev = int(len(frame) * dev_fraction) if len(frame) > 1 else 0
    return frame.iloc[n_dev:].reset_index(drop=True), frame.iloc[:n_dev].reset_index(drop=True)


def require_known_speakers(label: str, requested: Sequence[str], available: Sequence[str]) -> List[str]:
    requested_set = set(str(value) for value in requested)
    available_set = set(str(value) for value in available)
    missing = sorted(requested_set - available_set)
    if missing:
        raise ValueError(f"{label} contains speakers absent from the manifest: {missing}")
    return sorted(requested_set)


def split_l2_by_speaker(frame, split_config: Dict[str, Any], seed: int):
    all_speakers = sorted(frame["speaker_id"].unique().tolist())
    mode = split_config.get("mode", "explicit")
    rng = random.Random(seed)

    if mode == "explicit":
        test_speakers = require_known_speakers("test_speakers", split_config.get("test_speakers", []), all_speakers)
        valid_speakers = require_known_speakers(
            "validation_speakers", split_config.get("validation_speakers", []), all_speakers
        )
        if not test_speakers or not valid_speakers:
            raise ValueError("Explicit learner split requires non-empty validation_speakers and test_speakers")
    elif mode == "ratio":
        test_fraction = float(split_config["test_speaker_fraction"])
        valid_fraction = float(split_config["validation_speaker_fraction"])
        if not (0 < test_fraction < 1 and 0 < valid_fraction < 1 and test_fraction + valid_fraction < 1):
            raise ValueError("Learner split fractions must be > 0 and sum to < 1")
        n_test = max(1, int(round(len(all_speakers) * test_fraction)))
        test_speakers = sorted(rng.sample(all_speakers, n_test))
        remaining = sorted(set(all_speakers) - set(test_speakers))
        n_valid = max(1, int(round(len(all_speakers) * valid_fraction)))
        n_valid = min(n_valid, len(remaining) - 1)
        valid_speakers = sorted(rng.sample(remaining, n_valid))
    else:
        raise ValueError(f"Unknown learner split mode: {mode!r}")

    overlap = sorted(set(valid_speakers) & set(test_speakers))
    if overlap:
        raise ValueError(f"Learner validation/test speaker overlap: {overlap}")

    test = frame[frame["speaker_id"].isin(test_speakers)].reset_index(drop=True)
    valid = frame[frame["speaker_id"].isin(valid_speakers)].reset_index(drop=True)
    train = frame[~frame["speaker_id"].isin(set(test_speakers) | set(valid_speakers))].reset_index(drop=True)
    if train.empty or valid.empty or test.empty:
        raise ValueError(
            f"Learner split produced an empty partition: train={len(train)}, valid={len(valid)}, test={len(test)}"
        )
    return train, valid, test, valid_speakers, test_speakers


def print_split_stats(name: str, frame) -> None:
    print(f"{name}: {len(frame):,} rows | speakers: {frame['speaker_id'].nunique():,}")


def build_vocab_from_labels(labels: Sequence[str]) -> Dict[str, int]:
    phone_set = sorted({phone for sequence in labels for phone in sequence.split()})
    if not phone_set:
        raise ValueError("Cannot build a vocabulary from empty labels")
    vocab = {phone: index for index, phone in enumerate(phone_set)}
    vocab["|"] = len(vocab)
    vocab["[UNK]"] = len(vocab)
    vocab["[PAD]"] = len(vocab)
    return vocab


def normalize_decoded_phone_seq(text: str) -> List[str]:
    text = str(text).replace("[PAD]", " ").replace("[UNK]", " ")
    text = " ".join(text.strip().split())
    return text.split() if text else []


def edit_distance(reference: List[str], hypothesis: List[str]) -> int:
    m, n = len(reference), len(hypothesis)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]


def align(reference: List[str], hypothesis: List[str]):
    """Return aligned reference, aligned hypothesis, and C/S/D/I operations."""
    n, m = len(reference), len(hypothesis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    backtrace = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0], backtrace[i][0] = i, "D"
    for j in range(1, m + 1):
        dp[0][j], backtrace[0][j] = j, "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                substitution = (dp[i - 1][j - 1], "C")
            else:
                substitution = (dp[i - 1][j - 1] + 1, "S")
            deletion = (dp[i - 1][j] + 1, "D")
            insertion = (dp[i][j - 1] + 1, "I")
            dp[i][j], backtrace[i][j] = min(substitution, deletion, insertion, key=lambda item: item[0])

    i, j = n, m
    aligned_reference, aligned_hypothesis, operations = [], [], []
    while i > 0 or j > 0:
        operation = backtrace[i][j]
        if operation in ("C", "S"):
            aligned_reference.append(reference[i - 1])
            aligned_hypothesis.append(hypothesis[j - 1])
            operations.append(operation)
            i, j = i - 1, j - 1
        elif operation == "D":
            aligned_reference.append(reference[i - 1])
            aligned_hypothesis.append("<eps>")
            operations.append("D")
            i -= 1
        elif operation == "I":
            aligned_reference.append("<eps>")
            aligned_hypothesis.append(hypothesis[j - 1])
            operations.append("I")
            j -= 1
        else:
            break
    return aligned_reference[::-1], aligned_hypothesis[::-1], operations[::-1]


def compute_mdd_detection_counts(expected_seqs, ground_truth_seqs, hypothesis_seqs):
    true_positive = false_positive = false_negative = true_negative = 0
    for expected, ground_truth, hypothesis in zip(expected_seqs, ground_truth_seqs, hypothesis_seqs):
        expected_gt_ref, _, expected_gt_ops = align(expected, ground_truth)
        expected_hyp_ref, _, expected_hyp_ops = align(expected, hypothesis)
        i = j = 0
        while i < len(expected_gt_ops) and j < len(expected_hyp_ops):
            if expected_gt_ref[i] == "<eps>":
                i += 1
                continue
            if expected_hyp_ref[j] == "<eps>":
                j += 1
                continue
            if expected_gt_ref[i] != expected_hyp_ref[j]:
                j += 1
                continue
            ground_truth_error = expected_gt_ops[i] != "C"
            system_error = expected_hyp_ops[j] != "C"
            if ground_truth_error and system_error:
                true_positive += 1
            elif ground_truth_error:
                false_negative += 1
            elif system_error:
                false_positive += 1
            else:
                true_negative += 1
            i, j = i + 1, j + 1
    return true_positive, false_positive, false_negative, true_negative


class MetricsComputer:
    def __init__(self, processor, expected_sequences: Sequence[Sequence[str]]):
        self.processor = processor
        self.expected_sequences = list(expected_sequences)

    def set_expected(self, expected_sequences: Sequence[Sequence[str]]) -> None:
        self.expected_sequences = list(expected_sequences)

    def __call__(self, prediction):
        import numpy as np

        prediction_ids = np.argmax(prediction.predictions, axis=-1)
        label_ids = prediction.label_ids.copy()
        label_ids[label_ids == -100] = self.processor.tokenizer.pad_token_id
        prediction_texts = self.processor.batch_decode(prediction_ids, group_tokens=True)
        reference_texts = self.processor.batch_decode(label_ids, group_tokens=False)
        hypothesis_seqs = [normalize_decoded_phone_seq(text) for text in prediction_texts]
        ground_truth_seqs = [normalize_decoded_phone_seq(text) for text in reference_texts]
        distances = [edit_distance(ref, hyp) for ref, hyp in zip(ground_truth_seqs, hypothesis_seqs)]
        denominator = sum(len(ref) for ref in ground_truth_seqs)
        per = float(sum(distances) / denominator) if denominator else 0.0
        expected_seqs = self.expected_sequences[: len(ground_truth_seqs)]
        tp, fp, fn, tn = compute_mdd_detection_counts(expected_seqs, ground_truth_seqs, hypothesis_seqs)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        total = tp + fp + fn + tn
        return {
            "per": per,
            "mdd_f1": float(f1),
            "mdd_precision": float(precision),
            "mdd_recall": float(recall),
            "mdd_accuracy": float((tp + tn) / total) if total else 0.0,
            "mdd_tp": tp,
            "mdd_fp": fp,
            "mdd_fn": fn,
            "mdd_tn": tn,
        }


def expected_sequences(frame) -> List[List[str]]:
    values = frame["expected_phones"].where(frame["expected_phones"].str.len() > 0, frame["target_phones"])
    return [normalize_decoded_phone_seq(value) for value in values.tolist()]


def make_hf_dataset(frame, Dataset):
    columns = [
        "audio_path",
        "speaker_id",
        "domain",
        "target_phones",
        "expected_phones",
        "ground_truth_phones",
        "source_dataset",
    ]
    work = frame.copy()
    for column in columns:
        if column not in work:
            work[column] = ""
        work[column] = work[column].fillna("").astype(str)
    return Dataset.from_dict({column: work[column].tolist() for column in columns})


@dataclass
class DataCollatorCTCWithPadding:
    processor: Any
    padding: Union[bool, str] = True

    def __call__(self, features):
        input_features = [{"input_values": feature["input_values"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        batch = self.processor.pad(input_features, padding=self.padding, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, padding=self.padding, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch


def latest_checkpoint(run_dir: Path) -> Optional[str]:
    candidates = []
    for path in run_dir.glob("checkpoint-*"):
        if path.is_dir():
            try:
                candidates.append((int(path.name.rsplit("-", 1)[1]), path))
            except ValueError:
                continue
    return str(max(candidates)[1]) if candidates else None


def archive_existing(path: Path) -> None:
    if not path.exists():
        return
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    destination = path.with_name(f"{path.name}.previous-{stamp}")
    counter = 1
    while destination.exists():
        destination = path.with_name(f"{path.name}.previous-{stamp}-{counter}")
        counter += 1
    path.replace(destination)


def save_log_history(history: Sequence[Dict[str, Any]], run_dir: Path) -> None:
    atomic_json(run_dir / "log_history.json", list(history))
    columns = sorted({key for item in history for key in item})
    with (run_dir / "log_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(history)


def make_training_arguments(
    TrainingArguments,
    run_dir: Path,
    training: Dict[str, Any],
    seed: int,
    train_size: int,
):
    """Build TrainingArguments across Transformers API variants.

    Some server builds expose warmup_steps but not warmup_ratio. In that case,
    calculate the equivalent number of single-GPU optimiser-update steps.
    """
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    accepts_extra = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )

    train_batch_size = int(training.get("per_device_train_batch_size", 8))
    gradient_accumulation = int(training.get("gradient_accumulation_steps", 4))
    epochs = float(training.get("num_train_epochs", 30))
    warmup_ratio = float(training.get("warmup_ratio", 0.1))
    if not 0.0 <= warmup_ratio <= 1.0:
        raise ValueError(f"warmup_ratio must be between 0 and 1; received {warmup_ratio}")

    if "eval_strategy" in parameters or accepts_extra:
        evaluation_key = "eval_strategy"
    elif "evaluation_strategy" in parameters:
        evaluation_key = "evaluation_strategy"
    else:
        raise RuntimeError("This Transformers TrainingArguments has no evaluation-strategy parameter")

    kwargs = {
        "output_dir": str(run_dir),
        "per_device_train_batch_size": train_batch_size,
        "per_device_eval_batch_size": int(training.get("per_device_eval_batch_size", 8)),
        "gradient_accumulation_steps": gradient_accumulation,
        evaluation_key: "epoch",
        "save_strategy": "epoch",
        "logging_strategy": "steps",
        "logging_steps": int(training.get("logging_steps", 20)),
        "num_train_epochs": epochs,
        "fp16": bool(training.get("fp16", True)),
        "bf16": bool(training.get("bf16", False)),
        "gradient_checkpointing": bool(training.get("gradient_checkpointing", False)),
        "learning_rate": float(training.get("learning_rate", 3e-5)),
        "save_total_limit": int(training.get("save_total_limit", 5)),
        "load_best_model_at_end": True,
        "metric_for_best_model": "mdd_f1",
        "greater_is_better": True,
        "report_to": "none",
        "remove_unused_columns": False,
        "disable_tqdm": False,
        "seed": seed,
        "data_seed": seed,
    }

    if "warmup_ratio" in parameters or accepts_extra:
        kwargs["warmup_ratio"] = warmup_ratio
    elif "warmup_steps" in parameters:
        batches_per_epoch = max(1, math.ceil(train_size / train_batch_size))
        updates_per_epoch = max(1, math.ceil(batches_per_epoch / gradient_accumulation))
        total_update_steps = max(1, math.ceil(epochs * updates_per_epoch))
        warmup_steps = math.ceil(warmup_ratio * total_update_steps)
        kwargs["warmup_steps"] = warmup_steps
        print(
            "TrainingArguments does not support warmup_ratio; "
            f"using warmup_steps={warmup_steps} "
            f"({warmup_ratio:.3f} of approximately {total_update_steps} optimiser updates)."
        )
    else:
        raise RuntimeError("This Transformers TrainingArguments supports neither warmup_ratio nor warmup_steps")

    if not accepts_extra:
        unsupported = sorted(set(kwargs) - set(parameters))
        if unsupported:
            raise RuntimeError(
                "This Transformers TrainingArguments does not support required options: "
                + ", ".join(unsupported)
            )
    return TrainingArguments(**kwargs)


def run_one(
    name: str,
    config: Dict[str, Any],
    config_path: Path,
    allow_resume: bool,
) -> int:
    runtime = config["runtime"]
    training = config["training"]
    experiment = experiment_by_name(config, name)
    run_dir = output_root(config, config_path) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir = run_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = experiment_fingerprint(config, name, config_path)
    fingerprint_path = run_dir / FINGERPRINT_FILE
    if fingerprint_path.is_file() and fingerprint_path.read_text(encoding="utf-8").strip() != fingerprint:
        raise RuntimeError("Configuration fingerprint mismatch; refusing unsafe resume")
    fingerprint_path.write_text(fingerprint + "\n", encoding="utf-8")

    with (run_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    atomic_json(run_dir / "resolved_experiment.json", {
        "fingerprint": fingerprint,
        "experiment": experiment,
        "training": training,
        "datasets": {
            dataset_name: config["datasets"][dataset_name]
            for dataset_name in list(experiment["l1_datasets"]) + [experiment["l2_dataset"]]
        },
    })
    atomic_json(run_dir / STATUS_FILE, {
        "name": name,
        "state": "running",
        "started_at": utc_now(),
        "config_fingerprint": fingerprint,
    })

    gpu = str(runtime.get("gpu", "0"))
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    cache_root = resolve_path(runtime.get("cache_root", "./hf_cache"), config_path.parent)
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HF_HUB_CACHE"] = str(cache_root / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(cache_root / "datasets")
    os.environ["TRANSFORMERS_CACHE"] = str(cache_root / "transformers")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import librosa
    import numpy as np
    import pandas as pd
    import soundfile as sf
    import torch
    from datasets import Dataset, DatasetDict
    from transformers import (
        Trainer,
        TrainerCallback,
        TrainingArguments,
        Wav2Vec2CTCTokenizer,
        Wav2Vec2FeatureExtractor,
        Wav2Vec2ForCTC,
        Wav2Vec2Processor,
        set_seed,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is not available after selecting CUDA_VISIBLE_DEVICES={gpu}")
    print(f"Using GPU: {torch.cuda.get_device_name(0)} (CUDA_VISIBLE_DEVICES={gpu})")
    seed = int(training.get("seed", 42))
    set_seed(seed)

    rebuild_manifests = bool(runtime.get("rebuild_manifests", False))
    l1_frames = []
    for dataset_name in experiment["l1_datasets"]:
        frame = load_or_build_dataset_manifest(
            dataset_name,
            config["datasets"][dataset_name],
            config_path.parent,
            manifest_dir,
            rebuild_manifests,
        )
        frame["target_phones"] = frame["phones"].map(clean_phone_string)
        frame["expected_phones"] = frame["target_phones"]
        frame["ground_truth_phones"] = frame["target_phones"]
        frame["domain"] = "L1"
        l1_frames.append(frame)
    l1 = pd.concat(l1_frames, ignore_index=True)
    l1 = l1[l1["target_phones"].str.len() > 0].reset_index(drop=True)

    l2_name = experiment["l2_dataset"]
    l2_config = config["datasets"][l2_name]
    l2 = load_or_build_dataset_manifest(
        l2_name, l2_config, config_path.parent, manifest_dir, rebuild_manifests
    )
    l2["target_phones"] = l2["ground_truth_phones"].map(clean_phone_string)
    l2["domain"] = "L2"
    l2 = l2[l2["target_phones"].str.len() > 0].reset_index(drop=True)

    l1.to_csv(manifest_dir / "l1_combined.csv", index=False)
    l2.to_csv(manifest_dir / "l2.csv", index=False)
    l1_train, l1_valid = split_l1(l1, float(training.get("l1_dev_fraction", 0.0)), seed)
    l2_train, l2_valid, l2_test, valid_speakers, test_speakers = split_l2_by_speaker(
        l2, l2_config["split"], seed
    )
    train_frame = pd.concat([l1_train, l2_train], ignore_index=True)
    valid_frame = pd.concat([l1_valid, l2_valid], ignore_index=True)
    test_frame = l2_test.copy()
    for split_name, frame in (("train", train_frame), ("validation", valid_frame), ("test", test_frame)):
        frame.to_csv(manifest_dir / f"{split_name}.csv", index=False)
        print_split_stats(split_name.title(), frame)
    atomic_json(manifest_dir / "split_summary.json", {
        "seed": seed,
        "l2_validation_speakers": valid_speakers,
        "l2_test_speakers": test_speakers,
        "rows": {"train": len(train_frame), "validation": len(valid_frame), "test": len(test_frame)},
        "domains": {
            "train": train_frame["domain"].value_counts().to_dict(),
            "validation": valid_frame["domain"].value_counts().to_dict(),
            "test": test_frame["domain"].value_counts().to_dict(),
        },
    })

    vocab = build_vocab_from_labels(
        train_frame["target_phones"].tolist() + valid_frame["target_phones"].tolist()
    )
    vocab_path = run_dir / "vocab.json"
    atomic_json(vocab_path, vocab)
    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_path), unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|"
    )
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=16000,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=True,
    )
    processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)

    dataset = DatasetDict({
        "train": make_hf_dataset(train_frame, Dataset),
        "validation": make_hf_dataset(valid_frame, Dataset),
        "test": make_hf_dataset(test_frame, Dataset),
    })

    def load_audio_16k(path: str):
        array, sample_rate = sf.read(path)
        if array.ndim > 1:
            array = array.mean(axis=1)
        array = array.astype(np.float32)
        if sample_rate != 16000:
            array = librosa.resample(array, orig_sr=sample_rate, target_sr=16000)
            sample_rate = 16000
        return array, sample_rate

    def prepare_example(batch):
        array, sample_rate = load_audio_16k(batch["audio_path"])
        batch["input_values"] = processor(audio=array, sampling_rate=sample_rate).input_values[0]
        ctc_text = "|".join(batch["target_phones"].split())
        batch["labels"] = processor(text=ctc_text).input_ids
        return batch

    dataset = dataset.map(
        prepare_example,
        remove_columns=dataset["train"].column_names,
        num_proc=int(runtime.get("dataset_num_proc", 1)),
        load_from_cache_file=bool(runtime.get("use_dataset_cache", True)),
        desc=f"Preparing {name} audio",
    )
    data_collator = DataCollatorCTCWithPadding(processor=processor, padding=True)
    metrics_computer = MetricsComputer(processor, expected_sequences(valid_frame))

    model = Wav2Vec2ForCTC.from_pretrained(
        training["model_checkpoint"],
        vocab_size=len(processor.tokenizer),
        pad_token_id=processor.tokenizer.pad_token_id,
        ctc_loss_reduction="mean",
        attention_dropout=float(training.get("attention_dropout", 0.1)),
        hidden_dropout=float(training.get("hidden_dropout", 0.1)),
        feat_proj_dropout=float(training.get("feat_proj_dropout", 0.1)),
        mask_time_prob=float(training.get("mask_time_prob", 0.075)),
        layerdrop=float(training.get("layerdrop", 0.1)),
        ignore_mismatched_sizes=True,
    )
    if training.get("freeze_feature_encoder", False):
        model.freeze_feature_encoder()
    model.config.ctc_zero_infinity = True

    training_arguments = make_training_arguments(
        TrainingArguments=TrainingArguments,
        run_dir=run_dir,
        training=training,
        seed=seed,
        train_size=len(dataset["train"]),
    )

    log_jsonl = run_dir / "training_log.jsonl"

    class DurableLogCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                record = {"timestamp": utc_now(), "step": state.global_step, **logs}
                with log_jsonl.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, default=json_default) + "\n")

    trainer = Trainer(
        model=model,
        data_collator=data_collator,
        args=training_arguments,
        compute_metrics=metrics_computer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        callbacks=[DurableLogCallback()],
    )

    checkpoint = latest_checkpoint(run_dir) if allow_resume else None
    if checkpoint:
        print(f"Resuming from checkpoint: {checkpoint}")
    elif not allow_resume and any(run_dir.glob("checkpoint-*")):
        raise RuntimeError("Checkpoints exist but --no-resume was supplied; use a new output root")
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    validation_metrics = trainer.evaluate(dataset["validation"], metric_key_prefix="validation")
    metrics_computer.set_expected(expected_sequences(test_frame))
    test_output = trainer.predict(dataset["test"], metric_key_prefix="test")
    test_metrics = test_output.metrics
    save_log_history(trainer.state.log_history, run_dir)

    export_dir = run_dir / "model_export"
    archive_existing(export_dir)
    export_tmp = run_dir / "model_export.incomplete"
    if export_tmp.exists():
        archive_existing(export_tmp)
    export_tmp.mkdir(parents=True)
    trainer.save_model(str(export_tmp))
    processor.save_pretrained(str(export_tmp))
    export_tmp.replace(export_dir)

    zip_path = run_dir / f"{name}_best_model.zip"
    archive_existing(zip_path)
    shutil.make_archive(str(zip_path.with_suffix("")), "zip", root_dir=str(export_dir))
    results = {
        "experiment": name,
        "completed_at": utc_now(),
        "config_fingerprint": fingerprint,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_metric": trainer.state.best_metric,
        "train_metrics": train_result.metrics,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "split_rows": {"train": len(train_frame), "validation": len(valid_frame), "test": len(test_frame)},
        "model_export": str(export_dir),
        "model_zip": str(zip_path),
    }
    atomic_json(run_dir / "results.json", results)
    atomic_json(run_dir / STATUS_FILE, {"name": name, "state": "completed", **results})
    atomic_json(run_dir / SUCCESS_FILE, results)
    print(f"Completed {name}; best checkpoint={trainer.state.best_model_checkpoint}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML experiment configuration")
    parser.add_argument("--experiments", nargs="+", help="Run only these experiments, in the given order")
    parser.add_argument("--dry-run", action="store_true", help="Show queue/skip decisions without training")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume an incomplete matching run")
    parser.add_argument("--run-one", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    config = load_config(config_path)
    try:
        if args.run_one:
            return run_one(args.run_one, config, config_path, allow_resume=not args.no_resume)
        return run_queue(args, config, config_path)
    except Exception as exc:
        if args.run_one:
            run_dir = output_root(config, config_path) / args.run_one
            prior_status = read_json(run_dir / STATUS_FILE) if (run_dir / STATUS_FILE).is_file() else {}
            atomic_json(run_dir / STATUS_FILE, {
                **prior_status,
                "name": args.run_one,
                "state": "failed",
                "failed_at": utc_now(),
                "error": f"{type(exc).__name__}: {exc}",
            })
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
