"""Shared helpers for the lane scripts: configs, image lists, resumable JSONL logs."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
POLAR = ("positive", "paraphrase", "negative")
DEFAULT_SAMPLE = ROOT / "data" / "openi" / "sample_n200_gate20_seed0.csv"
BLANK_SIZE = (1024, 1024)  # the processor resizes anyway; a fixed size keeps blanks identical


# ---------------------------------------------------------------- configs

def load_yaml(rel: str) -> dict:
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


def model_config(key: str) -> dict:
    cfgs = load_yaml("configs/models.yaml")
    if key not in cfgs:
        sys.exit(f"Unknown model '{key}'; configs/models.yaml has {list(cfgs)}")
    return cfgs[key]


def findings_config() -> dict:
    return load_yaml("configs/findings.yaml")


def question_text(fcfg: dict, finding: str, form: str) -> str:
    """Question-lane question for one finding and polar form."""
    f = fcfg["findings"][finding]
    if "questions" in f:
        return f["questions"][form]
    return fcfg["forms"][form].format(phrase=f["phrase"])


def reading_text(fcfg: dict, finding: str, form: str, report: str) -> str | None:
    """Report-reading question, or None for findings without a phrase (No Finding)."""
    f = fcfg["findings"][finding]
    if "phrase" not in f:
        return None
    return fcfg["reading_forms"][form].format(report=report, phrase=f["phrase"])


def output_dir(model_key: str, dataset: str = "openi") -> Path:
    d = ROOT / "outputs" / model_key / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- images

def blank_variants() -> dict[str, Image.Image]:
    """Five blank inputs: uniform grey at three levels and two with faint noise."""
    out = {f"blank-grey{g}": Image.new("RGB", BLANK_SIZE, (g, g, g)) for g in (96, 128, 160)}
    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        arr = np.clip(rng.normal(128, 6, BLANK_SIZE[::-1]), 0, 255).astype(np.uint8)
        out[f"blank-noise{seed}"] = Image.fromarray(arr).convert("RGB")  # 2-D uint8 = greyscale
    return out


def load_sample(path: Path, split: str) -> pd.DataFrame:
    if not Path(path).is_file():
        sys.exit(f"Sample file not found: {path}. Run data/prepare_openi.py first.")
    df = pd.read_csv(path, keep_default_na=False)
    return df if split == "all" else df[df["split"] == split]


def iter_images(sample: pd.DataFrame | None, blanks: bool):
    """Yield (image_id, kind, load) for real images, then blank variants."""
    if sample is not None:
        for row in sample.itertuples():
            yield row.study_id, "real", (lambda p=row.image_path: Image.open(p).convert("RGB"))
    if blanks:
        for image_id, img in blank_variants().items():
            yield image_id, "blank", (lambda im=img: im)


# ---------------------------------------------------------------- outputs

class JsonlLog:
    """Append-only JSONL file that remembers which keys are done, for resuming.

    Each row is written and flushed as soon as it exists, so an interrupted run
    loses at most the item in progress. A line cut off by a crash is removed on
    reopening.
    """

    def __init__(self, path: Path, key_fields: tuple[str, ...]):
        self.path, self.key_fields, self.done = Path(path), key_fields, set()
        if self.path.exists():
            raw = self.path.read_bytes()
            if raw and not raw.endswith(b"\n"):
                self.path.write_bytes(raw[: raw.rfind(b"\n") + 1])
            for row in read_jsonl(self.path):
                self.done.add(self._key(row))
        self._f = open(self.path, "a", encoding="utf-8")

    def _key(self, row: dict) -> tuple:
        return tuple(row[k] for k in self.key_fields)

    def has(self, *key) -> bool:
        return tuple(key) in self.done

    def write(self, row: dict) -> None:
        self._f.write(json.dumps(row) + "\n")
        self._f.flush()
        self.done.add(self._key(row))

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class Progress:
    """One line per item: count, seconds for this item, average, time left."""

    def __init__(self, total: int, label: str):
        self.total, self.label, self.n, self.t0 = total, label, 0, time.perf_counter()

    def step(self, item: str, seconds: float) -> None:
        self.n += 1
        avg = (time.perf_counter() - self.t0) / self.n
        left = avg * (self.total - self.n)
        print(f"[{self.label} {self.n}/{self.total}] {item}  {seconds:.1f}s  "
              f"avg {avg:.1f}s  left {left / 3600:.1f}h", flush=True)
