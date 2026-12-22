"""Report lane: one greedy report per image, saved to outputs/{model}/openi/reports.jsonl.

Resumable: images already in the file are skipped.

  python lanes/generate_reports.py --model medgemma-4b --split pilot --blanks --dtype float32
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lanes.common import (DEFAULT_SAMPLE, JsonlLog, Progress, iter_images,  # noqa: E402
                          load_sample, now, output_dir)
from lanes.models import add_model_args, load_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    ap.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    ap.add_argument("--split", default="pilot", choices=["pilot", "gate", "all"])
    ap.add_argument("--no-real", action="store_true", help="skip the real images")
    ap.add_argument("--blanks", action="store_true", help="also run the five blank variants")
    ap.add_argument("--limit", type=int, default=None, help="only the first N real images (testing)")
    args = ap.parse_args()

    sample = None if args.no_real else load_sample(args.sample, args.split)
    if sample is not None and args.limit:
        sample = sample.head(args.limit)
    images = list(iter_images(sample, args.blanks))
    out = output_dir(args.model)
    log = JsonlLog(out / "reports.jsonl", ("image_id",))
    todo = [im for im in images if not log.has(im[0])]
    print(f"{len(images)} images, {len(images) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return

    model, cfg = load_model(args)
    progress = Progress(len(todo), "report")
    with log:
        for image_id, kind, load in todo:
            t0 = time.perf_counter()
            text = model.generate(cfg["report_prompt"], load(), max_new_tokens=cfg["max_new_tokens"])
            seconds = time.perf_counter() - t0
            log.write({
                "image_id": image_id, "kind": kind, "report_raw": text,
                "model": args.model, "hf_id": model.hf_id, "revision": model.revision,
                "prompt_id": cfg["report_prompt_id"], "seconds": round(seconds, 2), "time": now(),
            })
            progress.step(image_id, seconds)
    print(f"Saved to {out / 'reports.jsonl'}")


if __name__ == "__main__":
    main()
