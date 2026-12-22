"""Report-reading lane: the model reads its own cleaned report as text, with no
image, and answers the three yes/no forms for each finding (No Finding has no
phrase and is skipped). Saved to outputs/{model}/openi/readings.jsonl.

Needs reports.jsonl from generate_reports.py. Real-image reports only by default.
Resumable: (image, finding, form) rows already in the file are skipped.

  python lanes/read_reports.py --model medgemma-4b --dtype float32
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extract.clean import clean_report  # noqa: E402
from lanes.common import (POLAR, JsonlLog, Progress, findings_config, now,  # noqa: E402
                          output_dir, read_jsonl, reading_text, short_hash)
from lanes.models import add_model_args, load_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    ap.add_argument("--blanks", action="store_true", help="also read the blank-image reports")
    ap.add_argument("--limit", type=int, default=None, help="only the first N reports (testing)")
    ap.add_argument("--no-cache", action="store_true", help="never reuse the report prefix")
    ap.add_argument("--cache-tol", type=float, default=0.02,
                    help="largest allowed cached-vs-uncached difference in normalised P(yes)")
    args = ap.parse_args()

    out = output_dir(args.model)
    reports_path = out / "reports.jsonl"
    if not reports_path.is_file():
        sys.exit(f"{reports_path} not found; run lanes/generate_reports.py first.")
    reports = [r for r in read_jsonl(reports_path) if args.blanks or r["kind"] == "real"][: args.limit]

    fcfg = findings_config()
    pairs = [(f, form) for f in fcfg["findings"] for form in POLAR if "phrase" in fcfg["findings"][f]]
    log = JsonlLog(out / "readings.jsonl", ("image_id", "finding", "form"))
    todo = [r for r in reports if any(not log.has(r["image_id"], f, form) for f, form in pairs)]
    print(f"{len(reports)} reports x {len(pairs)} questions; {len(todo)} reports still to run")
    if not todo:
        return

    model, _ = load_model(args)
    use_cache = not args.no_cache and hasattr(model, "check_prefix_cache")
    if use_cache:
        report = clean_report(todo[0]["report_raw"])
        try:
            diff = model.check_prefix_cache([reading_text(fcfg, f, form, report) for f, form in pairs[:3]])
        except Exception as e:  # noqa: BLE001 - any failure means: do not use the cache
            print(f"Prefix cache failed ({type(e).__name__}: {e})")
            diff = float("inf")
        print(f"Prefix-cache check on {todo[0]['image_id']}: max difference {diff:.4f}")
        if not diff <= args.cache_tol:
            print(f"WARNING: above {args.cache_tol}; continuing without the cache (slower).")
            use_cache = False

    progress = Progress(len(todo), "reading")
    with log:
        for rep in todo:
            report = clean_report(rep["report_raw"])
            pending = [(f, form) for f, form in pairs if not log.has(rep["image_id"], f, form)]
            questions = [reading_text(fcfg, f, form, report) for f, form in pending]
            t0 = time.perf_counter()
            results = model.yes_no_many(questions, None, use_cache=use_cache)
            seconds = time.perf_counter() - t0
            stamp = now()
            for (f, form), q, r in zip(pending, questions, results):
                log.write({
                    "image_id": rep["image_id"], "kind": rep["kind"], "finding": f, "form": form,
                    "question_hash": short_hash(q), **r,
                    "model": args.model, "revision": model.revision,
                    "cache_used": use_cache, "time": stamp,
                })
            progress.step(rep["image_id"], seconds)
    print(f"Saved to {out / 'readings.jsonl'}")


if __name__ == "__main__":
    main()
