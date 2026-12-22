"""Question lane: three yes/no forms x 14 findings per image, in a fresh context
with only the image. Saved to outputs/{model}/openi/answers.jsonl, one row per
(image, finding, form).

The image's prompt prefix is computed once and reused for its 42 questions. On
the first image, cached and uncached answers are compared; if they differ by
more than --cache-tol, the run continues without the cache.

Resumable: (image, finding, form) rows already in the file are skipped.

  python lanes/ask_questions.py --model medgemma-4b --split pilot --blanks --dtype float32
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lanes.common import (DEFAULT_SAMPLE, POLAR, JsonlLog, Progress,  # noqa: E402
                          findings_config, iter_images, load_sample, now, output_dir,
                          question_text, short_hash)
from lanes.models import add_model_args, load_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    ap.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    ap.add_argument("--split", default="pilot", choices=["pilot", "gate", "all"])
    ap.add_argument("--no-real", action="store_true", help="skip the real images")
    ap.add_argument("--blanks", action="store_true", help="also run the five blank variants")
    ap.add_argument("--limit", type=int, default=None, help="only the first N real images (testing)")
    ap.add_argument("--no-cache", action="store_true", help="never reuse the image prefix")
    ap.add_argument("--cache-tol", type=float, default=0.02,
                    help="largest allowed cached-vs-uncached difference in normalised P(yes)")
    args = ap.parse_args()

    fcfg = findings_config()
    pairs = [(f, form) for f in fcfg["findings"] for form in POLAR]
    sample = None if args.no_real else load_sample(args.sample, args.split)
    if sample is not None and args.limit:
        sample = sample.head(args.limit)
    images = list(iter_images(sample, args.blanks))
    out = output_dir(args.model)
    log = JsonlLog(out / "answers.jsonl", ("image_id", "finding", "form"))
    todo = [im for im in images if any(not log.has(im[0], f, form) for f, form in pairs)]
    print(f"{len(images)} images x {len(pairs)} questions; {len(todo)} images still to run")
    if not todo:
        return

    model, _ = load_model(args)
    use_cache = not args.no_cache and hasattr(model, "check_prefix_cache")
    if use_cache:
        first = todo[0][2]()
        try:
            diff = model.check_prefix_cache([question_text(fcfg, f, form) for f, form in pairs[:3]], first)
        except Exception as e:  # noqa: BLE001 - any failure means: do not use the cache
            print(f"Prefix cache failed ({type(e).__name__}: {e})")
            diff = float("inf")
        print(f"Prefix-cache check on {todo[0][0]}: max difference {diff:.4f}")
        if not diff <= args.cache_tol:
            print(f"WARNING: above {args.cache_tol}; continuing without the cache (slower).")
            use_cache = False

    progress = Progress(len(todo), "questions")
    with log:
        for image_id, kind, load in todo:
            pending = [(f, form) for f, form in pairs if not log.has(image_id, f, form)]
            questions = [question_text(fcfg, f, form) for f, form in pending]
            t0 = time.perf_counter()
            results = model.yes_no_many(questions, load(), use_cache=use_cache)
            seconds = time.perf_counter() - t0
            stamp = now()
            for (f, form), q, r in zip(pending, questions, results):
                log.write({
                    "image_id": image_id, "kind": kind, "finding": f, "form": form,
                    "question_hash": short_hash(q), **r,
                    "model": args.model, "revision": model.revision,
                    "cache_used": use_cache, "time": stamp,
                })
            progress.step(f"{image_id} ({len(pending)} questions)", seconds)
    print(f"Saved to {out / 'answers.jsonl'}")


if __name__ == "__main__":
    main()
