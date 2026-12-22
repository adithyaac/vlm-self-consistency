"""Load a model by its key in configs/models.yaml.

Every backend offers the same interface: hf_id, revision, generate(),
yes_no(), yes_no_many(); MedGemma also offers check_prefix_cache().
"""
from __future__ import annotations

import argparse

from lanes.common import model_config


def add_model_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--model", default="medgemma-4b", help="key in configs/models.yaml")
    ap.add_argument("--dtype", default=None, choices=["bfloat16", "float16", "float32"],
                    help="override the config dtype (float32 is usually fastest on CPU)")
    ap.add_argument("--threads", type=int, default=None,
                    help="CPU threads for torch (default: torch's choice)")


def load_model(args: argparse.Namespace):
    cfg = model_config(args.model)
    backend = cfg.get("backend", "medgemma")
    if backend == "fake":
        from lanes.fake_model import FakeVLM
        return FakeVLM(), cfg

    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    dtype = getattr(torch, args.dtype or cfg.get("dtype", "bfloat16"))
    if backend == "medgemma":
        from lanes.medgemma import MedGemma
        model = MedGemma(cfg["hf_id"], revision=cfg.get("revision"), dtype=dtype,
                         system_prompt=cfg.get("system_prompt"))
        print(f"Loaded {model.hf_id} revision {model.revision} on {model.model.device}, {dtype}",
              flush=True)
        return model, cfg
    raise SystemExit(f"Unknown backend '{backend}' for model '{args.model}'")
