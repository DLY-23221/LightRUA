"""Start the local LightNav-0.5 server for the 8 GB As2-W laptop."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "LightNav-0.5/checkpoints/LightNav-0.5"


def prepare_model(directory, task="vlnce"):
    """Share original weights and change only the selected task's history schedule."""
    config = json.loads((MODEL / "eval_config.json").read_text())
    key = "trackvla" if task == "tracking" else "vlnce"
    tiers = {t["name"]: t for t in config["tasks"][key]["slowfast_tiers"]}
    # At 10 Hz keep the latest second dense, including the two full-detail frames.
    # Retain the episode anchor and sample older views less often.
    tiers["fast"]["age_hi"] = 9
    tiers["mid"].update(age_lo=10, pair_stride=16)
    tiers["long"]["num_pairs"] = 5
    for item in MODEL.iterdir():
        if not item.name.startswith(".") and item.name != "eval_config.json":
            (directory / item.name).symlink_to(item)
    (directory / "eval_config.json").write_text(json.dumps(config, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("vlnce", "tracking"), default="vlnce",
                        help="vlnce for navigation (default), tracking for person following")
    parser.add_argument("--original-history", action="store_true", help="use the unmodified checkpoint")
    args = parser.parse_args()
    for key in ("ALL_PROXY", "all_proxy"):
        os.environ.pop(key, None)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        VLN_KV_CACHE_GIB="0.25",
        VLN_VLLM_ENFORCE_EAGER="1",
        LIGHTNAV_GDN_PREFILL_BACKEND="triton",
        LIGHTNAV_DISABLE_FLASHINFER_AUTOTUNE="1",
    )
    from lightnav.serving.ws_server import main as serve

    with TemporaryDirectory(prefix="as2w-lightnav-") as tmp:
        model = MODEL
        if not args.original_history:
            model = Path(tmp)
            prepare_model(model, args.task)
        return serve([
            "--model_path", str(model), "--task", args.task,
            "--backend", "vllm_local", "--quantization", "fp8_llm_only",
            "--gpu_memory_utilization", "0.80", "--max_model_len", "2048",
            "--max_batch_size", "1", "--host", "127.0.0.1", "--port", "8050",
        ])


if __name__ == "__main__":
    raise SystemExit(main())
