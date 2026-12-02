"""Score the 40,008 held-out test customers with the frozen 8,192-customer Qwen3 8B adapter.

Only customer IDs and pre-SMS token histories are read. Test outcomes are never loaded here.
"""

import argparse
from pathlib import Path

import corrected_qwen as cq  # Sets HF_HUB_OFFLINE before transformers is imported.
import numpy as np
import torch
from filelock import FileLock
from peft import PeftModel
from run import ROOT, checked, id_hash, read, save, sha, write

import qwen
import qwen_recipe as recipe

PRIMARY = ROOT / "outputs/retailhero_corrected_oof"
OUT = ROOT / "outputs/retailhero_stable_oof"
CHECK_ROWS = 128


def load_ids(source):
    prepared = source / "retailhero_removal/prepared.npz"
    design = read(PRIMARY / "inputs/design.json")
    checked(prepared, design["prepared_sha256"])
    with np.load(prepared, allow_pickle=False) as data:
        ids = data["client_id"]
        order = np.concatenate([data["train_index"], data["validation_index"], data["test_index"]])
        test = data["test_index"]
    return ids[order], ids[test], len(order) - len(test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=cq.SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--model", type=Path, default=qwen.MODEL)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    folder = out / "qwen_test"
    folder.mkdir(parents=True, exist_ok=True)

    ordered_ids, test_ids, offset = load_ids(source)
    token_path = source / "retailhero_abcd/full/features/C/tokens.npz"
    checked(token_path, cq.TOKEN_HASH)
    tokens = qwen.TokenBank(token_path)
    np.testing.assert_array_equal(tokens.ids, ordered_ids)
    test_rows = np.arange(offset, len(ordered_ids))
    np.testing.assert_array_equal(tokens.ids[test_rows], test_ids)

    reference = PRIMARY / "qwen" / cq.REFERENCE
    meta = read(reference / "adapter.json")
    files = {file.replace("\\", "/"): digest for file, digest in meta["files"].items()}
    for file, digest in files.items():
        checked(reference / file, digest)
    adapter_sha = files["adapter/adapter_model.safetensors"]
    bank = read(PRIMARY / "inputs/C.json")
    checked(PRIMARY / "inputs/C.npz", bank["sha256"])
    if bank["identity"]["adapter"] != adapter_sha:
        raise ValueError("The training-customer C bank was not produced by the reference adapter")
    stamp = dict(adapter=adapter_sha, tokens=cq.TOKEN_HASH, test_id_hash=id_hash(test_ids))

    checked(args.model / "model.safetensors", recipe.CHECKPOINT["sha256"])
    with FileLock(str(out / "features-gpu.lock")):
        torch.cuda.set_per_process_memory_fraction(10 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        model, body, _, head = recipe.load(args.model)
        wrapper = PeftModel.from_pretrained(model, reference / "adapter", is_trainable=False).eval()
        # Reproduce the first cached training-customer batch exactly. Scores depend slightly on batch
        # composition, so the replay keeps the cached chunk's length-sorted customer order.
        cached = reference / "host/chunk_000000.npz"
        checked(cached, read(cached.with_suffix(".json"))["sha256"])
        with np.load(cached, allow_pickle=False) as frozen:
            position = {key: i for i, key in enumerate(tokens.ids)}
            known = np.array([position[key] for key in frozen["id"][:CHECK_ROWS]])
            expected = frozen["score"][:CHECK_ROWS]
        prompts = (2 * known[:, None] + np.arange(2)).ravel()
        logits = recipe.infer(body, head, tokens, prompts, tokens.pad_id).reshape(-1, 2)
        probabilities = recipe.probabilities(logits)
        replay = (probabilities[:, 1] - probabilities[:, 0]).astype(np.float32)
        gap = float(np.max(np.abs(replay - expected)))
        print(f"Replay check on {len(known)} training customers: max abs difference {gap:.2e}", flush=True)
        if gap > 1e-6:
            raise ValueError(f"Reloaded adapter does not reproduce the frozen C bank (gap {gap})")
        scores = cq.score_rows(body, head, tokens, test_rows, folder / "chunks", stamp)
        del wrapper
    dest = out / "inputs/C_test.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    save(dest, id=test_ids, score=scores)
    write(dest.with_suffix(".json"), dict(identity=stamp, sha256=sha(dest), rows=len(test_ids),
                                          replay_max_abs_difference=gap, replay_rows=len(known)))
    print(f"Scored {len(test_ids):,} test customers", flush=True)


if __name__ == "__main__":
    main()
