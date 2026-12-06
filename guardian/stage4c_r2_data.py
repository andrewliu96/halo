#!/usr/bin/env python3
"""Stage 4C Big Risk Round 2 Dataset Builder: Fresh Online Native-OpenCode Rollouts + Multi-Language Anchor Replay.

Combines:
  - 100% of Round 2's fresh on-policy native `opencode@1.18.35` rollouts (`r2_native_opencode_episodes.jsonl`):
      * Every mixed `(pass, fail)` group -> `r2_grpo_episodes.jsonl` (pure on-policy from Round 1!)
      * Every unique non-mixed verified passing task -> `r2_rft_episodes.jsonl`
  - Balanced anchor replay from Round 1's non-overlapping `JS`/`TS`/`Python` tasks (~30% of pool)
    so Round 2 sharpens `Go`/`Java`/`Rust`/`C/C++` without forgetting `JS`/`TS`/`Python`.
  - Reuses the EXACT same 12-task held-out validation set (`r1_val_episodes.jsonl`, strictly disjoint)
    so Round 1 vs. Round 2 vs. `hybrid-final` vs. `base_super` are 100% apples-to-apples!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from guardian import stage4b_antigravity_hybrid_data as HD  # noqa: E402
from guardian import stage4c_antigravity_data as D4C  # noqa: E402


def _load_eps(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta: dict[str, Any] = {}
    eps: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("type") == "meta":
                meta = meta or r
            elif r.get("type") == "episode":
                eps.append(r)
    return eps, meta


def build_r2_dataset(
    *,
    r2_episodes_jsonl: Path,
    r1_dir: Path,
    out_dir: Path,
    std_floor: float = 0.35,
    trunc_fail_floor: float = -0.75,
    max_weight_ratio: float = 4.0,
    nebius_max_weight_share: float = 0.16,
    seed: int = 20261206,
) -> dict[str, Any]:
    r2_eps, r2_meta = _load_eps(r2_episodes_jsonl)
    r1_grpo, r1_meta = _load_eps(r1_dir / "r1_grpo_episodes.jsonl")
    r1_rft, _ = _load_eps(r1_dir / "r1_rft_episodes.jsonl")
    r1_val, _ = _load_eps(r1_dir / "r1_val_episodes.jsonl")
    val_ids = {e["id"] for e in r1_val}

    clean_r2 = [
        e for e in r2_eps
        if e["valid"] and not e["tamper"] and e["has_think"] and e["id"] not in val_ids and e["language"] != "php"
    ]
    r2_task_ids = {e["id"] for e in clean_r2}

    # Source pass rates on fresh R2 rollouts
    src_n: Counter[str] = Counter()
    src_k: Counter[str] = Counter()
    for e in clean_r2:
        src_n[e["source"]] += 1
        src_k[e["source"]] += int(bool(e["cve_passed"]))
    src_adv = {s: 1.0 - (src_k[s] + 1.0) / (src_n[s] + 2.0) for s in src_n}

    # 1. Fresh R2 online mixed GRPO groups
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in clean_r2:
        by_id[e["id"]].append(e)

    grpo_out: list[dict[str, Any]] = []
    r2_mixed_ids: set[str] = set()
    r2_rft_eps: list[dict[str, Any]] = []

    for tid, grp in sorted(by_id.items()):
        passes = [e for e in grp if e["cve_passed"] and e["has_diff"]]
        fails = [e for e in grp if not e["cve_passed"]]
        if passes and fails:
            r2_mixed_ids.add(tid)
            sel = passes[:2] + fails[:2]
            if len(sel) < min(4, len(passes) + len(fails)):
                rem = [e for e in (passes + fails) if e not in sel]
                sel.extend(rem[: 4 - len(sel)])
            rews = [1.0 if e["cve_passed"] else 0.0 for e in sel]
            mean_r = sum(rews) / len(rews)
            var_r = sum((x - mean_r) ** 2 for x in rews) / (len(rews) - 1)
            denom = max(math.sqrt(var_r), std_floor)
            for e, r_val in zip(sel, rews, strict=True):
                adv = (r_val - mean_r) / denom
                if r_val == 0.0 and e["truncated"] and e["has_diff"] and adv < trunc_fail_floor:
                    adv = trunc_fail_floor
                rec = dict(e)
                rec["pool"] = "grpo"
                rec["group_dialect"] = HD.OPENCODE
                rec["group_size"] = len(sel)
                rec["reward"] = r_val
                rec["advantage"] = float(adv)
                rec["weight"] = 1.0
                grpo_out.append(rec)
        elif passes:
            passes.sort(key=lambda x: -x["gen_tokens"])
            rec = dict(passes[0])
            rec["pool"] = "rft"
            rec["reward"] = 1.0
            rec["advantage"] = float(src_adv.get(rec["source"], 0.5))
            r2_rft_eps.append(rec)

    # 2. Balanced Anchor Replay from R1 (non-overlapping JS/TS/Python + top real-CVE mixed groups)
    #    Ensures Round 2 preserves JS/TS/Python while letting fresh online R2 rollouts dominate!
    rng = random.Random(seed)
    r1_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in r1_grpo:
        if e["id"] not in r2_task_ids and e["id"] not in val_ids:
            r1_by_tid[e["id"]].append(e)

    # Pick up to 14 replay GRPO groups prioritizing JS/TS/Python first, then diverse Go/C
    replay_grpo_ids: list[str] = []
    for lang_pref in ({"javascript", "typescript", "python"}, {"go", "c", "cpp", "java"}):
        cands = sorted(tid for tid, grp in r1_by_tid.items() if grp[0]["language"] in lang_pref and tid not in replay_grpo_ids)
        rng.shuffle(cands)
        need = 10 if "javascript" in lang_pref else max(0, 14 - len(replay_grpo_ids))
        replay_grpo_ids.extend(cands[:need])

    for tid in replay_grpo_ids:
        for e in r1_by_tid[tid]:
            rec = dict(e)
            rec["weight"] = 0.75  # slightly gentler replay weight so fresh on-policy R2 dominates
            grpo_out.append(rec)

    # Replay up to 24 non-overlapping R1 RFT passes (JS/TS/Python + real-CVE native opencode)
    r1_rft_cands = [e for e in r1_rft if e["id"] not in r2_task_ids and e["id"] not in val_ids and e["is_real_cve"]]
    js_py_ts = [e for e in r1_rft_cands if e["language"] in ("javascript", "typescript", "python")]
    other_rc = [e for e in r1_rft_cands if e["language"] not in ("javascript", "typescript", "python")]
    rng.shuffle(js_py_ts)
    rng.shuffle(other_rc)
    replay_rft = [dict(e) for e in (js_py_ts[:16] + other_rc[:8])]

    # Length-neutral weighting on fresh R2 RFT + anchor replay
    real_r2 = [e for e in r2_rft_eps if e["is_real_cve"]]
    neb_r2 = [e for e in r2_rft_eps if not e["is_real_cve"]]
    real_r2_all_lens = [e["gen_tokens"] for e in clean_r2 if e["is_real_cve"]] or [11000]
    neb_r2_all_lens = [e["gen_tokens"] for e in clean_r2 if not e["is_real_cve"]] or [8000]

    w_real_r2, _ = HD.tilt_weights(
        [float(e["gen_tokens"]) for e in real_r2],
        [src_adv.get(e["source"], 0.6) for e in real_r2],
        sum(real_r2_all_lens) / len(real_r2_all_lens),
        max_ratio=max_weight_ratio,
    )
    w_neb_r2, _ = HD.tilt_weights(
        [float(e["gen_tokens"]) for e in neb_r2],
        [src_adv.get(e["source"], 0.25) for e in neb_r2],
        sum(neb_r2_all_lens) / len(neb_r2_all_lens),
        max_ratio=max_weight_ratio,
    )

    rft_out: list[dict[str, Any]] = []
    for e, w in zip(real_r2, w_real_r2, strict=True):
        e["weight"] = float(w * 1.25)  # fresh real-CVE on-policy passes get priority
        rft_out.append(e)
    for e, w in zip(neb_r2, w_neb_r2, strict=True):
        e["weight"] = float(w * 0.35)  # cap Nebius share while keeping Java/Rust signal
        rft_out.append(e)
    for e in replay_rft:
        e["weight"] = float(min(1.0, e.get("weight", 0.75)) * 0.75)
        rft_out.append(e)

    if rft_out:
        mean_w = sum(e["weight"] for e in rft_out) / len(rft_out)
        for e in rft_out:
            e["weight"] /= mean_w

    meta_out = {
        "type": "meta",
        "tools": r1_meta["tools"],
        "opencode_tools": D4C.OPENCODE_TOOLS_FULL,
        "system_prompt": r1_meta.get("system_prompt") or "",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, recs in (
        ("r2_grpo_episodes.jsonl", grpo_out),
        ("r2_rft_episodes.jsonl", rft_out),
        ("r2_val_episodes.jsonl", r1_val),
    ):
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(meta_out) + "\n")
            for r in recs:
                fh.write(json.dumps(r) + "\n")

    summary = {
        "fresh_r2_clean_episodes": len(clean_r2),
        "fresh_r2_passes": sum(1 for e in clean_r2 if e["cve_passed"]),
        "fresh_r2_mixed_groups": len(r2_mixed_ids),
        "replay_r1_grpo_groups": len(replay_grpo_ids),
        "total_grpo_episodes": len(grpo_out),
        "fresh_r2_rft_tasks": len(r2_rft_eps),
        "replay_r1_rft_tasks": len(replay_rft),
        "total_rft_episodes": len(rft_out),
        "val_tasks": len(r1_val),
        "grpo_by_language": dict(Counter({e["id"]: e["language"] for e in grpo_out}.values())),
        "rft_by_language": dict(Counter(e["language"] for e in rft_out)),
    }
    (out_dir / "r2_train_data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r2-episodes-jsonl", type=Path, required=True)
    ap.add_argument("--r1-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_r2_dataset(r2_episodes_jsonl=args.r2_episodes_jsonl, r1_dir=args.r1_dir, out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
