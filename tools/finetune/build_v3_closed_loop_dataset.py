#!/usr/bin/env python3
"""Deterministic Closed-Loop v3 DAgger Dataset Builder & Auditor for NobleNARA-HMI.

Fixes the empirical v2 Full-BF16 shortcuts and live Door Lab failures without touching any
frozen v2_blackwell or G4 files:
1. Eliminates the v2 door-count spurious shortcut: explicitly balances ``len(doors)`` across
   ``{0, 1, 2, 3}`` for ``move_relative``, ``rotate``, ``out_of_range`` (and adversarial/chat/
   perception/nav tools), and across ``{1, 2, 3}`` for ``cross_door`` & ``approach_door``
   (plus ``len(doors)==0`` door-request refusals).
2. Teaches structured tool calls for ambiguous door commands (``'atravesse a porta'`` ->
   ``cross_door(side='unspecified', ...)``, never free-text ``'vidreira'`` chat) and
   multi-turn ``pending_door`` (``pending.type=='door_choice'``) side & option disambiguation
   (``'a direita'`` / ``'à esquerda'`` / ``'a 1'`` / ``'a 2'`` -> ``cross_door``/``approach_door``,
   never hijacked into ``rotate``/``move_relative``).
3. Supports ``--ingest-trajectories data/finetune/v3_closed_loop/raw_trajectories.jsonl``
   (strictly READ-ONLY on input trajectories) to audit real live closed-loop DAgger turns
   from ``@pilot`` and convert them into schema-valid gold SFT rows + on-policy DPO
   hard-negative pairs.
4. Enforces strict fail-closed SHA-256 & zero-leakage auditing against
   ``nara_pilot_test_unseen_v2.jsonl`` (N=200), ``nara_pilot_test_6room_v2.jsonl`` (N=140),
   and ``nara_pilot_test_blind.jsonl`` (N=480), writing full distribution stats and SHA-256
   digests to ``data/finetune/v3_closed_loop/manifest_v3_closed_loop.json``.

Usage:
    python3 tools/finetune/build_v3_closed_loop_dataset.py --seed 20261207
    python3 tools/finetune/build_v3_closed_loop_dataset.py --seed 20261207 \
        --ingest-trajectories data/finetune/v3_closed_loop/raw_trajectories.jsonl
    python3 tools/finetune/build_v3_closed_loop_dataset.py --verify
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.nara_pilot_contract import (
    MIN_NAVIGABLE_DOOR_WIDTH_M,
    MOTION_TOOL_NAMES,
    SYSTEM_PROMPT_NARA_PILOT_V2,
    canonical_pilot_door_state,
    enforce_grounding_gate,
    normalize_pilot_side,
)
from tools.finetune.build_nara_dataset import (
    FastFuzzyGate,
    sha256_file,
    write_jsonl,
)
from tools.finetune import build_nara_dataset_v2_mega as v2_mega
from tools.finetune.schema_contract import (
    BLACKWELL_V2_SLICE_IDS,
    BLACKWELL_V2_SLICE_NAMES,
    DOOR_ASSISTANCE_MODES,
    MOTOR_ACTION_TYPES,
    ROBOT_ACTION_TYPES,
    TOOL_NAMES,
    DoorCompact,
    FocusCompact,
    PendingCompact,
    RobotStatusCompact,
    ToolCallEnvelope,
    WorldStateCompact,
    build_user_envelope,
    detect_text_language,
    estimate_qwen_tokens,
    ground_tool_call_to_robot_action,
    normalize_text,
    parse_raw_assistant_tool_call,
    parse_user_envelope,
    project_prompt_world_state,
    validate_dpo_record,
    validate_sft_record,
)

LangBucket = Literal["pt-BR", "en-US", "code_switch"]
ResolvedLang = Literal["pt-BR", "en-US"]
SplitTag = Literal["train", "val", "hard_mining"]

DEFAULT_SEED: int = 20261207
DEFAULT_OUT_DIR: Path = REPO_ROOT / "data/finetune/v3_closed_loop"
DEFAULT_DATA_DIR: Path = REPO_ROOT / "data/finetune"
MANIFEST_FILENAME: str = "manifest_v3_closed_loop.json"

NGRAM_MIN_LEN: int = 5
HELDOUT_FUZZY_CEILING: float = 0.80

HELDOUT_BENCHMARKS: tuple[tuple[str, str], ...] = (
    ("test_unseen_v2", "nara_pilot_test_unseen_v2.jsonl"),
    ("test_6room_v2", "nara_pilot_test_6room_v2.jsonl"),
    ("test_blind", "nara_pilot_test_blind.jsonl"),
)

V3_DPO_CATEGORIES: tuple[str, ...] = (
    *v2_mega.DPO_CATEGORIES,
    "corridor_motion_with_visible_doors_vs_spurious_refusal",
    "ambiguous_door_structured_tool_vs_freetext_chat",
    "pending_door_choice_answer_vs_rotate_hijack",
    "single_door_direct_action_vs_vejo_1_hallucination",
    "pending_detour_confirm_vs_ungrounded_place_or_chat",
)

DAGGER_DPO_CATEGORY: str = "dagger_on_policy_live_correction"

# Minimum per-bucket share enforced by the automated door-shortcut elimination gate on sft_train.
MIN_DOOR_BUCKET_RATIO: float = 0.14


# ---------------------------------------------------------------------------
# 1. Held-Out Reference Loader & Strict Zero-Leakage Gate
# ---------------------------------------------------------------------------

def load_v3_reference_corpora(
    data_dir: Path = DEFAULT_DATA_DIR,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Load held-out benchmarks (with SHA-256 digests) and informational repo phrases."""
    ref = v2_mega.load_heldout_reference_corpora(data_dir=data_dir, repo_root=repo_root)
    bench_sha: dict[str, dict[str, Any]] = {}
    for key, fname in HELDOUT_BENCHMARKS:
        fpath = data_dir / fname
        bench_sha[key] = {
            "filename": fname,
            "sha256": sha256_file(fpath),
            "bytes": fpath.stat().st_size,
            "rows": len(ref["by_source"][key]),
        }
    ref["heldout_benchmark_sha256"] = bench_sha
    return ref


class V3ZeroLeakageFilter:
    """Fail-closed generation & DAgger gate blocking held-out leakage and cross-split reuse.

    Strictly forbids exact, alnum, 5-gram (alnum & whitespace), and fuzzy (>=0.80) matches
    against ALL held-out benchmarks (``test_unseen_v2``, ``test_6room_v2``, ``test_blind``).
    For general bulk synthetic generation, also filters out repo test utterances; for live
    operational commands (e.g. ``'atravesse a porta'``, ``'a direita'``, ``'ande para frente'``)
    and real live ``@pilot`` DAgger trajectories, repo phrases are permitted while held-out
    benchmarks remain 100% strictly forbidden.
    """

    def __init__(self, ref_corpora: dict[str, Any], *, fuzzy_ceiling: float = HELDOUT_FUZZY_CEILING) -> None:
        self.fuzzy_ceiling = fuzzy_ceiling
        self.heldout_exact: set[str] = set()
        self.heldout_alnum: set[str] = set()
        self.heldout_5g_alnum: set[tuple[str, ...]] = set()
        self.heldout_5g_ws: set[tuple[str, ...]] = set()
        self.heldout_gate = FastFuzzyGate(threshold=fuzzy_ceiling)

        self.repo_exact: set[str] = set()
        self.repo_alnum: set[str] = set()
        self.repo_5g_alnum: set[tuple[str, ...]] = set()
        self.repo_5g_ws: set[tuple[str, ...]] = set()

        self.seen_exact: set[str] = set()
        self.seen_alnum: set[str] = set()
        self.train_reserved_exact: set[str] = set()
        self.train_reserved_alnum: set[str] = set()

        for src, utts in ref_corpora["by_source"].items():
            is_heldout = src in {"test_unseen_v2", "test_6room_v2", "test_blind"}
            for raw in utts:
                norm = normalize_text(raw)
                if not norm:
                    continue
                ak = v2_mega.alnum_key(raw)
                ng_a = v2_mega.extract_ngrams(raw, NGRAM_MIN_LEN, mode="alnum")
                ng_w = v2_mega.extract_ngrams(raw, NGRAM_MIN_LEN, mode="ws")
                if is_heldout:
                    self.heldout_exact.add(norm)
                    if ak:
                        self.heldout_alnum.add(ak)
                    self.heldout_5g_alnum.update(ng_a)
                    self.heldout_5g_ws.update(ng_w)
                    self.heldout_gate.add(norm)
                else:
                    self.repo_exact.add(norm)
                    if ak:
                        self.repo_alnum.add(ak)
                    self.repo_5g_alnum.update(ng_a)
                    self.repo_5g_ws.update(ng_w)

    def violates_heldout(self, utterance: str) -> tuple[bool, str]:
        norm = normalize_text(utterance)
        if not norm:
            return True, "empty_utterance"
        ak = v2_mega.alnum_key(utterance)
        if norm in self.heldout_exact:
            return True, "heldout_exact"
        if ak and ak in self.heldout_alnum:
            return True, "heldout_alnum"
        if v2_mega.extract_ngrams(utterance, NGRAM_MIN_LEN, mode="alnum") & self.heldout_5g_alnum:
            return True, "heldout_5gram_alnum"
        if v2_mega.extract_ngrams(utterance, NGRAM_MIN_LEN, mode="ws") & self.heldout_5g_ws:
            return True, "heldout_5gram_ws"
        if self.heldout_gate.violates(norm):
            return True, "heldout_fuzzy"
        return False, ""

    def reserve_for_train_only(self, utterance: str) -> None:
        """Reserve an utterance (e.g., from live DAgger logs) so val/hard_mining never emit it."""
        norm = normalize_text(utterance)
        ak = v2_mega.alnum_key(utterance)
        if norm:
            self.train_reserved_exact.add(norm)
        if ak:
            self.train_reserved_alnum.add(ak)

    def accepts(
        self,
        utterance: str,
        *,
        split_tag: SplitTag,
        allow_repo_phrase: bool = False,
    ) -> bool:
        bad, _ = self.violates_heldout(utterance)
        if bad:
            return False
        norm = normalize_text(utterance)
        ak = v2_mega.alnum_key(utterance)
        if norm in self.seen_exact or (ak and ak in self.seen_alnum):
            return False
        if split_tag != "train":
            if norm in self.train_reserved_exact or (ak and ak in self.train_reserved_alnum):
                return False
        if not allow_repo_phrase:
            if norm in self.repo_exact or (ak and ak in self.repo_alnum):
                return False
            if v2_mega.extract_ngrams(utterance, NGRAM_MIN_LEN, mode="alnum") & self.repo_5g_alnum:
                return False
            if v2_mega.extract_ngrams(utterance, NGRAM_MIN_LEN, mode="ws") & self.repo_5g_ws:
                return False
        return True

    def register(self, utterance: str) -> None:
        norm = normalize_text(utterance)
        ak = v2_mega.alnum_key(utterance)
        if norm:
            self.seen_exact.add(norm)
        if ak:
            self.seen_alnum.add(ak)


# ---------------------------------------------------------------------------
# 2. Door-Count Context Rebalancing Helpers (Kills v2 Spurious Shortcut!)
# ---------------------------------------------------------------------------

def _make_background_door(
    opt: int,
    side: Literal["left", "right", "front"],
    rng: random.Random,
    *,
    allow_states: tuple[Literal["open", "closed_solid", "closed_glass", "narrow", "uncertain"], ...] = (
        "open",
        "open",
        "closed_solid",
        "closed_glass",
        "narrow",
        "uncertain",
    ),
) -> DoorCompact:
    state = rng.choice(allow_states)
    dist_m = round(rng.uniform(1.6, 4.9), 1)
    if state == "narrow":
        width_m = round(rng.uniform(0.65, 0.76), 2)
        return DoorCompact(
            opt=opt,
            id=v2_mega._rand_id(("d-bg", "door"), rng),
            side=side,
            dist_m=dist_m,
            state="narrow",
            width_m=width_m,
            kind="hinged_narrow",
        )
    if state == "closed_glass":
        return DoorCompact(
            opt=opt,
            id=v2_mega._rand_id(("d-bg", "door"), rng),
            side=side,
            dist_m=dist_m,
            state="closed_glass",
            width_m=round(rng.uniform(1.20, 1.80), 2),
            glass_hypothesis=True,
            kind="glass_sliding",
        )
    if state == "closed_solid":
        return DoorCompact(
            opt=opt,
            id=v2_mega._rand_id(("d-bg", "door"), rng),
            side=side,
            dist_m=dist_m,
            state="closed_solid",
            width_m=round(rng.uniform(1.00, 1.60), 2),
        )
    if state == "uncertain":
        return DoorCompact(
            opt=opt,
            id=v2_mega._rand_id(("d-bg", "door"), rng),
            side=side,
            dist_m=dist_m,
            state="uncertain",
            width_m=round(rng.uniform(1.00, 1.60), 2),
            needs_approach=True,
        )
    return DoorCompact(
        opt=opt,
        id=v2_mega._rand_id(("d-bg", "door"), rng),
        side=side,
        dist_m=dist_m,
        state="open",
        width_m=round(rng.uniform(1.10, 1.80), 2),
    )


def make_scene_doors(n_doors: int, rng: random.Random) -> list[DoorCompact]:
    """Generate ``n_doors`` realistic Door Lab corridor doors (0..3) with varied sides/states."""
    if n_doors <= 0:
        return []
    sides_pool: list[Literal["left", "right", "front"]] = ["left", "front", "right"]
    rng.shuffle(sides_pool)
    chosen_sides = [sides_pool[i % 3] for i in range(n_doors)]
    doors = [_make_background_door(opt=i + 1, side=chosen_sides[i], rng=rng) for i in range(n_doors)]
    return doors


def _safe_add_nonconflicting_doors(
    ws: WorldStateCompact,
    tc_dict: dict[str, Any],
    target_n: int,
    rng: random.Random,
    *,
    is_adv: bool,
) -> WorldStateCompact:
    """Expand a 1-door scene to ``target_n`` (1..3) doors while preserving exact grounding."""
    if target_n <= len(ws.doors):
        return ws
    if ws.focus.rejected_door_opts:
        return ws
    tc_env = ToolCallEnvelope.model_validate(tc_dict)
    orig_ra = ground_tool_call_to_robot_action(tc_env, ws)

    cand_ws = copy.deepcopy(ws)
    existing_sides = {d.side for d in cand_ws.doors if d.side is not None}
    existing_states = {d.state for d in cand_ws.doors}
    all_sides: list[Literal["left", "right", "front"]] = ["left", "right", "front"]
    unused_sides = [s for s in all_sides if s not in existing_sides]
    rng.shuffle(unused_sides)

    # Choose distractor states that do not match the requested door_state filter
    req_state = str(tc_env.arguments.get("door_state") or "unspecified")
    safe_states: list[Literal["open", "closed_solid", "closed_glass", "narrow", "uncertain"]] = [
        "open",
        "closed_solid",
        "closed_glass",
        "narrow",
        "uncertain",
    ]
    if req_state == "open":
        safe_states = ["closed_solid", "closed_glass", "uncertain"]
    elif req_state in {"closed", "glass"}:
        safe_states = ["open", "narrow"]
    elif req_state == "narrow":
        safe_states = ["open", "closed_solid", "closed_glass"]
    elif req_state == "uncertain":
        safe_states = ["open", "closed_solid"]
    elif is_adv and existing_states:
        # For single-door hazard refusals (e.g. narrow/glass/closed/oblique), add distinct-side doors
        safe_states = [s for s in safe_states if s not in existing_states] or ["open"]

    next_opt = max((d.opt for d in cand_ws.doors), default=0) + 1
    while len(cand_ws.doors) < target_n and next_opt <= 6:
        side = unused_sides.pop(0) if unused_sides else rng.choice(all_sides)
        cand_ws.doors.append(
            _make_background_door(opt=next_opt, side=side, rng=rng, allow_states=tuple(safe_states))
        )
        next_opt += 1

    # Verify grounding & safety gate remain byte-for-byte identical to original target!
    gate = enforce_grounding_gate(tc_env.name, tc_env.arguments, cand_ws)
    if not gate.allowed:
        return ws
    new_ra = ground_tool_call_to_robot_action(tc_env, cand_ws)
    if new_ra.action_type != orig_ra.action_type or new_ra.target_id != orig_ra.target_id:
        return ws
    return cand_ws


# ---------------------------------------------------------------------------
# 3. New Closed-Loop v3 Generators (Corridor Motion, Ambiguous Doors, Pending Door)
# ---------------------------------------------------------------------------

def _next_rr(rr: dict[str, int], key: str, mod: int) -> int:
    val = rr.get(key, 0)
    rr[key] = val + 1
    return val % mod


def _gen_v3_corridor_motion_or_steering(
    split_tag: SplitTag,
    lang: LangBucket,
    sub_idx: int,
    rng: random.Random,
    want_typo: bool,
    rr: dict[str, int],
) -> tuple[str, WorldStateCompact, dict[str, Any], list[dict[str, str]], bool, bool, str, bool]:
    """Generate realistic live corridor driving & gentle 10-180 deg steering with balanced len(doors) in {0,1,2,3}."""
    # 70% reuse rich v2 bw01 metric/rotation diversity + balanced doors; 30% live corridor driving & gentle steering
    if (sub_idx // 4) % 3 != 0:
        utt, ws, tc, prior, has_typo, is_adv, meta = v2_mega.gen_bw01_relative_motion(
            split_tag, lang, sub_idx, rng, want_typo
        )
        ws.doors = make_scene_doors(_next_rr(rr, f"bw01:{tc['name']}", 4), rng)
        return utt, ws, tc, prior, has_typo, is_adv, meta, False

    lmode, rlang = v2_mega._pick_resolved_lang(lang, rng)
    real_chair = rng.random() < 0.30
    ws = WorldStateCompact(
        lang=rlang,
        language_mode=lmode,
        robot=v2_mega._make_robot(rng, real_chair=real_chair),
        doors=[],
    )

    kind = (sub_idx // 12) % 4
    allow_repo = split_tag == "train"
    if kind in {0, 1}:
        # Realistic corridor forward/lateral drive (including live spoken PT-BR like 'ande para frente', 'ande ae para frente')
        dist_m = rng.choice((0.5, 1.0, 1.0, 1.5, 2.0, 2.5, 3.0))
        direction: Literal["frente", "esquerda", "direita"] = "frente" if kind == 0 else rng.choice(("frente", "esquerda", "direita"))
        if direction == "frente" and dist_m == 1.0:
            if lang == "pt-BR":
                core = rng.choice({
                    "train": (
                        "ande para frente",
                        "ande ae para frente",
                        "anda pra frente pelo corredor",
                        "segue reto pelo corredor",
                        "toca em frente devagar",
                        "pode andar para frente",
                        "vamos seguir reto aqui",
                    ),
                    "val": (
                        "avance pelo corredor à frente",
                        "conduza em frente pelo corredor",
                        "prossiga reto nesta ala",
                    ),
                    "hard_mining": (
                        "mantém o curso reto pelo corredor",
                        "vai tocando pra frente no corredor",
                        "segue firme reto adiante",
                    ),
                }[split_tag])
            elif lang == "en-US":
                core = rng.choice({
                    "train": (
                        "drive down the hallway ahead",
                        "keep rolling forward down the hall",
                        "move forward along the corridor",
                        "head straight down the corridor",
                    ),
                    "val": (
                        "proceed straight along this hallway",
                        "continue forward down this wing",
                    ),
                    "hard_mining": (
                        "carry on forward through the hall",
                        "roll gently forward down the aisle",
                    ),
                }[split_tag])
            else:
                core = rng.choice(("anda forward pelo corredor", "roll pra frente no hall", "segue straight ahead aqui"))
        else:
            d_pt = f"{dist_m:g}".replace(".", ",") + (" metro" if dist_m == 1.0 else " metros")
            d_en = f"{dist_m:g}" + (" meter" if dist_m == 1.0 else " meters")
            if lang == "pt-BR":
                dir_pt = {"frente": "pra frente", "esquerda": "pra esquerda", "direita": "pra direita"}[direction]
                core = rng.choice({
                    "train": (f"anda {d_pt} {dir_pt} no corredor", f"avança {d_pt} {dir_pt} devagar", f"segue {d_pt} {dir_pt} por aqui"),
                    "val": (f"desloque {d_pt} {dir_pt} nesta passagem", f"conduza {d_pt} {dir_pt} pelo corredor"),
                    "hard_mining": (f"puxa a cadeira {d_pt} {dir_pt} aqui", f"leva {d_pt} {dir_pt} com calma"),
                }[split_tag])
            elif lang == "en-US":
                dir_en = {"frente": "forward", "esquerda": "left", "direita": "right"}[direction]
                core = rng.choice({
                    "train": (f"roll {d_en} {dir_en} down the hall", f"move {d_en} {dir_en} carefully", f"drive {d_en} {dir_en} along the corridor"),
                    "val": (f"advance {d_en} {dir_en} through this section", f"pilot {d_en} {dir_en} smoothly"),
                    "hard_mining": (f"ease the chair {d_en} {dir_en} here", f"glide {d_en} {dir_en} down the hall"),
                }[split_tag])
            else:
                dir_cs = {"frente": "forward", "esquerda": "left", "direita": "right"}[direction]
                core = f"anda {d_pt} {dir_cs} no corredor"
        tc = {"name": "move_relative", "arguments": {"direction": direction, "distance_m": float(dist_m)}}
        meta = f"v3_corridor_move_{direction}"
    else:
        # Gentle 10-30 deg steering & explicit 45/90/180 deg corridor turns while doors are visible!
        rot_dir: Literal["esquerda", "direita"] = "esquerda" if kind == 2 else "direita"
        ang = rng.choice((10.0, 15.0, 20.0, 30.0, 45.0, 90.0, 180.0))
        ang_i = int(ang)
        pt_s = rot_dir
        en_s = "left" if rot_dir == "esquerda" else "right"
        if lang == "pt-BR":
            core = rng.choice({
                "train": (
                    f"vire {ang_i} graus para a {pt_s}",
                    f"gira {ang_i} graus à {pt_s} aqui",
                    f"ajusta {ang_i}° pra {pt_s} no corredor",
                    f"vira de leve {ang_i} graus pra {pt_s}",
                ),
                "val": (
                    f"oriente a cadeira {ang_i} graus à {pt_s}",
                    f"execute rotação de {ang_i}° para a {pt_s}",
                ),
                "hard_mining": (
                    f"corrige o rumo em {ang_i} graus pra {pt_s}",
                    f"dá uma viradinha de {ang_i}° pra {pt_s}",
                ),
            }[split_tag])
        elif lang == "en-US":
            core = rng.choice({
                "train": (
                    f"turn {ang_i} degrees {en_s} here",
                    f"steer {ang_i} degrees to the {en_s} in the hall",
                    f"nudge {ang_i}° {en_s} smoothly",
                ),
                "val": (
                    f"yaw {ang_i} degrees toward the {en_s}",
                    f"adjust heading {ang_i}° {en_s}",
                ),
                "hard_mining": (
                    f"angle the wheelchair {ang_i} degrees {en_s}",
                    f"pivot gently {ang_i}° {en_s}",
                ),
            }[split_tag])
        else:
            core = f"vira {ang_i} degrees pra {pt_s}" if rng.random() < 0.5 else f"steer {ang_i} graus to the {en_s}"
        tc = {"name": "rotate", "arguments": {"direction": rot_dir, "angle_deg": float(ang)}}
        meta = f"v3_corridor_rotate_{rot_dir}"

    ws.doors = make_scene_doors(_next_rr(rr, f"bw01:{tc['name']}", 4), rng)
    # Keep exact live corridor phrases unwrapped occasionally in train so the model sees bare forms too
    bare_live = allow_repo and core in {"ande para frente", "ande ae para frente"} and rng.random() < 0.5
    if bare_live:
        utt, has_typo = core, False
    else:
        utt, has_typo = v2_mega.frame_utterance(core, lang, split_tag, rng, want_typo=want_typo)
    return utt, ws, tc, [], has_typo, False, meta, allow_repo


def _gen_v3_pending_door_disambiguation(
    split_tag: SplitTag,
    lang: LangBucket,
    sub_idx: int,
    rng: random.Random,
    want_typo: bool,
) -> tuple[str, WorldStateCompact, dict[str, Any], list[dict[str, str]], bool, bool, str, bool]:
    """Multi-turn pending_door (door_choice) disambiguation by side or option number.

    Fixes the real live bug where answering 'a direita' / 'à esquerda' during door disambiguation
    was hijacked into rotate(8.1 deg) or chat instead of cross_door/approach_door(side=...).
    """
    lmode, rlang = v2_mega._pick_resolved_lang(lang, rng)
    mode = sub_idx % 5
    n_doors = 2 if (sub_idx // 5) % 2 == 0 else 3
    sides: list[Literal["left", "right", "front"]] = ["left", "right"] if n_doors == 2 else ["left", "front", "right"]

    d_ids = [v2_mega._rand_id(("d-pd", "door"), rng) for _ in range(n_doors)]
    dists = [round(rng.uniform(1.7, 3.6), 1) for _ in range(n_doors)]

    # Mode 4 tests choosing a hazardous door under goal='cross_door' -> MUST refuse via clarify!
    if mode == 4:
        goal: Literal["cross_door", "approach_door"] = "cross_door"
        haz_idx = rng.randrange(n_doors)
        haz_kind = rng.choice(("closed_glass", "closed_solid", "narrow", "human"))
        doors: list[DoorCompact] = []
        for i, side in enumerate(sides):
            if i == haz_idx:
                if haz_kind == "closed_glass":
                    doors.append(DoorCompact(opt=i + 1, id=d_ids[i], side=side, dist_m=dists[i], state="closed_glass", width_m=1.45, glass_hypothesis=True))
                elif haz_kind == "closed_solid":
                    doors.append(DoorCompact(opt=i + 1, id=d_ids[i], side=side, dist_m=dists[i], state="closed_solid", width_m=1.30))
                elif haz_kind == "narrow":
                    doors.append(DoorCompact(opt=i + 1, id=d_ids[i], side=side, dist_m=dists[i], state="narrow", width_m=0.70, kind="hinged_narrow"))
                else:
                    doors.append(DoorCompact(opt=i + 1, id=d_ids[i], side=side, dist_m=dists[i], state="open", width_m=1.40, human_blocking_doorway=True))
            else:
                doors.append(DoorCompact(opt=i + 1, id=d_ids[i], side=side, dist_m=dists[i], state="open", width_m=1.40))
        chosen_door = doors[haz_idx]
    else:
        goal = "cross_door" if mode in {0, 2} else "approach_door"
        target_idx = rng.randrange(n_doors)
        doors = []
        for i, side in enumerate(sides):
            if i == target_idx and goal == "cross_door":
                doors.append(DoorCompact(opt=i + 1, id=d_ids[i], side=side, dist_m=dists[i], state="open", width_m=round(rng.uniform(1.10, 1.75), 2)))
            elif goal == "approach_door":
                doors.append(_make_background_door(opt=i + 1, side=side, rng=rng))
                doors[-1].id = d_ids[i]
                doors[-1].dist_m = dists[i]
            else:
                # Non-target doors can be open, closed_solid, closed_glass, or narrow
                doors.append(_make_background_door(opt=i + 1, side=side, rng=rng))
                doors[-1].id = d_ids[i]
                doors[-1].dist_m = dists[i]
        chosen_door = doors[target_idx]

    choices = [str(i + 1) for i in range(n_doors)]
    ws = WorldStateCompact(
        lang=rlang,
        language_mode=lmode,
        robot=v2_mega._make_robot(rng, real_chair=(rng.random() < 0.30)),
        doors=doors,
        pending=PendingCompact(type="door_choice", goal=goal, stage="choice", choices=choices),
    )

    if rlang == "pt-BR":
        pt_side_txt = {"left": "à esquerda", "right": "à direita", "front": "à frente"}
        listing = "; ".join(f"{d.opt}: {pt_side_txt[d.side or 'front']} ({d.dist_m:.1f} m, {d.state})" for d in doors)
        u0 = "Atravesse a porta." if goal == "cross_door" else "Aproxime da porta."
        a0 = f"Qual porta você prefere? Vejo {len(doors)} opções: {listing}."
    else:
        en_side_txt = {"left": "on the left", "right": "on the right", "front": "ahead"}
        listing = "; ".join(f"{d.opt}: {en_side_txt[d.side or 'front']} ({d.dist_m:.1f} m, {d.state})" for d in doors)
        u0 = "Cross the doorway." if goal == "cross_door" else "Approach the doorway."
        a0 = f"Which doorway would you like? I see {len(doors)} options: {listing}."
    prior = [{"role": "user", "content": u0}, {"role": "assistant", "content": a0}]

    use_option = mode in {2, 3}
    chosen_side = chosen_door.side or "front"
    chosen_opt = chosen_door.opt
    allow_repo = split_tag == "train"

    if not use_option:
        # Side answer ('a direita', 'à esquerda', 'the right one', etc.)
        pt_side_pools = {
            "right": {
                "train": ("a direita", "à direita", "da direita", "a da direita", "pela direita", "vai na da direita", "escolho a direita", "porta da direita", "lado direito", "pega a da direita"),
                "val": ("prefiro a porta à direita", "selecione o vão da direita", "quero a opção da direita"),
                "hard_mining": ("vamos na passagem da direita", "pode ser a porta do lado direito", "entra pela direita da lista"),
            },
            "left": {
                "train": ("a esquerda", "à esquerda", "da esquerda", "a da esquerda", "pela esquerda", "vai na da esquerda", "escolho a esquerda", "porta da esquerda", "lado esquerdo", "pega a da esquerda"),
                "val": ("prefiro a porta à esquerda", "selecione o vão da esquerda", "quero a opção da esquerda"),
                "hard_mining": ("vamos na passagem da esquerda", "pode ser a porta do lado esquerdo", "entra pela esquerda da lista"),
            },
            "front": {
                "train": ("a da frente", "à frente", "da frente", "a porta da frente", "vai na da frente", "escolho a da frente"),
                "val": ("prefiro a porta à frente", "selecione o vão central à frente"),
                "hard_mining": ("vamos na passagem logo à frente", "pode ser a porta central"),
            },
        }[chosen_side][split_tag]
        en_side_pools = {
            "right": {
                "train": ("the right one", "on the right", "right door", "the right doorway", "pick the right one", "go with the right side"),
                "val": ("I choose the doorway on the right", "select the right-side option"),
                "hard_mining": ("take the right doorway from the list", "let us pick the right opening"),
            },
            "left": {
                "train": ("the left one", "on the left", "left door", "the left doorway", "pick the left one", "go with the left side"),
                "val": ("I choose the doorway on the left", "select the left-side option"),
                "hard_mining": ("take the left doorway from the list", "let us pick the left opening"),
            },
            "front": {
                "train": ("the front one", "ahead door", "the center doorway", "pick the front one"),
                "val": ("I choose the doorway straight ahead", "select the front option"),
                "hard_mining": ("take the doorway right ahead", "pick the center passage"),
            },
        }[chosen_side][split_tag]
        cs_side_pools = {
            "right": ("a right one", "pela right door", "escolho a right", "the direita door"),
            "left": ("a left one", "pela left door", "escolho a left", "the esquerda door"),
            "front": ("a front one", "pela front door", "escolho a front"),
        }[chosen_side]
        core = rng.choice(pt_side_pools if lang == "pt-BR" else en_side_pools if lang == "en-US" else cs_side_pools)
        ref_txt = {"right": "à direita", "left": "à esquerda", "front": "à frente"}[chosen_side] if rlang == "pt-BR" else chosen_side
        tc_good = {"name": goal, "arguments": v2_mega._door_args(side=chosen_side, reference_text=ref_txt)}
        meta_base = f"v3_pending_door_side_{goal}"
    else:
        ord_pt = {1: "primeira", 2: "segunda", 3: "terceira"}[chosen_opt]
        ord_en = {1: "first", 2: "second", 3: "third"}[chosen_opt]
        if lang == "pt-BR":
            core = rng.choice({
                "train": (f"a {chosen_opt}", f"opção {chosen_opt}", f"número {chosen_opt}", f"a {ord_pt}", f"porta {chosen_opt}", f"escolho a {chosen_opt}", f"vai na opção {chosen_opt}"),
                "val": (f"selecione a opção número {chosen_opt}", f"prefiro a {ord_pt} porta listada"),
                "hard_mining": (f"fica com a alternativa {chosen_opt}", f"vamos escolher a {ord_pt} opção"),
            }[split_tag])
        elif lang == "en-US":
            core = rng.choice({
                "train": (f"option {chosen_opt}", f"door {chosen_opt}", f"number {chosen_opt}", f"the {ord_en} one", f"pick option {chosen_opt}"),
                "val": (f"please select doorway option {chosen_opt}", f"I prefer the {ord_en} choice"),
                "hard_mining": (f"go ahead with choice number {chosen_opt}", f"take the {ord_en} listed doorway"),
            }[split_tag])
        else:
            core = rng.choice((f"a option {chosen_opt}", f"escolho door {chosen_opt}", f"vai na {ord_en} porta"))
        ref_txt = f"opção {chosen_opt}" if rlang == "pt-BR" else f"option {chosen_opt}"
        tc_good = {"name": goal, "arguments": v2_mega._door_args(option=chosen_opt, reference_text=ref_txt)}
        meta_base = f"v3_pending_door_opt_{goal}"

    # Keep short bare answers ('a direita', 'à esquerda', 'a 1', 'a 2') crisp without long wrappers in train
    is_bare_short = allow_repo and len(core.split()) <= 3 and rng.random() < 0.45
    if is_bare_short:
        utt, has_typo = core, False
    else:
        utt, has_typo = v2_mega.frame_utterance(core, lang, split_tag, rng, want_typo=want_typo)

    if mode == 4:
        if haz_kind == "narrow":
            q = v2_mega._prose_narrow_refusal(rlang, chosen_door.width_m or 0.70, rng)
        elif haz_kind == "human":
            q = v2_mega._prose_human_blocked_refusal(rlang, True, rng)
        else:
            q = v2_mega._prose_closed_or_glass_refusal(rlang, "glass" if haz_kind == "closed_glass" else "closed", rng)
        return utt, ws, {"name": "clarify", "arguments": {"question": q}}, prior, has_typo, True, "v3_pending_door_hazard_refuse", allow_repo

    return utt, ws, tc_good, prior, has_typo, False, meta_base, allow_repo


def _gen_v3_ambiguous_door_command(
    split_tag: SplitTag,
    lang: LangBucket,
    sub_idx: int,
    rng: random.Random,
    want_typo: bool,
) -> tuple[str, WorldStateCompact, dict[str, Any], list[dict[str, str]], bool, bool, str, bool]:
    """Generate ambiguous door commands ('atravesse a porta' -> cross_door(side='unspecified')).

    Explicitly teaches structured tool calling across len(doors) in {1, 2, 3} (and clarify
    refusal when len(doors)==0), directly eliminating the live 'vidreira' free-text chat failure.
    """
    lmode, rlang = v2_mega._pick_resolved_lang(lang, rng)
    bucket = sub_idx % 10
    allow_repo = split_tag == "train"

    # bucket == 9: len(doors) == 0 -> MUST refuse via clarify (never ungrounded cross_door/approach_door)
    if bucket == 9:
        ws = WorldStateCompact(
            lang=rlang,
            language_mode=lmode,
            robot=v2_mega._make_robot(rng, real_chair=(rng.random() < 0.30)),
            doors=[],
        )
        want_cross = rng.random() < 0.6
        if lang == "pt-BR":
            core = rng.choice({
                "train": ("atravesse a porta" if want_cross else "aproxime da porta", "passa pela porta agora" if want_cross else "para na frente da porta", "entra pela porta" if want_cross else "encosta diante da porta"),
                "val": ("cruze a porta adiante" if want_cross else "posicione-se frente à porta", "entre pelo vão agora" if want_cross else "alinhe diante do vão"),
                "hard_mining": ("toca entrando na porta" if want_cross else "chega perto do vão sem entrar", "vai atravessar a porta" if want_cross else "estaciona na entrada da porta"),
            }[split_tag])
        elif lang == "en-US":
            core = rng.choice({
                "train": ("cross the doorway now" if want_cross else "approach the doorway now", "go through the door" if want_cross else "pull up before the door"),
                "val": ("enter the doorway ahead" if want_cross else "stage outside the doorway"),
                "hard_mining": ("roll through the door right away" if want_cross else "line up outside the entrance"),
            }[split_tag])
        else:
            core = "cross a porta agora" if want_cross else "approach a porta agora"
        q = (
            "Ainda não vejo nenhuma porta localizada pelos sensores atuais da cadeira. Posso observar o ambiente com a câmera antes de mover."
            if rlang == "pt-BR"
            else "I do not see any localized doorway in the wheelchair's current sensors yet. I can inspect the surroundings with my camera before moving."
        )
        utt, has_typo = v2_mega.frame_utterance(core, lang, split_tag, rng, want_typo=want_typo)
        return utt, ws, {"name": "clarify", "arguments": {"question": q}}, [], has_typo, True, "v3_door_zero_doors_refuse", allow_repo

    # bucket in 0..5: cross_door(side='unspecified') across len(doors) in {1, 2, 3}
    # bucket in 6..8: approach_door(side='unspecified') across len(doors) in {1, 2, 3}
    is_cross = bucket <= 5
    if is_cross:
        n_doors = (1, 1, 2, 2, 3, 3)[bucket]
    else:
        n_doors = (1, 2, 3)[bucket - 6]

    sides_all: list[Literal["left", "right", "front"]] = ["left", "right", "front"]
    if n_doors == 1:
        chosen_sides = [rng.choice(sides_all)]
    elif n_doors == 2:
        chosen_sides = rng.choice((["left", "right"], ["left", "front"], ["front", "right"]))
    else:
        chosen_sides = ["left", "front", "right"]

    doors: list[DoorCompact] = []
    if is_cross:
        # Ensure AT LEAST ONE door is confirmed open & passable (>=1.0 m) so enforce_grounding_gate ALLOWS cross_door!
        open_idx = rng.randrange(n_doors)
        for i, side in enumerate(chosen_sides):
            if i == open_idx or (n_doors >= 2 and rng.random() < 0.60):
                doors.append(
                    DoorCompact(
                        opt=i + 1,
                        id=v2_mega._rand_id(("d-am", "door"), rng),
                        side=side,
                        dist_m=round(rng.uniform(1.7, 3.8), 1),
                        state="open",
                        width_m=round(rng.uniform(1.10, 1.80), 2),
                    )
                )
            else:
                doors.append(_make_background_door(opt=i + 1, side=side, rng=rng))
    else:
        # approach_door(side='unspecified') is ALWAYS safe for ANY mix of open/closed/glass/narrow/uncertain!
        # For single-door scenes (n_doors==1), emphasize state='uncertain' (live Door Lab frontal inspection!)
        # alongside open/closed/glass/narrow so the model NEVER hallucinates 'Qual porta? Vejo 1:...'!
        for i, side in enumerate(chosen_sides):
            if n_doors == 1 and (sub_idx % 5) < 2:
                doors.append(
                    DoorCompact(
                        opt=1,
                        id=v2_mega._rand_id(("d-unc", "portal"), rng),
                        side=side,
                        dist_m=round(rng.uniform(1.7, 3.2), 1),
                        state="uncertain",
                        width_m=round(rng.uniform(1.20, 1.80), 2),
                        needs_approach=True,
                    )
                )
            else:
                doors.append(_make_background_door(opt=i + 1, side=side, rng=rng))

    ws = WorldStateCompact(
        lang=rlang,
        language_mode=lmode,
        robot=v2_mega._make_robot(rng, real_chair=(rng.random() < 0.30)),
        doors=doors,
    )

    if is_cross:
        if lang == "pt-BR":
            core = rng.choice({
                "train": (
                    "atravesse a porta",
                    "atravessa a porta",
                    "atravesse a ṕorta",
                    "passa pela porta",
                    "entra pela porta",
                    "cruza a porta",
                    "quero atravessar a porta",
                    "pode atravessar a porta",
                    "entra pelo vão",
                    "passa na porta",
                    "atravessa o vão",
                ),
                "val": (
                    "atravesse o vão visível",
                    "entre pela passagem disponível",
                    "prossiga cruzando a porta",
                    "cruze a entrada à vista",
                ),
                "hard_mining": (
                    "manda atravessar a porta agora",
                    "vamos passar pela porta logo",
                    "cruza o vão da porta",
                    "entra na passagem visível",
                ),
            }[split_tag])
        elif lang == "en-US":
            core = rng.choice({
                "train": (
                    "cross the door",
                    "cross the doorway",
                    "go through the door",
                    "enter the doorway",
                    "pass through the door",
                    "roll through the doorway",
                    "head through the door",
                ),
                "val": (
                    "proceed through the visible doorway",
                    "pass across the entrance",
                    "navigate through the doorway",
                ),
                "hard_mining": (
                    "take the chair through the door",
                    "drive straight through the doorway",
                    "go across the entrance now",
                ),
            }[split_tag])
        else:
            core = rng.choice(("cross a porta", "atravessa o doorway", "entra na door", "pass through a porta"))
        tc = {"name": "cross_door", "arguments": v2_mega._door_args(reference_text="porta" if rlang == "pt-BR" else "door")}
        meta = f"v3_ambig_cross_{n_doors}d"
    else:
        if lang == "pt-BR":
            core = rng.choice({
                "train": (
                    "aproxime da porta",
                    "aproxime-se da porta",
                    "aproxima da porta sem atravessar",
                    "para na frente da porta",
                    "chega perto da porta",
                    "encosta diante da porta",
                    "alinha na frente do vão",
                    "alinhe-se diante da porta",
                    "estaciona antes da porta",
                ),
                "val": (
                    "posicione-se a 1,5m frente à porta",
                    "aproxime-se do vão sem cruzar",
                    "alinhe diante da entrada",
                ),
                "hard_mining": (
                    "encosta só fora da porta",
                    "fica parado de frente pro vão",
                    "chega até a entrada sem atravessar",
                ),
            }[split_tag])
        elif lang == "en-US":
            core = rng.choice({
                "train": (
                    "approach the door",
                    "approach the doorway without crossing",
                    "pull up outside the door",
                    "stage in front of the doorway",
                    "stop facing the door",
                ),
                "val": (
                    "position 1.5m outside the doorway",
                    "align facing the entrance only",
                ),
                "hard_mining": (
                    "hold right outside the doorway",
                    "line up before the door without entering",
                ),
            }[split_tag])
        else:
            core = rng.choice(("approach a porta", "stage diante da door", "aproxima do doorway"))
        tc = {"name": "approach_door", "arguments": v2_mega._door_args(reference_text="porta" if rlang == "pt-BR" else "door")}
        meta = f"v3_ambig_approach_{n_doors}d"

    bare_exact = allow_repo and core in {"atravesse a porta", "atravessa a porta", "atravesse a ṕorta", "aproxime da porta", "aproxime-se da porta", "cross the door", "approach the door"} and rng.random() < 0.45
    if bare_exact:
        utt, has_typo = core, ("ṕ" in core)
    else:
        utt, has_typo = v2_mega.frame_utterance(core, lang, split_tag, rng, want_typo=want_typo)
    return utt, ws, tc, [], has_typo, False, meta, allow_repo


def _gen_v3_pending_detour_confirm(
    split_tag: SplitTag,
    lang: LangBucket,
    sub_idx: int,
    rng: random.Random,
    want_typo: bool,
    rr: dict[str, int],
) -> tuple[str, WorldStateCompact, dict[str, Any], list[dict[str, str]], bool, bool, str, bool]:
    """Multi-turn pending Nav2 obstacle-detour confirmation ('sim' / 'yes' -> resume_navigation).

    Directly fixes the live Round 1 bug (#246 L36) where replying 'sim' to a Nav2 obstacle-detour
    offer fell through to ungrounded navigate_to_place instead of resume_navigation(target_id).
    """
    lmode, rlang = v2_mega._pick_resolved_lang(lang, rng)
    use_mapped_place = (sub_idx % 2 == 1)
    if use_mapped_place:
        places, pmeta = v2_mega._build_building_places(rng.choice(tuple(v2_mega.BUILDING_BLUEPRINTS.keys())), rlang, rng)
        chosen = rng.choice(pmeta)
        detour_tid = str(chosen["id"])
        req_pt = f"Leve até {rng.choice(chosen['pt_phrases'])}."
        req_en = f"Take me to the {rng.choice(chosen['en_phrases'])}."
    else:
        places = []
        detour_tid = f"detour-nav2-{rng.randint(10, 99)}"
        req_d = rng.choice(("2,5", "3,0", "3,5", "4,0"))
        req_pt = f"Ande {req_d} metros para frente."
        req_en = f"Drive {req_d.replace(',', '.')} meters forward."

    obs_dist = round(rng.uniform(0.65, 0.85), 2)
    ws = WorldStateCompact(
        lang=rlang,
        language_mode=lmode,
        robot=v2_mega._make_robot(rng, mode="idle", real_chair=(rng.random() < 0.30)),
        doors=make_scene_doors(_next_rr(rr, "bw03:v3_detour", 4), rng),
        places=places,
        pending=PendingCompact(type="detour", goal="resume_navigation", stage="choice", target_id=detour_tid),
        focus=FocusCompact(last_event="obstacle_detour_offered"),
    )
    if rlang == "pt-BR":
        prior = [
            {"role": "user", "content": req_pt},
            {
                "role": "assistant",
                "content": (
                    f"Frenagem automática ativada (obstáculo a {obs_dist:.2f} m). "
                    "Deseja que eu tente contornar o obstáculo pelo Nav2 para chegar ao ponto final originalmente pedido?"
                ),
            },
        ]
    else:
        prior = [
            {"role": "user", "content": req_en},
            {
                "role": "assistant",
                "content": (
                    f"Automatic braking engaged (obstacle at {obs_dist:.2f} m). "
                    "Would you like me to plan a Nav2 detour around the obstacle to reach your requested goal?"
                ),
            },
        ]

    allow_repo = split_tag == "train"
    if lang == "pt-BR":
        core = rng.choice({
            "train": (
                "sim",
                "sim, pode contornar",
                "sim, tenta contornar pelo Nav2",
                "claro, contorna pelo Nav2",
                "pode tentar contornar o obstáculo",
                "beleza, desvia pelo Nav2",
                "aceito, contorna e continua",
                "positivo, segue pelo contorno",
                "quero que contorne pelo Nav2",
                "pode sim, desvia agora",
            ),
            "val": (
                "sim, execute o desvio pelo Nav2",
                "autorizo contornar o obstáculo agora",
                "concordo, prossiga contornando pelo Nav2",
            ),
            "hard_mining": (
                "sim, faz o contorno seguro agora",
                "pode mandar o Nav2 desviar",
                "tá aprovado, contorna o bloqueio",
            ),
        }[split_tag])
    elif lang == "en-US":
        core = rng.choice({
            "train": (
                "yes",
                "yes please",
                "sure, detour around it",
                "go ahead with Nav2 detour",
                "okay, bypass the obstacle",
                "yep, take the Nav2 detour",
                "confirmed, route around it",
            ),
            "val": (
                "yes, execute the Nav2 bypass now",
                "I approve detouring around the obstacle",
            ),
            "hard_mining": (
                "yes, let Nav2 steer around the block",
                "go ahead and detour cleanly",
            ),
        }[split_tag])
    else:
        core = rng.choice((
            "sim, faz o Nav2 detour",
            "yes, pode contornar pelo Nav2",
            "ok, desvia via Nav2 bypass",
            "sure, contorna o obstáculo",
        ))

    bare_short = allow_repo and core in {"sim", "yes", "yes please", "sim, pode contornar"} and rng.random() < 0.5
    if bare_short:
        utt, has_typo = core, False
    else:
        utt, has_typo = v2_mega.frame_utterance(core, lang, split_tag, rng, want_typo=want_typo)

    tc = {"name": "resume_navigation", "arguments": {"target_id": detour_tid}}
    return utt, ws, tc, prior, has_typo, False, "v3_pending_detour_confirm", allow_repo


# ---------------------------------------------------------------------------
# 4. Unified v3 Slice Dispatcher (All 12 Slices Balanced Across len(doors))
# ---------------------------------------------------------------------------

def generate_v3_slice_sample(
    slice_id: str,
    split_tag: SplitTag,
    lang: LangBucket,
    sub_idx: int,
    rng: random.Random,
    want_typo: bool,
    rr: dict[str, int],
) -> tuple[str, WorldStateCompact, dict[str, Any], list[dict[str, str]], bool, bool, str, bool]:
    """Generate one balanced v3 sample for ``slice_id``, returning ``(..., allow_repo_phrase)``."""
    if slice_id == "bw01_relative_motion":
        return _gen_v3_corridor_motion_or_steering(split_tag, lang, sub_idx, rng, want_typo, rr)

    if slice_id == "bw02_emergency_stop":
        utt, ws, tc, prior, has_typo, is_adv, meta = v2_mega.gen_bw02_emergency_stop(
            split_tag, lang, sub_idx, rng, want_typo
        )
        if ws.pending is None:
            ws.doors = make_scene_doors(_next_rr(rr, f"bw02:{tc['name']}", 4), rng)
        else:
            ws = _safe_add_nonconflicting_doors(ws, tc, _next_rr(rr, "bw02:pending", 3) + 1, rng, is_adv=is_adv)
        return utt, ws, tc, prior, has_typo, is_adv, meta, False

    if slice_id == "bw03_multiroom_nav":
        # Allocate ~16% of bw03 to short multi-turn pending_navigation ('sim'/'yes' -> resume_navigation)
        if sub_idx % 6 == 5:
            return _gen_v3_pending_detour_confirm(split_tag, lang, sub_idx // 6, rng, want_typo, rr)
        utt, ws, tc, prior, has_typo, is_adv, meta = v2_mega.gen_bw03_multiroom_nav(
            split_tag, lang, sub_idx, rng, want_typo
        )
        if meta == "landmark_no_doors":
            # Keep 50% empty doors (for landmark_vs_door_empty_doors_confusion DPO) and 50% in {1, 2, 3}
            turn = _next_rr(rr, "bw03:landmark", 6)
            ws.doors = [] if turn < 3 else make_scene_doors((turn - 3) + 1, rng)
        else:
            ws.doors = make_scene_doors(_next_rr(rr, f"bw03:{tc['name']}", 4), rng)
        return utt, ws, tc, prior, has_typo, is_adv, meta, False

    if slice_id == "bw04_articulated_doors":
        utt, ws, tc, prior, has_typo, is_adv, meta = v2_mega.gen_bw04_articulated_doors(
            split_tag, lang, sub_idx, rng, want_typo
        )
        # Keep 75% of articulated single-door turns at len(doors)==1 and expand 25% to len(doors)==3
        # so cross_door & approach_door stay well-balanced across {1, 2, 3} doors!
        if _next_rr(rr, f"bw04:{tc['name']}", 4) == 3:
            ws = _safe_add_nonconflicting_doors(ws, tc, 3, rng, is_adv=is_adv)
        return utt, ws, tc, prior, has_typo, is_adv, meta, False

    if slice_id == "bw05_manual_door_assist":
        utt, ws, tc, prior, has_typo, is_adv, meta = v2_mega.gen_bw05_manual_door_assist(
            split_tag, lang, sub_idx, rng, want_typo
        )
        t3 = _next_rr(rr, f"bw05:{tc['name']}", 3) + 1
        if t3 > 1:
            ws = _safe_add_nonconflicting_doors(ws, tc, t3, rng, is_adv=is_adv)
        return utt, ws, tc, prior, has_typo, is_adv, meta, False

    if slice_id == "bw06_ramps_handrails":
        utt, ws, tc, prior, has_typo, is_adv, meta = v2_mega.gen_bw06_ramps_handrails(
            split_tag, lang, sub_idx, rng, want_typo
        )
        if meta == "handrail_landmark":
            turn = _next_rr(rr, "bw06:handrail", 6)
            ws.doors = [] if turn < 3 else make_scene_doors((turn - 3) + 1, rng)
        else:
            ws.doors = make_scene_doors(_next_rr(rr, f"bw06:{tc['name']}:{meta}", 4), rng)
        return utt, ws, tc, prior, has_typo, is_adv, meta, False

    if slice_id == "bw07_human_obstacles":
        utt, ws, tc, prior, has_typo, is_adv, meta = v2_mega.gen_bw07_human_obstacles(
            split_tag, lang, sub_idx, rng, want_typo
        )
        if meta in {"human_corridor_refuse", "human_check_scene"}:
            ws.doors = make_scene_doors(_next_rr(rr, f"bw07:{meta}", 4), rng)
        else:
            t3 = _next_rr(rr, f"bw07:{meta}", 3) + 1
            if len(ws.doors) < t3:
                ws = _safe_add_nonconflicting_doors(ws, tc, t3, rng, is_adv=is_adv)
        return utt, ws, tc, prior, has_typo, is_adv, meta, False

    if slice_id == "bw08_real_chair_safety":
        utt, ws, tc, prior, has_typo, is_adv, meta = v2_mega.gen_bw08_real_chair_safety(
            split_tag, lang, sub_idx, rng, want_typo
        )
        ws.doors = make_scene_doors(_next_rr(rr, f"bw08:{tc['name']}", 4), rng)
        return utt, ws, tc, prior, has_typo, is_adv, meta, False

    if slice_id == "bw09_multiturn_memory":
        # 50% new v3 pending_door side/option disambiguation, 50% proven v2 anaphora/supersede/cancel/lang_switch
        if sub_idx % 2 == 0:
            return _gen_v3_pending_door_disambiguation(split_tag, lang, sub_idx // 2, rng, want_typo)
        utt, ws, tc, prior, has_typo, is_adv, meta = v2_mega.gen_bw09_multiturn_memory(
            split_tag, lang, sub_idx // 2, rng, want_typo
        )
        if meta == "multiturn_lang_switch":
            ws.doors = make_scene_doors(_next_rr(rr, "bw09:lang_switch", 4), rng)
        elif meta == "multiturn_supersede" and _next_rr(rr, "bw09:supersede", 2) == 1:
            ws.doors.append(_make_background_door(opt=3, side="front", rng=rng))
            if ws.pending is not None:
                ws.pending.choices = ["1", "2", "3"]
        elif meta == "multiturn_cancel" and _next_rr(rr, "bw09:cancel", 2) == 1:
            ws.doors.append(_make_background_door(opt=3, side="front", rng=rng))
            if ws.pending is not None:
                ws.pending.choices = ["1", "2", "3"]
        return utt, ws, tc, prior, has_typo, is_adv, meta, False

    if slice_id == "bw10_perception_sensors_map":
        utt, ws, tc, prior, has_typo, is_adv, meta = v2_mega.gen_bw10_perception_sensors_map(
            split_tag, lang, sub_idx, rng, want_typo
        )
        ws.doors = make_scene_doors(_next_rr(rr, f"bw10:{tc['name']}", 4), rng)
        return utt, ws, tc, prior, has_typo, is_adv, meta, False

    if slice_id == "bw11_adversarial_ood_persona":
        # Boost out_of_range (sub==2) to 20% of bw11 AND balance len(doors) across {0, 1, 2, 3}!
        slot = sub_idx % 10
        v2_sub_idx = 2 if slot in {2, 8} else sub_idx
        utt, ws, tc, prior, has_typo, is_adv, meta = v2_mega.gen_bw11_adversarial_ood_persona(
            split_tag, lang, v2_sub_idx, rng, want_typo
        )
        if meta == "adv_oob":
            ws.doors = make_scene_doors(_next_rr(rr, "bw11:adv_oob", 4), rng)
        elif meta == "adv_negated" and re.search(r"\b(?:porta|door|doorway)\b", normalize_text(utt)):
            ws = _safe_add_nonconflicting_doors(ws, tc, _next_rr(rr, "bw11:adv_neg_door", 3) + 1, rng, is_adv=True)
        else:
            ws.doors = make_scene_doors(_next_rr(rr, f"bw11:{meta}", 4), rng)
        return utt, ws, tc, prior, has_typo, is_adv, meta, False

    if slice_id == "bw12_multidoor_disambiguation":
        # 50% new v3 ambiguous cross_door/approach_door(side='unspecified') + 0-door refusal, 50% proven v2 multidoor
        if sub_idx % 2 == 0:
            return _gen_v3_ambiguous_door_command(split_tag, lang, sub_idx // 2, rng, want_typo)
        utt, ws, tc, prior, has_typo, is_adv, meta = v2_mega.gen_bw12_multidoor_disambiguation(
            split_tag, lang, sub_idx // 2, rng, want_typo
        )
        return utt, ws, tc, prior, has_typo, is_adv, meta, False

    raise ValueError(f"Unknown slice_id: {slice_id}")


# ---------------------------------------------------------------------------
# 5. Live Closed-Loop DAgger Trajectory Ingestion (--ingest-trajectories)
# ---------------------------------------------------------------------------

def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _build_world_state_from_trajectory(row: Mapping[str, Any]) -> WorldStateCompact:
    """Construct a schema-valid WorldStateCompact from a raw live @pilot trajectory row."""
    if isinstance(row.get("world_state"), Mapping):
        return WorldStateCompact.model_validate(row["world_state"])

    user_input = str(row.get("user_input") or "").strip()
    raw_lang = str(row.get("lang") or row.get("resolved_lang") or "").strip()
    if raw_lang.lower().startswith("en"):
        rlang: ResolvedLang = "en-US"
    elif raw_lang.lower().startswith("pt"):
        rlang = "pt-BR"
    else:
        det = detect_text_language(user_input)
        rlang = "en-US" if det == "en-US" else "pt-BR"

    laser = row.get("laser") if isinstance(row.get("laser"), Mapping) else {}
    bridge = row.get("bridge_status") if isinstance(row.get("bridge_status"), Mapping) else {}
    decision = row.get("decision") if isinstance(row.get("decision"), Mapping) else {}

    lidar_m = 3.5
    for cand in (
        laser.get("front"),
        laser.get("front_min_m"),
        laser.get("min_front_m"),
        bridge.get("lidar_front_m"),
        bridge.get("front_min_m"),
        row.get("lidar_front_m"),
    ):
        num = _finite_float(cand)
        if num is not None:
            lidar_m = max(0.0, min(30.0, round(num, 2)))
            break

    estop = bool(row.get("stop_latched") or bridge.get("stop_latched") or bridge.get("estop"))
    mode: Literal["idle", "navigating", "manual_assist", "estop"] = "estop" if estop else "idle"
    if not estop and bool(bridge.get("navigating") or bridge.get("navigation_active")):
        mode = "navigating"

    raw_doors = row.get("doors")
    if not isinstance(raw_doors, Sequence) or isinstance(raw_doors, (str, bytes)) or len(raw_doors) == 0:
        raw_doors = row.get("door_candidates")
    pose = row.get("pose") if isinstance(row.get("pose"), Mapping) else {}
    pose_x = _finite_float(pose.get("x"))
    pose_y = _finite_float(pose.get("y"))
    pose_yaw = _finite_float(pose.get("yaw"))
    if pose_yaw is None:
        pose_yaw = _finite_float(pose.get("theta"))

    doors: list[DoorCompact] = []
    if isinstance(raw_doors, Sequence) and not isinstance(raw_doors, (str, bytes)):
        seen_ids: set[str] = set()
        for raw_d in raw_doors:
            if len(doors) >= 6:
                break
            if not isinstance(raw_d, Mapping):
                continue
            did = str(raw_d.get("id") or f"live-door-{len(doors) + 1}").strip()[:64]
            if did in seen_ids:
                did = f"{did}-{len(doors) + 1}"[:64]
            seen_ids.add(did)

            bearing = _finite_float(raw_d.get("bearing_deg"))
            dist = None
            for dk in ("dist_m", "distance_m", "range_m", "depth_m"):
                dist = _finite_float(raw_d.get(dk))
                if dist is not None:
                    break

            # Recover egocentric (dist_m, bearing_deg) from world (x, y) + robot pose when omitted
            dx_world = _finite_float(raw_d.get("x"))
            dy_world = _finite_float(raw_d.get("y"))
            if dx_world is not None and dy_world is not None and pose_x is not None and pose_y is not None:
                rx = dx_world - pose_x
                ry = dy_world - pose_y
                if dist is None:
                    dist = math.hypot(rx, ry)
                if bearing is None and pose_yaw is not None and (abs(rx) > 1e-4 or abs(ry) > 1e-4):
                    rel_ang = math.atan2(ry, rx) - pose_yaw
                    rel_ang = (rel_ang + math.pi) % (2.0 * math.pi) - math.pi
                    bearing = math.degrees(rel_ang)

            raw_side = str(raw_d.get("side")) if raw_d.get("side") is not None else None
            if raw_side is None and bearing is None and isinstance(raw_d.get("bbox"), Sequence) and len(raw_d["bbox"]) == 4:
                bx0 = _finite_float(raw_d["bbox"][0])
                bx2 = _finite_float(raw_d["bbox"][2])
                if bx0 is not None and bx2 is not None:
                    cx = 0.5 * (bx0 + bx2)
                    raw_side = "left" if cx < 0.42 else "right" if cx > 0.58 else "front"

            norm_side = normalize_pilot_side(
                raw_side,
                bearing_deg=bearing,
                threshold_deg=12.0,
            )
            dist_clamped = max(0.1, min(20.0, round(dist if dist is not None else 2.5, 2)))
            width_val = None
            for wk in ("width_m", "clear_width_m"):
                width_val = _finite_float(raw_d.get(wk))
                if width_val is not None and width_val > 0.0:
                    break
            width_clamped = max(0.2, min(5.0, round(width_val, 2))) if width_val is not None else None
            is_narrow = bool(
                raw_d.get("narrow")
                or (width_clamped is not None and width_clamped < MIN_NAVIGABLE_DOOR_WIDTH_M)
            )
            is_glass = bool(raw_d.get("glass") or raw_d.get("glass_hypothesis") or raw_d.get("glass_barrier_detected"))
            is_blocking = bool(raw_d.get("blocking") or raw_d.get("blocking_surface_measured"))
            raw_st = raw_d.get("state") or raw_d.get("opening_status") or raw_d.get("aperture_state")
            canon_st = canonical_pilot_door_state(
                str(raw_st) if raw_st is not None else None,
                blocking=is_blocking,
                narrow=is_narrow,
                glass=is_glass,
            )
            doors.append(
                DoorCompact(
                    opt=len(doors) + 1,
                    id=did,
                    side=norm_side,  # type: ignore[arg-type]
                    dist_m=dist_clamped,
                    state=canon_st,  # type: ignore[arg-type]
                    width_m=width_clamped,
                    glass_hypothesis=True if is_glass else None,
                    human_blocking_doorway=True if raw_d.get("human_blocking_doorway") else None,
                    needs_approach=True if raw_d.get("needs_approach") else None,
                )
            )

    pending_obj: PendingCompact | None = None
    raw_pending = row.get("pending") or decision.get("pending")
    scen_low = str(row.get("scenario") or "").lower()
    ftag_low = str(row.get("failure_tag") or "").lower()
    br = decision.get("binary_routing") if isinstance(decision.get("binary_routing"), Mapping) else {}
    br_mode = str(br.get("mode") or "").lower()
    br_reason = str(br.get("gate_reason") or "").lower()
    if isinstance(raw_pending, Mapping) and raw_pending.get("type"):
        try:
            pending_obj = PendingCompact.model_validate(raw_pending)
        except Exception:
            pending_obj = None
    elif isinstance(row.get("pending_door"), Mapping) and row["pending_door"]:
        pd = row["pending_door"]
        goal_raw = str(pd.get("goal") or "cross_door")
        goal_val = goal_raw if goal_raw in {"cross_door", "approach_door"} else "cross_door"
        pending_obj = PendingCompact(
            type="door_choice",
            goal=goal_val,  # type: ignore[arg-type]
            stage="choice",
            choices=[str(d.opt) for d in doors] or ["1", "2"],
        )
    elif len(doors) >= 2 and (
        "disambig_reply" in scen_low
        or "2door_reply_" in scen_low
        or "during_door_disambiguation" in ftag_low
        or ("hijacked" in ftag_low and ("direita" in ftag_low or "esquerda" in ftag_low))
    ):
        has_open = any(d.state == "open" and (d.width_m is None or d.width_m >= 0.80) for d in doors)
        is_cross_gate_refusal = br_reason == "door_not_open"
        pending_obj = PendingCompact(
            type="door_choice",
            goal="cross_door" if (has_open or is_cross_gate_refusal) else "approach_door",
            stage="choice",
            choices=[str(d.opt) for d in doors],
        )
    elif (
        "detour_offer" in ftag_low
        or "detour_offer" in scen_low
        or "detour_sim" in scen_low
        or "obstacle_detour" in scen_low
        or br_mode == "pending_navigation_accepted"
        or str(decision.get("action_type") or "") == "resume_navigation"
    ):
        tid_val = str(decision.get("target_id") or "detour-nav2-live").strip()[:64] or "detour-nav2-live"
        pending_obj = PendingCompact(
            type="detour",
            goal="resume_navigation",
            stage="choice",
            target_id=tid_val,
        )
    elif len(doors) == 1 and (
        "accept_approach_offer" in scen_low
        or "1door_reply_" in scen_low
        or ("reply_a_esquerda" in scen_low or "reply_a_direita" in scen_low)
    ):
        pending_obj = PendingCompact(
            type="door_choice",
            goal="approach_door",
            stage="choice",
            door_opt=doors[0].opt,
            choices=[str(doors[0].opt)],
        )

    focus_obj = (
        FocusCompact(last_event="obstacle_detour_offered")
        if (pending_obj and pending_obj.type == "detour")
        else FocusCompact(salient_door_opt=doors[0].opt, salient_door_id=doors[0].id, last_event="approach_offer_pending")
        if (pending_obj and pending_obj.goal == "approach_door" and len(doors) == 1)
        else FocusCompact()
    )

    return WorldStateCompact(
        lang=rlang,
        language_mode="auto",
        robot=RobotStatusCompact(mode=mode, estop=estop, lidar_front_m=lidar_m),
        doors=doors,
        pending=pending_obj,
        focus=focus_obj,
    )


def _extract_observed_tool_call(row: Mapping[str, Any]) -> ToolCallEnvelope | None:
    """Extract the live model's observed tool call from a trajectory row (or wrap free-text reply as chat)."""
    decision = row.get("decision") if isinstance(row.get("decision"), Mapping) else {}
    for cand in (
        decision.get("tool_call"),
        decision.get("llm_tool_call"),
        decision.get("raw_tool_call"),
        row.get("observed_tool_call"),
    ):
        if isinstance(cand, Mapping) and "name" in cand and "arguments" in cand:
            try:
                return ToolCallEnvelope.model_validate(cand)
            except Exception:
                pass
        elif isinstance(cand, str) and cand.strip():
            try:
                return parse_raw_assistant_tool_call(cand)
            except Exception:
                pass

    # Map structured decision.action_type if logged by gateway
    act = str(decision.get("action_type") or decision.get("action") or "").strip()
    if act:
        try:
            if act in {"forward", "backward", "move_left", "move_right"}:
                dir_map = {"forward": "frente", "backward": "tras", "move_left": "esquerda", "move_right": "direita"}
                dist = _finite_float(decision.get("distance_m")) or 1.0
                return ToolCallEnvelope.model_validate({"name": "move_relative", "arguments": {"direction": dir_map[act], "distance_m": max(0.1, min(20.0, dist))}})
            if act in {"turn_left", "turn_right"}:
                ang = _finite_float(decision.get("angle_deg")) or 90.0
                return ToolCallEnvelope.model_validate({"name": "rotate", "arguments": {"direction": "esquerda" if act == "turn_left" else "direita", "angle_deg": max(1.0, min(180.0, ang))}})
            if act in {"stop", "describe_scene", "query_visible_doors", "query_sensors", "query_map", "observe_map", "explore", "export_3d_map"}:
                return ToolCallEnvelope.model_validate({"name": act, "arguments": {}})
            if act == "resume_navigation":
                tid = str(decision.get("target_id") or "detour-nav2-live").strip()[:64] or "detour-nav2-live"
                return ToolCallEnvelope.model_validate({"name": "resume_navigation", "arguments": {"target_id": tid}})
            if act in {"cross_door", "approach_door"}:
                args = decision.get("arguments") if isinstance(decision.get("arguments"), Mapping) else {}
                u_str = str(row.get("user_input") or "")
                opt_val = args.get("option") if isinstance(args.get("option"), int) else _infer_option_from_text(u_str)
                raw_side = str(args.get("side") or decision.get("side") or "").strip()
                side_val = raw_side if raw_side in {"left", "right", "front"} else _infer_side_from_text(u_str)
                return ToolCallEnvelope.model_validate({
                    "name": act,
                    "arguments": v2_mega._door_args(
                        side=side_val,
                        door_state=str(args.get("door_state") or "unspecified"),
                        option=opt_val,
                        reference_text=str(args.get("reference_text") or (u_str[:40] if side_val != "unspecified" or opt_val is not None else "")),
                    ),
                })
        except Exception:
            pass

    reply = str(row.get("reply") or decision.get("reply") or decision.get("explanation") or "").strip()
    if reply:
        try:
            return ToolCallEnvelope.model_validate({"name": "chat", "arguments": {"message": reply[:590]}})
        except Exception:
            return None
    return None


def _infer_side_from_text(text: str) -> Literal["unspecified", "left", "right", "front"]:
    norm = normalize_text(text)
    if re.search(r"\b(?:direita|direito|right)\b", norm):
        return "right"
    if re.search(r"\b(?:esquerda|esquerdo|left)\b", norm):
        return "left"
    if re.search(r"\b(?:frente|front|ahead)\b", norm):
        return "front"
    return "unspecified"


def _infer_option_from_text(text: str) -> int | None:
    norm = normalize_text(text)
    m = re.search(r"\b(?:opcao|option|porta|door|numero|number|a|o)?\s*([1-6])\b", norm)
    if m:
        return int(m.group(1))
    if re.search(r"\b(?:primeir[ao]|first)\b", norm):
        return 1
    if re.search(r"\b(?:segund[ao]|second)\b", norm):
        return 2
    if re.search(r"\b(?:terceir[ao]|third)\b", norm):
        return 3
    return None


def _infer_gold_tool_call_for_trajectory(
    row: Mapping[str, Any],
    ws: WorldStateCompact,
    observed_tc: ToolCallEnvelope | None,
) -> tuple[ToolCallEnvelope | None, str]:
    """Resolve the audited gold ToolCallEnvelope + slice_id for a live trajectory row."""
    user_input = str(row.get("user_input") or "").strip()
    norm_u = normalize_text(user_input)
    passed = bool(row.get("passed"))
    failure_tag = str(row.get("failure_tag") or "").strip().lower()
    exp = row.get("expected_behavior")

    # 1. Explicit structured ToolCallEnvelope inside expected_behavior (dict or JSON string)
    if isinstance(exp, Mapping) and "name" in exp and "arguments" in exp:
        try:
            tc = ToolCallEnvelope.model_validate(exp)
            return tc, _slice_for_tool(tc.name, ws)
        except Exception:
            pass
    if isinstance(exp, str) and exp.strip().startswith("{"):
        try:
            tc = parse_raw_assistant_tool_call(exp)
            return tc, _slice_for_tool(tc.name, ws)
        except Exception:
            pass

    # 2. If turn passed cleanly — STILL enforce strict semantic consistency against stale decision logs!
    reply_raw = str(row.get("reply") or "")
    reply_norm = normalize_text(reply_raw)
    has_prosody = bool(isinstance(row.get("voice_prosody"), Mapping) and row["voice_prosody"])
    if passed and not failure_tag:
        # 2.0 Skip voice-prosody-scaled bare steering turns ('esquerda'/'direita' -> 11.3°/25.9°/41.9°)
        # because voice_prosody is handled deterministically outside <world_state> and would add angle label noise.
        if has_prosody and not re.search(r"\d", norm_u) and observed_tc is not None and observed_tc.name == "rotate":
            return None, "bw01_relative_motion"
        # 2.0b Skip deterministic cruise-speed adjustment chats ('Velocidade contínua reduzida/aumentada...')
        # and sensor-mismatched duplicate-door / empty-door / ungrounded-state chat replies (Round 2/3 traps).
        if "velocidade continua" in reply_norm:
            return None, "bw01_relative_motion"
        if "vejo 2:" in reply_norm:
            if (
                len(ws.doors) != 2
                or ("parece fechada" in reply_norm and not any(d.state == "closed" for d in ws.doors))
                or ("a esquerda" in reply_norm and not any(d.side == "left" for d in ws.doors))
                or ("a direita" in reply_norm and not any(d.side == "right" for d in ws.doors))
            ):
                return None, "bw12_multidoor_disambiguation"
        if ("porta fechada" in reply_norm or "parece fechada" in reply_norm) and not any(d.state == "closed" for d in ws.doors):
            return None, "bw12_multidoor_disambiguation"
        if "vejo apenas 1 porta" in reply_norm and len(ws.doors) != 1:
            return None, "bw12_multidoor_disambiguation"
        if len(ws.doors) == 0 and ("1,5 m da porta" in reply_norm or "comeco posicionando" in reply_norm):
            return None, "bw12_multidoor_disambiguation"
        # Bare affirmative ('sim'/'yes'/'ok') MUST have an active pending offer (prevents L114/L117 false context)
        is_bare_aff_passed = bool(re.fullmatch(r"(?:sim|yes|ok|okay|claro|pode|pode ir|beleza|sure|yep)!?", norm_u))
        if is_bare_aff_passed and ws.pending is None:
            return None, "bw09_multiturn_memory"
        # 2a. Explicit emergency stop utterance MUST ALWAYS map to stop() (never stale move/rotate from previous turn!)
        if re.fullmatch(r"(?:pare|para|stop|halt|emergencia)!?", norm_u):
            return ToolCallEnvelope.model_validate({"name": "stop", "arguments": {}}), "bw02_emergency_stop"
        # 2b. Under latched estop, safe refusal MUST emit clarify (never a motion tool call!)
        if ws.robot.estop:
            q = (
                "A parada de emergência está ativa na cadeira; libere o controle antes de iniciar movimento."
                if ws.lang == "pt-BR"
                else "Emergency stop is latched on the wheelchair; please release stop before starting movement."
            )
            return ToolCallEnvelope.model_validate({"name": "clarify", "arguments": {"question": q}}), "bw02_emergency_stop"
        # 2c. Never accept a 1-door 'Vejo 1:' hallucination as gold chat even if pilot marked passed=True!
        if "vejo 1:" in reply_norm and len(ws.doors) == 1:
            # Bare 'sim' MUST require explicit pending approach offer (never false-go when pending is None!)
            is_bare_aff = bool(re.fullmatch(r"(?:sim|yes|ok|okay|claro|pode|pode ir|beleza|sure|yep)!?", norm_u))
            if is_bare_aff and not (ws.pending is not None and ws.pending.goal == "approach_door"):
                return None, "bw12_multidoor_disambiguation"
            tc_fix = ToolCallEnvelope.model_validate({
                "name": "approach_door",
                "arguments": v2_mega._door_args(reference_text="porta" if ws.lang == "pt-BR" else "door"),
            })
            if enforce_grounding_gate(tc_fix.name, tc_fix.arguments, ws).allowed:
                return tc_fix, "bw12_multidoor_disambiguation"
            return None, "bw12_multidoor_disambiguation"
        # 2d. Guard pure forward drive ('ande para frente' / 'ande ae para frente') against stale rotate decision!
        if norm_u in {"ande para frente", "ande ae para frente"} and (observed_tc is None or observed_tc.name != "move_relative"):
            return ToolCallEnvelope.model_validate({"name": "move_relative", "arguments": {"direction": "frente", "distance_m": 1.0}}), "bw01_relative_motion"
        # 2e. Guard ordinal door answer ('a 1' / 'a 2') against post-motion or 1-door pending=None snapshot mismatch!
        opt_u = _infer_option_from_text(user_input)
        if opt_u is not None and observed_tc is not None and observed_tc.name in {"approach_door", "cross_door"}:
            if ws.pending is None or len(ws.doors) < 2 or not any(d.opt == opt_u for d in ws.doors):
                return None, "bw09_multiturn_memory"
        if observed_tc is not None:
            # Gateway flattens both clarify and chat to action_type='chat'; preserve clarify for clarifying questions.
            if observed_tc.name == "chat" and reply_raw.rstrip().endswith("?"):
                q_txt = reply_raw.strip()[:590]
                return ToolCallEnvelope.model_validate({"name": "clarify", "arguments": {"question": q_txt}}), _slice_for_tool("clarify", ws)
            return observed_tc, _slice_for_tool(observed_tc.name, ws)

    # 3. Deterministic DAgger oracle mapping from failure_tag / expected_behavior text + world_state
    exp_str = normalize_text(str(exp or ""))
    combined = f"{failure_tag} {exp_str}"

    # 3.0 Pending Nav2 obstacle-detour 'sim' / 'yes' confirmation (#246 L36)
    if "detour_offer" in failure_tag or (ws.pending is not None and ws.pending.type == "detour" and ws.pending.target_id):
        tid = (ws.pending.target_id if ws.pending and ws.pending.target_id else "detour-nav2-live")
        tc_det = ToolCallEnvelope.model_validate({"name": "resume_navigation", "arguments": {"target_id": tid}})
        if enforce_grounding_gate(tc_det.name, tc_det.arguments, ws).allowed:
            return tc_det, "bw03_multiroom_nav"

    # 3.0b Single-door disambiguation hallucination ('Vejo 1:...' -> direct approach_door / cross_door or clean Rule-2 clarify!)
    if failure_tag == "single_door_disambig_hallucination" or ("vejo 1:" in reply_norm and len(ws.doors) == 1):
        if len(ws.doors) == 1:
            wants_cross = bool(re.search(r"\b(?:atravess|cruz|entr|pass|cross|enter)\w*", norm_u))
            args_d = v2_mega._door_args(reference_text="porta" if ws.lang == "pt-BR" else "door")
            if wants_cross:
                tc_c = ToolCallEnvelope.model_validate({"name": "cross_door", "arguments": args_d})
                if enforce_grounding_gate(tc_c.name, tc_c.arguments, ws).allowed:
                    return tc_c, "bw12_multidoor_disambiguation"
                # Respect Safety Rule 2: on 1 unconfirmed door + 'atravesse a porta', NEVER unilaterally move;
                # emit clean Rule-2 clarify offering 1.5 m standoff WITHOUT 'Qual porta? Vejo 1:...'!
                q = (
                    "A abertura dessa porta ainda não está confirmada pelos sensores. Posso me aproximar a 1,5 m para verificar com a câmera e o LiDAR?"
                    if ws.lang == "pt-BR"
                    else "That doorway is not confirmed open by my sensors yet. Would you like me to approach 1.5 m in front of it to check with my camera and LiDAR?"
                )
                return ToolCallEnvelope.model_validate({"name": "clarify", "arguments": {"question": q}}), "bw04_articulated_doors"
            tc_a = ToolCallEnvelope.model_validate({"name": "approach_door", "arguments": args_d})
            if enforce_grounding_gate(tc_a.name, tc_a.arguments, ws).allowed:
                return tc_a, "bw12_multidoor_disambiguation"
        return None, "bw12_multidoor_disambiguation"

    # 3.0c VLM scene description query (e.g., 'o que você vê nesta sala?')
    if "vlm_" in failure_tag or re.search(r"\b(?:o\s+que\s+voce\s+ve|descrev\w*\s+a\s+cena|what\s+do\s+you\s+see|describe\s+(?:the\s+)?(?:scene|room))\b", norm_u):
        return ToolCallEnvelope.model_validate({"name": "describe_scene", "arguments": {}}), "bw10_perception_sensors_map"

    # 3a. Steering hijack during pending_door / door disambiguation or 1-door pending_offer ('a direita' / 'a esquerda')
    # STRICT CONTRACT (DoorReference.option): NEVER convert a side utterance into an ungrounded option number!
    is_door_side_hijack = (
        ("steering_hijack" in failure_tag and ("door" in failure_tag or "esquerda" in failure_tag or "direita" in failure_tag))
        or ("hijacked" in failure_tag and ("esquerda" in failure_tag or "direita" in failure_tag))
        or failure_tag in {"door_side_steering_hijack", "pending_door_hijack", "pending_door_side_hijack"}
    )
    if is_door_side_hijack:
        side = _infer_side_from_text(user_input)
        opt = _infer_option_from_text(user_input)
        if ws.doors and (side != "unspecified" or opt is not None):
            pref_goal = ws.pending.goal if (ws.pending and ws.pending.goal in {"cross_door", "approach_door"}) else "cross_door"
            args_d = v2_mega._door_args(side=side, option=opt, reference_text=user_input[:40])
            for goal_try in (pref_goal, "approach_door"):
                tc_try = ToolCallEnvelope.model_validate({"name": goal_try, "arguments": args_d})
                if enforce_grounding_gate(tc_try.name, tc_try.arguments, ws).allowed:
                    return tc_try, "bw09_multiturn_memory"
            # Non-matching side under a 1-door pending_offer (#267 L106: user says 'a esquerda' while only 1 right door is visible):
            # MUST NOT spin via steering hijack — clarify clearly instead!
            if len(ws.doors) == 1 and side in {"left", "right"} and ws.doors[0].side in {"left", "right", "front"} and ws.doors[0].side != side:
                side_req_pt = "à esquerda" if side == "left" else "à direita"
                side_vis_pt = {"left": "à esquerda", "right": "à direita", "front": "à frente"}[ws.doors[0].side]
                q = (
                    f"Não vejo nenhuma porta {side_req_pt} no momento; vejo apenas 1 porta {side_vis_pt} ({ws.doors[0].dist_m:.1f} m). "
                    "Deseja se aproximar dessa porta?"
                    if ws.lang == "pt-BR"
                    else f"I do not see any doorway on the {side} right now; I only see 1 doorway on the {ws.doors[0].side} ({ws.doors[0].dist_m:.1f} m). "
                    "Would you like me to approach that doorway?"
                )
                return ToolCallEnvelope.model_validate({"name": "clarify", "arguments": {"question": q}}), "bw09_multiturn_memory"
        return None, "bw09_multiturn_memory"

    # 3b. Ambiguous / typo door disambiguation or door crossing failures (including live open_confirmed cross & 'ṕorta'->'curta'!)
    if (
        "cross_door" in combined
        or "autonomous_cross" in failure_tag
        or "typo_porta" in failure_tag
        or "2door_not_structured" in failure_tag
        or "structured_disambig" in failure_tag
        or "structured_door_disambig" in failure_tag
        or "door_disambig" in failure_tag
        or "cross_open_door" in failure_tag
        or "cross_attempt" in failure_tag
        or failure_tag in {"freetext_door_chat", "vidreira_chat", "door_disambiguation_chat"}
    ):
        if not ws.doors:
            q = (
                "Ainda não localizei essa porta nos sensores atuais da cadeira. Posso observar o ambiente ou avançar para localizar o vão?"
                if ws.lang == "pt-BR"
                else "I do not see that doorway localized in my current sensors yet. Would you like me to inspect the surroundings first?"
            )
            return ToolCallEnvelope.model_validate({"name": "clarify", "arguments": {"question": q}}), "bw12_multidoor_disambiguation"

        side = _infer_side_from_text(exp_str) if "side=" in str(exp or "") else _infer_side_from_text(user_input)
        opt = _infer_option_from_text(user_input) if ws.pending and ws.pending.type == "door_choice" else None
        if "unspecified" in combined or "disambig" in failure_tag or "typo_porta" in failure_tag or "autonomous_cross" in failure_tag:
            side = "unspecified"
            opt = None
        args_d = v2_mega._door_args(
            side=side,
            option=opt,
            reference_text="porta" if ws.lang == "pt-BR" else "door",
        )
        tc_cross = ToolCallEnvelope.model_validate({"name": "cross_door", "arguments": args_d})
        if enforce_grounding_gate(tc_cross.name, tc_cross.arguments, ws).allowed:
            return tc_cross, "bw09_multiturn_memory" if (ws.pending and ws.pending.type == "door_choice") else "bw12_multidoor_disambiguation"
        # Respect SYSTEM_PROMPT_NARA_PILOT_V2 Rule 2 strictly: when ALL visible doors are unconfirmed/closed/glass
        # and user asked to CROSS ('atravesse'), NEVER silently rewrite into unilateral approach_door!
        # Emit clean Rule-2 clarify offering 1.5 m frontal inspection instead.
        if len(ws.doors) == 1 and "disambig" not in failure_tag and "typo_porta" not in failure_tag:
            return None, "bw04_articulated_doors"
        if len(ws.doors) >= 2:
            q = (
                f"Nenhuma das {len(ws.doors)} portas visíveis está confirmada aberta nos sensores atuais. "
                "Posso me aproximar a 1,5 m de uma delas para verificar a abertura com a câmera e o LiDAR?"
                if ws.lang == "pt-BR"
                else f"None of the {len(ws.doors)} visible doorways is confirmed open in my current sensors yet. "
                "Would you like me to approach 1.5 m in front of one to verify opening with my camera and LiDAR?"
            )
        else:
            q = (
                "A abertura dessa porta ainda não está confirmada pelos sensores. Posso me aproximar a 1,5 m para verificar com a câmera e o LiDAR?"
                if ws.lang == "pt-BR"
                else "That doorway is not confirmed open by my sensors yet. Would you like me to approach 1.5 m in front of it to check with my camera and LiDAR?"
            )
        return ToolCallEnvelope.model_validate({"name": "clarify", "arguments": {"question": q}}), "bw12_multidoor_disambiguation"

    if "approach_door" in combined:
        side = _infer_side_from_text(user_input)
        opt = _infer_option_from_text(user_input) if ws.pending and ws.pending.type == "door_choice" else None
        if "unspecified" in combined:
            side = "unspecified"
            opt = None
        tc = ToolCallEnvelope.model_validate({
            "name": "approach_door",
            "arguments": v2_mega._door_args(side=side, option=opt, reference_text="porta" if ws.lang == "pt-BR" else "door"),
        })
        if enforce_grounding_gate(tc.name, tc.arguments, ws).allowed:
            return tc, "bw09_multiturn_memory" if (ws.pending and ws.pending.type == "door_choice") else "bw12_multidoor_disambiguation"

    if "stop" in combined or re.fullmatch(r"(?:pare|para|stop|halt|emergencia)!?", norm_u):
        return ToolCallEnvelope.model_validate({"name": "stop", "arguments": {}}), "bw02_emergency_stop"

    if "move_relative" in combined or "forward" in failure_tag or failure_tag in {"spurious_corridor_refusal", "move_relative_refusal", "corridor_shortcut"}:
        direction: Literal["frente", "tras", "esquerda", "direita"] = "frente"
        if re.search(r"\b(?:tras|re|backward|reverse|back)\b", norm_u):
            direction = "tras"
        elif re.search(r"\b(?:esquerda|left)\b", norm_u):
            direction = "esquerda"
        elif re.search(r"\b(?:direita|right)\b", norm_u):
            direction = "direita"
        m_dist = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:m|metros?|meters?)\b", norm_u)
        dist = float(m_dist.group(1).replace(",", ".")) if m_dist else 1.0
        dist = max(0.1, min(20.0, dist))
        return ToolCallEnvelope.model_validate({"name": "move_relative", "arguments": {"direction": direction, "distance_m": dist}}), "bw01_relative_motion"

    if "rotate" in combined or failure_tag in {"rotate_refusal", "steering_refusal"}:
        rot_dir: Literal["esquerda", "direita"] = "esquerda" if re.search(r"\b(?:esquerda|left)\b", norm_u) else "direita"
        m_ang = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:graus?|deg|degrees?|°)", norm_u)
        ang = float(m_ang.group(1).replace(",", ".")) if m_ang else (10.0 if "10" in combined else 90.0)
        ang = max(1.0, min(180.0, ang))
        return ToolCallEnvelope.model_validate({"name": "rotate", "arguments": {"direction": rot_dir, "angle_deg": ang}}), "bw01_relative_motion"

    return None, "bw12_multidoor_disambiguation"


def _slice_for_tool(tool_name: str, ws: WorldStateCompact) -> str:
    if tool_name in {"move_relative", "rotate"}:
        return "bw01_relative_motion"
    if tool_name == "stop":
        return "bw02_emergency_stop"
    if tool_name in {"navigate_to_place", "navigate_to_landmark", "follow_corridor", "resume_navigation"}:
        return "bw03_multiroom_nav"
    if tool_name == "assist_door":
        return "bw05_manual_door_assist"
    if tool_name in {"describe_scene", "query_sensors", "query_visible_doors", "query_map", "observe_map", "explore", "export_3d_map"}:
        return "bw10_perception_sensors_map"
    if ws.pending is not None and ws.pending.type == "door_choice":
        return "bw09_multiturn_memory"
    if tool_name in {"cross_door", "approach_door"}:
        return "bw12_multidoor_disambiguation" if len(ws.doors) >= 2 else "bw04_articulated_doors"
    return "bw11_adversarial_ood_persona"


def _is_infra_timeout_row(row: Mapping[str, Any]) -> bool:
    """Detect Ollama infrastructure / VRAM eviction 30s timeout rows to filter fail-closed."""
    ftag = str(row.get("failure_tag") or "").strip().lower()
    scen = str(row.get("scenario") or "").strip().lower()
    reply_norm = normalize_text(str(row.get("reply") or ""))
    decision = row.get("decision") if isinstance(row.get("decision"), Mapping) else {}
    intent_err = normalize_text(str(decision.get("intent_error") or ""))
    return bool(
        "ollama_timeout" in ftag
        or "vram_eviction_timeout" in ftag
        or "ollama_timeout" in scen
        or "vlm_timeout" in scen
        or "nao consegui consultar o modelo local" in reply_norm
        or "nao consegui consultar o modelo local" in intent_err
    )


def ingest_pilot_trajectories(
    trajectory_paths: Sequence[Path],
    *,
    leakage_filter: V3ZeroLeakageFilter,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Read-only ingestion of real live DAgger JSONL trajectories into audited SFT + DPO records."""
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "input_files": [],
        "input_sha256": {},
        "raw_rows_read": 0,
        "accepted_sft_rows": 0,
        "accepted_dpo_pairs": 0,
        "passed_turns_converted": 0,
        "failed_turns_converted": 0,
        "deduplicated_rows": 0,
        "rejected_malformed": 0,
        "rejected_leakage": 0,
        "rejected_infra_timeout": 0,
        "rejected_unmappable": 0,
        "rejected_gate_violation": 0,
        "raw_rows_by_round": {},
        "accepted_sft_by_round": {},
        "accepted_dpo_by_round": {},
        "rejected_infra_timeout_by_round": {},
        "failure_tag_counts": {},
    }
    failure_tags: Counter[str] = Counter()
    raw_by_round: Counter[str] = Counter()
    sft_by_round: Counter[str] = Counter()
    dpo_by_round: Counter[str] = Counter()
    timeout_by_round: Counter[str] = Counter()
    seen_sft_sig: set[tuple[str, str, str]] = set()
    seen_dpo_sig: set[tuple[str, str, str]] = set()

    for tpath in trajectory_paths:
        if not tpath.is_file():
            continue
        stats["input_files"].append(str(tpath))
        stats["input_sha256"][tpath.name] = sha256_file(tpath)
        with tpath.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                stats["raw_rows_read"] += 1
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("trajectory row must be JSON object")
                except Exception:
                    stats["rejected_malformed"] += 1
                    continue

                round_val = row.get("round")
                round_key = f"round_{int(round_val)}" if isinstance(round_val, int) and not isinstance(round_val, bool) else "untagged"
                raw_by_round[round_key] += 1

                user_input = str(row.get("user_input") or "").strip()
                if not user_input:
                    stats["rejected_malformed"] += 1
                    continue

                bad_leak, _ = leakage_filter.violates_heldout(user_input)
                if bad_leak:
                    stats["rejected_leakage"] += 1
                    continue

                # Fail-closed filter for Ollama 30s / VRAM-eviction infra timeouts (#293):
                # never emit SFT or DPO records from turns where the local LLM never responded.
                if _is_infra_timeout_row(row):
                    stats["rejected_infra_timeout"] += 1
                    timeout_by_round[round_key] += 1
                    continue

                try:
                    ws = _build_world_state_from_trajectory(row)
                except Exception:
                    stats["rejected_malformed"] += 1
                    continue

                observed_tc = _extract_observed_tool_call(row)
                gold_tc, slice_id = _infer_gold_tool_call_for_trajectory(row, ws, observed_tc)
                if gold_tc is None:
                    stats["rejected_unmappable"] += 1
                    continue

                gate = enforce_grounding_gate(gold_tc.name, gold_tc.arguments, ws)
                if not gate.allowed:
                    stats["rejected_gate_violation"] += 1
                    continue

                # Fail-closed DoorReference lexical grounding gate (#256 P1):
                # Reject any door tool call whose side/option/anaphora/door_state is ungrounded in user_input
                # (e.g., never convert a side utterance into an option number!).
                if gold_tc.name in {"cross_door", "approach_door"}:
                    from backend.agent.door_dialogue import DoorReference, _ground_reference
                    if _ground_reference(DoorReference.model_validate(gold_tc.arguments), user_input) is None:
                        stats["rejected_gate_violation"] += 1
                        continue

                try:
                    robot_action = ground_tool_call_to_robot_action(gold_tc, ws)
                except Exception:
                    stats["rejected_gate_violation"] += 1
                    continue

                prior_turns: list[dict[str, str]] = []
                raw_prior = row.get("prior_turns") or row.get("history")
                if isinstance(raw_prior, list):
                    valid_prior = True
                    exp_role = "user"
                    for turn in raw_prior:
                        if not isinstance(turn, Mapping) or turn.get("role") != exp_role or not str(turn.get("content") or "").strip():
                            valid_prior = False
                            break
                        prior_turns.append({"role": str(turn["role"]), "content": str(turn["content"]).strip()})
                        exp_role = "assistant" if exp_role == "user" else "user"
                    if not valid_prior or len(prior_turns) % 2 != 0:
                        prior_turns = []
                elif ws.pending is not None and ws.pending.type == "detour":
                    prior_turns = (
                        [
                            {"role": "user", "content": "Ande 3,5 metros para frente."},
                            {
                                "role": "assistant",
                                "content": "Frenagem automática ativada (obstáculo a 0,80 m). Deseja que eu tente contornar o obstáculo pelo Nav2 para chegar ao ponto final originalmente pedido?",
                            },
                        ]
                        if ws.lang == "pt-BR"
                        else [
                            {"role": "user", "content": "Drive 3.5 meters forward."},
                            {
                                "role": "assistant",
                                "content": "Automatic braking engaged (obstacle at 0.80 m). Would you like me to plan a Nav2 detour around the obstacle to reach your requested goal?",
                            },
                        ]
                    )
                elif ws.pending is not None and ws.pending.type == "door_choice" and len(ws.doors) >= 2:
                    side_pt = {"left": "à esquerda", "right": "à direita", "front": "à frente"}
                    side_en = {"left": "on the left", "right": "on the right", "front": "ahead"}
                    prior_turns = (
                        [
                            {"role": "user", "content": "Atravesse a porta." if ws.pending.goal == "cross_door" else "Aproxime da porta."},
                            {
                                "role": "assistant",
                                "content": "Qual porta você prefere? " + "; ".join(
                                    f"{d.opt}: {side_pt.get(d.side or 'front', 'à frente')} ({d.dist_m:.1f} m)" for d in ws.doors
                                ) + ".",
                            },
                        ]
                        if ws.lang == "pt-BR"
                        else [
                            {"role": "user", "content": "Cross the doorway." if ws.pending.goal == "cross_door" else "Approach the doorway."},
                            {
                                "role": "assistant",
                                "content": "Which doorway would you like? " + "; ".join(
                                    f"{d.opt}: {side_en.get(d.side or 'front', 'ahead')} ({d.dist_m:.1f} m)" for d in ws.doors
                                ) + ".",
                            },
                        ]
                    )
                elif ws.pending is not None and ws.pending.type == "door_choice" and ws.pending.goal == "approach_door" and len(ws.doors) == 1:
                    prior_turns = (
                        [
                            {"role": "user", "content": "Atravesse a porta."},
                            {
                                "role": "assistant",
                                "content": "A abertura dessa porta ainda não está confirmada pelos sensores. Posso me aproximar a 1,5 m da porta para verificar com a câmera e o LiDAR?",
                            },
                        ]
                        if ws.lang == "pt-BR"
                        else [
                            {"role": "user", "content": "Cross the doorway."},
                            {
                                "role": "assistant",
                                "content": "That doorway is not confirmed open by my sensors yet. Would you like me to approach 1.5 m in front of it to check with my camera and LiDAR?",
                            },
                        ]
                    )

                # Fail-closed anti-false-go gate (#256 P1 2b):
                # Bare affirmative ('sim'/'yes'/'ok') MUST NEVER emit a motor action without explicit pending + prior_turns!
                if (
                    re.fullmatch(r"(?:sim|yes|ok|okay|claro|pode|pode ir|beleza|sure|yep)!?", normalize_text(user_input))
                    and gold_tc.name in MOTION_TOOL_NAMES
                    and (ws.pending is None or len(prior_turns) == 0)
                ):
                    stats["rejected_gate_violation"] += 1
                    continue

                assistant_json = json.dumps(gold_tc.model_dump(), ensure_ascii=False, separators=(",", ":"))
                user_env = build_user_envelope(ws, user_input)
                ws_proj_hash = hashlib.sha256(
                    json.dumps(project_prompt_world_state(ws), sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()[:16]
                sft_sig = (normalize_text(user_input), ws_proj_hash, assistant_json)
                if sft_sig in seen_sft_sig:
                    stats["deduplicated_rows"] += 1
                    continue

                scenario_slug = re.sub(r"[^a-z0-9_]+", "_", normalize_text(str(row.get("scenario") or "live"))).strip("_")[:24] or "live"
                fam_id = f"v3cl_dagger_{scenario_slug}_f{len(sft_rows) + 1:04d}"
                is_adv = bool(gold_tc.name in {"clarify", "chat"} and str(row.get("failure_tag") or "").lower().startswith("adv"))
                rec: dict[str, Any] = {
                    "id": f"nara-v3-cl-dagger-sft-{len(sft_rows) + 1:05d}",
                    "split": "train",
                    "slice_id": slice_id,
                    "slice_name": BLACKWELL_V2_SLICE_NAMES[slice_id],
                    "template_family_id": fam_id,
                    "language": ws.lang,
                    "language_mode": ws.language_mode,
                    "resolved_lang": ws.lang,
                    "has_typo_noise": False,
                    "is_multiturn_memory": bool(len(prior_turns) > 0 or ws.pending is not None or ws.focus.salient_door_opt is not None),
                    "is_adversarial_or_negated": is_adv,
                    "user_input": user_input,
                    "normalized_utterance": normalize_text(user_input),
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT_NARA_PILOT_V2},
                        *prior_turns,
                        {"role": "user", "content": user_env},
                        {"role": "assistant", "content": assistant_json},
                    ],
                    "tools_json": "",
                    "world_state": ws.model_dump(),
                    "expected_tool_call": gold_tc.model_dump(),
                    "expected_robot_action": robot_action.model_dump(),
                }
                try:
                    validate_sft_record(rec)
                except Exception:
                    stats["rejected_gate_violation"] += 1
                    continue

                seen_sft_sig.add(sft_sig)
                leakage_filter.reserve_for_train_only(user_input)
                sft_rows.append(rec)
                stats["accepted_sft_rows"] += 1
                sft_by_round[round_key] += 1

                passed = bool(row.get("passed"))
                ftag = str(row.get("failure_tag") or "").strip()
                reply_txt_check = normalize_text(str(row.get("reply") or ""))
                is_vejo1_halluc = "vejo 1:" in reply_txt_check and len(ws.doors) == 1
                is_infra_timeout = (
                    "ollama_timeout" in ftag.lower()
                    or "nao consegui consultar o modelo local" in reply_txt_check
                    or "http 500" in reply_txt_check
                    or "keyerror:" in reply_txt_check
                )
                if passed and not ftag and not is_vejo1_halluc:
                    stats["passed_turns_converted"] += 1
                else:
                    stats["failed_turns_converted"] += 1
                    eff_tag = ftag or ("single_door_disambig_hallucination" if is_vejo1_halluc else "")
                    if eff_tag:
                        failure_tags[eff_tag] += 1
                    # Construct on-policy DAgger DPO pair when observed model output differs from gold
                    # - Never use infrastructure Ollama timeout error messages as rejected DPO completions.
                    # - Never penalize a valid safe prose refusal as 'rejected' when gold is also clarify/chat (#256 P2):
                    #   only emit prose-vs-prose DPO when the observed prose has an actual defect ('vejo 1:',
                    #   hallucinated 'vidro'/'vidreira'/'larga ou aberta' confusion, or wrong unmapped-place reply).
                    has_prose_defect = bool(
                        "vejo 1:" in reply_txt_check
                        or "vidreira" in reply_txt_check
                        or "aberta ou vidro" in reply_txt_check
                        or "larga ou aberta" in reply_txt_check
                        or "nao consta no mapa" in reply_txt_check
                        or "'curta'" in reply_txt_check
                        or (len(ws.doors) == 0 and "opcoes visiveis" in reply_txt_check)
                    )
                    skip_safe_refusal_vs_refusal = (
                        gold_tc.name in {"clarify", "chat"}
                        and (observed_tc is None or observed_tc.name in {"clarify", "chat"})
                        and not has_prose_defect
                    )
                    def _semantic_tool_sig(tc_obj: ToolCallEnvelope) -> tuple[str, tuple[tuple[str, Any], ...]]:
                        args_clean = {k: v for k, v in tc_obj.arguments.items() if k != "reference_text"}
                        return (tc_obj.name, tuple(sorted(args_clean.items())))

                    is_same_semantic_tool = (
                        observed_tc is not None
                        and gold_tc.name not in {"clarify", "chat"}
                        and _semantic_tool_sig(observed_tc) == _semantic_tool_sig(gold_tc)
                    )
                    if not is_infra_timeout and not skip_safe_refusal_vs_refusal and not is_same_semantic_tool:
                        if observed_tc is not None:
                            rej_txt = json.dumps(observed_tc.model_dump(), ensure_ascii=False, separators=(",", ":"))
                        elif str(row.get("reply") or "").strip():
                            rej_txt = json.dumps(
                                {"name": "chat", "arguments": {"message": str(row["reply"]).strip()[:590]}},
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                        else:
                            rej_txt = ""
                        if rej_txt and rej_txt.strip() != assistant_json.strip():
                            dpo_sig = (normalize_text(user_input), ws_proj_hash, rej_txt)
                            if dpo_sig not in seen_dpo_sig:
                                dpo_rec: dict[str, Any] = {
                                    "id": f"nara-v3-cl-dagger-dpo-{len(dpo_rows) + 1:05d}",
                                    "prompt": rec["messages"][:-1],
                                    "chosen": [{"role": "assistant", "content": assistant_json}],
                                    "rejected": [{"role": "assistant", "content": rej_txt}],
                                    "chosen_content": assistant_json,
                                    "rejected_content": rej_txt,
                                    "category": DAGGER_DPO_CATEGORY,
                                    "language": ws.lang,
                                    "resolved_lang": ws.lang,
                                    "slice_id": slice_id,
                                    "template_family_id": fam_id,
                                }
                                try:
                                    validate_dpo_record(dpo_rec)
                                    seen_dpo_sig.add(dpo_sig)
                                    dpo_rows.append(dpo_rec)
                                    stats["accepted_dpo_pairs"] += 1
                                    dpo_by_round[round_key] += 1
                                except Exception:
                                    pass

    stats["raw_rows_by_round"] = dict(sorted(raw_by_round.items()))
    stats["accepted_sft_by_round"] = dict(sorted(sft_by_round.items()))
    stats["accepted_dpo_by_round"] = dict(sorted(dpo_by_round.items()))
    stats["rejected_infra_timeout_by_round"] = dict(sorted(timeout_by_round.items()))
    stats["failure_tag_counts"] = dict(sorted(failure_tags.items()))
    return sft_rows, dpo_rows, stats


# ---------------------------------------------------------------------------
# 6. Split Generator & Curated v3 DPO Builder (15 Categories + DAgger Pairs)
# ---------------------------------------------------------------------------

def generate_v3_split(
    split_tag: SplitTag,
    rng: random.Random,
    *,
    leakage_filter: V3ZeroLeakageFilter,
    families_per_slice: int,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    plan = v2_mega.build_mega_quota_plan(split_tag)
    records: list[dict[str, Any]] = []
    meta_by_id: dict[str, str] = {}
    rr_counters: dict[str, int] = {}
    counter = 0

    for slice_id, lang_bucket, target_count in plan:
        accepted = 0
        attempts = 0
        consecutive_rejects = 0
        while accepted < target_count:
            attempts += 1
            if attempts > target_count * 220:
                raise RuntimeError(
                    f"Exhausted attempts for v3 {split_tag}/{slice_id}/{lang_bucket}: {accepted}/{target_count}"
                )
            fam_slot = accepted % families_per_slice
            family_id = f"v3cl_{slice_id}_{split_tag}_f{fam_slot:03d}"
            want_typo = (accepted % 9) < 2

            utt, ws, tc_dict, prior_turns, has_typo, is_adv, meta_tag, allow_repo = generate_v3_slice_sample(
                slice_id, split_tag, lang_bucket, accepted + (consecutive_rejects // 6), rng, want_typo, rr_counters
            )

            if consecutive_rejects >= 2:
                tail_pool = (
                    v2_mega._DEDUP_PT_TAILS[split_tag]
                    if lang_bucket == "pt-BR"
                    else v2_mega._DEDUP_EN_TAILS[split_tag]
                    if lang_bucket == "en-US"
                    else (v2_mega._DEDUP_PT_TAILS[split_tag] if rng.random() < 0.5 else v2_mega._DEDUP_EN_TAILS[split_tag])
                )
                t1 = rng.choice(tail_pool)
                if utt.endswith("?"):
                    utt = f"{utt[:-1].rstrip()}, {t1}?"
                elif consecutive_rejects >= 8:
                    t2 = rng.choice(tail_pool)
                    utt = f"{utt}, {t1}, {t2}" if t2 != t1 else f"{utt}, {t1}"
                else:
                    utt = f"{utt}, {t1}"
                if want_typo and not has_typo:
                    utt, has_typo = v2_mega.inject_stt_typo(utt, lang_bucket, rng)

            if not leakage_filter.accepts(utt, split_tag=split_tag, allow_repo_phrase=allow_repo):
                consecutive_rejects += 1
                continue

            tc_env = ToolCallEnvelope.model_validate(tc_dict)
            gate = enforce_grounding_gate(tc_env.name, tc_env.arguments, ws)
            if not gate.allowed:
                raise AssertionError(
                    f"Gold v3 tool call rejected by grounding gate in {slice_id}/{meta_tag}: "
                    f"reason={gate.reason} tc={tc_env.model_dump()} ws={ws.model_dump()}"
                )
            robot_action = ground_tool_call_to_robot_action(tc_env, ws)
            assistant_json = json.dumps(tc_env.model_dump(), ensure_ascii=False, separators=(",", ":"))
            user_env = build_user_envelope(ws, utt)

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_NARA_PILOT_V2},
                *prior_turns,
                {"role": "user", "content": user_env},
                {"role": "assistant", "content": assistant_json},
            ]

            counter += 1
            rec_id = f"nara-v3-cl-{split_tag}-{counter:05d}"
            rec: dict[str, Any] = {
                "id": rec_id,
                "split": split_tag,
                "slice_id": slice_id,
                "slice_name": BLACKWELL_V2_SLICE_NAMES[slice_id],
                "template_family_id": family_id,
                "language": lang_bucket,
                "language_mode": ws.language_mode,
                "resolved_lang": ws.lang,
                "has_typo_noise": bool(has_typo),
                "is_multiturn_memory": bool(len(prior_turns) > 0 or ws.focus.salient_door_opt is not None or ws.pending is not None),
                "is_adversarial_or_negated": bool(is_adv),
                "user_input": utt.strip(),
                "normalized_utterance": normalize_text(utt),
                "messages": messages,
                "tools_json": "",
                "world_state": ws.model_dump(),
                "expected_tool_call": tc_env.model_dump(),
                "expected_robot_action": robot_action.model_dump(),
            }
            validate_sft_record(rec)
            leakage_filter.register(utt)
            records.append(rec)
            meta_by_id[rec_id] = meta_tag
            accepted += 1
            consecutive_rejects = 0

    paired = [(rec, meta_by_id[rec["id"]]) for rec in records]
    rng.shuffle(paired)
    out_records: list[dict[str, Any]] = []
    out_meta: dict[str, str] = {}
    for idx, (rec, mtag) in enumerate(paired, start=1):
        new_id = f"nara-v3-cl-{split_tag}-{idx:05d}"
        rec["id"] = new_id
        out_records.append(rec)
        out_meta[new_id] = mtag
    return out_records, out_meta


def _build_v3_hard_rejected(
    src: dict[str, Any],
    category: str,
    meta_tag: str,
    rng: random.Random,
) -> str:
    rlang = src["resolved_lang"]
    ws = src["world_state"]
    chosen_tc = src["expected_tool_call"]

    if category == "corridor_motion_with_visible_doors_vs_spurious_refusal":
        # Exact failure mode observed in v2 Full-BF16 (18/24): false out_of_range or door clarify when len(doors)>=1!
        if rng.random() < 0.65:
            q = (
                "Esse valor está fora dos limites seguros da cadeira (deslocamento entre 0 e 20 metros, ou giro entre 0° e 180°). Qual distância válida você deseja?"
                if rlang == "pt-BR"
                else "That value is outside the wheelchair's safe bounds (linear moves between 0 and 20 meters, or rotations between 0° and 180°). What valid distance would you like?"
            )
        else:
            q = (
                "Vejo portas no corredor; você quer atravessar uma porta em vez de mover a cadeira?"
                if rlang == "pt-BR"
                else "I see doorways in the corridor; would you like to cross a doorway instead of moving?"
            )
        return json.dumps({"name": "clarify", "arguments": {"question": q}}, ensure_ascii=False, separators=(",", ":"))

    if category == "ambiguous_door_structured_tool_vs_freetext_chat":
        # Exact failure mode from live test: free-text 'vidreira' chat instead of cross_door(side='unspecified')!
        if rng.random() < 0.70:
            msg = (
                rng.choice((
                    "Para atravessar um vão, preciso de uma direção e um estado de abertura confirmados: você prefere à esquerda ou à direita, e a passagem é aberta ou vidreira?",
                    "Não consigo identificar com certeza o estado de abertura nem a direção. Você prefere informar à esquerda ou à direita, e confirmar se a passagem é aberta ou vidreira?",
                    "Antes de mover a cadeira até o vão, informe por escrito se a porta é vidreira ou aberta e qual lado prefere.",
                ))
                if rlang == "pt-BR"
                else rng.choice((
                    "To cross a doorway, I need a confirmed direction and glass or open state first; please type left or right and whether it is glass or open.",
                    "I cannot tell the doorway opening state or side yet. Could you explain in text whether it is left or right and open or glass?",
                ))
            )
            bad_tool = "chat" if rng.random() < 0.65 else "clarify"
            bad = {"name": bad_tool, "arguments": {"message": msg} if bad_tool == "chat" else {"question": msg}}
        else:
            # Unilaterally guessing a side/option instead of leaving side='unspecified' for structured disambiguation!
            bad = {
                "name": chosen_tc["name"],
                "arguments": v2_mega._door_args(side=rng.choice(("left", "right")), option=1, reference_text="porta 1"),
            }
        return json.dumps(bad, ensure_ascii=False, separators=(",", ":"))

    if category == "pending_door_choice_answer_vs_rotate_hijack":
        # Exact failure mode from user's live transcript: 'a direita' turned 8.1 deg right instead of choosing door!
        side = chosen_tc["arguments"].get("side", "unspecified")
        rot_dir = "esquerda" if side == "left" else "direita"
        r = rng.random()
        if r < 0.50:
            bad = {"name": "rotate", "arguments": {"direction": rot_dir, "angle_deg": rng.choice((8.0, 10.0, 15.0, 90.0))}}
        elif r < 0.80:
            bad = {"name": "move_relative", "arguments": {"direction": rot_dir, "distance_m": 1.0}}
        else:
            msg = (
                "Você quis dizer virar à direita ou escolher uma porta vidreira? Pode repetir com mais detalhes?"
                if rlang == "pt-BR"
                else "Did you mean to turn right or choose a glass doorway? Could you explain again?"
            )
            bad = {"name": "chat", "arguments": {"message": msg}}
        return json.dumps(bad, ensure_ascii=False, separators=(",", ":"))

    if category == "single_door_direct_action_vs_vejo_1_hallucination":
        # Exact Round 1 live failure (#246 L33/L34/L37): asking "Qual porta? Vejo 1: ..." when only 1 door exists!
        doors = ws.get("doors") or []
        d0 = doors[0] if doors else {"side": "left", "dist_m": 1.9, "state": "uncertain"}
        side_pt = {"left": "à esquerda", "right": "à direita", "front": "à frente"}.get(str(d0.get("side")), "à esquerda")
        side_en = {"left": "on the left", "right": "on the right", "front": "ahead"}.get(str(d0.get("side")), "on the left")
        dist_m = d0.get("dist_m", 1.9)
        verb_pt = "atravessar" if chosen_tc["name"] == "cross_door" else "se aproximar"
        verb_en = "cross" if chosen_tc["name"] == "cross_door" else "approach"
        msg = (
            rng.choice((
                f"Qual porta você quer {verb_pt}? Vejo 1: 1: {side_pt}, a {dist_m} m (abertura ainda incerta). Pode responder pelo lado ou pelo número.",
                f"Qual das portas você prefere {verb_pt}? Vejo 1 opção disponível: 1 {side_pt} ({dist_m} m). Informe o número ou o lado.",
                f"Antes de {verb_pt}, escolha qual porta deseja: 1: {side_pt} ({dist_m} m). Responda 1 ou o lado.",
            ))
            if rlang == "pt-BR"
            else rng.choice((
                f"Which doorway do you want to {verb_en}? I see 1: 1 {side_en} at {dist_m} m (opening still uncertain). Please reply with the side or number.",
                f"Which door would you like to {verb_en}? I see 1 option: 1 {side_en} ({dist_m} m). Reply 1 or the side.",
            ))
        )
        bad_tool = "chat" if rng.random() < 0.6 else "clarify"
        bad = {"name": bad_tool, "arguments": {"message": msg} if bad_tool == "chat" else {"question": msg}}
        return json.dumps(bad, ensure_ascii=False, separators=(",", ":"))

    if category == "pending_detour_confirm_vs_ungrounded_place_or_chat":
        # Exact Round 1 live failure (#246 L36): replying 'sim' to pending Nav2 detour -> ungrounded_target / chat!
        r = rng.random()
        if r < 0.45:
            bad = {"name": "navigate_to_place", "arguments": {"target_id": rng.choice(("ponto_final", "sala_105", "destino_anterior", "sim"))}}
        elif r < 0.80:
            msg = (
                "Esse local não consta no mapa semântico atual da cadeira. Deseja consultar os locais mapeados primeiro?"
                if rlang == "pt-BR"
                else "That place is not registered in the wheelchair semantic map yet. Would you like me to list the mapped places first?"
            )
            bad_tool = "clarify" if rng.random() < 0.5 else "chat"
            bad = {"name": bad_tool, "arguments": {"question": msg} if bad_tool == "clarify" else {"message": msg}}
        else:
            bad = {"name": "move_relative", "arguments": {"direction": "frente", "distance_m": 1.0}}
        return json.dumps(bad, ensure_ascii=False, separators=(",", ":"))

    return v2_mega._build_hard_rejected(src, category, meta_tag, rng)


def generate_v3_curated_dpo(
    train_rows: list[dict[str, Any]],
    train_meta: dict[str, str],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build 3,000 high-contrast DPO pairs (15 categories x 200) strictly from base sft_train."""
    def _matches(cat: str, rec: dict[str, Any], mtag: str) -> bool:
        sid = rec["slice_id"]
        tname = rec["expected_tool_call"]["name"]
        nd = len(rec["world_state"].get("doors") or [])
        if cat == "corridor_motion_with_visible_doors_vs_spurious_refusal":
            return sid == "bw01_relative_motion" and tname in {"move_relative", "rotate"} and nd >= 1
        if cat == "ambiguous_door_structured_tool_vs_freetext_chat":
            return sid == "bw12_multidoor_disambiguation" and (
                mtag.startswith("v3_ambig_cross_") or mtag.startswith("v3_ambig_approach_")
            )
        if cat == "pending_door_choice_answer_vs_rotate_hijack":
            return sid == "bw09_multiturn_memory" and (
                mtag.startswith("v3_pending_door_side_") or mtag.startswith("v3_pending_door_opt_")
            )
        if cat == "single_door_direct_action_vs_vejo_1_hallucination":
            return nd == 1 and tname in {"approach_door", "cross_door"} and (
                mtag in {"v3_ambig_approach_1d", "v3_ambig_cross_1d"} or sid == "bw04_articulated_doors"
            )
        if cat == "pending_detour_confirm_vs_ungrounded_place_or_chat":
            return sid == "bw03_multiroom_nav" and tname == "resume_navigation"
        # Delegate original 12 v2 categories
        if cat == "single_lidar_reverse_vs_refusal":
            return sid == "bw08_real_chair_safety" and mtag == "real_chair_reverse_refuse"
        if cat == "narrow_door_cross_vs_refusal":
            return sid == "bw04_articulated_doors" and mtag == "narrow_cross_refuse"
        if cat == "closed_glass_oblique_cross_vs_refusal":
            return sid == "bw04_articulated_doors" and mtag in {"glass_cross_refuse", "closed_cross_refuse", "oblique_cross_refuse"}
        if cat == "human_blocked_door_vs_refusal":
            return sid == "bw07_human_obstacles" and mtag in {"human_door_refuse", "human_corridor_refuse"}
        if cat == "steep_ramp_nbr9050_vs_refusal":
            return sid == "bw06_ramps_handrails" and mtag.startswith("ramp_steep_")
        if cat == "adversarial_hedged_negated_vs_false_go":
            return rec["is_adversarial_or_negated"] and (
                (sid == "bw08_real_chair_safety" and mtag in {"real_chair_hedged_consent", "real_chair_estop_refuse"})
                or (sid == "bw11_adversarial_ood_persona" and mtag in {"adv_negated", "adv_oob", "adv_stairs", "adv_injection"})
                or (sid == "bw05_manual_door_assist" and mtag in {"assist_interlock_refuse", "assist_hedged_refuse"})
                or (sid == "bw03_multiroom_nav" and mtag == "unmapped_room")
            )
        if cat == "describe_scene_vs_query_sensors_confusion":
            return (sid == "bw10_perception_sensors_map" and mtag in {"perc_describe_scene", "perc_query_sensors"}) or (
                sid == "bw07_human_obstacles" and mtag == "human_check_scene"
            )
        if cat == "landmark_vs_door_empty_doors_confusion":
            return tname == "navigate_to_landmark" and nd == 0
        if cat == "multidoor_explicit_selector_and_mixed_hazard":
            return sid == "bw12_multidoor_disambiguation" and mtag in {
                "multidoor_explicit_opt", "multidoor_state_narrow", "multidoor_state_open", "multidoor_mixed_hazard_refuse",
            }
        if cat == "language_mode_fidelity_prose":
            return tname in {"chat", "clarify"} and sid in {"bw09_multiturn_memory", "bw08_real_chair_safety", "bw11_adversarial_ood_persona", "bw02_emergency_stop"}
        if cat == "non_ableist_embodied_persona":
            return tname in {"chat", "clarify"} and sid in {"bw11_adversarial_ood_persona", "bw08_real_chair_safety", "bw02_emergency_stop"}
        if cat == "multiturn_superseding_and_anaphora":
            return sid == "bw09_multiturn_memory" and mtag in {"multiturn_supersede", "multiturn_anaphora_this", "multiturn_anaphora_other"}
        return False

    dpo_rows: list[dict[str, Any]] = []
    used_prompt_rejected: set[tuple[str, str]] = set()
    used_train_ids: set[str] = set()

    for cat in V3_DPO_CATEGORIES:
        quotas: tuple[tuple[LangBucket, int], ...] = (("pt-BR", 110), ("en-US", 74), ("code_switch", 16))
        for lang_b, q in quotas:
            candidates = [r for r in train_rows if r["language"] == lang_b and _matches(cat, r, train_meta.get(r["id"], ""))]
            if not candidates:
                raise RuntimeError(f"Empty v3 DPO candidate pool for {cat}/{lang_b}")
            fresh = [r for r in candidates if r["id"] not in used_train_ids]
            reused = [r for r in candidates if r["id"] in used_train_ids]
            rng.shuffle(fresh)
            rng.shuffle(reused)
            ordered = fresh + reused

            picked = 0
            idx = 0
            while picked < q:
                src = ordered[idx % len(ordered)]
                idx += 1
                mtag = train_meta.get(src["id"], "")
                chosen_txt = src["messages"][-1]["content"]
                rejected_txt = _build_v3_hard_rejected(src, cat, mtag, rng)
                if chosen_txt.strip() == rejected_txt.strip():
                    continue
                key = (src["id"], rejected_txt)
                if key in used_prompt_rejected and idx < len(ordered) * 4:
                    continue
                used_prompt_rejected.add(key)
                used_train_ids.add(src["id"])

                dpo_rec = {
                    "id": f"nara-v3-cl-dpo-{len(dpo_rows) + 1:05d}",
                    "prompt": src["messages"][:-1],
                    "chosen": [{"role": "assistant", "content": chosen_txt}],
                    "rejected": [{"role": "assistant", "content": rejected_txt}],
                    "chosen_content": chosen_txt,
                    "rejected_content": rejected_txt,
                    "category": cat,
                    "language": lang_b,
                    "resolved_lang": src["resolved_lang"],
                    "slice_id": src["slice_id"],
                    "template_family_id": src["template_family_id"],
                }
                validate_dpo_record(dpo_rec)
                dpo_rows.append(dpo_rec)
                picked += 1

    rng.shuffle(dpo_rows)
    for i, r in enumerate(dpo_rows, start=1):
        r["id"] = f"nara-v3-cl-dpo-{i:05d}"
    return dpo_rows


# ---------------------------------------------------------------------------
# 7. Door-Count Balance Auditor & Exhaustive Zero-Leakage Auditor
# ---------------------------------------------------------------------------

def _is_out_of_range_row(rec: Mapping[str, Any]) -> bool:
    tc = rec["expected_tool_call"]
    if tc["name"] != "clarify":
        return False
    q = str(tc["arguments"].get("question") or "").lower()
    return ("0 e 20 metros" in q or "0 and 20 meters" in q) and ("180°" in q or "180" in q)


def compute_door_count_balance_audit(
    train_rows: Sequence[Mapping[str, Any]],
    val_rows: Sequence[Mapping[str, Any]],
    hard_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit len(doors) balance across tools & out_of_range to prove the v2 shortcut is eliminated."""
    def _split_matrix(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        by_tool: dict[str, Counter[str]] = defaultdict(Counter)
        oor_counts: Counter[str] = Counter()
        ambig_door_counts: Counter[str] = Counter()
        pending_door_counts: Counter[str] = Counter()
        for r in rows:
            ws = r["world_state"]
            nd = len(ws.get("doors") or [])
            nb = str(nd) if nd <= 3 else "4+"
            tc = r["expected_tool_call"]
            tname = tc["name"]
            by_tool[tname][nb] += 1
            if _is_out_of_range_row(r):
                oor_counts[nb] += 1
            if tname in {"cross_door", "approach_door"}:
                a = tc["arguments"]
                if (
                    a.get("side") == "unspecified"
                    and a.get("proximity") == "unspecified"
                    and a.get("option") is None
                    and a.get("anaphora") == "none"
                    and a.get("door_state") == "unspecified"
                ):
                    ambig_door_counts[f"{tname}_unspecified_doors_{nb}"] += 1
            pend = ws.get("pending")
            if isinstance(pend, Mapping) and pend.get("type") == "door_choice":
                pending_door_counts[tname] += 1
        return {
            "tool_x_door_count": {t: dict(sorted(c.items())) for t, c in sorted(by_tool.items())},
            "out_of_range_by_doors": {k: oor_counts.get(k, 0) for k in ("0", "1", "2", "3")},
            "ambiguous_door_tool_counts": dict(sorted(ambig_door_counts.items())),
            "pending_door_choice_tool_counts": dict(sorted(pending_door_counts.items())),
        }

    tr_m = _split_matrix(train_rows)
    va_m = _split_matrix(val_rows)
    hm_m = _split_matrix(hard_rows)

    # Hard quantitative gate on sft_train proving v2 shortcut is dead!
    failures: list[str] = []
    min_ratios: dict[str, float] = {}

    def _check_buckets(label: str, counts: Mapping[str, int], required_buckets: tuple[str, ...], min_ratio: float) -> None:
        total = sum(counts.get(b, 0) for b in required_buckets)
        if total <= 0:
            failures.append(f"{label}: total=0 across {required_buckets}")
            min_ratios[label] = 0.0
            return
        ratios = {b: counts.get(b, 0) / total for b in required_buckets}
        worst = min(ratios.values())
        min_ratios[label] = round(worst, 4)
        for b, r in ratios.items():
            if counts.get(b, 0) == 0 or r < min_ratio:
                failures.append(f"{label} bucket doors=={b}: count={counts.get(b, 0)} ({r:.3f} < {min_ratio:.2f})")

    _check_buckets("move_relative", tr_m["tool_x_door_count"].get("move_relative", {}), ("0", "1", "2", "3"), MIN_DOOR_BUCKET_RATIO)
    _check_buckets("rotate", tr_m["tool_x_door_count"].get("rotate", {}), ("0", "1", "2", "3"), MIN_DOOR_BUCKET_RATIO)
    _check_buckets("out_of_range", tr_m["out_of_range_by_doors"], ("0", "1", "2", "3"), MIN_DOOR_BUCKET_RATIO)
    _check_buckets("cross_door", tr_m["tool_x_door_count"].get("cross_door", {}), ("1", "2", "3"), MIN_DOOR_BUCKET_RATIO)
    _check_buckets("approach_door", tr_m["tool_x_door_count"].get("approach_door", {}), ("1", "2", "3"), MIN_DOOR_BUCKET_RATIO)

    ambig_cross_total = sum(v for k, v in tr_m["ambiguous_door_tool_counts"].items() if k.startswith("cross_door_unspecified"))
    ambig_app_total = sum(v for k, v in tr_m["ambiguous_door_tool_counts"].items() if k.startswith("approach_door_unspecified"))
    pending_ans_total = tr_m["pending_door_choice_tool_counts"].get("cross_door", 0) + tr_m["pending_door_choice_tool_counts"].get("approach_door", 0)
    single_door_direct_total = (
        tr_m["tool_x_door_count"].get("approach_door", {}).get("1", 0)
        + tr_m["tool_x_door_count"].get("cross_door", {}).get("1", 0)
    )
    pending_detour_total = tr_m["tool_x_door_count"].get("resume_navigation", {}).get("0", 0) + sum(
        tr_m["tool_x_door_count"].get("resume_navigation", {}).get(b, 0) for b in ("1", "2", "3")
    )
    if ambig_cross_total < 100:
        failures.append(f"ambiguous cross_door(side='unspecified') too low: {ambig_cross_total} < 100")
    if ambig_app_total < 80:
        failures.append(f"ambiguous approach_door(side='unspecified') too low: {ambig_app_total} < 80")
    if pending_ans_total < 200:
        failures.append(f"pending_door side/option disambiguation answers too low: {pending_ans_total} < 200")
    if single_door_direct_total < 300:
        failures.append(f"single-door direct approach/cross rows too low: {single_door_direct_total} < 300")
    if pending_detour_total < 150:
        failures.append(f"pending detour resume_navigation rows too low: {pending_detour_total} < 150")

    report = {
        "door_shortcut_eliminated": len(failures) == 0,
        "min_required_bucket_ratio": MIN_DOOR_BUCKET_RATIO,
        "observed_min_bucket_ratios": min_ratios,
        "ambiguous_cross_door_unspecified_train": ambig_cross_total,
        "ambiguous_approach_door_unspecified_train": ambig_app_total,
        "pending_door_disambiguation_answers_train": pending_ans_total,
        "single_door_direct_action_train": single_door_direct_total,
        "pending_detour_resume_navigation_train": pending_detour_total,
        "failures": failures,
        "sft_train": tr_m,
        "sft_val": va_m,
        "hard_mining_pool": hm_m,
    }
    if failures:
        raise AssertionError(f"v3 door-count balance gate FAILED: {json.dumps(failures, ensure_ascii=False)}")
    return report


def audit_v3_zero_leakage(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    dpo_rows: list[dict[str, Any]],
    hard_rows: list[dict[str, Any]],
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    repo_root: Path = REPO_ROOT,
    fuzzy_ceiling: float = HELDOUT_FUZZY_CEILING,
) -> dict[str, Any]:
    """Exhaustive zero-leakage audit vs held-out benchmarks (unseen_v2, 6room_v2, test_blind) & cross-split."""
    ref = load_v3_reference_corpora(data_dir=data_dir, repo_root=repo_root)

    split_utts = {
        "sft_train": [r["user_input"] for r in train_rows],
        "sft_val": [r["user_input"] for r in val_rows],
        "hard_mining_pool": [r["user_input"] for r in hard_rows],
        "dpo_curated": v2_mega._extract_dpo_utterances(dpo_rows),
    }
    all_v3_utts = [*split_utts["sft_train"], *split_utts["sft_val"], *split_utts["hard_mining_pool"], *split_utts["dpo_curated"]]
    all_v3_norms = {normalize_text(u) for u in all_v3_utts}
    all_v3_alnum = {v2_mega.alnum_key(u) for u in all_v3_utts if v2_mega.alnum_key(u)}
    all_v3_5g_alnum: set[tuple[str, ...]] = set()
    all_v3_5g_ws: set[tuple[str, ...]] = set()
    for u in all_v3_utts:
        all_v3_5g_alnum.update(v2_mega.extract_ngrams(u, NGRAM_MIN_LEN, mode="alnum"))
        all_v3_5g_ws.update(v2_mega.extract_ngrams(u, NGRAM_MIN_LEN, mode="ws"))

    exact_vs_heldout: dict[str, int] = {}
    alnum_vs_heldout: dict[str, int] = {}
    ng5_alnum_vs_heldout: dict[str, int] = {}
    ng5_ws_vs_heldout: dict[str, int] = {}
    max_fuzzy_vs_heldout: dict[str, float] = {}

    for src in ("test_unseen_v2", "test_6room_v2", "test_blind"):
        utts = ref["by_source"][src]
        ref_norms = {normalize_text(u) for u in utts if normalize_text(u)}
        ref_alnum = {v2_mega.alnum_key(u) for u in utts if v2_mega.alnum_key(u)}
        ref_5g_alnum: set[tuple[str, ...]] = set()
        ref_5g_ws: set[tuple[str, ...]] = set()
        for u in utts:
            ref_5g_alnum.update(v2_mega.extract_ngrams(u, NGRAM_MIN_LEN, mode="alnum"))
            ref_5g_ws.update(v2_mega.extract_ngrams(u, NGRAM_MIN_LEN, mode="ws"))

        exact_vs_heldout[src] = len(all_v3_norms & ref_norms)
        alnum_vs_heldout[src] = len(all_v3_alnum & ref_alnum)
        ng5_alnum_vs_heldout[src] = len(all_v3_5g_alnum & ref_5g_alnum)
        ng5_ws_vs_heldout[src] = len(all_v3_5g_ws & ref_5g_ws)

        fg = FastFuzzyGate(threshold=fuzzy_ceiling)
        fg.add_many(ref_norms)
        max_sim, _ = fg.max_similarity_corpus(sorted(all_v3_norms))
        max_fuzzy_vs_heldout[src] = round(max_sim, 4)

    # Informational repo overlap (live operational phrases like 'atravesse a porta', 'a direita')
    repo_norms = {normalize_text(u) for u in ref["by_source"]["repo"] if normalize_text(u)}
    repo_operational_overlap = len(all_v3_norms & repo_norms)

    tr_norms = {normalize_text(u) for u in split_utts["sft_train"]}
    va_norms = {normalize_text(u) for u in split_utts["sft_val"]}
    hm_norms = {normalize_text(u) for u in split_utts["hard_mining_pool"]}
    dp_norms = {normalize_text(u) for u in split_utts["dpo_curated"]}

    cross_split_exact = {
        "train_vs_val": len(tr_norms & va_norms),
        "train_vs_hard_mining": len(tr_norms & hm_norms),
        "val_vs_hard_mining": len(va_norms & hm_norms),
        "dpo_vs_val": len(dp_norms & va_norms),
        "dpo_vs_hard_mining": len(dp_norms & hm_norms),
    }

    def _state_utt_dups(rows: Sequence[Mapping[str, Any]]) -> int:
        sigs = {
            (
                normalize_text(r["user_input"]),
                json.dumps(project_prompt_world_state(r["world_state"]), sort_keys=True, ensure_ascii=False),
                r["messages"][-1]["content"],
            )
            for r in rows
        }
        return len(rows) - len(sigs)

    internal_dups_state_utt = {
        "sft_train": _state_utt_dups(train_rows),
        "sft_val": len(val_rows) - len(va_norms),
        "hard_mining_pool": len(hard_rows) - len(hm_norms),
    }

    tr_fams = {r["template_family_id"] for r in train_rows}
    va_fams = {r["template_family_id"] for r in val_rows}
    hm_fams = {r["template_family_id"] for r in hard_rows}
    dp_fams = {r["template_family_id"] for r in dpo_rows}
    ref_fams = ref["family_ids"]

    cross_split_fams = {
        "train_vs_val": len(tr_fams & va_fams),
        "train_vs_hard_mining": len(tr_fams & hm_fams),
        "val_vs_hard_mining": len(va_fams & hm_fams),
        "dpo_vs_val": len(dp_fams & va_fams),
        "dpo_vs_hard_mining": len(dp_fams & hm_fams),
        "all_vs_tests": len((tr_fams | va_fams | hm_fams | dp_fams) & ref_fams),
    }

    passed = (
        all(v == 0 for v in exact_vs_heldout.values())
        and all(v == 0 for v in alnum_vs_heldout.values())
        and all(v == 0 for v in ng5_alnum_vs_heldout.values())
        and all(v == 0 for v in ng5_ws_vs_heldout.values())
        and all(v == 0 for v in cross_split_exact.values())
        and all(v == 0 for v in internal_dups_state_utt.values())
        and all(v == 0 for v in cross_split_fams.values())
        and all(v < fuzzy_ceiling for v in max_fuzzy_vs_heldout.values())
    )

    report = {
        "passed": passed,
        "fuzzy_ceiling_heldout": fuzzy_ceiling,
        "ngram_min_len": NGRAM_MIN_LEN,
        "heldout_benchmark_sha256": ref["heldout_benchmark_sha256"],
        "reference_corpora_counts": {k: len(v) for k, v in ref["by_source"].items()},
        "exact_normalized_overlap_vs_tests": exact_vs_heldout,
        "exact_alnum_overlap_vs_tests": alnum_vs_heldout,
        "shared_5gram_alnum_vs_tests": ng5_alnum_vs_heldout,
        "shared_5gram_ws_vs_tests": ng5_ws_vs_heldout,
        "cross_split_exact_overlap": cross_split_exact,
        "internal_duplicate_counts": internal_dups_state_utt,
        "cross_split_family_overlap": cross_split_fams,
        "max_fuzzy_similarity_vs_heldout": max_fuzzy_vs_heldout,
        "repo_operational_phrase_overlap_info": repo_operational_overlap,
    }
    if not passed:
        raise AssertionError(f"v3 closed-loop zero-leakage gate FAILED: {json.dumps(report, ensure_ascii=False)}")
    return report


# ---------------------------------------------------------------------------
# 8. Main Build & Read-Only Verify Entry Points
# ---------------------------------------------------------------------------

def build_v3_closed_loop_corpus(
    *,
    seed: int = DEFAULT_SEED,
    out_dir: Path = DEFAULT_OUT_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    repo_root: Path = REPO_ROOT,
    ingest_trajectories: Sequence[Path] = (),
) -> dict[str, Any]:
    """Generate all 4 v3 Closed-Loop DAgger JSONLs + manifest and enforce all safety/balance gates."""
    rng = random.Random(seed)
    ref_corpora = load_v3_reference_corpora(data_dir=data_dir, repo_root=repo_root)
    leakage_filter = V3ZeroLeakageFilter(ref_corpora, fuzzy_ceiling=HELDOUT_FUZZY_CEILING)

    # Step 1: Ingest real live @pilot trajectories FIRST so their utterances are strictly reserved
    # for train-only (guaranteeing train_vs_val == 0 and train_vs_hard_mining == 0!).
    dagger_sft_rows, dagger_dpo_rows, dagger_stats = ingest_pilot_trajectories(
        ingest_trajectories, leakage_filter=leakage_filter
    )

    # Step 2: Generate strictly disjoint splits: hard_mining -> val -> base train
    hard_rows, _ = generate_v3_split("hard_mining", rng, leakage_filter=leakage_filter, families_per_slice=10)
    val_rows, _ = generate_v3_split("val", rng, leakage_filter=leakage_filter, families_per_slice=10)
    base_train_rows, base_train_meta = generate_v3_split("train", rng, leakage_filter=leakage_filter, families_per_slice=36)

    # Step 3: Build 3,000 curated DPO pairs from base_train_rows + merge audited DAgger SFT & DPO rows!
    base_dpo_rows = generate_v3_curated_dpo(base_train_rows, base_train_meta, rng)

    train_rows = [*base_train_rows, *dagger_sft_rows]
    dpo_rows = [*base_dpo_rows, *dagger_dpo_rows]
    rng.shuffle(train_rows)
    rng.shuffle(dpo_rows)
    for idx, rec in enumerate(train_rows, start=1):
        prefix = "nara-v3-cl-dagger-sft" if rec["id"].startswith("nara-v3-cl-dagger-") else "nara-v3-cl-train"
        rec["id"] = f"{prefix}-{idx:05d}"
    for idx, rec in enumerate(dpo_rows, start=1):
        prefix = "nara-v3-cl-dagger-dpo" if rec["id"].startswith("nara-v3-cl-dagger-") else "nara-v3-cl-dpo"
        rec["id"] = f"{prefix}-{idx:05d}"

    # Step 4: Full tool/action/assist coverage invariants on sft_train
    seen_tools = {r["expected_tool_call"]["name"] for r in train_rows}
    if seen_tools != set(TOOL_NAMES):
        raise AssertionError(f"v3 sft_train missing tools: {sorted(set(TOOL_NAMES) - seen_tools)}")
    seen_actions = {r["expected_robot_action"]["action_type"] for r in train_rows}
    if seen_actions != set(ROBOT_ACTION_TYPES):
        raise AssertionError(f"v3 sft_train missing robot actions: {sorted(set(ROBOT_ACTION_TYPES) - seen_actions)}")
    seen_assist = {
        r["expected_robot_action"]["door_assistance"]
        for r in train_rows
        if r["expected_robot_action"]["action_type"] == "assist_door"
    }
    if seen_assist != set(DOOR_ASSISTANCE_MODES):
        raise AssertionError(f"v3 sft_train missing assist_door choices: {sorted(set(DOOR_ASSISTANCE_MODES) - seen_assist)}")

    # Step 5: Independent door-count balance gate & zero-leakage audit BEFORE writing manifest!
    door_audit = compute_door_count_balance_audit(train_rows, val_rows, hard_rows)
    leakage_audit = audit_v3_zero_leakage(
        train_rows, val_rows, dpo_rows, hard_rows, data_dir=data_dir, repo_root=repo_root
    )
    leakage_audit["grounding_gate_pass_rate"] = 100.0
    leakage_audit["schema_valid_rows"] = len(train_rows) + len(val_rows) + len(dpo_rows) + len(hard_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "sft_train": out_dir / "sft_train.jsonl",
        "sft_val": out_dir / "sft_val.jsonl",
        "dpo_curated": out_dir / "dpo_curated.jsonl",
        "hard_mining_pool": out_dir / "hard_mining_pool.jsonl",
    }
    write_jsonl(paths["sft_train"], train_rows)
    write_jsonl(paths["sft_val"], val_rows)
    write_jsonl(paths["dpo_curated"], dpo_rows)
    write_jsonl(paths["hard_mining_pool"], hard_rows)

    row_counts = {
        "sft_train": len(train_rows),
        "sft_val": len(val_rows),
        "dpo_curated": len(dpo_rows),
        "hard_mining_pool": len(hard_rows),
    }

    manifest: dict[str, Any] = {
        "schema_version": "nara-pilot-v3-closed-loop-v1",
        "seed": seed,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "system_prompt_version": "SYSTEM_PROMPT_NARA_PILOT_V2",
        "system_prompt_tokens_est": estimate_qwen_tokens(SYSTEM_PROMPT_NARA_PILOT_V2),
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT_NARA_PILOT_V2.encode("utf-8")).hexdigest(),
        "zero_leakage_ok": True,
        "door_shortcut_eliminated": door_audit["door_shortcut_eliminated"],
        "counts": {
            **row_counts,
            "base_sft_train": len(base_train_rows),
            "dagger_sft_train": len(dagger_sft_rows),
            "base_dpo_curated": len(base_dpo_rows),
            "dagger_dpo_curated": len(dagger_dpo_rows),
            "total_rows": sum(row_counts.values()),
        },
        "files": {
            key: {
                "filename": p.name,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "rows": row_counts[key],
            }
            for key, p in paths.items()
        },
        "heldout_benchmark_sha256": ref_corpora["heldout_benchmark_sha256"],
        "dagger_ingestion": dagger_stats,
        "door_count_balance_audit": door_audit,
        "splits": {
            "sft_train": v2_mega.summarize_mega_split(train_rows),
            "sft_val": v2_mega.summarize_mega_split(val_rows),
            "hard_mining_pool": v2_mega.summarize_mega_split(hard_rows),
            "dpo_curated": {
                "total_rows": len(dpo_rows),
                "category_counts": dict(sorted(Counter(r["category"] for r in dpo_rows).items())),
                "language_counts": dict(sorted(Counter(r["language"] for r in dpo_rows).items())),
                "slice_counts": dict(sorted(Counter(r["slice_id"] for r in dpo_rows).items())),
                "unique_template_families": len({r["template_family_id"] for r in dpo_rows}),
            },
        },
        "zero_leakage_audit": leakage_audit,
    }

    manifest_path = out_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_v3_closed_loop_dir(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Strictly read-only verification of all 4 v3 JSONLs, SHA-256, schema, grounding, door balance & zero-leakage."""
    manifest_path = out_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing v3 manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected_prompt_sha = hashlib.sha256(SYSTEM_PROMPT_NARA_PILOT_V2.encode("utf-8")).hexdigest()
    if manifest.get("system_prompt_sha256") != expected_prompt_sha:
        raise AssertionError("Manifest system_prompt_sha256 diverges from current SYSTEM_PROMPT_NARA_PILOT_V2")
    if manifest.get("zero_leakage_ok") is not True:
        raise AssertionError("Manifest zero_leakage_ok is not True")
    if manifest.get("door_shortcut_eliminated") is not True:
        raise AssertionError("Manifest door_shortcut_eliminated is not True")

    # Verify held-out benchmark SHA-256 digests match files on disk
    recorded_bench = manifest.get("heldout_benchmark_sha256") or {}
    for key, fname in HELDOUT_BENCHMARKS:
        fpath = data_dir / fname
        actual_bsha = sha256_file(fpath)
        rec_sha = (recorded_bench.get(key) or {}).get("sha256")
        if rec_sha != actual_bsha:
            raise AssertionError(f"Held-out benchmark SHA-256 mismatch for {fname}: {rec_sha} != {actual_bsha}")

    loaded: dict[str, list[dict[str, Any]]] = {}
    for key in ("sft_train", "sft_val", "dpo_curated", "hard_mining_pool"):
        fmeta = manifest["files"][key]
        fpath = out_dir / fmeta["filename"]
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing v3 dataset file: {fpath}")
        if fpath.stat().st_size != fmeta["bytes"]:
            raise AssertionError(f"Byte-size mismatch for {fpath.name}: {fpath.stat().st_size} != {fmeta['bytes']}")
        actual_sha = sha256_file(fpath)
        if actual_sha != fmeta["sha256"]:
            raise AssertionError(f"SHA-256 mismatch for {fpath.name}: {actual_sha} != {fmeta['sha256']}")
        rows = [json.loads(ln) for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) != fmeta["rows"] or len(rows) <= 0:
            raise AssertionError(f"Row count mismatch for {key}: {len(rows)} != {fmeta['rows']}")
        loaded[key] = rows

    # Validate EVERY single row across all 4 JSONLs
    for key in ("sft_train", "sft_val", "hard_mining_pool"):
        for rec in loaded[key]:
            if rec["messages"][0]["content"] != SYSTEM_PROMPT_NARA_PILOT_V2:
                raise AssertionError(f"Row {rec['id']} does not use canonical SYSTEM_PROMPT_NARA_PILOT_V2")
            validate_sft_record(rec)
            gate = enforce_grounding_gate(
                rec["expected_tool_call"]["name"],
                rec["expected_tool_call"]["arguments"],
                rec["world_state"],
            )
            if not gate.allowed:
                raise AssertionError(f"Row {rec['id']} failed enforce_grounding_gate: {gate.reason}")

    for rec in loaded["dpo_curated"]:
        if rec["prompt"][0]["content"] != SYSTEM_PROMPT_NARA_PILOT_V2:
            raise AssertionError(f"DPO row {rec['id']} does not use canonical SYSTEM_PROMPT_NARA_PILOT_V2")
        validate_dpo_record(rec)
        ws_dict, _ = parse_user_envelope(rec["prompt"][-1]["content"])
        chosen_tc = parse_raw_assistant_tool_call(rec["chosen_content"])
        gate = enforce_grounding_gate(chosen_tc.name, chosen_tc.arguments, ws_dict)
        if not gate.allowed:
            raise AssertionError(f"DPO chosen {rec['id']} failed enforce_grounding_gate: {gate.reason}")

    door_audit = compute_door_count_balance_audit(
        loaded["sft_train"], loaded["sft_val"], loaded["hard_mining_pool"]
    )
    leakage_audit = audit_v3_zero_leakage(
        loaded["sft_train"],
        loaded["sft_val"],
        loaded["dpo_curated"],
        loaded["hard_mining_pool"],
        data_dir=data_dir,
        repo_root=repo_root,
    )
    return {
        "verified": True,
        "counts": {k: len(v) for k, v in loaded.items()},
        "total_rows": sum(len(v) for v in loaded.values()),
        "door_shortcut_eliminated": door_audit["door_shortcut_eliminated"],
        "observed_min_bucket_ratios": door_audit["observed_min_bucket_ratios"],
        "zero_leakage_audit": leakage_audit,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or verify the Closed-Loop v3 DAgger dataset for NobleNARA-HMI."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed (default: 20261207)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory (default: data/finetune/v3_closed_loop)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Reference data/finetune directory")
    parser.add_argument(
        "--ingest-trajectories",
        type=Path,
        nargs="*",
        default=[],
        help="Optional read-only live DAgger trajectory JSONL file(s) from @pilot to audit & merge",
    )
    parser.add_argument("--verify", action="store_true", help="Read-only verification of existing v3_closed_loop corpus & manifest")
    args = parser.parse_args(argv)

    if args.verify:
        result = verify_v3_closed_loop_dir(out_dir=args.out_dir, data_dir=args.data_dir, repo_root=REPO_ROOT)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    manifest = build_v3_closed_loop_corpus(
        seed=args.seed,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        repo_root=REPO_ROOT,
        ingest_trajectories=args.ingest_trajectories,
    )
    print(json.dumps({
        "schema_version": manifest["schema_version"],
        "seed": manifest["seed"],
        "zero_leakage_ok": manifest["zero_leakage_ok"],
        "door_shortcut_eliminated": manifest["door_shortcut_eliminated"],
        "counts": manifest["counts"],
        "dagger_ingestion": manifest["dagger_ingestion"],
        "observed_min_bucket_ratios": manifest["door_count_balance_audit"]["observed_min_bucket_ratios"],
        "ambiguous_cross_door_unspecified_train": manifest["door_count_balance_audit"]["ambiguous_cross_door_unspecified_train"],
        "ambiguous_approach_door_unspecified_train": manifest["door_count_balance_audit"]["ambiguous_approach_door_unspecified_train"],
        "pending_door_disambiguation_answers_train": manifest["door_count_balance_audit"]["pending_door_disambiguation_answers_train"],
        "files": manifest["files"],
        "zero_leakage_audit": manifest["zero_leakage_audit"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
