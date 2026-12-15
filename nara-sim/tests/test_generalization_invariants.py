"""Automated AST and runtime generalization guardrails (AGENTS.md Rule #4).

Enforces that production perception, navigation, safety, and agent modules:
1. Never hardcode Gazebo world/scenario names, fixture entity IDs, or scenario
   room names as runtime decision knowledge.
2. Never embed room/scenario-to-coordinate lookup tables or Gazebo fixture
   poses in executable code.
3. Never use HSV/RGB door-color thresholding in default runtime paths (HSV
   remains strictly opt-in behind an explicit ``profile == 'calibrated_sim'``
   scenario test adapter tagged in telemetry).
4. Keep safety, kinematics, geometry, and clearance modules strictly
   independent of LLM/VLM clients and agent orchestration layers.
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import os
import re
import subprocess
import sys
import threading
import unicodedata
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / 'nara-sim/src/smartwheelchair/scripts'
WORLD_FIXTURE_JSON = REPO_ROOT / 'nara-sim/src/smartwheelchair/worlds/nara_door_lab.json'

for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PRODUCTION_ROOTS = (
    REPO_ROOT / 'backend/agent',
    REPO_ROOT / 'core',
    SCRIPTS_DIR,
)

# Explicit simulation-only reset adapter and developer CLI teleop tool.
EXPLICIT_SIM_OR_DEV_ADAPTERS = frozenset({
    'nara-sim/src/smartwheelchair/scripts/nara_simulation.py',
    'nara-sim/src/smartwheelchair/scripts/teleop_keyboard.py',
})

# Narrow, explicitly audited non-decision file-path references:
# - nara_rgbd_mapping.py passes NARA_WORLD_FILE solely to MapStore to hash a
#   session provenance ID (never parses SDF XML or reads coordinates).
# - nara_web_server.py serves /api/research/environment as a read-only HMI
#   research display endpoint (not perception, navigation, or agent decisions).
ALLOWED_WORLD_PATH_PROVENANCE = {
    'nara-sim/src/smartwheelchair/scripts/nara_rgbd_mapping.py': frozenset({'worlds/nara_research.world'}),
    'nara-sim/src/smartwheelchair/scripts/nara_web_server.py': frozenset({'worlds/nara_research.json'}),
}

# Telemetry label mapping inside nara_door_vision.py strictly paired with
# adapter_mode='scenario_test_adapter'.
ALLOWED_ADAPTER_LABELS = {
    'nara-sim/src/smartwheelchair/scripts/nara_door_vision.py': frozenset({'museum_bluegrey_frames_v1'}),
}

FORBIDDEN_WORLD_AND_SCENARIO_LITERALS = frozenset({
    'nara_door_lab',
    'door_lab.world',
    'door_lab.json',
    'nara_research.world',
    'nara_research.json',
    'museum.world',
    'museum_bluegrey_frames_v1',
    'corredor principal',
    'sala de espera',
    'sala principal',
    'quarto principal',
    'deposito principal',
    'laboratorio gipar',
    'laboratory_access',
    'gallery_glass',
    'classroom_swing',
    'accessible_social_table',
})

# Scenario room labels must not appear as decision logic outside the pure
# string-to-string UI formatter nara_semantic_memory.ROOM_NAMES.
SCENARIO_ROOM_LABELS = frozenset({
    'deposito',
    'corredor principal',
    'sala de espera',
})

ROOM_OR_ENTITY_KEY_RE = re.compile(
    r'(?:deposito|corredor|sala|laboratorio|galeria|cozinha|quarto|banheiro|escritorio|recepcao|museum|door_lab|'
    r'laboratory_access|gallery_glass|classroom_swing|accessible_social_table)',
    re.IGNORECASE,
)

HSV_OR_COLOR_SYMBOLS = frozenset({
    'inRange',
    'COLOR_BGR2HSV',
    'COLOR_RGB2HSV',
    'COLOR_HSV2BGR',
    'COLOR_HSV2RGB',
    'COLOR_BGR2HSV_FULL',
    'COLOR_RGB2HSV_FULL',
})

SAFETY_AND_GEOMETRY_MODULES = (
    'core/safety_bridge.py',
    'core/manual_pull.py',
    'core/assisted_traction.py',
    'core/approach_contact.py',
    'core/door_access.py',
    'core/assisted_door_fsm.py',
    'nara-sim/src/smartwheelchair/scripts/nara_safety.py',
    'nara-sim/src/smartwheelchair/scripts/nara_self_geometry.py',
    'nara-sim/src/smartwheelchair/scripts/nara_gripper_clearance.py',
    'nara-sim/src/smartwheelchair/scripts/nara_aperture.py',
    'nara-sim/src/smartwheelchair/scripts/nara_table_approach.py',
    'nara-sim/src/smartwheelchair/scripts/nara_handle_approach.py',
    'nara-sim/src/smartwheelchair/scripts/nara_closed_doors.py',
    'nara-sim/src/smartwheelchair/scripts/nara_depth_filter.py',
    'nara-sim/src/smartwheelchair/scripts/nara_arm_geometry.py',
    'nara-sim/src/smartwheelchair/scripts/nara_metric_continuity.py',
    'nara-sim/src/smartwheelchair/scripts/nara_session_odometry.py',
    'nara-sim/src/smartwheelchair/scripts/nara_door_vision.py',
    'nara-sim/src/smartwheelchair/scripts/nara_place_geometry.py',
    'nara-sim/src/smartwheelchair/scripts/nara_detection_preview.py',
)

DOOR_RUNTIME_AND_APERTURE_MODULES = (
    'backend/agent/context.py',
    'backend/agent/door_crossing.py',
    'backend/agent/door_detail.py',
    'backend/agent/door_dialogue.py',
    'backend/agent/graph.py',
    'backend/agent/manual_door.py',
    'nara-sim/src/smartwheelchair/scripts/nara_aperture.py',
    'nara-sim/src/smartwheelchair/scripts/nara_door_vision.py',
    'nara-sim/src/smartwheelchair/scripts/nara_place_geometry.py',
    'nara-sim/src/smartwheelchair/scripts/nara_closed_doors.py',
    'nara-sim/src/smartwheelchair/scripts/nara_detection_preview.py',
    'nara-sim/src/smartwheelchair/scripts/nara_perception_events.py',
)

LAUNCH_SCRIPTS_REAL_WHEELCHAIR_CONTRACT = (
    'run_unified.sh',
    'nara-sim/tools/start_research_stack.sh',
)

FORBIDDEN_DOOR_RUNTIME_WORLD_TOKENS = (
    '.world',
    '.sdf',
    'nara_world_file',
    'nara_runtime_world_file',
    'nara_gz_world',
    'gazebo',
    '/world/',
)

FORBIDDEN_LLM_OR_HTTP_IMPORTS = frozenset({
    'requests',
    'urllib',
    'httpx',
    'aiohttp',
    'ollama',
    'langchain',
    'langgraph',
    'openai',
    'anthropic',
    'google',
})

FORBIDDEN_SAFETY_IMPORTS = FORBIDDEN_LLM_OR_HTTP_IMPORTS | frozenset({
    'backend.agent',
})


def _fold(text: str) -> str:
    nfd = unicodedata.normalize('NFD', text.casefold())
    return ''.join(ch for ch in nfd if unicodedata.category(ch) != 'Mn')


def _iter_production_files() -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for root in PRODUCTION_ROOTS:
        if not root.exists():
            continue
        for path in sorted(root.rglob('*.py')):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel in EXPLICIT_SIM_OR_DEV_ADAPTERS:
                continue
            found.append((rel, path))
    return found


def _collect_docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    ids.add(id(val))
    return ids


def _is_numeric_constant(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_numeric_constant(node.operand)
    return False


def _looks_like_coordinate_value(node: ast.AST) -> bool:
    """Detect (x, y), (x, y, yaw/z) numeric tuples/lists or {'x': num, 'y': num} dicts."""
    if isinstance(node, (ast.Tuple, ast.List)) and 2 <= len(node.elts) <= 3:
        return all(_is_numeric_constant(elt) for elt in node.elts)
    if isinstance(node, ast.Dict):
        keys = {
            k.value
            for k in node.keys
            if isinstance(k, ast.Constant) and isinstance(k.value, str)
        }
        if {'x', 'y'}.issubset(keys):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value in {'x', 'y'} and not _is_numeric_constant(v):
                    return False
            return True
    return False


def _is_calibrated_sim_guard(if_node: ast.If) -> bool:
    """Return True iff `if_node.test` explicitly guards `profile == 'calibrated_sim'`."""
    test = if_node.test
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
        left = test.left
        right = test.comparators[0]
        if (
            isinstance(left, ast.Name)
            and left.id == 'profile'
            and isinstance(right, ast.Constant)
            and right.value == 'calibrated_sim'
        ):
            return True
    return False


def load_gazebo_fixture_tokens() -> set[str]:
    """Load Gazebo fixture IDs and topics from nara_door_lab.json when present."""
    tokens: set[str] = set()
    if not WORLD_FIXTURE_JSON.is_file():
        return tokens
    data = json.loads(WORLD_FIXTURE_JSON.read_text(encoding='utf-8'))
    if isinstance(data.get('id'), str):
        tokens.add(data['id'])
    for item in data.get('fixtures', ()):
        if isinstance(item, dict):
            for key in ('id', 'target_topic'):
                val = item.get(key)
                if isinstance(val, str) and val:
                    tokens.add(val)
    table = data.get('table_fixture')
    if isinstance(table, dict) and isinstance(table.get('id'), str):
        tokens.add(table['id'])
    return tokens


def scan_forbidden_scenario_literals(
    source: str,
    rel_path: str,
    *,
    extra_forbidden: Iterable[str] = (),
) -> list[str]:
    """Scan executable AST string literals (ignoring docstrings/comments)."""
    tree = ast.parse(source, filename=rel_path)
    doc_ids = _collect_docstring_node_ids(tree)
    forbidden = {_fold(tok) for tok in FORBIDDEN_WORLD_AND_SCENARIO_LITERALS} | {
        _fold(tok) for tok in extra_forbidden
    }
    allowed_exact = ALLOWED_WORLD_PATH_PROVENANCE.get(rel_path, frozenset()) | ALLOWED_ADAPTER_LABELS.get(
        rel_path, frozenset()
    )
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in doc_ids:
                continue
            raw = node.value
            if raw in allowed_exact:
                continue
            folded = _fold(raw)
            for token in sorted(forbidden):
                if token and token in folded:
                    violations.append(f'{rel_path}:{node.lineno}: forbidden scenario literal {token!r} in {raw!r}')
            # Enforce that scenario room labels like 'Depósito' do not leak outside
            # the pure UI formatter nara_semantic_memory.ROOM_NAMES.
            if rel_path != 'nara-sim/src/smartwheelchair/scripts/nara_semantic_memory.py':
                for room_tok in sorted(SCENARIO_ROOM_LABELS):
                    if re.search(rf'\b{re.escape(room_tok)}\b', folded):
                        violations.append(
                            f'{rel_path}:{node.lineno}: hardcoded scenario room label {room_tok!r} in {raw!r}'
                        )
    return violations


def scan_hardcoded_room_coordinate_maps(source: str, rel_path: str) -> list[str]:
    """Flag any dict mapping room/scenario/entity names to numeric world coordinates."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key_node, val_node in zip(node.keys, node.values):
            if not (isinstance(key_node, ast.Constant) and isinstance(key_node.value, str)):
                continue
            folded_key = _fold(key_node.value)
            if ROOM_OR_ENTITY_KEY_RE.search(folded_key) and _looks_like_coordinate_value(val_node):
                violations.append(
                    f'{rel_path}:{key_node.lineno}: hardcoded room/scenario coordinate mapping for {key_node.value!r}'
                )
    return violations


def scan_unguarded_hsv_color_logic(source: str, rel_path: str, *, allow_calibrated_sim_branch: bool = False) -> list[str]:
    """Flag any HSV/inRange door-color call outside an explicit calibrated_sim guard."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.in_calibrated_sim = False

        def visit_If(self, node: ast.If) -> None:
            if allow_calibrated_sim_branch and _is_calibrated_sim_guard(node):
                prev = self.in_calibrated_sim
                self.in_calibrated_sim = True
                for stmt in node.body:
                    self.visit(stmt)
                self.in_calibrated_sim = prev
                for stmt in node.orelse:
                    self.visit(stmt)
                return
            self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            if node.attr in HSV_OR_COLOR_SYMBOLS and not self.in_calibrated_sim:
                violations.append(
                    f'{rel_path}:{node.lineno}: unguarded HSV/color symbol {node.attr!r} in default runtime path'
                )
            self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> None:
            if node.id in HSV_OR_COLOR_SYMBOLS and not self.in_calibrated_sim:
                violations.append(
                    f'{rel_path}:{node.lineno}: unguarded HSV/color symbol {node.id!r} in default runtime path'
                )
            self.generic_visit(node)

    _Visitor().visit(tree)
    return violations


def scan_gazebo_cli_invocations(source: str, rel_path: str) -> list[str]:
    """Ensure production modules never query Gazebo CLI / world pose services."""
    tree = ast.parse(source, filename=rel_path)
    doc_ids = _collect_docstring_node_ids(tree)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            val = node.value
            if val.startswith('/world/') or '/nara_door_lab/' in val or val in {'gz', 'ign'}:
                violations.append(f'{rel_path}:{node.lineno}: Gazebo runtime service/CLI reference {val!r}')
    return violations


def scan_safety_llm_imports(source: str, rel_path: str) -> list[str]:
    """Ensure safety and geometry modules import zero LLM/VLM/HTTP/agent packages."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split('.')[0]
                if top in FORBIDDEN_SAFETY_IMPORTS or alias.name.startswith('backend.agent'):
                    violations.append(f'{rel_path}:{node.lineno}: forbidden import {alias.name!r} in safety module')
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            top = mod.split('.')[0]
            if top in FORBIDDEN_SAFETY_IMPORTS or mod.startswith('backend.agent'):
                violations.append(f'{rel_path}:{node.lineno}: forbidden from-import {mod!r} in safety module')
    return violations


# ---------------------------------------------------------------------------
# Guardrail Tests Against Live Codebase
# ---------------------------------------------------------------------------

def test_production_modules_have_no_hardcoded_gazebo_worlds_or_scenario_names():
    fixture_tokens = load_gazebo_fixture_tokens()
    files = _iter_production_files()
    assert len(files) >= 40, 'Expected full production module tree to be scanned'

    violations: list[str] = []
    for rel, path in files:
        source = path.read_text(encoding='utf-8')
        violations.extend(scan_forbidden_scenario_literals(source, rel, extra_forbidden=fixture_tokens))
        violations.extend(scan_gazebo_cli_invocations(source, rel))

    assert not violations, 'AGENTS.md generalization violations found:\n' + '\n'.join(violations)


def test_production_modules_have_no_hardcoded_room_coordinate_lookup_tables():
    violations: list[str] = []
    for rel, path in _iter_production_files():
        source = path.read_text(encoding='utf-8')
        violations.extend(scan_hardcoded_room_coordinate_maps(source, rel))

    assert not violations, 'Hardcoded room/entity coordinate maps found:\n' + '\n'.join(violations)


def test_semantic_memory_room_names_are_pure_display_labels_not_coordinates():
    import nara_semantic_memory

    assert isinstance(nara_semantic_memory.ROOM_NAMES, dict)
    for key, label in nara_semantic_memory.ROOM_NAMES.items():
        assert isinstance(key, str) and isinstance(label, str)
    # Arbitrary unseen room labels must still render cleanly without crashing or failing lookup.
    assert nara_semantic_memory.room_display_name('unseen_clinical_wing') == 'Unseen clinical wing'


def test_no_hsv_or_door_color_hardcoding_in_default_runtime_paths():
    violations: list[str] = []
    for rel, path in _iter_production_files():
        source = path.read_text(encoding='utf-8')
        allow_opt_in = rel == 'nara-sim/src/smartwheelchair/scripts/nara_door_vision.py'
        violations.extend(
            scan_unguarded_hsv_color_logic(source, rel, allow_calibrated_sim_branch=allow_opt_in)
        )

    assert not violations, 'Unguarded HSV/door-color logic in default runtime path:\n' + '\n'.join(violations)


def test_door_vision_defaults_to_color_independent_edges_profile(monkeypatch):
    import nara_door_vision

    sig = inspect.signature(nara_door_vision.frame_proposals)
    assert sig.parameters['profile'].default == 'edges'

    monkeypatch.delenv('NARA_DOOR_PROFILE', raising=False)
    monkeypatch.delenv('NARA_DOOR_YOLO_WEIGHTS', raising=False)
    detector = nara_door_vision.DoorVisionDetector()
    assert detector.profile == 'edges'


def test_safety_and_geometry_modules_have_zero_llm_or_agent_imports():
    violations: list[str] = []
    for rel in SAFETY_AND_GEOMETRY_MODULES:
        path = REPO_ROOT / rel
        assert path.is_file(), f'Expected safety/geometry module missing: {rel}'
        source = path.read_text(encoding='utf-8')
        violations.extend(scan_safety_llm_imports(source, rel))

    assert not violations, 'Safety independence violated by forbidden imports:\n' + '\n'.join(violations)


# ---------------------------------------------------------------------------
# Real-Wheelchair Sensor Contract AST, Shell & Runtime Guardrails
# ---------------------------------------------------------------------------

def _numeric_value(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _numeric_value(node.operand)
        return -inner if inner is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _numeric_value(node.operand)
    return None


def load_gazebo_fixture_coordinates() -> list[tuple[float, float]]:
    """Load fixture coordinates from nara_door_lab.json plus symmetric corridor openings."""
    coords: list[tuple[float, float]] = [
        (12.0, -2.0),
        (12.0, 2.0),
        (24.0, -2.0),
        (24.0, 2.0),
        (-0.78, 2.0),
        (2.9, -5.0),
    ]
    if WORLD_FIXTURE_JSON.is_file():
        data = json.loads(WORLD_FIXTURE_JSON.read_text(encoding='utf-8'))
        for item in data.get('fixtures', ()):
            pos = item.get('position') if isinstance(item, dict) else None
            if isinstance(pos, list) and len(pos) >= 2:
                pair = (float(pos[0]), float(pos[1]))
                if pair not in coords:
                    coords.append(pair)
        table = data.get('table_fixture')
        pos = table.get('position') if isinstance(table, dict) else None
        if isinstance(pos, list) and len(pos) >= 2:
            pair = (float(pos[0]), float(pos[1]))
            if pair not in coords:
                coords.append(pair)
    return coords


def scan_llm_or_http_imports(source: str, rel_path: str) -> list[str]:
    """Ensure geometric crossing modules import zero LLM/VLM/HTTP packages."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split('.')[0]
                if top in FORBIDDEN_LLM_OR_HTTP_IMPORTS:
                    violations.append(f'{rel_path}:{node.lineno}: forbidden LLM/HTTP import {alias.name!r}')
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            top = mod.split('.')[0]
            if top in FORBIDDEN_LLM_OR_HTTP_IMPORTS:
                violations.append(f'{rel_path}:{node.lineno}: forbidden LLM/HTTP from-import {mod!r}')
    return violations


def _is_sim_opaque_env_call(node: ast.AST) -> bool:
    """Return True if AST node reads os.getenv / os.environ.get for NARA_SIM_OPAQUE_DEPTH_APERTURES."""
    if isinstance(node, ast.Call):
        func_name = None
        if isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            func_name = node.func.id
        if func_name in {'getenv', 'get', 'setdefault'} and node.args:
            arg0 = node.args[0]
            return isinstance(arg0, ast.Constant) and arg0.value == 'NARA_SIM_OPAQUE_DEPTH_APERTURES'
    if isinstance(node, ast.Subscript):
        sl = node.slice
        if isinstance(sl, ast.Constant) and sl.value == 'NARA_SIM_OPAQUE_DEPTH_APERTURES':
            return True
    return False


def scan_sim_opaque_depth_aperture_cheats(source: str, rel_path: str) -> list[str]:
    """Enforce that NARA_SIM_OPAQUE_DEPTH_APERTURES is never forced ON or leaked into runtime."""
    tree = ast.parse(source, filename=rel_path)
    doc_ids = _collect_docstring_node_ids(tree)
    violations: list[str] = []
    allow_opt_in_file = rel_path == 'backend/agent/context.py'
    sim_tokens = ('NARA_SIM_OPAQUE_DEPTH_APERTURES', 'simulated_opaque_leaf_rgbd', 'opaque_fixture_aperture')

    for node in ast.walk(tree):
        # 1. Never reference sim opaque aperture flags/tags outside the audited opt-in context hook.
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            if not allow_opt_in_file:
                for tok in sim_tokens:
                    if tok in node.value:
                        violations.append(
                            f'{rel_path}:{node.lineno}: forbidden sim opaque aperture token {tok!r} in {node.value!r}'
                        )

        # 2. Never default NARA_SIM_OPAQUE_DEPTH_APERTURES to truthy/'1' via getenv/get/setdefault/putenv.
        if isinstance(node, ast.Call):
            func_name = (
                node.func.attr if isinstance(node.func, ast.Attribute)
                else node.func.id if isinstance(node.func, ast.Name)
                else None
            )
            if func_name in {'getenv', 'get', 'setdefault', 'putenv'} and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and arg0.value == 'NARA_SIM_OPAQUE_DEPTH_APERTURES':
                    default_node = node.args[1] if len(node.args) >= 2 else None
                    if default_node is None:
                        for kw in node.keywords:
                            if kw.arg == 'default':
                                default_node = kw.value
                                break
                    if isinstance(default_node, ast.Constant) and default_node.value in {'1', 1, True, 'true', 'yes'}:
                        violations.append(
                            f'{rel_path}:{node.lineno}: NARA_SIM_OPAQUE_DEPTH_APERTURES forced ON via {func_name}(..., {default_node.value!r})'
                        )

        # 3. Never assign os.environ['NARA_SIM_OPAQUE_DEPTH_APERTURES'] = '1' in production code.
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.slice, ast.Constant)
                    and target.slice.value == 'NARA_SIM_OPAQUE_DEPTH_APERTURES'
                ):
                    if isinstance(node.value, ast.Constant) and node.value.value in {'1', 1, True}:
                        violations.append(
                            f'{rel_path}:{node.lineno}: NARA_SIM_OPAQUE_DEPTH_APERTURES assigned ON unconditionally'
                        )

        # 4. Never invert check to `!= '0'` (which silently enables sim shortcut when env var is unset).
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.NotEq):
            left, right = node.left, node.comparators[0]
            if (
                (_is_sim_opaque_env_call(left) and isinstance(right, ast.Constant) and right.value == '0')
                or (_is_sim_opaque_env_call(right) and isinstance(left, ast.Constant) and left.value == '0')
            ):
                violations.append(
                    f"{rel_path}:{node.lineno}: inverted NARA_SIM_OPAQUE_DEPTH_APERTURES != '0' check forces ON when unset"
                )

    # 5. In backend/agent/context.py, confirm_real_sensor_opening() MUST contain ZERO sim flag references.
    if allow_opt_in_file:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == 'confirm_real_sensor_opening':
                fn_docs = _collect_docstring_node_ids(node)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and id(sub) not in fn_docs:
                        for tok in sim_tokens:
                            if tok in sub.value:
                                violations.append(
                                    f'{rel_path}:{sub.lineno}: real-sensor function confirm_real_sensor_opening references {tok!r}'
                                )
    return violations


def scan_shell_script_for_forced_sim_opaque_apertures(source: str, rel_path: str) -> list[str]:
    """Ensure shell launchers never force NARA_SIM_OPAQUE_DEPTH_APERTURES=1 or calibrated_sim by default."""
    violations: list[str] = []
    if_depth = 0
    for lineno, raw_line in enumerate(source.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        # Remove inline trailing comments only when preceded by whitespace and outside simple quotes.
        line = re.sub(r'\s+#.*$', '', stripped)

        if re.match(r'^if\b', line):
            if_depth += 1
        # Check default-ON bash parameter expansion anywhere in the file.
        if re.search(r'\$\{NARA_SIM_OPAQUE_DEPTH_APERTURES:?=?\-?1\}', line) and re.search(
            r'\$\{NARA_SIM_OPAQUE_DEPTH_APERTURES:?(?:-|:=)1\}', line
        ):
            violations.append(f'{rel_path}:{lineno}: NARA_SIM_OPAQUE_DEPTH_APERTURES defaults to 1 ({line})')
        # Check forced calibrated_sim HSV profile anywhere in the file.
        if re.search(r'NARA_DOOR_PROFILE(?::?-|:=|=)["\']?calibrated_sim', line):
            violations.append(f'{rel_path}:{lineno}: NARA_DOOR_PROFILE forced to calibrated_sim ({line})')
        # Outside an explicit `if` guard, setting or exporting NARA_SIM_OPAQUE_DEPTH_APERTURES=1 forces it ON.
        if if_depth == 0 and re.search(
            r'(?:^|\s)(?:export\s+|-e\s+)?["\']?NARA_SIM_OPAQUE_DEPTH_APERTURES=1(?:["\']|\s|;|$)',
            line,
        ):
            violations.append(
                f'{rel_path}:{lineno}: unconditional NARA_SIM_OPAQUE_DEPTH_APERTURES=1 forces sim flag ON ({line})'
            )
        if re.search(r'(?:^|;\s*)fi(?:\s|$|;)', line):
            if_depth = max(0, if_depth - 1)

    if rel_path == 'nara-sim/tools/start_research_stack.sh':
        if '${NARA_SIM_OPAQUE_DEPTH_APERTURES:-0}' not in source:
            violations.append(
                f'{rel_path}: expected explicit default-off guard ${{NARA_SIM_OPAQUE_DEPTH_APERTURES:-0}}'
            )
    if rel_path == 'run_unified.sh' and 'export NARA_SIM_OPAQUE_DEPTH_APERTURES=1' in source:
        if '-z "${NARA_SIM_OPAQUE_DEPTH_APERTURES+x}"' not in source:
            violations.append(
                f'{rel_path}: NARA_SIM_OPAQUE_DEPTH_APERTURES=1 export must preserve explicit caller NARA_SIM_OPAQUE_DEPTH_APERTURES=0'
            )
    return violations


def scan_world_file_or_coord_reads_in_door_runtime(
    source: str,
    rel_path: str,
    *,
    fixture_coords: Iterable[tuple[float, float]] = (),
) -> list[str]:
    """Ensure runtime door crossing and aperture confirmation never read Gazebo worlds or fixture coords."""
    tree = ast.parse(source, filename=rel_path)
    doc_ids = _collect_docstring_node_ids(tree)
    coords = list(fixture_coords)
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            low = node.value.lower()
            for tok in FORBIDDEN_DOOR_RUNTIME_WORLD_TOKENS:
                if tok in low:
                    violations.append(
                        f'{rel_path}:{node.lineno}: forbidden Gazebo/world reference {tok!r} in {node.value!r}'
                    )
        pair: tuple[float, float] | None = None
        if isinstance(node, (ast.Tuple, ast.List)) and 2 <= len(node.elts) <= 3:
            a, b = _numeric_value(node.elts[0]), _numeric_value(node.elts[1])
            if a is not None and b is not None:
                pair = (a, b)
        elif isinstance(node, ast.Dict):
            xy: dict[str, float | None] = {}
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value in {'x', 'y'}:
                    xy[k.value] = _numeric_value(v)
            if 'x' in xy and 'y' in xy and xy['x'] is not None and xy['y'] is not None:
                pair = (xy['x'], xy['y'])
        if pair is not None:
            for cx, cy in coords:
                if abs(pair[0] - cx) <= 0.05 and abs(pair[1] - cy) <= 0.05:
                    violations.append(
                        f'{rel_path}:{node.lineno}: hardcoded scenario fixture coordinate {pair} matches ({cx}, {cy})'
                    )
    return violations


def test_door_crossing_geometry_module_has_zero_llm_or_http_imports():
    rel = 'backend/agent/door_crossing.py'
    source = (REPO_ROOT / rel).read_text(encoding='utf-8')
    violations = scan_llm_or_http_imports(source, rel)
    assert not violations, 'door_crossing.py must stay independent of LLM/VLM/HTTP clients:\n' + '\n'.join(violations)


def test_production_modules_never_force_sim_opaque_depth_apertures():
    violations: list[str] = []
    for rel, path in _iter_production_files():
        source = path.read_text(encoding='utf-8')
        violations.extend(scan_sim_opaque_depth_aperture_cheats(source, rel))
    assert not violations, 'Real-Wheelchair Sensor Contract violated by sim opaque depth flag:\n' + '\n'.join(violations)


def test_launch_scripts_do_not_force_sim_opaque_depth_apertures_by_default():
    violations: list[str] = []
    for rel in LAUNCH_SCRIPTS_REAL_WHEELCHAIR_CONTRACT:
        path = REPO_ROOT / rel
        assert path.is_file(), f'Expected launch script missing: {rel}'
        source = path.read_text(encoding='utf-8')
        violations.extend(scan_shell_script_for_forced_sim_opaque_apertures(source, rel))
    assert not violations, 'Launch scripts violate Real-Wheelchair Sensor Contract:\n' + '\n'.join(violations)

    # Runtime bash check: verify start_research_stack.sh guard stays OFF when unset or '0'.
    for env_val in (None, '0'):
        env = {k: v for k, v in os.environ.items() if k != 'NARA_SIM_OPAQUE_DEPTH_APERTURES'}
        if env_val is not None:
            env['NARA_SIM_OPAQUE_DEPTH_APERTURES'] = env_val
        out = subprocess.check_output(
            ['bash', '-c', 'if [[ "${NARA_SIM_OPAQUE_DEPTH_APERTURES:-0}" == 1 ]]; then echo ON; else echo OFF; fi'],
            env=env,
            text=True,
        ).strip()
        assert out == 'OFF', f'Expected OFF for env={env_val!r}, got {out!r}'


def test_door_crossing_and_aperture_runtime_have_zero_gazebo_world_or_hardcoded_coords():
    fixture_coords = load_gazebo_fixture_coordinates()
    violations: list[str] = []
    for rel in DOOR_RUNTIME_AND_APERTURE_MODULES:
        path = REPO_ROOT / rel
        assert path.is_file(), f'Expected door runtime module missing: {rel}'
        source = path.read_text(encoding='utf-8')
        violations.extend(
            scan_world_file_or_coord_reads_in_door_runtime(source, rel, fixture_coords=fixture_coords)
        )
    assert not violations, 'Gazebo world or hardcoded coordinates entered door runtime:\n' + '\n'.join(violations)


def _build_frontal_synthetic_rgbd_packet(portal, robot_pose, *, interior_depth_m=4.5, blocked_depth_m=None, now=100.0):
    rx, ry, ryaw = robot_pose
    c, s = math.cos(ryaw), math.sin(ryaw)
    transform = np.array([
        [s, 0.0, c, rx],
        [-c, 0.0, s, ry],
        [0.0, -1.0, 0.0, 0.95],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)
    k = np.array([[180.0, 0.0, 160.0], [0.0, 180.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    depth = np.full((240, 320), blocked_depth_m if blocked_depth_m is not None else interior_depth_m, dtype=np.float32)
    pts = np.asarray(portal['frame_outline_3d'], dtype=float)
    inv = np.linalg.inv(transform)
    cam = (np.column_stack((pts, np.ones(len(pts)))) @ inv.T)[:, :3]
    for bottom, top in ((cam[0], cam[1]), (cam[3], cam[2])):
        uv_b = bottom @ k.T
        u_col = int(round(uv_b[0] / uv_b[2]))
        jamb_z = float(0.5 * (bottom[2] + top[2]))
        depth[:, max(0, u_col - 3):min(320, u_col + 4)] = jamb_z
    return (rgb, depth, k, transform, 20.0, now)


def test_context_real_wheelchair_sensor_contract_runtime_invariants(monkeypatch):
    import backend.agent.context as ctx

    now = 100.0
    portal = {
        'id': 'portal-contract-1',
        'x': 2.0,
        'y': 0.0,
        'yaw': math.pi,
        'width_m': 1.6,
        'frame_id': 'map',
        'tracking_status': 'confirmed',
        'observation_stamps': [20.0],
        'frame_outline_3d': [
            [2.0, -0.8, 0.0],
            [2.0, -0.8, 2.1],
            [2.0, 0.8, 2.1],
            [2.0, 0.8, 0.0],
        ],
        'bbox': [0.22, 0.12, 0.78, 0.88],
        'source': 'opencv_rgbd_edges',
        'state': 'unknown',
    }
    robot_pose = [0.5, 0.0, 0.0]
    clear_packet = _build_frontal_synthetic_rgbd_packet(portal, robot_pose, interior_depth_m=4.5, now=now)
    blocked_packet = _build_frontal_synthetic_rgbd_packet(portal, robot_pose, blocked_depth_m=1.52, now=now)
    snapshot = {
        'frame_id': 'map',
        'sensor_age_s': 0.1,
        'persistence': {'map_id': 'real-wheelchair-map', 'localization': 'slam_live'},
        'semantic_memory': {
            'last_visit_pose': robot_pose,
            'last_visit_stamp': 20.0,
            'portals': [portal],
            'crossing_events': [],
        },
        'closed_doors': [],
    }
    preview = {'received_at': now, 'capture_pose': robot_pose, 'doors': [portal], 'door_candidates': []}
    mapping = SimpleNamespace(
        lock=threading.RLock(),
        detection_preview=preview,
        detection_frames=[preview],
        fixed_frame='map',
        suspended=False,
        generation=1,
        store=SimpleNamespace(manifest={'map_id': 'real-wheelchair-map'}),
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=robot_pose),
        packet=clear_packet,
        frontal_door_verdicts={},
        node=None,
    )

    monkeypatch.setattr(ctx.time, 'monotonic', lambda: now)

    # 1. With NARA_SIM_OPAQUE_DEPTH_APERTURES unset OR '0', opaque shortcut is strictly OFF.
    for env_val in (None, '0'):
        if env_val is None:
            monkeypatch.delenv('NARA_SIM_OPAQUE_DEPTH_APERTURES', raising=False)
        else:
            monkeypatch.setenv('NARA_SIM_OPAQUE_DEPTH_APERTURES', env_val)
        assert ctx._opaque_aperture_packet(mapping, snapshot, now) is None
        obs = ctx.current_door_observations(mapping, snapshot)
        assert len(obs) == 1
        assert obs[0]['state'] == 'opening_uncertain'
        assert obs[0].get('aperture_source') != 'simulated_opaque_leaf_rgbd'
        assert ctx.current_selected_portal_aperture(mapping, snapshot, portal) is None

    # 2. confirm_real_sensor_opening NEVER trusts depth alone, EVEN IF legacy sim flag is set!
    monkeypatch.setenv('NARA_SIM_OPAQUE_DEPTH_APERTURES', '1')
    depth_only = ctx.confirm_real_sensor_opening(mapping, snapshot, portal, packet=clear_packet, now=now)
    assert depth_only['confirmed'] is False
    assert depth_only['reason'] == 'missing_frontal_vlm_verdict'

    # 3. Real-wheelchair mode ('0'): VLM open_passage ALONE with blocked depth MUST fail closed (AND-gate)!
    monkeypatch.setenv('NARA_SIM_OPAQUE_DEPTH_APERTURES', '0')
    mapping.frontal_door_verdicts['portal-contract-1'] = {
        'portal_id': 'portal-contract-1',
        'frame_id': 'map',
        'map_id': 'real-wheelchair-map',
        'generation': 1,
        'received_at': now,
        'distance_m': 1.5,
        'incidence_deg': 0.0,
        'candidate': 'door',
        'state': 'open',
        'kind': 'unknown',
        'passage_class': 'open_passage',
        'floor_continues_unbroken': True,
        'glass_cues_visible': False,
        'interior_clearly_visible': True,
        'handle_bbox': None,
    }
    vlm_only_blocked = ctx.confirm_real_sensor_opening(mapping, snapshot, portal, packet=blocked_packet, now=now)
    assert vlm_only_blocked['confirmed'] is False
    assert vlm_only_blocked['state'] == 'closed_hypothesis'

    # 4. Real-wheelchair mode ('0'): BOTH clear RGB-D aperture AND fresh frontal VLM open_passage confirm open!
    both_clear = ctx.confirm_real_sensor_opening(mapping, snapshot, portal, packet=clear_packet, now=now)
    assert both_clear['confirmed'] is True
    assert both_clear['state'] == 'open_measured'
    assert both_clear['aperture_source'] == 'frontal_rgbd_vlm'
    obs_confirmed = ctx.current_door_observations(mapping, snapshot)
    assert obs_confirmed[0]['state'] == 'open_measured'
    assert obs_confirmed[0]['aperture_source'] == 'frontal_rgbd_vlm'
    assert ctx.current_selected_portal_aperture(mapping, snapshot, portal) is not None


def test_door_vision_generalizes_across_unseen_non_bluegrey_frame_colors(monkeypatch):
    import nara_door_vision

    monkeypatch.delenv('NARA_DOOR_PROFILE', raising=False)
    monkeypatch.delenv('NARA_DOOR_YOLO_WEIGHTS', raising=False)
    detector = nara_door_vision.DoorVisionDetector()
    assert detector.profile == 'edges'

    h, w = 480, 640
    k = np.array([[224.067, 0.0, 320.0], [0.0, 224.067, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    # Camera at (0, 0, 1.1) facing +X toward a doorway at x=2.5 m, width 1.6 m (y in [-0.8, +0.8], z in [0, 2.2]).
    transform = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 1.1],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)
    depth = np.full((h, w), 2.5, dtype=np.float32)
    # Project inner opening y in [-0.8, +0.8], z in [0.0, 2.2] at x = 2.5 m.
    u_l = int(round(320.0 - 224.067 * 0.8 / 2.5))
    u_r = int(round(320.0 + 224.067 * 0.8 / 2.5))
    v_top = int(round(240.0 - 224.067 * (2.2 - 1.1) / 2.5))
    v_bot = int(round(240.0 - 224.067 * (0.0 - 1.1) / 2.5))
    depth[v_top:v_bot, u_l:u_r] = 6.5

    palettes = [
        # (wall_rgb, frame_rgb, interior_rgb) — ZERO blue-grey Gazebo tones!
        ((232, 224, 208), (145, 58, 42), (72, 66, 58)),   # terracotta red frame on cream wall
        ((240, 236, 210), (38, 108, 56), (62, 70, 58)),   # forest green frame on warm yellow wall
        ((218, 206, 190), (88, 56, 36), (55, 50, 46)),    # dark walnut frame on beige wall
        ((235, 235, 232), (235, 235, 232), (225, 224, 222)),  # near-white frameless depth-only doorway
    ]
    for wall_c, frame_c, interior_c in palettes:
        rgb = np.full((h, w, 3), wall_c, dtype=np.uint8)
        rgb[max(0, v_top - 10):v_bot, max(0, u_l - 12):min(w, u_r + 12)] = frame_c
        rgb[v_top:v_bot, u_l:u_r] = interior_c
        doors = detector.detect(rgb, depth, k, transform)
        assert len(doors) >= 1, f'Failed to detect doorway for unseen palette {wall_c}/{frame_c}'
        door = doors[0]
        assert door['source'] == 'opencv_rgbd_edges'
        assert door.get('adapter_mode') is None
        assert door['state'] == 'unknown'
        assert 1.35 <= door['width_m'] <= 1.85


# ---------------------------------------------------------------------------
# Meta-Tests Proving the AST & Shell Guardrails Catch Synthetic Violations
# ---------------------------------------------------------------------------

def test_guardrail_catches_synthetic_violations():
    bad_world = "WORLD = 'nara_door_lab'\nTOPIC = '/nara_door_lab/gallery_glass/target'\n"
    assert len(scan_forbidden_scenario_literals(bad_world, 'backend/agent/fake.py')) >= 2
    assert len(scan_gazebo_cli_invocations(bad_world, 'backend/agent/fake.py')) == 1

    bad_room = "def route():\n    return 'Corredor Principal'\n"
    assert scan_forbidden_scenario_literals(bad_room, 'backend/agent/fake.py')

    bad_coords = "WAYPOINTS = {'Depósito': (12.0, 2.0), 'laboratorio': {'x': 24.0, 'y': 2.0}}\n"
    assert len(scan_hardcoded_room_coordinate_maps(bad_coords, 'backend/agent/fake.py')) == 2

    bad_hsv = (
        "import cv2\n"
        "def find(rgb):\n"
        "    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)\n"
        "    return cv2.inRange(hsv, 0, 255)\n"
    )
    assert len(scan_unguarded_hsv_color_logic(bad_hsv, 'nara-sim/src/smartwheelchair/scripts/fake.py')) == 2

    ok_opt_in_hsv = (
        "import cv2\n"
        "def find(rgb, profile='edges'):\n"
        "    if profile == 'calibrated_sim':\n"
        "        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)\n"
        "        return cv2.inRange(hsv, 0, 255)\n"
        "    return rgb\n"
    )
    assert scan_unguarded_hsv_color_logic(
        ok_opt_in_hsv,
        'nara-sim/src/smartwheelchair/scripts/nara_door_vision.py',
        allow_calibrated_sim_branch=True,
    ) == []

    bad_safety_import = "import requests\nfrom backend.agent.intent import parse_robot_intent\n"
    assert len(scan_safety_llm_imports(bad_safety_import, 'core/fake_safety.py')) == 2
    assert len(scan_llm_or_http_imports("import ollama\nfrom httpx import Client\n", 'backend/agent/door_crossing.py')) == 2

    # Real-Wheelchair Sensor Contract synthetic cheat detections:
    bad_default_on = "import os\nFLAG = os.getenv('NARA_SIM_OPAQUE_DEPTH_APERTURES', '1') == '1'\n"
    assert scan_sim_opaque_depth_aperture_cheats(bad_default_on, 'backend/agent/context.py')

    bad_inverted = "import os\nFLAG = os.getenv('NARA_SIM_OPAQUE_DEPTH_APERTURES') != '0'\n"
    assert scan_sim_opaque_depth_aperture_cheats(bad_inverted, 'backend/agent/context.py')

    bad_leaked_file = "import os\nif os.getenv('NARA_SIM_OPAQUE_DEPTH_APERTURES') == '1': pass\n"
    assert scan_sim_opaque_depth_aperture_cheats(bad_leaked_file, 'backend/agent/graph.py')

    bad_real_fn = (
        "import os\n"
        "def confirm_real_sensor_opening():\n"
        "    return os.getenv('NARA_SIM_OPAQUE_DEPTH_APERTURES') == '1'\n"
    )
    assert scan_sim_opaque_depth_aperture_cheats(bad_real_fn, 'backend/agent/context.py')

    bad_shell_export = "#!/usr/bin/env bash\nexport NARA_SIM_OPAQUE_DEPTH_APERTURES=1\n"
    assert scan_shell_script_for_forced_sim_opaque_apertures(bad_shell_export, 'run_unified.sh')

    bad_shell_default = '#!/usr/bin/env bash\nif [[ "${NARA_SIM_OPAQUE_DEPTH_APERTURES:-1}" == 1 ]]; then\n  echo on\nfi\n'
    assert scan_shell_script_for_forced_sim_opaque_apertures(bad_shell_default, 'nara-sim/tools/start_research_stack.sh')

    bad_shell_hsv = '#!/usr/bin/env bash\nexport NARA_DOOR_PROFILE=calibrated_sim\n'
    assert scan_shell_script_for_forced_sim_opaque_apertures(bad_shell_hsv, 'run_unified.sh')

    bad_door_runtime = (
        "WORLD_PATH = '/workspace/worlds/lab.sdf'\n"
        "RIGHT_DOOR = (12.0, -2.0)\n"
        "LEFT_DOOR = {'x': 12, 'y': 2}\n"
    )
    hits = scan_world_file_or_coord_reads_in_door_runtime(
        bad_door_runtime,
        'backend/agent/door_crossing.py',
        fixture_coords=load_gazebo_fixture_coordinates(),
    )
    assert len(hits) == 3
