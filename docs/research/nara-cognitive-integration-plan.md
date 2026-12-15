# NARA cognitive integration: reviewed implementation and research plan

Reviewed 2026-11-06, `AULO-LLM`, base `ffd33e7` plus the uncommitted working tree. This document supersedes the deterministic metric-command routing described in the initial Phase 1 report; it preserves that report as historical evidence.

## Project contract

A user can ask questions while a NARA mission runs, request a measured movement, or refer to an observed portal/landmark. The local language model selects typed tools; the executor resolves coordinates and owns motion. Independent geometric checks and an explicit emergency latch can veto movement. The site shows detections on their actual source image and retains observations with capture pose and visit identity. Preserve the GIPAR interface, panorama, login and ROS topic configuration.

The current repair scope is reliable release acknowledgement, directional slow reverse away from a frontal obstruction, visible door hypotheses versus measured openings, and conversational tool routing. Complete room recognition, arbitrary natural-language task execution, autonomous inspection around any object, hardware safety certification and drone integration are not delivered claims.

## Research coverage

ProjectZero job: `nara-cognitive-grounding-20261106`. Input plan/context: adjacent JSON files. Retained provider envelopes: `nara-sim/evidence/projectzero/{brief,perception-result,synthesis}.json`.

| Component / requirements | Research stage | Actual coverage | Remaining evidence |
| --- | --- | --- | --- |
| C1 dialogue: grounded tool use, cancellation, natural Portuguese | `cognitive` | Interrupted after controller loss; no completed source review retained | ProjectZero did not establish a reusable cognitive implementation |
| C2 perception: RGB-D doors, tracked objects, visit memory | `perception` | 3 pinned repositories; 2 with code citations; 10 distinct authored guidance files, 5 whole files delivered/presented | Worker stopped at 64 calls; strict useful-review counts are **0 repositories and 0 guidance reviews**. Partial snippets do not satisfy the whole component |
| C1/C2 supplementary inspection by the coding agent | Separate from ProjectZero | RAI tool graph file; yolo_ros 3D plugin; ConceptGraphs README; three license files | Not an exhaustive repository audit; no benchmark or complete Jazzy integration established |
| C3 control ownership / C4 HMI observability | Local checkout and tests | Gateway/final writer/React interaction reviewed and exercised | No exact-pose physical reverse trial; no human usability study |

The target of 10–15 useful sources per component was not achieved. Native quality scores, relevance, whole-file delivery, reviewed behavior and running software are separate measures. Do not inflate the counts with superficial candidates. No external skill was installed or approved as authority. ProjectZero found ROS-oriented guidance, including `Leehyunbin0131/claude-ros2-skills`, but this session does not claim its complete practical evaluation or adoption. Local project skills guided diagnosis, source review and Obsidian recording.

## Source decisions

| Source / immutable revision | Inspected scope and useful mechanism | Decision and limits |
| --- | --- | --- |
| [AmSach/voxelnav](https://github.com/AmSach/voxelnav/tree/f6d9d4715e4cf6398c63148e474b97f629c7b595) | ProjectZero excerpts from `test_standalone.cpp`, `src/costmap_plugin.cpp`: voxel representation, coordinate conversion and confidence thresholds | Reference only. Do not turn semantic confidence into collision-free space. MIT reported by metadata; not a complete license/code audit. README timing is not our measurement |
| [RICHKUNG/ros2-autonomous-pick-and-place](https://github.com/RICHKUNG/ros2-autonomous-pick-and-place/tree/28f4645d40918651161a1d47a97d8d58f4944d83) | Partial `rne_final_pkg/rne_final_pkg/door_test.py` and `yolo_client.py` excerpts: visual offsets and distance interface | Defer reuse: not proof of unique doorway crossing or robust multiview tracking. MIT metadata only |
| [mowglinext/mowglinext](https://github.com/mowglinext/mowglinext/tree/8d78819a124ca3b4f7f3b02d095aefa16c69f770) | `AGENTS.md`, `gui/CLAUDE.md` architecture guidance around UI/ROS responsibilities | Reference only, no imported instructions. License unresolved (`NOASSERTION`) |
| [RobotecAI/rai](https://github.com/RobotecAI/rai/blob/b018729833742c6f71e1e9f332ee2b435676fb4f/src/rai_core/rai/agents/langchain/core/react_agent.py) | `create_react_runnable`: binds tools, branches from LLM to tool runner, returns to conversation | Adopt the tool-first boundary as a design reference, not the whole agent. Our movement ownership/cancellation remains deterministic. Earlier `conversational_agent.py` is deprecated. Apache-2.0 license inspected; no source transplanted |
| [mgonzs13/yolo_ros](https://github.com/mgonzs13/yolo_ros/blob/94d2dd500cb26027ee9c019f4d3a02029ac615cc/yolo_ros/src/plugins/detect_3d_plugin.cpp) | Synchronized detections/depth, 16UC1/32FC1 conversion, 3D boxes transformed into target frame | Retain this separation in the current adapter. Do not copy latest-TF lookup into a delayed capture pipeline: our timestamps matter. MIT repository license inspected; detector/weights licenses remain separate. Package not installed |
| [ConceptGraphs](https://github.com/concept-graphs/concept-graphs/tree/93277a02bd89171f8121e84203121cf7af9ebb5d) | README describes posed RGB-D object/scene graphs | Future comparison for persistent semantic memory. README and MIT license only; not implementation code review, not a lightweight ROS drop-in |

Supplementary downloaded sources and provenance are under `nara-sim/evidence/projectzero/supplement/`. These three sources were investigated independently; they are not reported as ProjectZero discoveries.

## Architecture and tool choices

```mermaid
flowchart LR
    U[Chat / manual controls] --> API[Gateway]
    API --> LLM[Qwen local + tool declarations]
    LLM --> V[Pydantic + observed-ID validation]
    V --> E[Measured skill / Nav2]
    E --> S[Independent final writer]
    S --> R[ROS robot]
    R --> P[RGB-D detector worker]
    P --> M[Capture-bound visit memory]
    M --> LLM
    P --> UI[Timestamp-matched camera overlay]
    R --> S
```

| Layer | Choice | Reason and boundary |
| --- | --- | --- |
| Cognition | Existing Python/LangGraph + native Ollama tool calling | Native tool declarations allow conversation or an action; Pydantic validates all accepted actions. No paid API. RAI is a reference, not a second orchestrator |
| Robotics | ROS 2 Jazzy / Nav2 C++ with existing Python adapters | Retain proven Actions and callbacks. A Rust rewrite would add integration risk without measured benefit; defer it until profiling identifies a useful native boundary |
| Vision | Optional YOLO11n worker + registered depth/TF; calibrated OpenCV frame fallback | Keeps inference outside motor control. yolo_ros is a possible future packaging alternative; adopting the whole stack now would duplicate state and transport |
| Semantic interpretation | Local VLM on events, persisted observations | More expensive than detector-only frames. ConceptGraphs offers a comparison direction; no dependency added |
| HMI | Existing React plus lightweight graph SVG and matching capture overlay | Keeps UI identity, avoids another visualization framework. Node highlighting follows actual execution events |
| Research | ProjectZero CLI fallback, primary repositories/docs | MCP failed with missing `XDG_RUNTIME_DIR`; CLI retained partial evidence. No paid research API introduced |

State ownership: one motion mission at a time, with an epoch invalidated by explicit stop. A concurrent chat request is read-only: any requested movement is rejected until the current mission ends. Ordinary obstacle braking stops that command, without permanently latching all directions. The final writer checks sensor freshness and body trajectory independently. Straight reverse can be limited to 0.08 m/s only when the existing egress predicate shows increasing clearance; rear obstruction, stale data and emergency stop still veto it.

Capture ownership: source image, depth, TF, pose and visit ID are acquired before inference. Overlay frames are retained briefly and retrieved by timestamp; expired images are not decorated with newer boxes. Pure 2D door candidates never create metric portals. Only geometrically measured, temporally supported portals can emit crossing events. Detector observations supplement, rather than replace, event-driven VLM descriptions. A room label remains a hypothesis.

Latency is bounded operationally by timeouts and small queues, not by a hard real-time claim. Read-only concurrent questions may still queue behind local inference; a per-session queue and persistent conversation history remain work items. Retries must not duplicate movement or reinterpret a canceled epoch.

## Work packages and observable acceptance

| ID | Behavior / files | Status and acceptance evidence |
| --- | --- | --- |
| T1 (C1) | `backend/agent/intent.py`, `context.py`, `state.py`: model-first tools, metric grounding, typed failure, no model-generated speeds | Implemented. 16/16 selected local utterances passed parser+guard expectations, including typos; 14/16 and 15/16 earlier runs retained. Median 367.53 ms, max 6914.53 ms. No robot execution in this corpus and no universal language claim |
| T2 (C3) | `useRobotControl.ts`, API state contract: enabled+epoch ACK; stop wins late ACK | Implemented and browser verified with mocked motion. Releasing twice is not needed to enter WASD; failed acknowledgement never enables control |
| T3 (C3) | `nara_safety.py`, final bridge and hold-to-reverse UI | Implemented. Geometric fixtures and browser checks cover frontal-margin egress, rear veto, stale sensors, emergency latch, release and competing keys. Exact screenshot pose still needs a supervised simulation trial |
| T4 (C2/C4) | Door candidates, measured openings, annotated image endpoint | Implemented and live image checked: two RGB-D measured corridor openings, one YOLO proposal and one calibrated visual fallback. This is a new corridor capture, not the user's earlier obstacle pose. Detector audit still weak: precision .50, recall .25 on four manually annotated apertures |
| T5 (C2) | `record_detector_view`: distinct capture history and multi-view object support | Implemented with unit fixtures; persistence inspected with 122 keyframes. This does not establish correct room partitioning or object recognition throughout the museum |
| T6 (C1/C4) | Read-only conversation during motion; simple LangGraph page | Implemented, cancellation/concurrency and graph routing/highlight tests. Persistent multi-turn dialogue and real microphone acceptance remain open |
| T7 (C1/C2) | `node_cross_door`: observed portal -> approach/exit Actions | Implemented; contract tests separate arrival, new transition, cancellation and geometry veto. Integrated unique-transition trial remains pending; earlier trial recorded duplicate portals |
| T8 (C2) | Door dataset and controlled recognition experiment | Next research/implementation task. Human labels, negatives, oblique/occluded views; split by trajectory/room. Preserve old pilot as baseline. Publish precision/recall per view class and end-to-end geometry rejection rate. Stop calling detection robust until held-out evidence exists |
| T9 (C2) | Active object inspection and revisit identity | Proposed, dependent on T8 and reliable localization. Select only known-free poses; cap inspection budget, honor cancellation and compare against stationary detection. Accept one room identity on a return visit and one crossing event per actual doorway traversal; do not use object counts alone as room identity |

T8/T9 require new evaluation data, not more guessed prompt rules. The existing simulated world should not be used as ground-truth input to the runtime detector. Ground truth can be used separately for evaluation if clearly labeled. The old weak-label training set is not an independent test set.

## Reproduction and handoff

- Run `bash tools/verify_cognitive_tests.sh` for isolated ROS/Python regressions; `npm run build --prefix frontend`; `node tools/check_hmi_controls.cjs` for browser interactions with motion intercepted.
- `tools/check_natural_intents.py` measures the local model without actuation. Archive original negative and positive results before changing the corpus.
- `bash run_cognitive_demo.sh` starts the demonstration, not a movement trial. Physical simulated-motion acceptance scripts require their explicit flag and an idle operator session.
- Preserve source snapshots, model digests, timestamps and SHA-256 manifests under the new evidence archive. Do not overwrite the earlier DWB/Phase 1 trial provenance with today's implementation.

Research is partial; a reviewed repair plan and its delivered subset are available. Runtime camera evidence is available, but complete perception/navigation acceptance is not. The next decisive experiment is a held-out doorway sequence with per-frame labels and unique crossing counts, followed by supervised slow reverse at the user's blocked pose. It cannot be replaced by another passing mock test.
