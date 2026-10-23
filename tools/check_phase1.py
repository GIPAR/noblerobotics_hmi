"""Acceptance smoke with installed Qwen/Ollama. Parses text; never imports ROS.

Usage: python3 tools/check_phase1.py --output /tmp/nara-phase1-live.json
Unit tests are separate and mock Ollama: tools/test_intent_parser.py.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent
from backend.agent.state import RobotAction
from test_intent_parser import ACCEPTANCE_CASES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("NARA_LLM_MODEL", "qwen2.5:3b"))
    parser.add_argument("--base-url", default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = []
    for text, expected_action, expected_distance in ACCEPTANCE_CASES:
        started = time.perf_counter()
        parsed = parse_robot_intent(text, model=args.model, base_url=args.base_url)
        elapsed_ms = (time.perf_counter() - started) * 1000
        plan = RobotAction.model_validate(parsed.action.model_dump())
        matched = not parsed.error and plan.action_type == expected_action and plan.distance_m == expected_distance
        record = {"command": text, "action": plan.model_dump(), "typed": True,
                  "correct": matched, "source": parsed.source, "error": parsed.error,
                  "elapsed_ms": round(elapsed_ms, 3)}
        results.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    report = {"model": args.model, "typed": sum(row["typed"] for row in results),
              "correct": sum(row["correct"] for row in results), "total": len(results),
              "robot_execution": False, "results": results}
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, ensure_ascii=False))
    return 0 if report["correct"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
