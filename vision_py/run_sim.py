"""
run_sim.py — End-to-End Space Inspector Runner (C++17 Core <-> Python Vision)

Wires the compiled C++17 `cpp_core/mission_brain` binary to the Python 3
simulation (`sim_world.py`), detector (`detector.py`), and OpenCV HUD (`hud.py`)
via plain JSON-lines over stdin/stdout so every message is traceable.

Usage:
  # Interactive OpenCV window (press S to start mission)
  python3 vision_py/run_sim.py --auto-start

  # Headless terminal trace (auto-starts, exits when DOCKED)
  python3 vision_py/run_sim.py --headless --auto-start --max-seconds 60

  # Optional: inspect recorded replay telemetry file
  python3 vision_py/run_sim.py --replay data/mission_replay.json --headless
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

from detector import DefectDetector
from sim_world import SimWorld


def _stdout_reader(proc: subprocess.Popen, out_q: queue.Queue) -> None:
    """Background reader thread so pipe I/O never stalls the render loop."""
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line:
            continue
        try:
            out_q.put(json.loads(line))
        except json.JSONDecodeError:
            print(f"[WARN] Non-JSON stdout line from C++ core: {line}", file=sys.stderr)


def send_json(proc: subprocess.Popen, msg: Dict, verbose: bool = False) -> None:
    assert proc.stdin is not None
    line = json.dumps(msg)
    proc.stdin.write(line + "\n")
    proc.stdin.flush()
    if verbose:
        print(f"[SUB->CPP] {line}", file=sys.stderr)


def run_replay(replay_path: str) -> int:
    path = Path(replay_path)
    if not path.exists():
        print(f"[WARN] Replay file not found: {path}", file=sys.stderr)
        return 1

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        print(f"[STATE] Loaded replay '{path}' with {len(data)} frame records.", file=sys.stderr)
        for sample in data[:3]:
            print("[REPLAY]", json.dumps(sample))
    elif isinstance(data, dict):
        print(f"[STATE] Loaded replay '{path}' keys={list(data.keys())}", file=sys.stderr)
        print("[REPLAY]", json.dumps(data)[:400])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Space Inspector C++17 + Python 3 Simulator")
    parser.add_argument("--brain", default="cpp_core/mission_brain", help="Path to compiled C++ binary")
    parser.add_argument("--dt", type=float, default=0.10, help="Sim timestep in seconds (SI)")
    parser.add_argument("--rate-hz", type=float, default=10.0, help="Wall-clock loop rate in Hz")
    parser.add_argument("--auto-start", action="store_true", help="Immediately send START command")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="Optional sim time cap (0=unlimited)")
    parser.add_argument("--verbose", action="store_true", help="Print every JSON-line sent to C++")
    parser.add_argument("--replay", default="", help="Optional path to data/mission_replay.json")
    args = parser.parse_args()

    if args.replay:
        return run_replay(args.replay)

    brain_path = Path(args.brain)
    if not brain_path.exists():
        print(
            f"[ERROR] C++ binary not found at '{brain_path}'. Compile it first:\n"
            "  g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic cpp_core/mission_brain.cpp -o cpp_core/mission_brain",
            file=sys.stderr,
        )
        return 1

    # Import HUD only when GUI is requested (lets headless mode run without X11)
    hud = None
    poll_key_command = None
    if not args.headless:
        from hud import SpaceInspectorHUD, poll_key_command as _poll_key
        hud = SpaceInspectorHUD()
        poll_key_command = _poll_key

    world = SimWorld()
    detector = DefectDetector()

    # stderr=None forwards C++ [SUB]/[PUB]/[STATE] logs straight to this terminal
    proc = subprocess.Popen(
        [str(brain_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        bufsize=1,
    )

    out_q: queue.Queue = queue.Queue()
    reader = threading.Thread(target=_stdout_reader, args=(proc, out_q), daemon=True)
    reader.start()

    latest_cmd_vel: Dict = {
        "topic": "/inspector/cmd_vel",
        "linear": {"x": 0.0, "y": 0.0, "z": 0.0},
        "angular": {"x": 0.0, "y": 0.0, "z": 0.0},
    }
    latest_state: Dict = {"state": "IDLE", "waypoint_index": 0, "total_waypoints": 6}
    seen_finding_keys = set()
    total_findings = 0

    period_s = 1.0 / max(1.0, args.rate_hz)

    try:
        if args.auto_start:
            send_json(
                proc,
                {
                    "topic": "/inspector/mission_cmd",
                    "timestamp": 0.0,
                    "frame_id": "base_link",
                    "command": "START",
                },
                verbose=True,
            )

        while proc.poll() is None:
            loop_t0 = time.monotonic()

            # 1. Step 2D physics with latest /inspector/cmd_vel from C++
            world.step(latest_cmd_vel, args.dt)

            # 2. Publish synchronized /inspector/imu and /inspector/odom -> C++
            send_json(proc, world.imu_message(), verbose=args.verbose)
            send_json(proc, world.odom_message(), verbose=args.verbose)

            # 3. Render synchronized RGB / Thermal / Depth & run hybrid detector
            bundle = world.render_cameras()
            findings = detector.detect(bundle, robot_pose=world.pose)
            for f in findings:
                # Throttle duplicate alerts per waypoint + class so logs stay readable
                key = (latest_state.get("waypoint_index", 0), f.class_id)
                if key not in seen_finding_keys and f.class_id != 0 and f.confidence >= 0.50:
                    seen_finding_keys.add(key)
                    total_findings += 1
                    det_msg = detector.to_detection_message(f, bundle.timestamp)
                    send_json(proc, det_msg, verbose=True)

            # 4. Drain outbound JSON-lines from C++ (/inspector/cmd_vel, /inspector/state)
            deadline = time.monotonic() + 0.015
            while True:
                try:
                    msg = out_q.get(timeout=max(0.0, deadline - time.monotonic()))
                except queue.Empty:
                    break
                topic = msg.get("topic")
                if topic == "/inspector/cmd_vel":
                    latest_cmd_vel = msg
                elif topic == "/inspector/state":
                    latest_state = msg
                    if msg.get("state") == "IDLE":
                        seen_finding_keys.clear()
                        total_findings = 0

            # 5. Render optional OpenCV HUD & handle hotkeys
            if hud is not None and poll_key_command is not None:
                frame = hud.render(world, bundle, findings, latest_state, latest_cmd_vel, total_findings)
                key = hud.show(frame)
                should_quit, user_cmd = poll_key_command(key, world.timestamp)
                if should_quit:
                    break
                if user_cmd is not None:
                    if user_cmd.get("command") == "RESET":
                        world.reset()
                        seen_finding_keys.clear()
                        total_findings = 0
                    send_json(proc, user_cmd, verbose=True)

            # 6. Headless auto-exit conditions
            if args.headless and latest_state.get("state") == "DOCKED":
                print(
                    f"[STATE] Mission complete (DOCKED) at t={world.timestamp:.2f}s "
                    f"with {total_findings} unique findings.",
                    file=sys.stderr,
                )
                break
            if args.max_seconds > 0.0 and world.timestamp >= args.max_seconds:
                print(f"[STATE] Reached --max-seconds={args.max_seconds:.1f}s", file=sys.stderr)
                break

            elapsed = time.monotonic() - loop_t0
            if elapsed < period_s:
                time.sleep(period_s - elapsed)

    except KeyboardInterrupt:
        print("[STATE] Interrupted by user.", file=sys.stderr)
    finally:
        if hud is not None:
            hud.close()
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
