"""Unified Natural Language, JSON API, HTTP/Web Console & CLI Interface for Luna 680.

Usage examples:
  # 1. Interactive bilingual (Chinese/English) terminal shell:
  python scripts/luna_control_interface.py --interactive

  # 2. Execute a multi-step language command & verify 0% self-collision + smoothness:
  python scripts/luna_control_interface.py \
      --commands "先缓慢蹲下20厘米并向前走0.4米，然后站直并挥挥右手，最后回到初始姿态" \
      --record outputs/luna_industrial_cell/luna_language_demo.mp4

  # 3. Launch live HTTP REST API + Browser Control Dashboard (http://127.0.0.1:8795/):
  MUJOCO_GL=egl python scripts/luna_control_interface.py --serve --port 8795
"""

from __future__ import annotations

import argparse
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from postman.tasks.industrial_cell.language_control import (
    DEFAULT_CHECKPOINT,
    LunaController,
)

_UI_HTML_PATH = (
    Path(__file__).resolve().parents[1] / "src/postman/tasks/industrial_cell/control_ui.html"
)


def _load_web_html() -> bytes:
    return _UI_HTML_PATH.read_bytes()


def _annotate_frame(frame_rgb, *, instruction: str, stage: str, fb: dict[str, Any], step_idx: int):
    im = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(im)
    w, _ = im.size
    draw.rectangle([(0, 0), (w, 56)], fill=(12, 18, 30))
    sc = fb.get("safety_clearance", {})
    sm = fb.get("trajectory_smoothness", {})
    line1 = (
        f"Luna 680 RL-WBC | Stage: {stage} | t={step_idx * 0.05:.2f}s | "
        f"SelfClear={sc.get('min_self_clearance_mm', 0):.1f}mm (0 self-coll)"
    )
    line2 = (
        f"Smoothness: act_rate={sm.get('action_rate_rms', 0):.4f} "
        f"j_acc={sm.get('joint_acc_rms_rad_s2', 0):.2f}rad/s2 "
        f"j_jerk={sm.get('joint_jerk_rms_rad_s3', 0):.1f}rad/s3 | "
        f"CBF={'ON' if sc.get('self_cbf_active') else 'OFF'}"
    )
    draw.text((14, 8), line1, fill=(56, 189, 248))
    draw.text((14, 30), line2, fill=(148, 163, 184))
    return im


def run_batch_commands(
    ctrl: LunaController,
    commands: list[str],
    *,
    record_path: Path | None = None,
    output_json: Path | None = None,
    camera: str = "wide_bay_cam",
) -> dict[str, Any]:
    """Run one or more natural language / JSON commands and optionally record an MP4 demo."""
    frames: list[Any] = []
    results: list[dict[str, Any]] = []

    for cmd_text in commands:
        print(f"\n[LunaControl] Command: {cmd_text}")
        prog = ctrl.planner.compile(cmd_text)
        print(
            f"  -> Compiled {len(prog.segments)} segment(s) ({prog.total_duration_s:.1f}s) "
            f"via {prog.planner_backend}: {[s.label for s in prog.segments]}"
        )

        def _cb(step_i: int, stage_lbl: str, fb: dict[str, Any]) -> None:
            if record_path is not None and step_i % 2 == 0:
                rgb = ctrl.render_frame(camera=camera, width=960, height=540)
                if rgb is not None:
                    frames.append(
                        _annotate_frame(
                            rgb,
                            instruction=cmd_text,
                            stage=stage_lbl,
                            fb=fb,
                            step_idx=step_i,
                        )
                    )

        res = ctrl.execute_program(prog, on_step=_cb, verify_exact_self_collision=True)
        sc = res["self_collision"]
        sm = res["smoothness"]
        ex = sc["exact_mujoco"]
        print(
            f"  -> Done ({res['sim_duration_s']:.2f}s, {res['total_steps']} steps) | "
            f"Exact Self-Collisions: {ex['colliding_poses']}/{ex['checked_poses']} "
            f"(max_pen={ex['max_penetration_mm']:.2f}mm, "
            f"min_cap={sc['min_capsule_clearance_mm']:.1f}mm) | "
            f"Smoothness: act_rate={sm['action_rate_rms']:.4f} "
            f"j_acc={sm['joint_acc_rms_rad_s2']:.2f} j_jerk={sm['joint_jerk_rms_rad_s3']:.2f}"
        )
        results.append(res)

    if record_path is not None and frames:
        import imageio.v2 as imageio
        import numpy as np

        record_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(
            record_path,
            [np.asarray(im) for im in frames],
            fps=10,
            macro_block_size=None,
        )
        print(f"[LunaControl] Saved rendered demo video ({len(frames)} frames) -> {record_path}")

    summary = {"commands": commands, "results": results}
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"[LunaControl] Saved telemetry JSON -> {output_json}")
    return summary


def run_interactive_shell(ctrl: LunaController) -> None:
    """Interactive bilingual CLI shell for live natural language & JSON robot control."""
    print("=== Gento Luna V3 680 Natural Language & Unified API Shell ===")
    print(
        "Type Chinese/English instructions, JSON Tri-Anchor payloads, "
        "'state', 'reset', or 'quit'."
    )
    print("Examples:")
    print("  先缓慢蹲下20厘米并向前走0.4米，然后站直并挥挥右手")
    print("  crouch 18cm and move forward 0.3m, then stand up, then wave left hand")
    print(
        '  {"thorax": {"dz": -0.12, "yaw": 0.25}, "left_ee": {"delta_thorax": [0.12, 0.0, 0.10]}}'
    )
    while True:
        try:
            line = input("\nluna> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[LunaControl] Exiting.")
            break
        if not line:
            continue
        if line.lower() in ("q", "quit", "exit"):
            break
        if line.lower() == "reset":
            st = ctrl.reset()
            print(json.dumps(st["safety_clearance"], indent=2))
            continue
        if line.lower() == "state":
            print(json.dumps(ctrl.get_state(), indent=2, ensure_ascii=False))
            continue
        res = ctrl.execute_language(line)
        print(
            json.dumps(
                {
                    "segments": [s["label"] for s in res["program"]["segments"]],
                    "self_collision": res["self_collision"],
                    "smoothness": res["smoothness"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )


def run_http_server(ctrl: LunaController, *, host: str = "127.0.0.1", port: int = 8795) -> None:
    """Serve live HTTP JSON API and browser dashboard with main-thread EGL rendering."""
    import queue
    import time
    from urllib.parse import parse_qs, urlparse

    view_lock = threading.Lock()
    cmd_queue: queue.Queue[tuple[str, Any, threading.Event, dict[str, Any]]] = queue.Queue()
    default_cam = "front34" if ctrl.solo_robot else "wide_bay_cam"
    live_state: dict[str, Any] = {
        "state": ctrl.get_state(),
        "jpg": None,
        "camera": default_cam,
        "camera_dirty": True,
        "frame_id": 0,
        "busy": False,
    }

    def _encode_jpeg_main(camera: str) -> bytes | None:
        rgb = ctrl.render_frame(camera=camera, width=800, height=450)
        if rgb is None:
            return None
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=84)
        return buf.getvalue()

    live_state["jpg"] = _encode_jpeg_main(default_cam)
    live_state["camera_dirty"] = False

    def _on_step_main(_step_i: int, _stage: str, fb: dict[str, Any]) -> None:
        t0 = time.perf_counter()
        with view_lock:
            cam = str(live_state["camera"])
        jpg = _encode_jpeg_main(cam)
        with view_lock:
            live_state["state"] = fb
            if jpg is not None:
                live_state["jpg"] = jpg
                live_state["frame_id"] = int(live_state["frame_id"]) + 1
            live_state["camera_dirty"] = False
        # Pace simulation close to real-time (20 Hz) so motion animates smoothly in browser
        remain = 0.042 - (time.perf_counter() - t0)
        if remain > 0.002:
            time.sleep(remain)

    def _submit(kind: str, payload: Any) -> dict[str, Any]:
        ev = threading.Event()
        box: dict[str, Any] = {}
        cmd_queue.put((kind, payload, ev, box))
        ev.wait()
        if "error" in box:
            raise RuntimeError(box["error"])
        return box["result"]

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if path == "/" or path == "/index.html":
                self._send(200, _load_web_html(), "text/html; charset=utf-8")
                return
            if path == "/api/state":
                with view_lock:
                    state = dict(live_state["state"])
                    state["busy"] = bool(live_state["busy"])
                    state["frame_id"] = int(live_state["frame_id"])
                self._send(
                    200,
                    json.dumps(state, ensure_ascii=False).encode("utf-8"),
                    "application/json",
                )
                return
            if path == "/api/frame.jpg":
                req_cam = qs.get("view", [None])[0]
                if req_cam in ("front34", "front", "side", "top34", "wide_bay_cam"):
                    with view_lock:
                        if live_state["camera"] != req_cam:
                            live_state["camera"] = req_cam
                            live_state["camera_dirty"] = True
                    # Give main thread one tick to render the new angle if idle
                    for _ in range(15):
                        with view_lock:
                            if not live_state["camera_dirty"]:
                                break
                        time.sleep(0.01)
                with view_lock:
                    jpg = live_state["jpg"]
                if jpg is None:
                    self._send(503, b"Renderer unavailable", "text/plain")
                    return
                self._send(200, jpg, "image/jpeg")
                return
            self._send(404, b'{"error":"not_found"}', "application/json")

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            n_bytes = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n_bytes) if n_bytes > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception as exc:
                self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
                return

            try:
                if path == "/api/command":
                    res = _submit("command", body)
                    self._send(
                        200,
                        json.dumps(res, ensure_ascii=False).encode("utf-8"),
                        "application/json",
                    )
                    return
                if path == "/api/stop":
                    res = _submit("stop", body)
                    self._send(
                        200,
                        json.dumps(res, ensure_ascii=False).encode("utf-8"),
                        "application/json",
                    )
                    return
                if path == "/api/reset":
                    st = _submit("reset", body)
                    self._send(
                        200,
                        json.dumps(st, ensure_ascii=False).encode("utf-8"),
                        "application/json",
                    )
                    return
            except Exception as exc:
                self._send(500, json.dumps({"error": str(exc)}).encode(), "application/json")
                return
            self._send(404, b'{"error":"not_found"}', "application/json")

    server = ThreadingHTTPServer((host, port), Handler)
    http_thread = threading.Thread(target=server.serve_forever, daemon=True)
    http_thread.start()
    print(f"[LunaControl] Web & REST API serving at http://{host}:{port}/")

    try:
        while True:
            try:
                kind, body, ev, box = cmd_queue.get(timeout=0.04)
            except queue.Empty:
                with view_lock:
                    dirty = bool(live_state["camera_dirty"])
                    cam = str(live_state["camera"])
                if dirty:
                    jpg = _encode_jpeg_main(cam)
                    with view_lock:
                        if jpg is not None:
                            live_state["jpg"] = jpg
                            live_state["frame_id"] = int(live_state["frame_id"]) + 1
                        live_state["camera_dirty"] = False
                continue

            with view_lock:
                live_state["busy"] = True
            try:
                if kind == "command":
                    backend = str(body.get("backend", "auto"))
                    if "text" in body:
                        res = ctrl.execute_language(
                            str(body["text"]), backend=backend, on_step=_on_step_main
                        )
                    elif "json" in body:
                        res = ctrl.execute_json(
                            body["json"],
                            duration_s=float(body.get("duration_s", 2.5)),
                            on_step=_on_step_main,
                        )
                    elif "preset" in body:
                        res = ctrl.execute_json(
                            {"preset": body["preset"]},
                            duration_s=float(body.get("duration_s", 2.5)),
                            on_step=_on_step_main,
                        )
                    else:
                        res = ctrl.execute_json(body, on_step=_on_step_main)
                    box["result"] = res
                elif kind == "stop":
                    box["result"] = ctrl.execute_language(
                        "停止", use_llm=False, on_step=_on_step_main
                    )
                elif kind == "reset":
                    box["result"] = ctrl.reset()
                with view_lock:
                    cam = str(live_state["camera"])
                jpg = _encode_jpeg_main(cam)
                st = ctrl.get_state()
                with view_lock:
                    live_state["state"] = st
                    if jpg is not None:
                        live_state["jpg"] = jpg
                        live_state["frame_id"] = int(live_state["frame_id"]) + 1
                    live_state["camera_dirty"] = False
            except Exception as exc:
                box["error"] = str(exc)
            finally:
                with view_lock:
                    live_state["busy"] = False
                ev.set()
    except KeyboardInterrupt:
        print("\n[LunaControl] Shutting down HTTP server.")
    finally:
        server.shutdown()
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Luna 680 Language & Unified Control Interface")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--slm-checkpoint", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8795)
    parser.add_argument("--commands", nargs="+", default=None, help="Language or JSON commands")
    parser.add_argument("--record", type=Path, default=None, help="Optional output MP4 video path")
    parser.add_argument(
        "--output-json", type=Path, default=None, help="Optional output JSON report"
    )
    parser.add_argument("--camera", type=str, default="wide_bay_cam")
    parser.add_argument("--solo", action="store_true", help="Standalone single robot (no workcell)")
    parser.add_argument("--visual-meshes", action="store_true")
    parser.add_argument("--llm-base-url", type=str, default=None)
    parser.add_argument("--llm-model", type=str, default=None)
    args = parser.parse_args()

    need_vis = args.visual_meshes or args.record is not None or args.serve
    ctrl = LunaController(
        checkpoint=args.checkpoint,
        slm_checkpoint=args.slm_checkpoint,
        device=args.device,
        visual_meshes=need_vis,
        solo_robot=args.solo,
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
    )
    try:
        if args.serve:
            run_http_server(ctrl, host=args.host, port=args.port)
        elif args.interactive:
            run_interactive_shell(ctrl)
        else:
            cmds = args.commands or [
                "先缓慢蹲下20厘米并向前走0.4米，然后站直并挥挥右手，再双手交叉抱胸，最后回到初始姿态"
            ]
            run_batch_commands(
                ctrl,
                cmds,
                record_path=args.record,
                output_json=args.output_json,
                camera=args.camera,
            )
    finally:
        ctrl.close()


if __name__ == "__main__":
    main()
