"""Standalone browser 3D view of VR retargeted keybody positions."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import html
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

IGRIS_C_EDGES = (
    ("Link_Waist_Yaw", "Link_Waist_Roll"),
    ("Link_Waist_Roll", "Link_Waist_Pitch"),
    ("Link_Waist_Pitch", "Link_Hip_Pitch_Left"),
    ("Link_Hip_Pitch_Left", "Link_Hip_Roll_Left"),
    ("Link_Hip_Roll_Left", "Link_Hip_Yaw_Left"),
    ("Link_Hip_Yaw_Left", "Link_Knee_Pitch_Left"),
    ("Link_Knee_Pitch_Left", "Link_Ankle_Pitch_Left"),
    ("Link_Ankle_Pitch_Left", "Link_Ankle_Roll_Left"),
    ("Link_Waist_Pitch", "Link_Hip_Pitch_Right"),
    ("Link_Hip_Pitch_Right", "Link_Hip_Roll_Right"),
    ("Link_Hip_Roll_Right", "Link_Hip_Yaw_Right"),
    ("Link_Hip_Yaw_Right", "Link_Knee_Pitch_Right"),
    ("Link_Knee_Pitch_Right", "Link_Ankle_Pitch_Right"),
    ("Link_Ankle_Pitch_Right", "Link_Ankle_Roll_Right"),
    ("Link_Waist_Pitch", "Link_Shoulder_Pitch_Left"),
    ("Link_Shoulder_Pitch_Left", "Link_Shoulder_Roll_Left"),
    ("Link_Shoulder_Roll_Left", "Link_Shoulder_Yaw_Left"),
    ("Link_Shoulder_Yaw_Left", "Link_Elbow_Pitch_Left"),
    ("Link_Elbow_Pitch_Left", "Link_Wrist_Yaw_Left"),
    ("Link_Wrist_Yaw_Left", "Link_Wrist_Roll_Left"),
    ("Link_Wrist_Roll_Left", "Link_Wrist_Pitch_Left"),
    ("Link_Wrist_Pitch_Left", "Left_Hand"),
    ("Link_Waist_Pitch", "Link_Shoulder_Pitch_Right"),
    ("Link_Shoulder_Pitch_Right", "Link_Shoulder_Roll_Right"),
    ("Link_Shoulder_Roll_Right", "Link_Shoulder_Yaw_Right"),
    ("Link_Shoulder_Yaw_Right", "Link_Elbow_Pitch_Right"),
    ("Link_Elbow_Pitch_Right", "Link_Wrist_Yaw_Right"),
    ("Link_Wrist_Yaw_Right", "Link_Wrist_Roll_Right"),
    ("Link_Wrist_Roll_Right", "Link_Wrist_Pitch_Right"),
    ("Link_Wrist_Pitch_Right", "Right_Hand"),
    ("Link_Waist_Pitch", "Link_Neck_Yaw"),
    ("Link_Neck_Yaw", "Link_Neck_Pitch"),
)

BODY_CHAINS = (
    ("base_link", "Link_Waist_Yaw", "Link_Waist_Roll", "Link_Waist_Pitch"),
    ("base_link", "Link_Waist_Pitch", "Link_Hip_Pitch_Left", "Link_Hip_Roll_Left",
     "Link_Hip_Yaw_Left", "Link_Knee_Pitch_Left", "Link_Ankle_Pitch_Left", "Link_Ankle_Roll_Left"),
    ("base_link", "Link_Waist_Pitch", "Link_Hip_Pitch_Right", "Link_Hip_Roll_Right",
     "Link_Hip_Yaw_Right", "Link_Knee_Pitch_Right", "Link_Ankle_Pitch_Right", "Link_Ankle_Roll_Right"),
    ("base_link", "Link_Waist_Pitch", "Link_Shoulder_Pitch_Left", "Link_Shoulder_Roll_Left",
     "Link_Shoulder_Yaw_Left", "Link_Elbow_Pitch_Left", "Link_Wrist_Yaw_Left",
     "Link_Wrist_Roll_Left", "Link_Wrist_Pitch_Left", "Left_Hand"),
    ("base_link", "Link_Waist_Pitch", "Link_Shoulder_Pitch_Right", "Link_Shoulder_Roll_Right",
     "Link_Shoulder_Yaw_Right", "Link_Elbow_Pitch_Right", "Link_Wrist_Yaw_Right",
     "Link_Wrist_Roll_Right", "Link_Wrist_Pitch_Right", "Right_Hand"),
    ("base_link", "Link_Waist_Pitch", "Link_Neck_Yaw", "Link_Neck_Pitch"),
)


HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>VR Motion Viewer</title>
  <style>
    html, body { margin: 0; width: 100%; height: 100%; background: #101316; color: #e6edf3; font-family: system-ui, sans-serif; }
    body { overflow: hidden; }
    #hud { position: fixed; left: 16px; top: 12px; z-index: 2; font-size: 14px; line-height: 1.45; color: #d5dde5; }
    #hud b { color: #ffffff; }
    #canvas { display: block; width: 100vw; height: 100vh; touch-action: none; }
    #empty { position: fixed; inset: 0; display: grid; place-items: center; color: #8b949e; font-size: 18px; pointer-events: none; }
  </style>
</head>
<body>
  <canvas id="canvas"></canvas>
  <div id="hud">
    <div><b>VR Motion Viewer</b></div>
    <div id="status">connecting...</div>
    <div>drag: rotate, wheel/pinch: zoom · floor grid: 0.5 m</div>
  </div>
  <div id="empty">waiting for keybody positions</div>
  <script>
    const canvas = document.getElementById("canvas");
    const ctx = canvas.getContext("2d");
    const statusEl = document.getElementById("status");
    const emptyEl = document.getElementById("empty");
    let latest = null;
    let yaw = -0.75;
    let pitch = -0.35;
    let zoom = 190;
    const pointers = new Map();
    let lastDrag = null;
    let lastPinchDistance = null;

    function resize() {
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.floor(window.innerWidth * dpr);
      canvas.height = Math.floor(window.innerHeight * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    window.addEventListener("resize", resize);
    resize();

    function clampZoom() {
      zoom = Math.max(60, Math.min(600, zoom));
    }

    function pointerDistance() {
      const pts = Array.from(pointers.values());
      if (pts.length < 2) return null;
      return Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
    }

    canvas.addEventListener("pointerdown", (e) => {
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pointers.size === 1) {
        lastDrag = { x: e.clientX, y: e.clientY };
        lastPinchDistance = null;
      } else if (pointers.size === 2) {
        lastDrag = null;
        lastPinchDistance = pointerDistance();
      }
    });

    canvas.addEventListener("pointermove", (e) => {
      if (!pointers.has(e.pointerId)) return;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pointers.size === 1 && lastDrag) {
        yaw += (e.clientX - lastDrag.x) * 0.008;
        pitch -= (e.clientY - lastDrag.y) * 0.008;
        pitch = Math.max(-1.45, Math.min(1.45, pitch));
        lastDrag = { x: e.clientX, y: e.clientY };
        return;
      }
      if (pointers.size === 2) {
        const distance = pointerDistance();
        if (distance !== null && lastPinchDistance !== null && lastPinchDistance > 0) {
          zoom *= distance / lastPinchDistance;
          clampZoom();
        }
        lastPinchDistance = distance;
      }
    });

    function releasePointer(e) {
      pointers.delete(e.pointerId);
      if (pointers.size === 1) {
        const p = Array.from(pointers.values())[0];
        lastDrag = { x: p.x, y: p.y };
        lastPinchDistance = null;
      } else {
        lastDrag = null;
        lastPinchDistance = null;
      }
    }

    canvas.addEventListener("pointerup", releasePointer);
    canvas.addEventListener("pointercancel", releasePointer);
    canvas.addEventListener("lostpointercapture", releasePointer);

    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      zoom *= Math.exp(-e.deltaY * 0.001);
      clampZoom();
    }, { passive: false });

    function show(frame) {
      latest = frame;
      const parts = [latest.source, `frame ${latest.frame_idx ?? "–"}`, `${latest.points.length} bodies`];
      if (latest.hip_height != null) parts.push(`hip ${latest.hip_height.toFixed(3)} m`);
      if (latest.age_ms != null) parts.push(`age ${latest.age_ms} ms`);
      statusEl.textContent = parts.filter(Boolean).join(" · ");
    }

    const source = new EventSource("/events");
    source.onmessage = event => show(JSON.parse(event.data));
    source.onerror = () => { statusEl.textContent = "disconnected"; };

    function rotatePoint(p, center) {
      let x = p[0] - center[0];
      let y = p[1] - center[1];
      let z = p[2] - center[2];
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const x1 = cy * x + sy * y;
      const y1 = -sy * x + cy * y;
      const z1 = z;
      const y2 = cp * y1 - sp * z1;
      const z2 = sp * y1 + cp * z1;
      return [x1, y2, z2];
    }

    function project(p) {
      return [window.innerWidth * 0.5 + p[0] * zoom, window.innerHeight * 0.57 - p[2] * zoom];
    }

    function drawFloorGrid(center) {
      const step = 0.5;
      const radius = 3;
      const x0 = Math.floor(center[0] / step) * step;
      const y0 = Math.floor(center[1] / step) * step;
      const xMin = x0 - radius, xMax = x0 + radius;
      const yMin = y0 - radius, yMax = y0 + radius;
      ctx.lineWidth = 1;
      for (let i = -6; i <= 6; i++) {
        const x = x0 + i * step;
        const y = y0 + i * step;
        const xLine = [project(rotatePoint([x, yMin, 0], center)),
                       project(rotatePoint([x, yMax, 0], center))];
        const yLine = [project(rotatePoint([xMin, y, 0], center)),
                       project(rotatePoint([xMax, y, 0], center))];
        ctx.strokeStyle = Math.abs(x) < 1e-6 ? "#6f9b91" :
                          i % 2 === 0 ? "#394752" : "#29343d";
        ctx.beginPath();
        ctx.moveTo(xLine[0][0], xLine[0][1]);
        ctx.lineTo(xLine[1][0], xLine[1][1]);
        ctx.stroke();
        ctx.strokeStyle = Math.abs(y) < 1e-6 ? "#9b746f" :
                          i % 2 === 0 ? "#394752" : "#29343d";
        ctx.beginPath();
        ctx.moveTo(yLine[0][0], yLine[0][1]);
        ctx.lineTo(yLine[1][0], yLine[1][1]);
        ctx.stroke();
      }
    }

    function draw() {
      requestAnimationFrame(draw);
      ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
      if (!latest || latest.points.length === 0) {
        emptyEl.style.display = "grid";
        return;
      }
      emptyEl.style.display = "none";

      const pts = latest.points;
      const center = [0, 0, 0];
      for (const p of pts) {
        center[0] += p[0]; center[1] += p[1]; center[2] += p[2];
      }
      center[0] /= pts.length; center[1] /= pts.length; center[2] /= pts.length;

      drawFloorGrid(center);
      const projected = pts.map((p) => project(rotatePoint(p, center)));
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.strokeStyle = "#e6edf3";
      ctx.lineWidth = 2;
      for (const [a, b] of latest.edges) {
        if (!projected[a] || !projected[b]) continue;
        ctx.beginPath();
        ctx.moveTo(projected[a][0], projected[a][1]);
        ctx.lineTo(projected[b][0], projected[b][1]);
        ctx.stroke();
      }

      for (const [from, to, color] of latest.lines || []) {
        const a = project(rotatePoint(from, center)), b = project(rotatePoint(to, center));
        ctx.strokeStyle = color;
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.stroke();
      }

      for (let i = 0; i < projected.length; i++) {
        const p = projected[i];
        ctx.fillStyle = i === 0 ? "#ffcf33" : "#40a6ff";
        ctx.beginPath();
        ctx.arc(p[0], p[1], 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    draw();
  </script>
</body>
</html>
"""


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default="teleop/retarget_frame")
    parser.add_argument("--dds-domain-id", type=int, default=0)
    parser.add_argument("--dds-namespace", default="igris_c_IG00")
    parser.add_argument("--dds-topic-naming", choices=("native", "ros_compatible"), default="native")
    parser.add_argument("--dds-interface", default="")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--update_hz", "--update-hz", type=float, default=20.0)
    return parser


def decode_pose(frame_id: str, axes: list[float], buttons: list[int]) -> dict[str, Any]:
    """Read the fields used by the viewer from the retarget DDS message."""
    tag, separator, header = frame_id.partition(":")
    if not separator or len(frame_id.encode("utf-8")) > 16_384:
        raise ValueError("Invalid reference header")
    if tag == "igris_c.retarget_frame.v1":
        metadata = {"link_body_list": header.split(",")}
    elif tag == "igris_c.retarget_frame.v2":
        metadata = json.loads(header)
        if not isinstance(metadata, dict):
            raise ValueError("Invalid reference metadata")
    else:
        raise ValueError("Unknown reference format")

    body_names = metadata.get("link_body_list")
    if not isinstance(body_names, list) or not 0 < len(body_names) <= 256 or any(
        not isinstance(name, str) or not name for name in body_names
    ) or len(set(body_names)) != len(body_names):
        raise ValueError("Invalid reference body names")
    body_count = len(body_names)
    if (
        len(buttons) != 4 or buttons[0] not in (0, 1)
        or buttons[2] != body_count or not 0 <= buttons[3] <= 0b1111
    ):
        raise ValueError("Invalid reference flags or body count")
    flags = buttons[3]
    position_flags = 0b0011
    if (flags & position_flags) != position_flags:
        raise ValueError("Viewer needs keybody and root positions")

    # The axes layout is documented in docs/RETARGET_DDS.md.
    quaternion_offset = 1 + 2 * 31  # FPS, joint positions, and joint velocities.
    positions_offset = quaternion_offset + 4 + 4 * body_count
    root_offset = positions_offset + 3 * body_count
    expected_size = root_offset + 3  # Root position.
    expected_size += 3 * (flags >> 2).bit_count()  # Optional root velocities.
    if len(axes) != expected_size:
        raise ValueError("Invalid reference axes length")

    return {
        "link_body_list": body_names,
        "record_meta": metadata.get("record_meta"),
        "root_rot": axes[quaternion_offset:quaternion_offset + 4],
        "keybody_rot_local": [axes[i:i + 4] for i in range(quaternion_offset + 4, positions_offset, 4)],
        "sequence": buttons[1],
        "root_pos": axes[root_offset:root_offset + 3],
        "keybody_pos_local": [axes[index:index + 3] for index in range(positions_offset, root_offset, 3)],
    }


def vector(value: Any, size: int, field: str) -> list[float]:
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"{field} must contain {size} numbers")
    result = [float(item) for item in value]
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{field} contains a non-finite value")
    return result


def rotate_vector(q: list[float], p: list[float]) -> list[float]:
    w, x, y, z = q
    px, py, pz = p
    tx, ty, tz = 2 * (y * pz - z * py), 2 * (z * px - x * pz), 2 * (x * py - y * px)
    return [px + w * tx + y * tz - z * ty,
            py + w * ty + z * tx - x * tz,
            pz + w * tz + x * ty - y * tx]


def payload_points(payload: dict[str, Any]) -> tuple[list[list[float]], list[str]]:
    names = payload.get("link_body_list")
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("link_body_list must be a list of names")
    positions = payload.get("keybody_pos_local")
    if not isinstance(positions, list) or len(positions) != len(names):
        raise ValueError("keybody_pos_local does not match link_body_list")
    local = [vector(point, 3, "keybody_pos_local") for point in positions]
    if "base_link" not in names:
        names = ["base_link", *names]
        local = [[0.0, 0.0, 0.0], *local]
    root_pos = vector(payload.get("root_pos"), 3, "root_pos")
    q = vector(payload.get("root_rot"), 4, "root_rot")
    norm = math.sqrt(sum(item * item for item in q))
    if norm < 1e-8:
        raise ValueError("root_rot has zero norm")
    q = [item / norm for item in q]
    points = [[a + b for a, b in zip(root_pos, rotate_vector(q, point))] for point in local]
    return points, names


def named_edges(names: list[str]) -> list[tuple[int, int]]:
    name_to_idx = {name: idx for idx, name in enumerate(names)}
    edges = {(name_to_idx[a], name_to_idx[b]) for a, b in IGRIS_C_EDGES
             if a in name_to_idx and b in name_to_idx}
    for chain in BODY_CHAINS:
        if len(chain) > 1 and chain[1] == "Link_Waist_Pitch" and "Link_Waist_Pitch" in name_to_idx:
            chain = chain[1:]
        present = [name_to_idx[name] for name in chain if name in name_to_idx]
        edges.update(zip(present, present[1:]))
    return sorted(edges)


def display_frame(payload: dict[str, Any]) -> dict[str, Any]:
    points, names = payload_points(payload)
    meta = payload.get("record_meta") if isinstance(payload.get("record_meta"), dict) else {}
    return {
        "points": points,
        "names": names,
        "edges": named_edges(names),
        "source": meta.get("source") if isinstance(meta, dict) else None,
        "frame_idx": meta.get("frame_idx") if isinstance(meta, dict) else None,
    }


class LatestFrame:
    def __init__(self, render=display_frame):
        self.render = render
        self.lock = threading.Lock()
        self.frame: dict[str, Any] | None = None
        self.received_at: float | None = None
        self.frames = 0
        self.invalid_frames = 0
        self.last_error = ""

    def set(self, payload: dict[str, Any]) -> None:
        try:
            frame = self.render(payload)
        except (ValueError, TypeError, OverflowError) as exc:
            with self.lock:
                self.invalid_frames += 1
                self.last_error = str(exc)
            return
        with self.lock:
            self.frame = frame
            self.received_at = time.monotonic()
            self.frames += 1
            self.last_error = ""

    def get(self) -> dict[str, Any]:
        with self.lock:
            if self.frame is None:
                result = {"points": [], "names": [], "edges": [], "source": None, "frame_idx": None}
            else:
                result = dict(self.frame)
            result.update(age_ms=None if self.received_at is None else
                          int((time.monotonic() - self.received_at) * 1000),
                          frames=self.frames, invalid_frames=self.invalid_frames,
                          last_error=self.last_error)
            return result


def make_handler(latest: LatestFrame, update_hz: float, *, title="VR Motion Viewer"):
    period = 1.0 / max(1.0, update_hz)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self._send_html()
            elif path == "/events":
                self._send_events()
            elif path == "/api/state":
                body = json.dumps(latest.get(), separators=(",", ":")).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def _send_html(self) -> None:
            page = HTML.replace("VR Motion Viewer", html.escape(title))
            body = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_events(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            while True:
                data = json.dumps(latest.get(), separators=(",", ":")).encode("utf-8")
                try:
                    self.wfile.write(b"data: " + data + b"\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                time.sleep(period)

    return Handler


@contextmanager
def subscribe(args, receive):
    import igris_c_sdk as sdk

    interface = args.dds_interface.strip()
    if any(char in '\"<>&' or char.isspace() for char in interface):
        raise SystemExit("Invalid DDS network interface")
    config = ""
    if interface:
        routing = "<DontRoute>true</DontRoute>" if interface == "lo" else ""
        config = (
            '<CycloneDDS><Domain><General><Interfaces>'
            f'<NetworkInterface name="{interface}" autodetermine="false"/>'
            f'</Interfaces>{routing}</General></Domain></CycloneDDS>'
        )
    factory = sdk.ChannelFactory.Instance()
    factory.Init(args.dds_domain_id, args.dds_namespace, config, sdk.parse_topic_naming(args.dds_topic_naming))
    if not factory.IsInitialized():
        raise SystemExit("Failed to initialize the SDK DDS channel")

    qos = sdk.QosProfile.SensorData()
    qos.depth = 1
    reader = sdk.JoySubscriber(args.topic, qos)
    topic = factory.resolve(args.topic)
    try:
        if not reader.init(receive):
            raise SystemExit(f"Could not subscribe to {topic}")
        print(f"Subscribing to {topic} (DDS domain {args.dds_domain_id})", flush=True)
        yield
    finally:
        reader.stop()
        factory.Release()


def serve_live(args, *, title="VR Motion Viewer", render=display_frame) -> None:
    if not math.isfinite(args.update_hz) or args.update_hz <= 0:
        raise SystemExit("--update-hz must be positive")
    if args.dds_domain_id < 0 or not args.dds_namespace.strip():
        raise SystemExit("Provide a nonnegative DDS domain and a namespace")
    host = args.host or "127.0.0.1"
    latest = LatestFrame(render)

    def receive(sample) -> None:
        axes = sample.axes()
        if not axes:  # Active state edge without a pose.
            return
        try:
            frame = decode_pose(sample.header().frame_id(), axes, sample.buttons())
        except (TypeError, ValueError) as error:
            with latest.lock:
                latest.invalid_frames += 1
                latest.last_error = str(error)
            return
        latest.set(frame)

    try:
        with subscribe(args, receive), ThreadingHTTPServer((host, args.port), make_handler(latest, args.update_hz, title=title)) as server:
            print(f"{title}: http://{host}:{server.server_port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    serve_live(argument_parser().parse_args())
