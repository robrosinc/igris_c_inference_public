"""Show the live full-body reference produced by the HWC motion source."""

from pathlib import Path
import xml.etree.ElementTree as ET

from vr_motion_viewer import argument_parser, payload_points, rotate_vector, serve_live, vector

ROOT = Path(__file__).resolve().parents[1]


class HwcRig:
    def __init__(self):
        world = ET.parse(ROOT / "assets/igris_c/igris_c_v2.xml").find("worldbody")
        self.bones = [(parent.attrib["name"], child.attrib["name"])
                      for parent in world.iter("body") for child in parent.findall("body")]
        self.soles = {}
        for body in world.iter("body"):
            for geom in body.findall("geom"):
                if geom.get("name", "").startswith("foot_box_"):
                    x, y, z = map(float, geom.attrib["pos"].split())
                    dx, dy, dz = map(float, geom.attrib["size"].split())
                    self.soles[body.attrib["name"]] = [
                        [x + sx * dx, y + sy * dy, z - dz] for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))
                    ]

    def render(self, payload):
        points, names = payload_points(payload)
        index = {name: i for i, name in enumerate(names)}
        if names != payload["link_body_list"] or not all(a in index and b in index for a, b in self.bones):
            raise ValueError("Expected all bodies in the HWC fused reference")
        root = payload["root_rot"]
        rotations = payload["keybody_rot_local"]

        def world_point(name, offset):
            i = index[name]
            direction = rotate_vector(root, rotate_vector(vector(rotations[i], 4, name), offset))
            return [a + b for a, b in zip(points[i], direction)]

        lines = []
        for name, corners in self.soles.items():
            sole = [world_point(name, corner) for corner in corners]
            lines.extend([p, q, "#f4c86a"] for p, q in zip(sole, sole[1:] + sole[:1]))
        for name in ("base_link", "Left_Hand", "Right_Hand", "Link_Neck_Pitch"):
            for axis, color in zip(([.09, 0, 0], [0, .09, 0], [0, 0, .09]), ("#fa806c", "#77cf96", "#66adff")):
                lines.append([points[index[name]], world_point(name, axis), color])
        return dict(points=points, names=names, edges=[[index[a], index[b]] for a, b in self.bones],
                    lines=lines, hip_height=0.5 * (points[index["Link_Hip_Pitch_Left"]][2] + points[index["Link_Hip_Pitch_Right"]][2]),
                    source="HWC fused reference", frame_idx=payload["sequence"])


def main():
    parser = argument_parser()
    parser.description = __doc__
    parser.set_defaults(topic="hwc/fused_reference", update_hz=50)
    serve_live(parser.parse_args(), title="HWC Fused Reference", render=HwcRig().render)


if __name__ == "__main__":
    main()
