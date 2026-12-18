"""
Load an AR World Tester recorded session (poses.csv + frames.csv) into Blender.

Usage in Blender:
  1. Open Blender -> Scripting tab -> Open this file -> Run Script
  OR from terminal:
     blender --python tools/import_session_blender.py -- out/iphone_sessions/ArWorldSessions/session_2026-12-18T203411
"""

import csv
import os
import sys

try:
    import bpy
    from mathutils import Matrix, Quaternion, Vector
except ImportError:
    print("Run this script inside Blender (it uses bpy / mathutils).")
    sys.exit(1)

DEFAULT_SESSION = (
    r"C:\Users\Avelc\.gemini\antigravity\scratch\ar-world"
    r"\out\iphone_sessions\ArWorldSessions\session_2026-12-18T203411"
)


def parse_session_dir() -> str:
    if "--" in sys.argv:
        extra = sys.argv[sys.argv.index("--") + 1 :]
        if extra:
            return extra[0]
    return DEFAULT_SESSION


def arkit_to_blender_matrix(px, py, pz, qx, qy, qz, qw) -> Matrix:
    # ARKit is right-handed Y-up; Blender is right-handed Z-up.
    # Mapping (x, y, z)_arkit -> (x, -z, y)_blender preserves right-handedness
    # and local camera axes (-Z forward, +Y up).
    y_up_to_z_up = Matrix(
        (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, -1.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
    )
    rot_arkit = Quaternion((qw, qx, qy, qz)).to_matrix().to_4x4()
    rot_arkit.translation = Vector((px, py, pz))
    return y_up_to_z_up @ rot_arkit


def load_camera_intrinsics(frames_csv: str):
    with open(frames_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        first = next(reader, None)
        if not first:
            return 1463.5, 1920, 1440
        return float(first["fx"]), int(first["width"]), int(first["height"])


def load_poses(poses_csv: str):
    rows = []
    with open(poses_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                (
                    float(row["timestamp_s"]),
                    float(row["px"]),
                    float(row["py"]),
                    float(row["pz"]),
                    float(row["qx"]),
                    float(row["qy"]),
                    float(row["qz"]),
                    float(row["qw"]),
                )
            )
    return rows


def main():
    session_dir = parse_session_dir()
    frames_csv = os.path.join(session_dir, "frames.csv")
    poses_csv = os.path.join(session_dir, "poses.csv")

    if not os.path.isfile(poses_csv):
        raise FileNotFoundError(f"poses.csv not found: {poses_csv}")

    fx, width, height = load_camera_intrinsics(frames_csv)
    poses = load_poses(poses_csv)
    if not poses:
        raise RuntimeError("No poses found in poses.csv")

    fps = 60
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.frame_start = 1
    scene.frame_end = int(round(poses[-1][0] * fps)) + 1

    # Remove previous imported objects if re-running.
    for name in ("iPhone_AR_Camera", "iPhone_AR_Trajectory"):
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    # Create animated camera with exact iPhone intrinsics.
    cam_data = bpy.data.cameras.new("iPhone_AR_Camera")
    cam_data.sensor_width = 36.0
    cam_data.lens = fx * cam_data.sensor_width / width
    cam_obj = bpy.data.objects.new("iPhone_AR_Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Create 3D trajectory curve.
    curve_data = bpy.data.curves.new("iPhone_AR_Trajectory", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.012
    spline = curve_data.splines.new("POLY")
    spline.points.add(len(poses) - 1)

    for idx, (ts, px, py, pz, qx, qy, qz, qw) in enumerate(poses):
        mat = arkit_to_blender_matrix(px, py, pz, qx, qy, qz, qw)
        loc, rot, _ = mat.decompose()
        frame = int(round(ts * fps)) + 1

        cam_obj.location = loc
        cam_obj.rotation_mode = "QUATERNION"
        cam_obj.rotation_quaternion = rot
        cam_obj.keyframe_insert(data_path="location", frame=frame)
        cam_obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        spline.points[idx].co = (loc.x, loc.y, loc.z, 1.0)

    curve_obj = bpy.data.objects.new("iPhone_AR_Trajectory", curve_data)
    bpy.context.collection.objects.link(curve_obj)

    # Attach synchronized video.mp4 as camera background if present.
    video_path = os.path.join(session_dir, "video.mp4")
    if os.path.isfile(video_path):
        clip = bpy.data.movieclips.load(video_path)
        cam_data.show_background_images = True
        bg = cam_data.background_images.new()
        bg.source = "MOVIE_CLIP"
        bg.clip = clip
        bg.alpha = 0.85
        bg.frame_method = "FIT"
        print(f"Attached background video: {video_path}")

    scene.frame_set(1)
    print(
        f"Imported {len(poses)} ARKit poses ({poses[-1][0]:.2f}s @ {fps} FPS, "
        f"lens={cam_data.lens:.2f}mm) from {session_dir}"
    )


if __name__ == "__main__":
    main()
