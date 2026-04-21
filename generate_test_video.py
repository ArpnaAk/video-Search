"""
Generate a synthetic test video for demo/testing purposes.
Creates a 2-minute video with distinct scenes.
"""

import cv2
import numpy as np
import os


def generate_test_video(output_path: str = "sample_video/test_video.mp4", duration_sec: int = 120):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = 15
    width, height = 640, 360
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = duration_sec * fps
    scenes = [
        # (start_frac, end_frac, label, bg_color, objects)
        (0.0, 0.15, "entrance", (30, 60, 90), "person"),
        (0.15, 0.30, "corridor", (20, 40, 20), "empty"),
        (0.30, 0.45, "parking", (60, 40, 20), "red vehicle"),
        (0.45, 0.60, "server room", (10, 10, 50), "two people"),
        (0.60, 0.75, "entrance", (30, 60, 90), "bag"),
        (0.75, 0.90, "corridor", (20, 40, 20), "unusual"),
        (0.90, 1.00, "parking", (60, 40, 20), "empty"),
    ]

    def get_scene(frac):
        for s_start, s_end, label, color, obj in scenes:
            if s_start <= frac < s_end:
                return label, color, obj
        return "unknown", (0, 0, 0), "none"

    rng = np.random.default_rng(42)

    for f in range(total_frames):
        frac = f / total_frames
        label, bg, obj = get_scene(frac)

        # Background
        frame = np.full((height, width, 3), bg, dtype=np.uint8)
        # Add noise for realism
        noise = rng.integers(-15, 15, (height, width, 3), dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Draw scene elements
        if obj == "person":
            cx = int(width * 0.3 + 30 * np.sin(f * 0.05))
            cv2.ellipse(frame, (cx, height // 2), (20, 50), 0, 0, 360, (200, 160, 120), -1)
            cv2.circle(frame, (cx, height // 2 - 60), 20, (200, 160, 120), -1)

        elif obj == "red vehicle":
            vx = int(width * 0.5)
            cv2.rectangle(frame, (vx - 60, height // 2 - 20), (vx + 60, height // 2 + 20), (50, 50, 200), -1)
            cv2.circle(frame, (vx - 40, height // 2 + 20), 12, (30, 30, 30), -1)
            cv2.circle(frame, (vx + 40, height // 2 + 20), 12, (30, 30, 30), -1)

        elif obj == "two people":
            for cx in [width // 3, 2 * width // 3]:
                cv2.ellipse(frame, (cx, height // 2), (15, 40), 0, 0, 360, (180, 140, 100), -1)
                cv2.circle(frame, (cx, height // 2 - 50), 18, (180, 140, 100), -1)

        elif obj == "bag":
            cx, cy = width // 2, height // 2
            cv2.rectangle(frame, (cx - 15, cy - 10), (cx + 15, cy + 10), (100, 80, 60), -1)
            cv2.ellipse(frame, (cx, cy - 50), (18, 45), 0, 0, 360, (190, 150, 110), -1)

        elif obj == "unusual":
            # Flashing red light
            if (f // 5) % 2 == 0:
                cv2.circle(frame, (width // 2, height // 2), 40, (0, 0, 200), -1)
            cv2.putText(frame, "ALERT", (width // 2 - 40, height // 2 + 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        # Add timestamp
        ts = f // fps
        h, m, s = ts // 3600, (ts % 3600) // 60, ts % 60
        ts_str = f"{h:02d}:{m:02d}:{s:02d}"
        cv2.putText(frame, ts_str, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        cv2.putText(frame, label, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 200, 150), 1)

        out.write(frame)

    out.release()
    print(f"Test video created: {output_path} ({duration_sec}s @ {fps}fps)")
    return output_path


if __name__ == "__main__":
    generate_test_video()
