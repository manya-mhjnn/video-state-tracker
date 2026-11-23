import cv2
import numpy as np
import time
import argparse


def generate_synthetic_cctv_video(output_path: str = "test_cctv.mp4", duration_sec: int = 20, fps: int = 15):
    """Generates a synthetic surveillance video with moving vehicles and timestamps for testing."""
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = duration_sec * fps
    print(f"Generating synthetic surveillance video ({duration_sec}s, {total_frames} frames) -> {output_path}")

    # Road coordinates
    road_top = height // 2
    road_bottom = height - 50

    car_x = 0
    car_speed = 3

    for i in range(total_frames):
        frame = np.full((height, width, 3), 40, dtype=np.uint8)

        # Draw road
        cv2.rectangle(frame, (0, road_top), (width, road_bottom), (60, 60, 60), -1)
        # Lane divider
        for dash_x in range(0, width, 40):
            cv2.line(frame, (dash_x, road_top + 45), (dash_x + 20, road_top + 45), (255, 255, 255), 2)

        # Draw moving car (blue rectangle)
        car_x = (car_x + car_speed) % (width + 100)
        actual_x = car_x - 50
        cv2.rectangle(frame, (actual_x, road_top + 20), (actual_x + 70, road_top + 65), (200, 50, 20), -1)
        # Car windows
        cv2.rectangle(frame, (actual_x + 15, road_top + 25), (actual_x + 45, road_top + 45), (240, 240, 240), -1)

        # Overhead CCTV HUD text
        timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S") + f".{int((i % fps) / fps * 1000):03d}"
        cv2.putText(frame, f"CAM-01 [ZONE-A NORTH]  {timestamp_str}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"REC [LIVE]  FPS: {fps}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        out.write(frame)

    out.release()
    print(f"✅ Created synthetic CCTV test video: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="test_cctv.mp4")
    parser.add_argument("--duration", type=int, default=20)
    args = parser.parse_args()
    generate_synthetic_cctv_video(output_path=args.output, duration_sec=args.duration)
