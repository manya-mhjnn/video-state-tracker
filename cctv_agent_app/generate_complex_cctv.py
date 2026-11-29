import cv2
import numpy as np
import time
import math
import random
import argparse
import os


def generate_complex_cctv_video(
    output_path: str = "test_cctv_complex.mp4",
    duration_sec: int = 25,
    fps: int = 20
):
    """
    Generates a high-fidelity synthetic CCTV surveillance video with:
    - Multiple pedestrians (sidewalk walker + crosswalk pedestrian in high-vis jacket)
    - Realistic street environment (asphalt texture, curbs, zebra crosswalk, stop line, lane markings)
    - Dynamic multi-vehicle traffic (red sedan, blue SUV, passing silver van)
    - Traffic event: emergency braking, violent rear-end collision, impact debris, smoke/steam, skid marks
    - Aftermath: stopped vehicles with blinking amber hazard lights and rubbernecking traffic
    - Authentic CCTV HUD with real-time timestamp and recording indicators
    """
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = duration_sec * fps
    print(f"🎬 Generating complex CCTV surveillance video ({duration_sec}s, {total_frames} frames @ {fps}fps) -> {output_path}")

    # Set fixed random seed for reproducible debris and textures
    random.seed(42)
    np.random.seed(42)

    # Road layout coordinates
    top_sidewalk_y = (80, 150)
    road_y = (150, 390)
    bottom_sidewalk_y = (390, 445)
    grass_y = (445, 480)
    crosswalk_x = (340, 420)
    stop_line_x = 320

    # Base static background generation (asphalt texture, curbs, grass)
    base_bg = np.full((height, width, 3), 35, dtype=np.uint8)

    # Buildings / distant background at top (y: 0 - 80)
    cv2.rectangle(base_bg, (0, 0), (width, 80), (45, 42, 40), -1)
    for b_x in range(0, width, 80):
        b_w = random.randint(50, 75)
        b_h = random.randint(40, 75)
        cv2.rectangle(base_bg, (b_x, 80 - b_h), (b_x + b_w, 80), (55, 52, 50), -1)
        # Windows
        for win_y in range(80 - b_h + 10, 75, 15):
            for win_x in range(b_x + 8, b_x + b_w - 8, 14):
                cv2.rectangle(base_bg, (win_x, win_y), (win_x + 8, win_y + 10), (70, 75, 75), -1)

    # Top Sidewalk (concrete tiles)
    cv2.rectangle(base_bg, (0, top_sidewalk_y[0]), (width, top_sidewalk_y[1]), (165, 165, 165), -1)
    # Sidewalk curb top
    cv2.line(base_bg, (0, top_sidewalk_y[1]), (width, top_sidewalk_y[1]), (120, 120, 120), 3)
    # Sidewalk tile lines
    for tx in range(0, width, 35):
        cv2.line(base_bg, (tx, top_sidewalk_y[0]), (tx, top_sidewalk_y[1]), (145, 145, 145), 1)

    # Road Asphalt with subtle texture
    road_img = np.full((road_y[1] - road_y[0], width, 3), 48, dtype=np.uint8)
    road_noise = np.random.randint(-5, 5, road_img.shape, dtype=np.int16)
    road_img = np.clip(road_img.astype(np.int16) + road_noise, 0, 255).astype(np.uint8)
    base_bg[road_y[0]:road_y[1], 0:width] = road_img

    # Road Edge Lines (solid white)
    cv2.line(base_bg, (0, road_y[0] + 4), (width, road_y[0] + 4), (230, 230, 230), 2)
    cv2.line(base_bg, (0, road_y[1] - 4), (width, road_y[1] - 4), (230, 230, 230), 2)

    # Center Lane Divider (dashed yellow)
    center_y = 270
    for dx in range(0, width, 40):
        if not (crosswalk_x[0] - 10 <= dx <= crosswalk_x[1] + 10):
            cv2.line(base_bg, (dx, center_y), (dx + 22, center_y), (0, 215, 255), 2)

    # Zebra Crosswalk
    for zx in range(crosswalk_x[0], crosswalk_x[1], 16):
        cv2.rectangle(base_bg, (zx, road_y[0] + 6), (zx + 10, road_y[1] - 6), (240, 240, 240), -1)

    # Stop line before crosswalk
    cv2.line(base_bg, (stop_line_x, center_y), (stop_line_x, road_y[1] - 6), (250, 250, 250), 4)

    # Straight ahead lane arrow on asphalt
    arrow_pts = np.array([
        [180, center_y + 40], [180, center_y + 70],
        [175, center_y + 70], [175, center_y + 40],
        [168, center_y + 40], [177, center_y + 25],
        [187, center_y + 40]
    ], np.int32)
    cv2.polylines(base_bg, [arrow_pts], isClosed=True, color=(200, 200, 200), thickness=2)

    # Bottom Sidewalk
    cv2.rectangle(base_bg, (0, bottom_sidewalk_y[0]), (width, bottom_sidewalk_y[1]), (160, 160, 160), -1)
    cv2.line(base_bg, (0, bottom_sidewalk_y[0]), (width, bottom_sidewalk_y[0]), (110, 110, 110), 3)
    for bx in range(0, width, 40):
        cv2.line(base_bg, (bx, bottom_sidewalk_y[0]), (bx, bottom_sidewalk_y[1]), (140, 140, 140), 1)

    # Grass Verge
    cv2.rectangle(base_bg, (0, grass_y[0]), (width, grass_y[1]), (35, 75, 30), -1)

    # Street Lamp pole at crosswalk
    cv2.line(base_bg, (stop_line_x, 90), (stop_line_x, 150), (90, 90, 90), 3)
    cv2.circle(base_bg, (stop_line_x, 90), 5, (220, 220, 180), -1)

    # Pre-generate debris particles for collision (appear after crash frame)
    debris_particles = []
    for _ in range(35):
        dx = random.randint(290, 345)
        dy = random.randint(310, 360)
        d_size = random.randint(2, 4)
        d_color = random.choice([(220, 220, 220), (30, 30, 210), (210, 80, 20), (40, 40, 40)])
        debris_particles.append((dx, dy, d_size, d_color))

    # Pre-generate permanent skid marks (created during hard braking & crash)
    skid_marks = []
    for sk_x in range(230, 310, 4):
        skid_marks.append((sk_x, 322, sk_x + 3, 322))
        skid_marks.append((sk_x, 348, sk_x + 3, 348))

    # Dynamic Smoke particles list
    active_smoke = []

    # Animation state variables
    car1_x = -70.0
    car2_x = -190.0
    van_x = width + 90.0

    crash_frame = int(11.5 * fps)       # Frame ~230: Instant of collision
    brake_frame = int(8.0 * fps)        # Frame ~160: Leading car brakes for pedestrian

    for frame_idx in range(total_frames):
        frame = base_bg.copy()
        t_sec = frame_idx / fps

        # ---------------------------------------------------------------------
        # 1. DRAW PERSISTENT ACCIDENT MARKS AFTER BRAKING / IMPACT
        # ---------------------------------------------------------------------
        if frame_idx >= brake_frame:
            # Draw skid marks behind Car 1 and Car 2
            max_skid_x = min(310, 230 + int((frame_idx - brake_frame) * 4))
            for x1, y1, x2, y2 in skid_marks:
                if x1 <= max_skid_x:
                    cv2.line(frame, (x1, y1), (x2, y2), (25, 25, 25), 2)
                    cv2.line(frame, (x1, y2), (x2, y2), (25, 25, 25), 2)

        if frame_idx >= crash_frame:
            # Draw shattered glass & debris on road
            for dx, dy, d_size, d_color in debris_particles:
                cv2.rectangle(frame, (dx, dy), (dx + d_size, dy + d_size), d_color, -1)

        # ---------------------------------------------------------------------
        # 2. PEDESTRIAN 1: Continuous walker on top sidewalk (West to East)
        # ---------------------------------------------------------------------
        ped1_x = int((frame_idx * 1.4 + 20) % (width + 40)) - 20
        ped1_y = 115
        leg_swing1 = int(math.sin(frame_idx * 0.4) * 5)
        # Head
        cv2.circle(frame, (ped1_x, ped1_y - 12), 4, (180, 210, 240), -1)
        # Blue jacket torso
        cv2.rectangle(frame, (ped1_x - 3, ped1_y - 8), (ped1_x + 3, ped1_y + 2), (200, 110, 30), -1)
        # Legs
        cv2.line(frame, (ped1_x - 1, ped1_y + 2), (ped1_x - 2 + leg_swing1, ped1_y + 10), (40, 40, 40), 2)
        cv2.line(frame, (ped1_x + 1, ped1_y + 2), (ped1_x + 2 - leg_swing1, ped1_y + 10), (40, 40, 40), 2)

        # ---------------------------------------------------------------------
        # 3. PEDESTRIAN 2: Crossing roadway on zebra stripes (with Safety Jacket)
        # ---------------------------------------------------------------------
        # Starts on sidewalk (t=0..4s), walks across road (t=4..11s), stops/reacts to crash (t>11s)
        ped2_x = 375
        if t_sec < 4.0:
            ped2_y = 138
            ped2_leg_swing = 0
        elif t_sec < 11.2:
            walk_progress = (t_sec - 4.0) / 7.2
            ped2_y = int(138 + walk_progress * 130)  # Crossing south towards center line
            ped2_leg_swing = int(math.sin(frame_idx * 0.35) * 6)
        else:
            # Startled by the crash right behind them! Steps back towards safe crosswalk median
            retreat_prog = min(1.0, (t_sec - 11.2) / 2.0)
            ped2_y = int(268 - retreat_prog * 40)
            ped2_leg_swing = int(math.sin(frame_idx * 0.5) * 3)

        # Head with hair
        cv2.circle(frame, (ped2_x, ped2_y - 14), 5, (190, 215, 245), -1)
        cv2.circle(frame, (ped2_x, ped2_y - 16), 4, (30, 30, 30), -1)
        # High-Vis Neon Lime/Yellow Safety Jacket (Fluorescent Lime: BGR = 0, 240, 255)
        cv2.rectangle(frame, (ped2_x - 5, ped2_y - 9), (ped2_x + 5, ped2_y + 3), (0, 235, 255), -1)
        # Reflective silver cross-stripe on jacket
        cv2.line(frame, (ped2_x - 5, ped2_y - 3), (ped2_x + 5, ped2_y - 3), (220, 220, 220), 1)
        # Legs
        cv2.line(frame, (ped2_x - 2, ped2_y + 3), (ped2_x - 3 + ped2_leg_swing, ped2_y + 12), (30, 30, 30), 2)
        cv2.line(frame, (ped2_x + 2, ped2_y + 3), (ped2_x + 3 - ped2_leg_swing, ped2_y + 12), (30, 30, 30), 2)

        # ---------------------------------------------------------------------
        # 4. VEHICLE 1 (Leading Red Sedan)
        # ---------------------------------------------------------------------
        car1_y = 315
        is_car1_braking = False
        is_hazard_on = False

        if frame_idx < brake_frame:
            car1_x += 3.2
        elif frame_idx < crash_frame:
            # Hard braking to stop before crosswalk
            brake_progress = (frame_idx - brake_frame) / (crash_frame - brake_frame)
            car1_x += 3.2 * (1.0 - brake_progress ** 0.8)
            is_car1_braking = True
        else:
            # Impact displacement! Jolted forward by crash from behind
            jolt = min(26.0, (frame_idx - crash_frame) * 4.0)
            car1_x = 295.0 + jolt
            # Hazard blinkers start after crash (1.2 Hz cycle)
            is_hazard_on = ((frame_idx - crash_frame) % 18) < 10

        c1_int_x = int(car1_x)
        # Car 1 body (Red Sedan: BGR = 30, 30, 210)
        c1_w, c1_h = 72, 36
        # Shadow underneath
        cv2.ellipse(frame, (c1_int_x + c1_w // 2, car1_y + c1_h + 2), (c1_w // 2 + 4, 6), 0, 0, 360, (20, 20, 20), -1)
        # Main body chassis
        cv2.rectangle(frame, (c1_int_x, car1_y), (c1_int_x + c1_w, car1_y + c1_h), (30, 30, 210), -1)
        # Cabin roof / windows
        cv2.rectangle(frame, (c1_int_x + 18, car1_y + 4), (c1_int_x + 50, car1_y + c1_h - 4), (220, 220, 220), -1)
        cv2.rectangle(frame, (c1_int_x + 22, car1_y + 6), (c1_int_x + 46, car1_y + c1_h - 6), (50, 50, 50), -1)
        # Wheels (black with silver hubs)
        for wx in [c1_int_x + 14, c1_int_x + 56]:
            cv2.circle(frame, (wx, car1_y + c1_h), 4, (15, 15, 15), -1)
            cv2.circle(frame, (wx, car1_y + c1_h), 2, (180, 180, 180), -1)
        # Headlights (front / right side)
        cv2.rectangle(frame, (c1_int_x + c1_w - 3, car1_y + 4), (c1_int_x + c1_w, car1_y + 12), (200, 255, 255), -1)
        cv2.rectangle(frame, (c1_int_x + c1_w - 3, car1_y + c1_h - 12), (c1_int_x + c1_w, car1_y + c1_h - 4), (200, 255, 255), -1)
        # Tail / Brake lights (rear / left side)
        tail_color = (0, 0, 255) if is_car1_braking else (0, 0, 150)
        cv2.rectangle(frame, (c1_int_x, car1_y + 4), (c1_int_x + 3, car1_y + 12), tail_color, -1)
        cv2.rectangle(frame, (c1_int_x, car1_y + c1_h - 12), (c1_int_x + 3, car1_y + c1_h - 4), tail_color, -1)

        # Hazard lights (Amber flashing: BGR = 0, 165, 255)
        if is_hazard_on:
            amber = (0, 175, 255)
            cv2.circle(frame, (c1_int_x + 2, car1_y + 2), 4, amber, -1)
            cv2.circle(frame, (c1_int_x + 2, car1_y + c1_h - 2), 4, amber, -1)
            cv2.circle(frame, (c1_int_x + c1_w - 2, car1_y + 2), 4, amber, -1)
            cv2.circle(frame, (c1_int_x + c1_w - 2, car1_y + c1_h - 2), 4, amber, -1)

        # ---------------------------------------------------------------------
        # 5. VEHICLE 2 (Trailing Blue SUV / Coupe)
        # ---------------------------------------------------------------------
        car2_y = 317
        c2_w, c2_h = 70, 38

        if frame_idx < crash_frame:
            car2_x += 4.4  # Approaching rapidly
            c2_int_x = int(car2_x)
        else:
            # Crashed into rear of Car 1 and wedged against it!
            c2_int_x = int(c1_int_x - c2_w + 10)  # Overlapping bumper impact

        # Shadow underneath
        cv2.ellipse(frame, (c2_int_x + c2_w // 2, car2_y + c2_h + 2), (c2_w // 2 + 4, 6), 0, 0, 360, (20, 20, 20), -1)
        # Blue body (BGR = 210, 80, 25)
        cv2.rectangle(frame, (c2_int_x, car2_y), (c2_int_x + c2_w, car2_y + c2_h), (210, 80, 25), -1)
        # Cabin roof / windows
        cv2.rectangle(frame, (c2_int_x + 14, car2_y + 4), (c2_int_x + 46, car2_y + c2_h - 4), (230, 230, 230), -1)
        cv2.rectangle(frame, (c2_int_x + 18, car2_y + 6), (c2_int_x + 42, car2_y + c2_h - 6), (40, 40, 40), -1)
        # Wheels
        for wx in [c2_int_x + 14, c2_int_x + 54]:
            cv2.circle(frame, (wx, car2_y + c2_h), 4, (15, 15, 15), -1)
            cv2.circle(frame, (wx, car2_y + c2_h), 2, (170, 170, 170), -1)
        # Headlights
        cv2.rectangle(frame, (c2_int_x + c2_w - 3, car2_y + 4), (c2_int_x + c2_w, car2_y + 12), (200, 255, 255), -1)
        cv2.rectangle(frame, (c2_int_x + c2_w - 3, car2_y + c2_h - 12), (c2_int_x + c2_w, car2_y + c2_h - 4), (200, 255, 255), -1)

        # Hazard lights for Vehicle 2
        if is_hazard_on:
            amber = (0, 175, 255)
            cv2.circle(frame, (c2_int_x + 2, car2_y + 2), 4, amber, -1)
            cv2.circle(frame, (c2_int_x + 2, car2_y + c2_h - 2), 4, amber, -1)
            cv2.circle(frame, (c2_int_x + c2_w - 2, car2_y + 2), 4, amber, -1)
            cv2.circle(frame, (c2_int_x + c2_w - 2, car2_y + c2_h - 2), 4, amber, -1)

        # ---------------------------------------------------------------------
        # 6. COLLISION IMPACT FLASH & STEAM / RADIATOR SMOKE
        # ---------------------------------------------------------------------
        if crash_frame <= frame_idx <= crash_frame + 6:
            # Impact burst flash at point of collision
            impact_x = c1_int_x
            impact_y = car1_y + c1_h // 2
            cv2.circle(frame, (impact_x, impact_y), 24, (255, 255, 255), -1)
            cv2.circle(frame, (impact_x, impact_y), 14, (0, 255, 255), -1)

        if frame_idx >= crash_frame:
            # Spawn new smoke puff from radiator
            if frame_idx % 3 == 0:
                active_smoke.append({
                    "x": float(c2_int_x + c2_w - 5 + random.uniform(-4, 4)),
                    "y": float(car2_y + c2_h // 2 + random.uniform(-4, 4)),
                    "r": 4.0,
                    "alpha": 0.7
                })

            # Update & render active smoke particles
            new_smoke = []
            for sm in active_smoke:
                sm["y"] -= 0.6  # Drift upwards
                sm["x"] += random.uniform(-0.3, 0.4)
                sm["r"] += 0.35  # Expand
                sm["alpha"] -= 0.02  # Dissipate
                if sm["alpha"] > 0.05 and sm["y"] > 160:
                    overlay = frame.copy()
                    sm_color = (210, 210, 210)
                    cv2.circle(overlay, (int(sm["x"]), int(sm["y"])), int(sm["r"]), sm_color, -1)
                    cv2.addWeighted(overlay, sm["alpha"], frame, 1.0 - sm["alpha"], 0, frame)
                    new_smoke.append(sm)
            active_smoke = new_smoke

        # ---------------------------------------------------------------------
        # 7. VEHICLE 3: Silver Van in Upper Lane (East to West Rubbernecking)
        # ---------------------------------------------------------------------
        van_start_frame = int(14.0 * fps)
        if frame_idx >= van_start_frame:
            van_y = 195
            van_w, van_h = 82, 40
            # Slows down when passing the collision zone (rubbernecking)
            if 250 <= van_x <= 400:
                van_x -= 1.3
            else:
                van_x -= 2.6

            v_int_x = int(van_x)
            # Shadow
            cv2.ellipse(frame, (v_int_x + van_w // 2, van_y + van_h + 2), (van_w // 2 + 4, 6), 0, 0, 360, (20, 20, 20), -1)
            # Van Body (Silver: BGR = 215, 215, 220)
            cv2.rectangle(frame, (v_int_x, van_y), (v_int_x + van_w, van_y + van_h), (215, 215, 220), -1)
            # Van Side Windows
            cv2.rectangle(frame, (v_int_x + 10, van_y + 4), (v_int_x + 35, van_y + 14), (50, 50, 50), -1)
            cv2.rectangle(frame, (v_int_x + 40, van_y + 4), (v_int_x + 65, van_y + 14), (50, 50, 50), -1)
            # Headlights (left side, westbound)
            cv2.rectangle(frame, (v_int_x, van_y + 4), (v_int_x + 3, van_y + 12), (200, 255, 255), -1)
            cv2.rectangle(frame, (v_int_x, van_y + van_h - 12), (v_int_x + 3, van_y + van_h - 4), (200, 255, 255), -1)
            # Wheels
            for wx in [v_int_x + 16, v_int_x + 66]:
                cv2.circle(frame, (wx, van_y + van_h), 5, (20, 20, 20), -1)
                cv2.circle(frame, (wx, van_y + van_h), 2, (180, 180, 180), -1)

        # ---------------------------------------------------------------------
        # 8. AUTHENTIC CCTV HUD OVERLAY & TIMESTAMPS (CLEAN NON-OVERLAPPING)
        # ---------------------------------------------------------------------
        # Top banner backing bar (semi-transparent dark)
        hud_bar = frame[0:56, 0:width].copy()
        cv2.rectangle(hud_bar, (0, 0), (width, 56), (12, 12, 12), -1)
        cv2.addWeighted(hud_bar, 0.70, frame[0:56, 0:width], 0.30, 0, frame[0:56, 0:width])

        # Current timestamp incrementing with video elapsed time
        simulated_epoch = 1795775400.0 + t_sec
        time_struct = time.localtime(simulated_epoch)
        date_str = time.strftime("%Y-%m-%d %H:%M:%S", time_struct)
        millis = int((t_sec % 1.0) * 1000)
        timestamp_full = f"{date_str}.{millis:03d}"

        # LINE 1 (y = 22): Camera ID (left), REC badge (center), Timestamp (right)
        cv2.putText(frame, "CAM-04 [DOWNTOWN-NORTH]", (15, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        rec_dot_color = (0, 0, 255) if (frame_idx % 20 < 14) else (90, 90, 90)
        cv2.circle(frame, (246, 18), 4, rec_dot_color, -1)
        cv2.putText(frame, "REC [LIVE]", (256, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

        (ts_w, _), _ = cv2.getTextSize(timestamp_full, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.putText(frame, timestamp_full, (width - ts_w - 15, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 1, cv2.LINE_AA)

        # LINE 2 (y = 44): Incident / Flow Status (left), FPS / Codec (right)
        incident_label = "TRAFFIC INCIDENT [CRASH DETECTED]" if frame_idx >= crash_frame else "NORMAL FLOW"
        incident_color = (0, 140, 255) if frame_idx >= crash_frame else (0, 255, 0)
        cv2.putText(frame, f"STATUS: {incident_label}", (15, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, incident_color, 1, cv2.LINE_AA)

        fps_text = f"FPS: {fps}.0 | 1080p H.265"
        (fps_w, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(frame, fps_text, (width - fps_w - 15, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1, cv2.LINE_AA)

        # Crosshair reticles on corners for authentic CCTV look
        reticle_len = 12
        reticle_color = (120, 120, 120)
        for (rx, ry) in [(10, 10), (width - 10, 10), (10, height - 10), (width - 10, height - 10)]:
            sx = 1 if rx < width // 2 else -1
            sy = 1 if ry < height // 2 else -1
            cv2.line(frame, (rx, ry), (rx + sx * reticle_len, ry), reticle_color, 1)
            cv2.line(frame, (rx, ry), (rx, ry + sy * reticle_len), reticle_color, 1)

        out.write(frame)

    out.release()
    print(f"✅ Successfully generated complex surveillance video: {output_path} ({os.path.getsize(output_path) / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="test_cctv_complex.mp4")
    parser.add_argument("--duration", type=int, default=25)
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()

    generate_complex_cctv_video(
        output_path=args.output,
        duration_sec=args.duration,
        fps=args.fps
    )
