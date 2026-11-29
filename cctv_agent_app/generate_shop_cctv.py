import cv2
import numpy as np
import time
import math
import random
import argparse
import os


def generate_shop_cctv_video(
    output_path: str = "test_cctv_shop.mp4",
    duration_sec: int = 25,
    fps: int = 20
):
    """
    Generates realistic indoor retail shop / convenience store security camera footage:
    - Camera angle: Wall-mounted corner ceiling CCTV looking diagonally across the store interior.
    - Store Environment:
      - Tiled polished supermarket floor with perspective depth.
      - Suspended ceiling with glowing fluorescent panel lighting.
      - Multi-tiered grocery shelving units stocked with colorful merchandise (cans, cereal boxes, bottles).
      - Checkout counter on the right with POS monitor, card terminal, and shopping baskets.
      - Glass entrance door at the back with daylight backlight.
    - Dynamic Action & People:
      - Cashier behind the counter in green store apron.
      - Customer 1: Enters, walks down the aisle, examines shelf, picks up a red item, walks to checkout counter.
      - Cashier scans item with red laser scanner effect, customer completes purchase.
      - Customer 2: Enters, browses back beverage cooler/shelves.
    - Authentic CCTV HUD with clean non-overlapping text and timestamp.
    """
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = duration_sec * fps
    print(f"🎬 Generating indoor shop CCTV surveillance video ({duration_sec}s, {total_frames} frames @ {fps}fps) -> {output_path}")

    # Fixed seed for deterministic rendering
    random.seed(101)
    np.random.seed(101)

    # Perspective vanishing point for corner wall-mounted CCTV
    vp_x, vp_y = 380, 110

    # -------------------------------------------------------------------------
    # PRE-RENDER STATIC STORE BACKGROUND
    # -------------------------------------------------------------------------
    base_bg = np.full((height, width, 3), 30, dtype=np.uint8)

    # 1. CEILING (y: 0 to 110)
    # Ceiling tiles in muted warm gray
    cv2.rectangle(base_bg, (0, 0), (width, 110), (50, 52, 54), -1)
    # Fluorescent ceiling light panels (illuminated rectangular fixtures)
    for lx, ly, lw, lh in [(120, 25, 90, 18), (280, 20, 80, 16), (440, 25, 90, 18)]:
        cv2.rectangle(base_bg, (lx, ly), (lx + lw, ly + lh), (245, 250, 255), -1)
        # Soft diffuse halo around lights
        cv2.rectangle(base_bg, (lx - 4, ly - 3), (lx + lw + 4, ly + lh + 3), (120, 130, 135), 1)

    # 2. BACK WALL & ENTRANCE (y: 90 to 180)
    # Store back wall in light cream/beige
    cv2.rectangle(base_bg, (0, 90), (width, 180), (140, 145, 148), -1)

    # Glass Entrance Doors at back-left (x: 80 to 180, y: 85 to 190)
    cv2.rectangle(base_bg, (80, 85), (180, 190), (190, 215, 225), -1)  # Daylight through glass
    cv2.rectangle(base_bg, (80, 85), (180, 190), (60, 65, 70), 3)       # Door frame
    cv2.line(base_bg, (130, 85), (130, 190), (60, 65, 70), 2)           # Door split
    # "EXIT / WELCOME" green illuminated sign above door
    cv2.rectangle(base_bg, (100, 72), (160, 84), (20, 160, 40), -1)
    cv2.putText(base_bg, "EXIT", (115, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    # 3. POLISHED STORE FLOOR (y: 180 to 480)
    # Tiled floor with realistic perspective receding lines toward vanishing point
    floor_color = (195, 200, 205)  # Light vinyl floor
    cv2.rectangle(base_bg, (0, 180), (width, 480), floor_color, -1)

    # Floor tile lines radiating from vanishing point
    for f_x in range(-200, width + 400, 70):
        cv2.line(base_bg, (f_x, height), (vp_x + int((f_x - vp_x) * 0.1), vp_y), (160, 165, 170), 1)

    # Horizontal floor tile grid lines (spaced with perspective foreshortening)
    for grid_y in [195, 215, 245, 285, 335, 400, 478]:
        cv2.line(base_bg, (0, grid_y), (width, grid_y), (160, 165, 170), 1)

    # 4. AISLE SHELVING UNIT 1 - LEFT WALL (Snacks, Groceries, Boxes)
    # Left shelving unit: x from 0 to 170, y from 130 to 440
    shelf_pts = np.array([[0, 140], [160, 170], [160, 430], [0, 470]], np.int32)
    cv2.fillPoly(base_bg, [shelf_pts], (90, 95, 100))  # Metallic shelf frame

    # Shelf rack horizontal bars (4 tiers)
    for s_idx, (y_start, y_end) in enumerate([(155, 190), (220, 260), (295, 340), (375, 425)]):
        cv2.line(base_bg, (0, y_start), (160, y_end), (50, 55, 60), 3)

        # Draw colorful merchandise on shelves (cereal boxes, cans, snack bags)
        shelf_w = 150
        num_items = 12 + s_idx * 2
        for it in range(num_items):
            ix = int(5 + it * (shelf_w / num_items))
            # Perspective interpolate y
            p_ratio = ix / 160.0
            iy = int(y_start + p_ratio * (y_end - y_start))
            item_h = int(14 + p_ratio * 12)
            item_w = int(7 + p_ratio * 4)

            # Vibrant merchandise colors: Red, Blue, Yellow, Green, White
            colors = [
                (35, 40, 210),   # Red box
                (200, 100, 30),  # Blue detergent
                (20, 190, 220),  # Yellow chips
                (40, 170, 60),   # Green soda
                (230, 230, 235), # White bottle
                (140, 50, 180)   # Purple box
            ]
            it_color = colors[(it + s_idx * 3) % len(colors)]
            cv2.rectangle(base_bg, (ix, iy - item_h), (ix + item_w, iy), it_color, -1)
            cv2.rectangle(base_bg, (ix, iy - item_h), (ix + item_w, iy), (30, 30, 30), 1)

    # 5. BACK DISPLAY SHELF / DRINKS COOLER (x: 210 to 340, y: 130 to 220)
    cv2.rectangle(base_bg, (210, 130), (340, 220), (75, 80, 85), -1)
    cv2.rectangle(base_bg, (214, 134), (336, 216), (170, 210, 230), -1) # Cooler glass
    # Cooler interior beverage rows (soda cans, juice bottles)
    for row_y in [155, 180, 205]:
        cv2.line(base_bg, (216, row_y), (334, row_y), (60, 60, 60), 2)
        for bx in range(220, 330, 14):
            can_c = random.choice([(30, 40, 200), (30, 180, 50), (200, 120, 30), (220, 220, 220)])
            cv2.rectangle(base_bg, (bx, row_y - 14), (bx + 8, row_y), can_c, -1)

    # 6. CHECKOUT COUNTER & CASH REGISTER (Right Side: x: 440 to 640, y: 260 to 450)
    # Counter desk main structure
    counter_pts = np.array([
        [430, 320], [640, 270], [640, 450], [430, 450]
    ], np.int32)
    cv2.fillPoly(base_bg, [counter_pts], (140, 100, 70)) # Wood laminate counter
    # Top counter surface edge (highlight)
    cv2.line(base_bg, (430, 320), (640, 270), (190, 150, 110), 4)
    # Front counter panel groove lines
    cv2.line(base_bg, (430, 360), (640, 310), (110, 80, 50), 2)

    # POS Cash Register Monitor on counter (at x: 540, y: 250)
    cv2.rectangle(base_bg, (535, 235), (580, 270), (40, 40, 45), -1)   # Monitor screen
    cv2.rectangle(base_bg, (538, 238), (577, 267), (30, 120, 50), -1)  # Green POS screen display
    cv2.putText(base_bg, "POS", (544, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 255, 200), 1)
    cv2.rectangle(base_bg, (553, 270), (562, 285), (60, 60, 65), -1)   # Monitor stand
    # Barcode scanner base
    cv2.circle(base_bg, (520, 300), 8, (50, 50, 55), -1)

    # Stack of red shopping baskets next to counter (at x: 440, y: 340)
    for b_idx in range(4):
        by = 360 - b_idx * 8
        cv2.rectangle(base_bg, (435, by), (465, by + 12), (30, 30, 200), -1)
        cv2.rectangle(base_bg, (435, by), (465, by + 12), (20, 20, 140), 1)

    # Prominent Target Item on Shelf (Red cereal box at x: 120, y: 295)
    # This item will be grabbed by Customer 1!
    target_item_x, target_item_y = 120, 295
    target_item_w, target_item_h = 14, 26
    target_item_color = (30, 30, 225) # Bright Red

    # Pre-render base background with target item
    bg_with_item = base_bg.copy()
    cv2.rectangle(bg_with_item,
                  (target_item_x, target_item_y - target_item_h),
                  (target_item_x + target_item_w, target_item_y),
                  target_item_color, -1)
    cv2.rectangle(bg_with_item,
                  (target_item_x, target_item_y - target_item_h),
                  (target_item_x + target_item_w, target_item_y),
                  (255, 255, 255), 1)

    # Background without target item (after it is picked up)
    bg_without_item = base_bg.copy()

    # -------------------------------------------------------------------------
    # ANIMATION LOOP (25 SECONDS / 500 FRAMES)
    # -------------------------------------------------------------------------
    for frame_idx in range(total_frames):
        t_sec = frame_idx / fps

        # Item pickup happens at t = 11.5s
        is_item_picked = (t_sec >= 11.5)
        frame = bg_without_item.copy() if is_item_picked else bg_with_item.copy()

        # ---------------------------------------------------------------------
        # 1. CASHIER BEHIND CHECKOUT COUNTER (Right: x: 575, y: 260)
        # ---------------------------------------------------------------------
        cashier_x = 585
        cashier_y = 250
        cashier_idle = int(math.sin(frame_idx * 0.15) * 2)

        # Cashier Head & Hair
        cv2.circle(frame, (cashier_x, cashier_y - 20 + cashier_idle), 8, (190, 215, 240), -1)
        cv2.circle(frame, (cashier_x, cashier_y - 25 + cashier_idle), 8, (40, 35, 30), -1) # Dark hair
        # Cashier Uniform Polo (Navy blue)
        cv2.rectangle(frame, (cashier_x - 12, cashier_y - 12 + cashier_idle),
                             (cashier_x + 12, cashier_y + 16), (160, 80, 30), -1)
        # Cashier Store Apron (Green: BGR = 30, 140, 50)
        cv2.rectangle(frame, (cashier_x - 8, cashier_y - 6 + cashier_idle),
                             (cashier_x + 8, cashier_y + 16), (30, 140, 50), -1)

        # Cashier scanning action when customer is at counter (t >= 18.0s)
        is_scanning = (18.5 <= t_sec <= 21.0)
        if is_scanning:
            # Cashier arm reaching towards scanner
            cv2.line(frame, (cashier_x - 10, cashier_y + 2), (520, 295), (190, 215, 240), 4)
            # Red barcode laser scan beam blink (10 Hz)
            if (frame_idx % 4) < 2:
                cv2.line(frame, (510, 290), (535, 298), (0, 0, 255), 2)
        else:
            # Resting hands on counter
            cv2.line(frame, (cashier_x - 8, cashier_y + 4), (cashier_x - 14, cashier_y + 18), (190, 215, 240), 3)
            cv2.line(frame, (cashier_x + 8, cashier_y + 4), (cashier_x + 14, cashier_y + 18), (190, 215, 240), 3)

        # ---------------------------------------------------------------------
        # 2. CUSTOMER 1 (Main Shopper: Blue Jacket, Khaki Pants)
        # ---------------------------------------------------------------------
        # Stage 1 (0 to 9s): Walks from back entrance door down aisle to shelf
        # Stage 2 (9 to 13s): Stops at shelf, reaches out, grabs red item
        # Stage 3 (13 to 18s): Turns and walks across store to checkout counter
        # Stage 4 (18 to 25s): At counter, places item, completes purchase
        if t_sec < 9.0:
            walk_prog = t_sec / 9.0
            # Perspective interpolation from door (x: 135, y: 185) to shelf (x: 200, y: 330)
            c1_x = int(135 + walk_prog * (200 - 135))
            c1_y = int(185 + walk_prog * (330 - 185))
            c1_h = int(50 + walk_prog * 45) # Perspective scale: 50px up to 95px tall!
            leg_swing = int(math.sin(frame_idx * 0.45) * (c1_h * 0.12))
            is_reaching = False
            carries_item = False
            at_counter = False
        elif t_sec < 13.0:
            c1_x, c1_y, c1_h = 200, 330, 95
            leg_swing = 0
            # Reaching arm towards shelf (t = 10s to 12s)
            reach_prog = min(1.0, max(0.0, (t_sec - 9.5) / 1.5))
            is_reaching = True
            carries_item = (t_sec >= 11.5)
            at_counter = False
        elif t_sec < 18.0:
            walk_prog = (t_sec - 13.0) / 5.0
            # Walks from shelf (x: 200, y: 330) to counter (x: 440, y: 345)
            c1_x = int(200 + walk_prog * (440 - 200))
            c1_y = int(330 + walk_prog * (345 - 330))
            c1_h = 95
            leg_swing = int(math.sin(frame_idx * 0.45) * 10)
            is_reaching = False
            carries_item = True
            at_counter = False
        else:
            c1_x, c1_y, c1_h = 440, 345, 95
            leg_swing = 0
            is_reaching = False
            carries_item = False
            at_counter = True

        c1_w = int(c1_h * 0.32)
        # Perspective shadow on floor
        cv2.ellipse(frame, (c1_x, c1_y), (c1_w + 4, 8), 0, 0, 360, (140, 145, 150), -1)

        # Head & Hair
        head_r = int(c1_h * 0.11)
        head_y = c1_y - c1_h + head_r
        cv2.circle(frame, (c1_x, head_y), head_r, (190, 215, 240), -1)
        cv2.circle(frame, (c1_x, head_y - 2), head_r, (50, 45, 40), -1) # Brown hair

        # Torso (Blue Jacket: BGR = 200, 95, 30)
        torso_top = head_y + head_r
        torso_bot = c1_y - int(c1_h * 0.42)
        cv2.rectangle(frame, (c1_x - c1_w // 2, torso_top), (c1_x + c1_w // 2, torso_bot), (200, 95, 30), -1)
        # Zipper / collar line
        cv2.line(frame, (c1_x, torso_top), (c1_x, torso_bot), (240, 240, 240), 1)

        # Legs (Khaki / Tan Trousers: BGR = 110, 150, 185)
        leg_len = c1_y - torso_bot
        cv2.line(frame, (c1_x - 4, torso_bot), (c1_x - 5 + leg_swing, c1_y), (110, 150, 185), max(2, c1_w // 5))
        cv2.line(frame, (c1_x + 4, torso_bot), (c1_x + 5 - leg_swing, c1_y), (110, 150, 185), max(2, c1_w // 5))
        # Shoes (Dark)
        cv2.circle(frame, (c1_x - 5 + leg_swing, c1_y), 3, (25, 25, 25), -1)
        cv2.circle(frame, (c1_x + 5 - leg_swing, c1_y), 3, (25, 25, 25), -1)

        # Arm Actions:
        if is_reaching:
            # Left arm reaches out towards the left shelf item!
            cv2.line(frame, (c1_x - c1_w // 2, torso_top + 8),
                            (target_item_x + target_item_w // 2, target_item_y - target_item_h // 2),
                            (190, 215, 240), 4)
            if carries_item:
                # Target item held in hand!
                cv2.rectangle(frame, (target_item_x, target_item_y - target_item_h),
                                     (target_item_x + target_item_w, target_item_y),
                                     target_item_color, -1)
        elif carries_item:
            # Carrying the red item at chest level while walking
            item_carry_x = c1_x + c1_w // 2 + 2
            item_carry_y = torso_top + 18
            cv2.rectangle(frame, (item_carry_x, item_carry_y - 12),
                                 (item_carry_x + 10, item_carry_y),
                                 target_item_color, -1)
            cv2.line(frame, (c1_x + c1_w // 2 - 2, torso_top + 6),
                            (item_carry_x + 4, item_carry_y - 4), (190, 215, 240), 3)
        elif at_counter:
            # Item placed on the checkout counter surface!
            cv2.rectangle(frame, (485, 310), (500, 326), target_item_color, -1)
            # Customer hand resting near counter
            cv2.line(frame, (c1_x + c1_w // 2 - 2, torso_top + 10), (475, 330), (190, 215, 240), 3)

        # ---------------------------------------------------------------------
        # 3. CUSTOMER 2 (Back Aisle Shopper in Dark Hoodie: Enters at t = 7s)
        # ---------------------------------------------------------------------
        c2_start_t = 7.0
        if t_sec >= c2_start_t:
            c2_prog = min(1.0, (t_sec - c2_start_t) / 6.0)
            # Enters door and walks to back cooler (x: 155 to 260, y: 185 to 220)
            c2_x = int(155 + c2_prog * (260 - 155))
            c2_y = int(185 + c2_prog * (220 - 185))
            c2_h = int(48 + c2_prog * 12) # Small perspective scale in background (~55px)
            c2_leg_swing = int(math.sin(frame_idx * 0.4) * 4) if c2_prog < 1.0 else 0

            # Shadow
            cv2.ellipse(frame, (c2_x, c2_y), (8, 4), 0, 0, 360, (140, 145, 150), -1)
            # Dark Hoodie Head
            cv2.circle(frame, (c2_x, c2_y - c2_h + 6), 5, (45, 45, 50), -1)
            # Dark Torso / Jacket
            cv2.rectangle(frame, (c2_x - 6, c2_y - c2_h + 10), (c2_x + 6, c2_y - 14), (55, 55, 60), -1)
            # Backpack
            cv2.rectangle(frame, (c2_x - 9, c2_y - c2_h + 12), (c2_x - 5, c2_y - 18), (30, 30, 35), -1)
            # Dark Pants
            cv2.line(frame, (c2_x - 3, c2_y - 14), (c2_x - 3 + c2_leg_swing, c2_y), (35, 35, 40), 2)
            cv2.line(frame, (c2_x + 3, c2_y - 14), (c2_x + 3 - c2_leg_swing, c2_y), (35, 35, 40), 2)

        # ---------------------------------------------------------------------
        # 4. AUTHENTIC INDOOR CCTV HUD OVERLAY (CLEAN NON-OVERLAPPING)
        # ---------------------------------------------------------------------
        # Semi-transparent dark banner backing
        hud_bar = frame[0:56, 0:width].copy()
        cv2.rectangle(hud_bar, (0, 0), (width, 56), (12, 12, 14), -1)
        cv2.addWeighted(hud_bar, 0.72, frame[0:56, 0:width], 0.28, 0, frame[0:56, 0:width])

        # Current timestamp
        simulated_epoch = 1795779800.0 + t_sec
        time_struct = time.localtime(simulated_epoch)
        date_str = time.strftime("%Y-%m-%d %H:%M:%S", time_struct)
        millis = int((t_sec % 1.0) * 1000)
        timestamp_full = f"{date_str}.{millis:03d}"

        # LINE 1 (y = 22): Camera ID (left), REC badge (center), Timestamp (right)
        cv2.putText(frame, "CAM-02 [STORE 104 - AISLE & POS]", (15, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        rec_dot_color = (0, 0, 255) if (frame_idx % 20 < 14) else (90, 90, 90)
        cv2.circle(frame, (275, 18), 4, rec_dot_color, -1)
        cv2.putText(frame, "REC [LIVE]", (285, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

        (ts_w, _), _ = cv2.getTextSize(timestamp_full, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.putText(frame, timestamp_full, (width - ts_w - 15, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 1, cv2.LINE_AA)

        # LINE 2 (y = 44): Store Activity Status (left), Stream Telemetry (right)
        if t_sec < 9.0:
            status_text = "STORE STATUS: CUSTOMER ENTERING / BROWSING"
            status_color = (0, 240, 200) # Cyan
        elif t_sec < 14.0:
            status_text = "STORE STATUS: ITEM SELECTION AT GROCERY SHELF"
            status_color = (0, 215, 255) # Yellow
        elif t_sec < 18.0:
            status_text = "STORE STATUS: CUSTOMER PROCEEDING TO CHECKOUT"
            status_color = (0, 240, 200)
        else:
            status_text = "STORE STATUS: POS CHECKOUT TRANSACTION IN PROGRESS"
            status_color = (0, 255, 120) # Bright green

        cv2.putText(frame, status_text, (15, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.41, status_color, 1, cv2.LINE_AA)

        fps_text = f"FPS: {fps}.0 | INDOOR AUTO-EXP"
        (fps_w, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(frame, fps_text, (width - fps_w - 15, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1, cv2.LINE_AA)

        # Corner CCTV optical reticles
        ret_len = 10
        ret_c = (100, 100, 105)
        for (rx, ry) in [(10, 10), (width - 10, 10), (10, height - 10), (width - 10, height - 10)]:
            sx = 1 if rx < width // 2 else -1
            sy = 1 if ry < height // 2 else -1
            cv2.line(frame, (rx, ry), (rx + sx * ret_len, ry), ret_c, 1)
            cv2.line(frame, (rx, ry), (rx, ry + sy * ret_len), ret_c, 1)

        out.write(frame)

    out.release()
    print(f"✅ Successfully generated shop CCTV video: {output_path} ({os.path.getsize(output_path) / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="test_cctv_shop.mp4")
    parser.add_argument("--duration", type=int, default=25)
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()

    generate_shop_cctv_video(
        output_path=args.output,
        duration_sec=args.duration,
        fps=args.fps
    )
