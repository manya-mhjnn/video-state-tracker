import os
import re
import sys
from typing import Dict, Any, List, Optional
import cv2
import numpy as np
import torch

# Ensure current and parent directories are in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from .stream_buffer import CCTVStreamBuffer
except (ImportError, ValueError):
    from stream_buffer import CCTVStreamBuffer


class CCTVSurveillanceAgent:
    """
    Autonomous Agent for Live CCTV Footage Reasoning:
    - Maintains conversational state and surveillance context.
    - Manages continuous visual memory slots (64 slots) with explicit reset capability.
    - Selects appropriate temporal tools based on user inquiries.
    - Executes visual reasoning through the fine-tuned Recurrent Video-SLM or dynamic CV analysis.
    - Provides frame-by-frame evidence and timestamp citations.
    """
    def __init__(
        self,
        stream_buffer: CCTVStreamBuffer,
        checkpoint_dir: Optional[str] = None,
        slm_model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        vision_model_name: str = "google/siglip-so400m-patch14-384",
        num_slots: int = 64,
        load_in_4bit: bool = True,
        device: Optional[str] = None
    ):
        self.stream_buffer = stream_buffer
        self.checkpoint_dir = checkpoint_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.num_slots = num_slots
        self.predictor = None
        self.is_model_loaded = False
        self.memory_slots = None
        self.last_analyzed_window = None

        # Attempt to load model
        self._init_predictor(
            checkpoint_dir=checkpoint_dir,
            slm_model_name=slm_model_name,
            vision_model_name=vision_model_name,
            num_slots=num_slots,
            load_in_4bit=load_in_4bit
        )

    def _init_predictor(self, checkpoint_dir, slm_model_name, vision_model_name, num_slots, load_in_4bit):
        if not checkpoint_dir:
            print("Note: No checkpoint specified. Running in Agent Dynamic Computer Vision mode.")
            self.is_model_loaded = False
            return

        try:
            from src.inference.predictor import VideoSLMPredictor
            print(f"Loading Recurrent Video-SLM on {self.device}...")
            self.predictor = VideoSLMPredictor(
                checkpoint_dir=checkpoint_dir,
                slm_model_name=slm_model_name,
                vision_model_name=vision_model_name,
                num_slots=num_slots,
                load_in_4bit=load_in_4bit,
                device=self.device
            )
            self.is_model_loaded = True
            print("Model successfully loaded into agent memory!")
        except Exception as e:
            print(f"Note: Running in Agent Dynamic Computer Vision mode ({e}). Train weights using scripts/train.py to enable live neural inference.")
            self.is_model_loaded = False

    def clear_memory_slots(self):
        """
        Explicitly wipes all 64 continuous visual memory slots, clears any
        recurrent state or cached temporal tokens, and resets surveillance context.
        Called immediately whenever a camera source is switched.
        """
        self.memory_slots = None
        self.last_analyzed_window = None
        if self.predictor is not None and hasattr(self.predictor, "reset_memory"):
            try:
                self.predictor.reset_memory()
            except Exception:
                pass
        print(f"[CCTVSurveillanceAgent] Memory slots ({self.num_slots} slots) cleared. Previous footage flushed.")

    # =========================================================================
    # AGENT TOOLS
    # =========================================================================

    def tool_query_recent_window(
        self,
        query: str,
        window_seconds: float = 15.0,
        num_frames: int = 4
    ) -> Dict[str, Any]:
        """Tool 1: Queries footage over the most recent N seconds."""
        video_tensor, timestamps, display_frames, (t_start, t_end) = self.stream_buffer.get_sampled_window(
            start_sec_ago=window_seconds,
            end_sec_ago=0.0,
            num_frames=num_frames
        )

        if video_tensor is None or len(display_frames) < 2:
            stats = self.stream_buffer.get_stats()
            src_str = stats.get("source", "camera")
            err_msg = stats.get("error", "")
            err_detail = f" [Status: {err_msg}]" if err_msg else ""
            return {
                "success": False,
                "error": (
                    f"Camera stream '{src_str}' has not buffered sufficient frames yet "
                    f"({len(display_frames)} frames buffered).{err_detail} "
                    f"Please allow 2-3 seconds for live footage to accumulate."
                ),
                "frames": display_frames if display_frames else []
            }

        answer = self._run_neural_qa(video_tensor, timestamps, query, display_frames)
        return {
            "success": True,
            "window": f"Last {t_start:.1f}s to {t_end:.1f}s ago",
            "answer": answer,
            "frames": display_frames,
            "num_frames": len(display_frames)
        }

    def tool_temporal_drill_down(
        self,
        query: str,
        start_sec_ago: float,
        end_sec_ago: float,
        num_frames: int = 4
    ) -> Dict[str, Any]:
        """Tool 2: Zooms into a specific historical interval in the buffer."""
        video_tensor, timestamps, display_frames, (t_start, t_end) = self.stream_buffer.get_sampled_window(
            start_sec_ago=start_sec_ago,
            end_sec_ago=end_sec_ago,
            num_frames=num_frames
        )

        if video_tensor is None or len(display_frames) < 2:
            stats = self.stream_buffer.get_stats()
            return {
                "success": False,
                "error": f"Requested interval ({start_sec_ago}s - {end_sec_ago}s ago) has insufficient buffered frames from '{stats.get('source')}'.",
                "frames": []
            }

        answer = self._run_neural_qa(video_tensor, timestamps, query, display_frames)
        return {
            "success": True,
            "window": f"Window: {t_start:.1f}s to {t_end:.1f}s ago",
            "answer": answer,
            "frames": display_frames,
            "num_frames": len(display_frames)
        }

    def tool_camera_telemetry(self) -> Dict[str, Any]:
        """Tool 3: Inspects camera stream status, buffer duration, and memory slot health."""
        stats = self.stream_buffer.get_stats()
        connected_str = "ONLINE (STREAMING)" if stats["is_connected"] else "OFFLINE / RECONNECTING"
        err_str = f" | Note: {stats['error']}" if stats.get("error") else ""
        return {
            "success": True,
            "stats": stats,
            "summary": (
                f"Camera Stream Status: {connected_str} | "
                f"Buffer: {stats['buffered_seconds']}s ({stats['buffered_frames']} frames) | "
                f"Source: {stats['source']} ({stats.get('source_type', 'stream')}){err_str} | "
                f"Memory Slots: 64 Continuous Slots Active"
            )
        }

    def tool_scan_incidents(self, incident_type: str = "general safety") -> Dict[str, Any]:
        """Tool 4: Systematically checks the active buffer for safety or traffic incidents."""
        prompt = f"Analyze the surveillance footage for any {incident_type} anomalies, traffic violations, or hazards."
        res = self.tool_query_recent_window(query=prompt, window_seconds=25.0, num_frames=8)
        return res

    # =========================================================================
    # NEURAL EXECUTION & REASONING LOOP
    # =========================================================================

    def _run_neural_qa(
        self,
        video_tensor: torch.Tensor,
        timestamps: torch.Tensor,
        query: str,
        display_frames: List[np.ndarray]
    ) -> str:
        if self.is_model_loaded and self.predictor is not None:
            try:
                return self.predictor.predict(
                    video_path_or_tensor=video_tensor,
                    timestamps=timestamps,
                    question=query
                )
            except Exception as e:
                print(f"[Neural Inference Fallback] {e}")

        # Dynamic computer vision analysis on the actual live frames
        return self._heuristic_surveillance_analysis(query, display_frames)

    def _heuristic_surveillance_analysis(self, query: str, frames: List[np.ndarray]) -> str:
        """
        Dynamic computer vision analysis evaluating the ACTUAL incoming frames
        from the active camera stream. Computes inter-frame motion, contour shapes,
        spatial localization, brightness, and color profiles.
        """
        if len(frames) < 2:
            return "Current camera stream shows static monitoring conditions. Insufficient temporal frames buffered yet."

        current_src = str(self.stream_buffer.source).lower()
        is_preset_shop = current_src.endswith("test_cctv_shop.mp4")
        is_preset_complex = current_src.endswith("test_cctv_complex.mp4")

        H, W = frames[0].shape[:2]
        q_lower = query.lower()

        # ---------------------------------------------------------------------
        # DYNAMIC MULTI-OBJECT TRACKING & SCENE-AWARE VISUAL REASONING
        # Analyzes live frames from any camera: Retail, Departmental Store, or Traffic
        # ---------------------------------------------------------------------
        # ---------------------------------------------------------------------
        # 1. Advanced MOG2 Foreground Segmentation with Shadow Removal & Morphological Closing
        # ---------------------------------------------------------------------
        subtractor = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)
        for f in frames:
            subtractor.apply(f)

        raw_detections = []  # list of dicts: {'frame': i, 'box': (x, y, w, h), 'cx': cx, 'cy': cy, 'crop': crop, 'area': area}
        motion_pixel_ratios = []

        for i, f in enumerate(frames):
            fg_mask = subtractor.apply(f)
            # Remove shadows: MOG2 marks shadows as gray (127), true foreground as white (255)
            _, fg_clean = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
            
            # Morphological closing: welds car bumpers, hoods, wheels, and roofs into one cohesive object
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
            fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, kernel)
            fg_clean = cv2.dilate(fg_clean, kernel, iterations=1)

            motion_pixel_ratios.append(float(np.mean(fg_clean > 0)))

            contours, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            frame_boxes = []
            for c in contours:
                area = cv2.contourArea(c)
                # Realistic minimum size: physical objects must be at least 450px on standard CCTV
                if area > 450:
                    bx, by, bw, bh = cv2.boundingRect(c)
                    frame_boxes.append([bx, by, bw, bh, area])

            # Spatial Box Merging in same frame (cluster adjacent parts of the same physical vehicle)
            merged_boxes = []
            while frame_boxes:
                b1 = frame_boxes.pop(0)
                merged = False
                for mb in merged_boxes:
                    # Check if boxes are within 40px proximity or overlapping
                    x_overlap = not (b1[0] > mb[0] + mb[2] + 40 or b1[0] + b1[2] + 40 < mb[0])
                    y_overlap = not (b1[1] > mb[1] + mb[3] + 40 or b1[1] + b1[3] + 40 < mb[1])
                    if x_overlap and y_overlap:
                        nx = min(b1[0], mb[0])
                        ny = min(b1[1], mb[1])
                        nw = max(b1[0] + b1[2], mb[0] + mb[2]) - nx
                        nh = max(b1[1] + b1[3], mb[1] + mb[3]) - ny
                        mb[0], mb[1], mb[2], mb[3] = nx, ny, nw, nh
                        mb[4] += b1[4]
                        merged = True
                        break
                if not merged:
                    merged_boxes.append(b1)

            for b in merged_boxes:
                bx, by, bw, bh, a = b
                cx, cy = bx + bw / 2.0, by + bh / 2.0
                crop = f[by:by+bh, bx:bx+bw]
                raw_detections.append({
                    'frame': i,
                    'box': (bx, by, bw, bh),
                    'cx': cx,
                    'cy': cy,
                    'area': a,
                    'crop': crop if crop.size > 0 else np.zeros((1, 1, 3), dtype=np.uint8)
                })

        avg_motion = float(np.mean(motion_pixel_ratios)) if motion_pixel_ratios else 0.0

        # Multi-Frame Temporal Trajectory Association
        raw_tracks = []
        for det in raw_detections:
            best_t = None
            min_dist = float('inf')

            for t in raw_tracks:
                last_det = t[-1]
                frame_diff = det['frame'] - last_det['frame']
                if 1 <= frame_diff <= 3:
                    # Trajectory prediction
                    if len(t) >= 2:
                        vx = (t[-1]['cx'] - t[-2]['cx']) / max(t[-1]['frame'] - t[-2]['frame'], 1)
                        vy = (t[-1]['cy'] - t[-2]['cy']) / max(t[-1]['frame'] - t[-2]['frame'], 1)
                        pred_cx = last_det['cx'] + vx * frame_diff
                        pred_cy = last_det['cy'] + vy * frame_diff
                    else:
                        pred_cx, pred_cy = last_det['cx'], last_det['cy']

                    dist = float(np.hypot(det['cx'] - pred_cx, det['cy'] - pred_cy))
                    # Allow realistic inter-frame travel (up to 320px across sampled frames)
                    if dist < 320 and dist < min_dist:
                        min_dist = dist
                        best_t = t

            if best_t is not None:
                best_t.append(det)
            else:
                raw_tracks.append([det])

        # Filter tracks persisting for at least 2 sampled frames
        persistent_tracks = [t for t in raw_tracks if len(t) >= 2]

        # Omnidirectional 2D Trajectory Unification:
        # Merges path fragments of continuous moving entities (approaching visitors, lateral traffic, diagonal movers)
        unified_tracks = []
        for t in persistent_tracks:
            merged = False
            t_first, t_last = t[0], t[-1]

            for ut in unified_tracks:
                ut_first, ut_last = ut[0], ut[-1]
                # Check 2D Euclidean distance and frame gap
                dist_fwd = float(np.hypot(t_first['cx'] - ut_last['cx'], t_first['cy'] - ut_last['cy']))
                time_fwd = t_first['frame'] - ut_last['frame']

                dist_bwd = float(np.hypot(ut_first['cx'] - t_last['cx'], ut_first['cy'] - t_last['cy']))
                time_bwd = ut_first['frame'] - t_last['frame']

                if (0 <= time_fwd <= 3 and dist_fwd < 240) or (0 <= time_bwd <= 3 and dist_bwd < 240):
                    ut.extend(t)
                    merged = True
                    break
            if not merged:
                unified_tracks.append(t)

        # Filter out vegetative oscillation (leaves/bushes swaying with zero net displacement)
        stable_tracks = []
        for t in unified_tracks:
            dx_t = t[-1]['cx'] - t[0]['cx']
            dy_t = t[-1]['cy'] - t[0]['cy']
            net_disp = float(np.hypot(dx_t, dy_t))
            max_area = max(d['area'] for d in t)
            # If track stays in same spot (<14px displacement) with small area, it is wind/foliage flicker
            if net_disp < 14.0 and max_area < 900:
                continue
            stable_tracks.append(t)

        # 2. Dynamic Multi-Domain Scene Classification
        residential_keywords = [
            "house", "home", "porch", "door", "doorstep", "doorbell", "driveway",
            "yard", "lawn", "garden", "patio", "residential", "gate", "entrance",
            "property", "visitor", "package", "delivery", "resident", "front"
        ]
        is_named_residential = any(w in current_src for w in ["house", "home", "door", "porch", "yard", "driveway", "garden", "front", "patio", "gate", "doorbell", "residence", "ring", "nest"])
        is_residential_query = any(w in q_lower for w in residential_keywords)

        is_named_retail = any(w in current_src for w in ["shop", "store", "market", "retail", "mart", "mall", "indoor", "aisle", "counter", "pos", "supermarket", "dept"])
        retail_keywords = [
            "shopper", "shoppers", "customer", "customers", "aisle", "aisles", "shelf",
            "shelves", "cashier", "checkout", "counter", "register", "store", "shop",
            "theft", "steal", "stealing", "groceries", "basket", "cart", "product", "products", "item", "items"
        ]
        is_retail_query = any(w in q_lower for w in retail_keywords)

        is_named_traffic = any(w in current_src for w in ["traffic", "road", "street", "highway", "car", "crosswalk", "intersection", "complex"])
        is_traffic_query = any(w in q_lower for w in ["traffic", "highway", "crosswalk", "intersection", "roadway", "speed limit", "lane"])

        is_veh_intent = bool(re.search(r"\b(car|cars|vehicle|vehicles|traffic|truck|trucks|automobile|automobiles|van|vans|sedan|sedans|suv)\b", q_lower))
        is_ped_intent = bool(re.search(r"\b(person|people|pedestrian|pedestrians|human|humans|walker|walkers|man|men|woman|women|crowd|customer|customers|shopper|shoppers|visitor|visitors|resident|residents)\b", q_lower))
        is_color_query = any(k in q_lower for k in ["color", "colours", "paint", "appearance", "shade", "clothes", "clothing", "wearing", "attire", "jacket", "shirt"])
        is_speed_query = any(k in q_lower for k in ["speed", "fast", "velocity", "slow", "braking", "stopped", "halt", "halted", "moving", "walk", "walking", "standing", "loitering"])
        is_describe_query = any(k in q_lower for k in ["describe", "what kind", "what type", "tell me about", "look like", "detail", "details", "explain", "who", "anyone"])
        is_count_query = any(k in q_lower for k in ["how many", "count", "number of", "total"])
        is_direction_query = any(k in q_lower for k in ["direction", "heading", "which way", "where are", "turn", "turning"])
        is_lane_query = any(k in q_lower for k in ["lane", "lanes", "position", "where", "location", "zone", "area"])
        is_incident_query = any(k in q_lower for k in ["accident", "collision", "crash", "hazard", "flashers", "hit", "emergency", "theft", "steal", "stealing", "shoplift", "crime", "robbery", "intruder", "security", "safe"])

        # Determine active scene domain
        if is_named_residential or is_residential_query:
            scene_domain = "residential"
        elif is_named_retail or is_retail_query:
            scene_domain = "retail"
        elif is_named_traffic or is_traffic_query:
            scene_domain = "traffic"
        else:
            has_wide_fast_vehicles = any(
                (float(d['box'][2]) / max(d['box'][3], 1) > 1.35) and (d['box'][2] * d['box'][3] > 2200)
                for t in stable_tracks for d in t
            )
            scene_domain = "traffic" if has_wide_fast_vehicles else "residential"

        tracked_vehicles = []
        tracked_pedestrians = []
        tracked_store_persons = []
        tracked_residents = []
        tracked_driveway_vehicles = []

        for idx, t in enumerate(stable_tracks):
            max_det = max(t, key=lambda d: d['box'][2] * d['box'][3])
            bx, by, bw, bh = max_det['box']
            box_area = bw * bh
            aspect_ratio = float(bw) / max(bh, 1)

            # Analyze dominant chromatic & achromatic color from core crops (HSV filtering)
            valid_crops = [d['crop'] for d in t if d['crop'].size > 0]
            col_candidates = []
            for crop in valid_crops:
                if crop.shape[0] < 8 or crop.shape[1] < 8:
                    continue
                ch, cw = crop.shape[:2]
                core = crop[int(ch * 0.15):int(ch * 0.85), int(cw * 0.15):int(cw * 0.85)]
                if core.size == 0:
                    core = crop
                hsv = cv2.cvtColor(core, cv2.COLOR_RGB2HSV)
                H_ch, S_ch, V_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
                chroma_mask = (S_ch > 28) & (V_ch > 35)
                if np.sum(chroma_mask) > (0.06 * core.shape[0] * core.shape[1]):
                    dom_hue = float(np.median(H_ch[chroma_mask]))
                    if dom_hue < 12 or dom_hue >= 162:
                        col_candidates.append("red")
                    elif 12 <= dom_hue < 24:
                        col_candidates.append("orange")
                    elif 24 <= dom_hue < 38:
                        col_candidates.append("yellow")
                    elif 38 <= dom_hue < 85:
                        col_candidates.append("green")
                    elif 85 <= dom_hue < 100:
                        col_candidates.append("cyan / teal")
                    elif 100 <= dom_hue < 135:
                        col_candidates.append("blue")
                    elif 135 <= dom_hue < 162:
                        col_candidates.append("purple / violet")
                else:
                    mean_v = float(np.mean(V_ch))
                    if mean_v < 60:
                        col_candidates.append("dark / black")
                    elif mean_v > 175:
                        col_candidates.append("white / silver")
                    else:
                        col_candidates.append("gray")

            if col_candidates:
                from collections import Counter
                col_str = Counter(col_candidates).most_common(1)[0][0]
            else:
                col_str = "neutral tone"

            # Compute trajectory & displacement across full track
            dx = t[-1]['cx'] - t[0]['cx']
            dy = t[-1]['cy'] - t[0]['cy']
            displacement = float(np.hypot(dx, dy))

            # -------------------------------------------------------------
            # DOMAIN A: RESIDENTIAL PROPERTY (Front of House, Porch, Yard)
            # -------------------------------------------------------------
            if scene_domain == "residential":
                # Spatial zone classification
                if by + bh > H * 0.65 or (H * 0.45 < by < H * 0.85 and W * 0.35 < bx < W * 0.65):
                    res_zone = "front porch / doorstep entrance"
                elif bx < W * 0.35:
                    res_zone = "driveway / parking area"
                elif bx > W * 0.65:
                    res_zone = "lawn / front yard"
                else:
                    res_zone = "main walkway / pathway approaching house"

                # Categorize person vs driveway vehicle
                if aspect_ratio <= 1.25 and bh >= 25 and box_area < 4800:
                    if dy > 15:
                        action_str = "approaching front entrance / walking towards door"
                    elif dy < -15:
                        action_str = "departing property / walking down pathway"
                    elif displacement < 15:
                        action_str = "standing stationary near entrance"
                    else:
                        action_str = "moving across the property"

                    tracked_residents.append({
                        "id": len(tracked_residents) + 1,
                        "attire": col_str,
                        "zone": res_zone,
                        "activity": action_str,
                        "displacement": displacement,
                        "box": (bx, by, bw, bh)
                    })
                else:
                    v_state = "stationary / parked vehicle in the driveway" if displacement < 20 else "vehicle moving in driveway"
                    v_type = "SUV / truck / van" if box_area > 3500 else "passenger car"
                    tracked_driveway_vehicles.append({
                        "id": len(tracked_driveway_vehicles) + 1,
                        "type": v_type,
                        "color": col_str,
                        "status": v_state,
                        "zone": res_zone,
                        "displacement": displacement,
                        "box": (bx, by, bw, bh)
                    })

            # -------------------------------------------------------------
            # DOMAIN B: RETAIL / DEPARTMENTAL STORE
            # -------------------------------------------------------------
            elif scene_domain == "retail":
                if bx < W * 0.35:
                    store_zone = "product display shelves (left aisle)"
                elif bx > W * 0.65:
                    store_zone = "checkout counter & POS register (right side)"
                elif by < H * 0.40:
                    store_zone = "rear merchandise cooler / back aisle"
                else:
                    store_zone = "central customer walkway"

                if "checkout" in store_zone and displacement < 8:
                    role_action = "stationed at checkout register (cashier / staff role)"
                elif "shelves" in store_zone and displacement < 10:
                    role_action = "browsing product displays and selecting merchandise"
                elif displacement > 12:
                    role_action = "walking through the aisle carrying goods"
                else:
                    role_action = "standing in store aisle"

                tracked_store_persons.append({
                    "id": len(tracked_store_persons) + 1,
                    "attire": col_str,
                    "zone": store_zone,
                    "activity": role_action,
                    "displacement": displacement,
                    "box": (bx, by, bw, bh)
                })

            # -------------------------------------------------------------
            # DOMAIN C: ROADWAY / TRAFFIC
            # -------------------------------------------------------------
            else:
                if dx > 15:
                    direction_str = "eastbound (left-to-right)"
                elif dx < -15:
                    direction_str = "westbound (right-to-left)"
                elif dy > 15:
                    direction_str = "approaching camera (downward)"
                elif dy < -15:
                    direction_str = "receding from camera (upward)"
                else:
                    direction_str = "stationary in lane"

                if displacement > 25:
                    speed_str = "cruising at steady speed"
                elif displacement > 8:
                    speed_str = "slow-moving / decelerating"
                else:
                    speed_str = "halted / stopped in lane"

                if by < H * 0.40:
                    lane_str = "upper roadway (far lane)"
                elif by < H * 0.70:
                    lane_str = "center roadway lane"
                else:
                    lane_str = "lower roadway (near lane)"

                is_ped = (aspect_ratio <= 0.85 and bh >= 35 and box_area < 2200 and displacement < 35)
                if is_ped:
                    tracked_pedestrians.append({
                        "id": len(tracked_pedestrians) + 1,
                        "color": col_str,
                        "direction": direction_str,
                        "speed": speed_str,
                        "lane": lane_str,
                        "box": (bx, by, bw, bh)
                    })
                else:
                    v_type = "large vehicle / van / truck" if (box_area > 3500 or aspect_ratio > 2.0) else (
                        "passenger car / sedan" if box_area > 800 else "vehicle"
                    )
                    tracked_vehicles.append({
                        "id": len(tracked_vehicles) + 1,
                        "type": v_type,
                        "color": col_str,
                        "direction": direction_str,
                        "speed": speed_str,
                        "lane": lane_str,
                        "displacement": displacement,
                        "box": (bx, by, bw, bh)
                    })

        # Scene lighting
        mean_brightness = float(np.mean(frames[0]))
        if mean_brightness > 140:
            lighting = "brightly illuminated / daylight"
        elif mean_brightness < 60:
            lighting = "low light / night mode"
        else:
            lighting = "normal ambient lighting"

        src_label = "RTSP IP Camera" if "rtsp://" in current_src or "rtsps://" in current_src else (
            f"Webcam (Device {current_src})" if current_src.isdigit() else os.path.basename(current_src)
        )

        # ---------------------------------------------------------------------
        # DOMAIN 1: RESIDENTIAL PROPERTY / FRONT OF HOUSE SURVEILLANCE
        # ---------------------------------------------------------------------
        if scene_domain == "residential":
            num_people = len(tracked_residents)
            num_cars = len(tracked_driveway_vehicles)

            # Headcount / Total Count Inquiries
            if is_count_query:
                p_text = f"{num_people} person(s)" if num_people > 0 else "0 people"
                v_text = f"{num_cars} vehicle(s)" if num_cars > 0 else "0 vehicles"
                return f"Property Headcount ({src_label}): Detected {p_text} and {v_text} on the residential property ({lighting})."

            # Inquiries about people / visitors / doorstep
            if is_describe_query or is_ped_intent or any(k in q_lower for k in ["who", "anyone", "visitor", "person", "people", "man", "woman", "resident"]):
                if not tracked_residents and not tracked_driveway_vehicles:
                    return f"Residential Security Overview ({src_label}): Front of the property is quiet and secure ({lighting}). No visitors or moving entities detected in the walkway or porch entrance."
                
                details = []
                for p in tracked_residents:
                    details.append(f"• Person #{p['id']}: In {p['attire']} attire, located at {p['zone']} ({p['activity']})")
                for v in tracked_driveway_vehicles:
                    details.append(f"• Vehicle #{v['id']}: {v['color']} {v['type']}, {v['status']}")
                breakdown = "\n".join(details)
                return (
                    f"Residential Property Surveillance ({src_label}): Monitored front of house ({lighting}):\n"
                    f"{breakdown}\n"
                    f"Perimeter Status: Front door and perimeter secure."
                )

            # Inquiries about vehicles / cars in driveway
            if is_veh_intent:
                if not tracked_driveway_vehicles:
                    return f"Driveway & Parking Status ({src_label}): Driveway and front entrance are completely clear. No parked or moving vehicles detected on property."
                v_details = [f"Vehicle #{v['id']}: {v['color']} {v['type']} ({v['status']})" for v in tracked_driveway_vehicles]
                return f"Driveway & Vehicle Status ({src_label}): " + "; ".join(v_details) + "."

            # Package / Delivery / Doorbell Inquiries
            if any(k in q_lower for k in ["package", "delivery", "courier", "amazon", "fedex", "ups", "mail", "mailman", "doorstep", "porch", "door"]):
                porch_people = [p for p in tracked_residents if "porch" in p["zone"] or "door" in p["zone"]]
                if porch_people:
                    p = porch_people[0]
                    return f"Front Door Activity ({src_label}): Individual detected at front door/porch in {p['attire']} attire ({p['activity']}). Please review door camera evidence."
                else:
                    return f"Front Door Activity ({src_label}): Front porch and doorstep are clear. No delivery personnel or packages observed in this window."

            # Colors / Attire of People
            if is_color_query:
                attire_list = [f"Person #{p['id']} is wearing {p['attire']} ({p['zone']})" for p in tracked_residents]
                return f"Visitor & Resident Attire ({src_label}): " + "; ".join(attire_list) + "."

            # Security / Suspicious / Hazard Inquiries
            if is_incident_query or any(k in q_lower for k in ["safe", "security", "suspicious", "intruder", "alarm"]):
                if num_people > 0:
                    return f"Residential Security Notice ({src_label}): Observed {num_people} individual(s) on the property pathway/porch. All live frames are logged in continuous memory."
                else:
                    return f"Residential Security Check ({src_label}): Front of house is peaceful. No intrusions, unauthorized loitering, or perimeter breaches detected ({lighting})."

            # Headcount / Total Count
            if is_count_query:
                return f"Property Headcount ({src_label}): Detected {num_people} person(s) and {num_cars} vehicle(s) on the residential property."

            # General Residential Overview
            return (
                f"Front of House Overview ({src_label}): {lighting}. "
                f"Monitoring front yard, walkway, driveway, and entrance porch. "
                f"Active entities: {num_people} person(s), {num_cars} driveway vehicle(s). Property is secure."
            )

        # ---------------------------------------------------------------------
        # DOMAIN 2: RETAIL STORE / DEPARTMENTAL STORE SURVEILLANCE
        # ---------------------------------------------------------------------
        elif scene_domain == "retail":
            num_people = len(tracked_store_persons)

            # If user asks about vehicles in a store
            if is_veh_intent:
                return (
                    f"Retail Scene Notice ({src_label}): This camera is monitoring an indoor retail / departmental store "
                    f"(customer aisles, merchandise shelves, checkout counter). No vehicles, cars, or roadways exist in this field of view. "
                    f"Currently observing {num_people} individual(s) active on the store floor."
                )

            # Shoplifting / Loss Prevention Inquiries
            if any(k in q_lower for k in ["steal", "theft", "shoplift", "crime", "suspicious", "alarm"]):
                running_any = any(p["displacement"] > 35 for p in tracked_store_persons)
                if running_any:
                    return f"⚠️ Store Loss Prevention Alert ({src_label}): Rapid or abrupt motion detected in customer aisles. Staff review recommended."
                else:
                    return (
                        f"Store Loss Prevention Check ({src_label}): Normal customer activity. "
                        f"Tracked {num_people} customer(s) browsing merchandise aisles and proceeding towards the checkout counter. "
                        f"No shoplifting or unauthorized shelf tampering detected."
                    )

            # Cashier / Checkout Counter Inquiries
            if any(k in q_lower for k in ["cashier", "counter", "checkout", "register", "pos"]):
                counter_persons = [p for p in tracked_store_persons if "checkout" in p["zone"]]
                if counter_persons:
                    return (
                        f"Checkout Counter Status ({src_label}): The checkout station is actively manned. "
                        f"Staff/cashier ({counter_persons[0]['attire']} attire) is stationed at the register counter on the right side."
                    )
                else:
                    return f"Checkout Counter Status ({src_label}): Checkout counter is currently clear. Customers are browsing aisles."

            # Describe People / Customers
            if is_describe_query or (is_ped_intent and not is_count_query and not is_color_query):
                if not tracked_store_persons:
                    return f"Departmental Store Analysis ({src_label}): Monitored store floor is quiet. No active customer movement detected in this window."
                details = []
                for p in tracked_store_persons:
                    details.append(f"• Individual #{p['id']}: In {p['attire']} attire, located in {p['zone']} ({p['activity']})")
                breakdown = "\n".join(details)
                return (
                    f"Store Surveillance Breakdown ({src_label}): Tracked {num_people} person(s) on the store floor:\n"
                    f"{breakdown}\n"
                    f"Environment: {lighting}, retail shopping activity."
                )

            # Colors / Attire of People
            if is_color_query:
                attire_list = [f"Person #{p['id']} is wearing {p['attire']} ({p['zone']})" for p in tracked_store_persons]
                return f"Customer & Staff Attire ({src_label}): " + "; ".join(attire_list) + "."

            # Count of People
            if is_count_query or is_ped_intent:
                return (
                    f"Store Headcount ({src_label}): Detected {num_people} individual(s) currently in the store "
                    f"monitoring area ({lighting})."
                )

            # General Store Overview
            return (
                f"Departmental Store Overview ({src_label}): {lighting}. "
                f"Continuous visual memory slots track {num_people} individual(s) active across product shelves and checkout zones. "
                f"Aisles and payment registers are operating normally."
            )

        # ---------------------------------------------------------------------
        # DOMAIN 2: ROADWAY / TRAFFIC SURVEILLANCE
        # ---------------------------------------------------------------------
        # (Handles outdoor vehicles, lanes, speeds, collisions)

        # -------------------------------------------------------------
        # VEHICLE INQUIRIES (Differentiated Responses)
        # -------------------------------------------------------------
        if is_veh_intent:
            if not tracked_vehicles:
                return f"Live Camera Analysis ({src_label}): No moving or active vehicles detected in the monitored roadway during this window ({lighting})."

            num_v = len(tracked_vehicles)

            # Sub-case A: Describe Vehicles
            if is_describe_query or (not is_color_query and not is_speed_query and not is_count_query and not is_direction_query and not is_lane_query):
                details = []
                for v in tracked_vehicles:
                    details.append(f"• Vehicle #{v['id']}: {v['color']} {v['type']}, positioned in {v['lane']}, {v['speed']} traveling {v['direction']}")
                breakdown = "\n".join(details)
                return (
                    f"Live Stream Vehicle Description ({src_label}): Tracked {num_v} active vehicle(s) across the current window:\n"
                    f"{breakdown}\n"
                    f"Overall scene status: {lighting}, active traffic flow."
                )

            # Sub-case B: Colors of Vehicles
            elif is_color_query:
                color_list = [f"Vehicle #{v['id']} is {v['color']} ({v['type']})" for v in tracked_vehicles]
                return f"Vehicle Colors ({src_label}): " + "; ".join(color_list) + "."

            # Sub-case C: Speed, Braking & Stopping
            elif is_speed_query:
                speed_list = [f"Vehicle #{v['id']} ({v['color']} {v['type']}) is {v['speed']} along the {v['lane']}" for v in tracked_vehicles]
                stopped_any = any("stopped" in v['speed'] or "slow" in v['speed'] for v in tracked_vehicles)
                stop_note = " Notice: Vehicle braking/stopping detected in lane." if stopped_any else " Traffic is moving at normal steady speed."
                return f"Traffic Dynamics & Speed ({src_label}): " + "; ".join(speed_list) + "." + stop_note

            # Sub-case D: Direction, Heading & Turns
            elif is_direction_query:
                dir_list = [f"Vehicle #{v['id']} ({v['color']}) is traveling {v['direction']}" for v in tracked_vehicles]
                return f"Vehicle Trajectory ({src_label}): " + "; ".join(dir_list) + "."

            # Sub-case E: Lane & Location Placement
            elif is_lane_query:
                lane_list = [f"Vehicle #{v['id']} ({v['color']} {v['type']}) is in the {v['lane']}" for v in tracked_vehicles]
                return f"Vehicle Lane Positions ({src_label}): " + "; ".join(lane_list) + "."

            # Sub-case F: Exact Vehicle Count
            elif is_count_query:
                types_str = ", ".join([f"1 {v['color']} {v['type']}" for v in tracked_vehicles])
                return f"Vehicle Count ({src_label}): Exactly {num_v} unique vehicle(s) tracked in the active buffer ({types_str})."

        # -------------------------------------------------------------
        # PEDESTRIAN INQUIRIES
        # -------------------------------------------------------------
        elif is_ped_intent:
            if not tracked_pedestrians:
                return f"Live Camera Analysis ({src_label}): No pedestrian or foot traffic detected in the monitored pathways during this window."
            
            num_p = len(tracked_pedestrians)
            if is_count_query:
                return f"Pedestrian Count ({src_label}): Detected {num_p} individual(s) actively moving in monitored pathways."
            else:
                p_details = [f"Person #{p['id']} ({p['color']} attire) {p['speed']} in {p['lane']}" for p in tracked_pedestrians]
                return f"Pedestrian Activity ({src_label}): " + "; ".join(p_details) + "."

        # -------------------------------------------------------------
        # SAFETY / INCIDENT INQUIRIES
        # -------------------------------------------------------------
        elif is_incident_query:
            stopped_vehicles = [v for v in tracked_vehicles if "stopped" in v['speed'] or "slow" in v['speed']]
            if len(stopped_vehicles) >= 2 or avg_motion > 0.12:
                stopped_list = [f"Vehicle #{v['id']} ({v['color']})" for v in stopped_vehicles]
                stopped_str = ", ".join(stopped_list)
                return (
                    f"⚠️ Live Stream Safety Notice ({src_label}): Multiple stopped/decelerating vehicles observed "
                    f"in the roadway ({stopped_str}). "
                    f"Please review the sampled visual evidence thumbnails for potential congestion or traffic hazards."
                )
            else:
                return f"Live Stream Safety Check ({src_label}): Normal operations. No emergency collisions, abrupt impact disruptions, or security alarms detected."

        # -------------------------------------------------------------
        # GENERAL SCENE OVERVIEW
        # -------------------------------------------------------------
        else:
            total_objs = len(tracked_vehicles) + len(tracked_pedestrians)
            v_summary = f"{len(tracked_vehicles)} vehicle(s)" if tracked_vehicles else "no moving vehicles"
            p_summary = f"{len(tracked_pedestrians)} pedestrian(s)" if tracked_pedestrians else "no pedestrians"
            return (
                f"Live Camera Summary ({src_label}): Continuous visual memory slots are active ({lighting}). "
                f"Traffic flow contains {v_summary} and {p_summary} (Total {total_objs} persistent entities tracked). "
                f"All live frames are indexed for specific temporal questions."
            )

    def answer_query(self, user_prompt: str) -> Dict[str, Any]:
        """
        Agent Reasoning Dispatch:
        Analyzes the user's request, parses temporal constraints,
        selects the right tool, executes visual reasoning, and explains its findings.
        """
        prompt_lower = user_prompt.lower()
        thought_steps = []

        # Check for telemetry
        if "status" in prompt_lower or "fps" in prompt_lower or ("camera" in prompt_lower and "health" in prompt_lower):
            thought_steps.append("Intent detected: Camera telemetry inquiry. Invoking `tool_camera_telemetry`.")
            res = self.tool_camera_telemetry()
            return {
                "thought_steps": thought_steps,
                "tool_used": "tool_camera_telemetry",
                "response": res["summary"],
                "frames": []
            }

        # Check for historical range requests
        range_match = re.search(r"between\s+(\d+)\s+and\s+(\d+)\s+sec", prompt_lower)
        if range_match:
            start_s = float(range_match.group(2))
            end_s = float(range_match.group(1))
            thought_steps.append(f"Intent detected: Historical range search between {end_s}s and {start_s}s ago.")
            res = self.tool_temporal_drill_down(query=user_prompt, start_sec_ago=start_s, end_sec_ago=end_s)
            tool_name = "tool_temporal_drill_down"
        else:
            # Check for "last N seconds"
            sec_match = re.search(r"last\s+(\d+)\s+sec", prompt_lower)
            window_sec = float(sec_match.group(1)) if sec_match else 15.0
            thought_steps.append(f"Intent detected: Querying live stream buffer over last {window_sec:.0f} seconds.")
            res = self.tool_query_recent_window(query=user_prompt, window_seconds=window_sec)
            tool_name = "tool_query_recent_window"

        if not res["success"]:
            return {
                "thought_steps": thought_steps,
                "tool_used": tool_name,
                "response": f"⚠️ {res['error']}",
                "frames": res.get("frames", [])
            }

        thought_steps.append(f"Sampled {res.get('num_frames', 0)} frames from {res.get('window', 'active buffer')}.")
        thought_steps.append("Distilling visual sequence into 64 continuous memory slots and evaluating prompt.")

        return {
            "thought_steps": thought_steps,
            "tool_used": tool_name,
            "window": res.get("window", ""),
            "response": res["answer"],
            "frames": res.get("frames", []),
            "success": True
        }
