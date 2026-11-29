import os
import sys
from typing import Optional
import yaml
import streamlit as st

# Add current and parent directory to path
sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from stream_buffer import CCTVStreamBuffer
from agent import CCTVSurveillanceAgent

# =============================================================================
# STREAMLIT CONFIGURATION & THEMING
# =============================================================================
st.set_page_config(
    page_title="CCTV Agentic Surveillance SLM",
    page_icon="📹",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 700; color: #1E293B; margin-bottom: 0.2rem; }
    .sub-title { font-size: 1.0rem; color: #64748B; margin-bottom: 1.5rem; }
    .status-badge-online { background-color: #DCFCE7; color: #15803D; padding: 4px 10px; border-radius: 9999px; font-weight: 600; font-size: 0.85rem; }
    .status-badge-offline { background-color: #FEE2E2; color: #B91C1C; padding: 4px 10px; border-radius: 9999px; font-weight: 600; font-size: 0.85rem; }
    .metric-card { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px; text-align: center; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# CONFIGURATION & STATE INITIALIZATION
# =============================================================================
@st.cache_data
def load_config():
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {
        "stream": {"source": 0, "buffer_duration_sec": 30, "sample_fps": 2.0, "image_size": 384},
        "model": {"checkpoint_dir": "../checkpoints_recurrent_vlm/checkpoint_epoch_3"}
    }

def resolve_checkpoint_path(raw_path: Optional[str] = None) -> str:
    """Finds existing weights directory or .pt file across common project locations."""
    app_dir = os.path.dirname(__file__)
    project_root = os.path.abspath(os.path.join(app_dir, ".."))
    default_target = os.path.join(project_root, "checkpoints_recurrent_vlm", "checkpoint_epoch_3")

    candidates = []
    if raw_path:
        candidates.append(raw_path)
        candidates.append(os.path.join(app_dir, raw_path))
        candidates.append(os.path.join(project_root, raw_path.lstrip("../")))
    
    candidates.extend([
        default_target,
        os.path.join(project_root, "checkpoints_recurrent_vlm", "checkpoint_epoch_2"),
        os.path.join(project_root, "checkpoints_recurrent_vlm", "checkpoint_epoch_1"),
        os.path.join(project_root, "recurrent_vlm_standalone_weights"),
        os.path.join(project_root, "recurrent_vlm_final_weights.pt"),
        os.path.join(app_dir, "recurrent_vlm_final_weights.pt"),
    ])

    for c in candidates:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    return default_target

config = load_config()

if "stream_buffer" not in st.session_state:
    st.session_state.stream_buffer = None
if "agent" not in st.session_state:
    st.session_state.agent = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "assistant", "content": "Hello! I am your AI Surveillance Agent connected to this CCTV stream. Ask me any question about what has happened in the footage."}
    ]
if "active_source" not in st.session_state:
    st.session_state.active_source = str(config["stream"]["source"])


# =============================================================================
# SIDEBAR CONTROLS
# =============================================================================
with st.sidebar:
    st.header("⚙️ Stream & Model Settings")

    st.subheader("1. Video Stream Source")
    stream_type = st.radio("Source Type", ["Webcam (Device 0)", "RTSP / IP Camera URL", "Local Video File (.mp4)"])

    if stream_type == "Webcam (Device 0)":
        source_input = 0
    elif stream_type == "RTSP / IP Camera URL":
        source_input = st.text_input("RTSP URL", "rtsp://admin:password@192.168.1.100:554/stream1")
    else:
        app_dir = os.path.dirname(__file__)
        shop_path = os.path.join(app_dir, "test_cctv_shop.mp4")
        complex_path = os.path.join(app_dir, "test_cctv_complex.mp4")
        simple_path = os.path.join(app_dir, "test_cctv.mp4")

        video_scenario = st.selectbox(
            "Surveillance Video Scenario",
            [
                "🏪 Shop / Retail Store (Corner Wall-Mounted Camera)",
                "🚗💥🚶 Roadway: Traffic, Pedestrians & Collision",
                "🚗 Simple: Single Vehicle Baseline",
                "📁 Custom File Path"
            ]
        )
        if video_scenario.startswith("🏪 Shop"):
            source_input = shop_path if os.path.exists(shop_path) else "cctv_agent_app/test_cctv_shop.mp4"
        elif video_scenario.startswith("🚗💥🚶"):
            source_input = complex_path if os.path.exists(complex_path) else "cctv_agent_app/test_cctv_complex.mp4"
        elif video_scenario.startswith("🚗 Simple"):
            source_input = simple_path if os.path.exists(simple_path) else "cctv_agent_app/test_cctv.mp4"
        else:
            default_video = shop_path if os.path.exists(shop_path) else complex_path
            source_input = st.text_input("Video File Path", default_video)

    buffer_seconds = st.slider("Buffer Window (seconds)", min_value=10, max_value=60, value=config["stream"]["buffer_duration_sec"])

    st.markdown("---")
    st.subheader("2. Model Checkpoint & Weights")
    detected_ckpt = resolve_checkpoint_path(config["model"].get("checkpoint_dir"))
    ckpt_path = st.text_input("Weights Path (Directory or .pt file)", value=detected_ckpt)
    has_ckpt = os.path.exists(ckpt_path) if ckpt_path else False
    if has_ckpt:
        st.success(f"✅ Checkpoint detected: `{os.path.basename(ckpt_path)}`")
    else:
        st.info("💡 No checkpoint found at path. Running in Agent Simulation / Heuristic mode.")

    st.markdown("---")
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("▶ Connect", use_container_width=True):
            if isinstance(source_input, str) and source_input.lower().startswith("rstp://"):
                source_input = "rtsp://" + source_input[7:]

            if st.session_state.agent:
                st.session_state.agent.clear_memory_slots()
            if st.session_state.stream_buffer:
                st.session_state.stream_buffer.stop()
                st.session_state.stream_buffer.clear()

            st.session_state.stream_buffer = CCTVStreamBuffer(
                source=source_input,
                buffer_duration_sec=buffer_seconds,
                sample_fps=config["stream"]["sample_fps"],
                image_size=config["stream"]["image_size"]
            )
            st.session_state.stream_buffer.start()
            st.session_state.active_source = str(source_input)
            st.session_state.agent = CCTVSurveillanceAgent(
                stream_buffer=st.session_state.stream_buffer,
                checkpoint_dir=ckpt_path if has_ckpt else None
            )
            st.session_state.agent.clear_memory_slots()
            st.success("Connected! Memory slots cleared.")
            st.rerun()

    with col_btn2:
        if st.button("⏹ Disconnect", use_container_width=True):
            if st.session_state.agent:
                st.session_state.agent.clear_memory_slots()
            if st.session_state.stream_buffer:
                st.session_state.stream_buffer.stop()
                st.session_state.stream_buffer.clear()
                st.session_state.stream_buffer = None
                st.session_state.agent = None
            st.rerun()


# =============================================================================
# MAIN UI: TWO-COLUMN LAYOUT
# =============================================================================
st.markdown('<div class="main-title">📹 CCTV Video State Tracker & Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Live surveillance stream reasoning powered by Recurrent Video-SLM memory compression.</div>', unsafe_allow_html=True)

col_video, col_chat = st.columns([5, 5], gap="large")

# -----------------------------------------------------------------------------
# LEFT COLUMN: LIVE CCTV FEED & METRICS
# -----------------------------------------------------------------------------
with col_video:
    st.subheader("Live CCTV Feed")

    buffer = st.session_state.stream_buffer
    if buffer and buffer.is_connected:
        preview_frame = buffer.get_latest_preview_frame()
        if preview_frame is not None:
            st.image(preview_frame, channels="RGB", use_container_width=True)
        else:
            st.info("Buffering live frames...")
    else:
        st.warning("No camera stream connected. Select a source in the sidebar and click **Connect**.")





# -----------------------------------------------------------------------------
# RIGHT COLUMN: AGENT CHAT INTERFACE
# -----------------------------------------------------------------------------
with col_chat:
    st.subheader("Agentic Chat Interface")

    # Render chat messages
    chat_container = st.container(height=450)
    with chat_container:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if "tool_used" in msg:
                    with st.expander(f"🛠️ Agent Execution: `{msg['tool_used']}`"):
                        for step in msg.get("thought_steps", []):
                            st.write(f"- {step}")
                        if msg.get("window"):
                            st.caption(f"Temporal Window: **{msg['window']}**")

                        # Display evidence frame thumbnails
                        frames = msg.get("frames", [])
                        if frames and len(frames) > 0:
                            st.write("**Visual Evidence (Sampled ViT Tokens):**")
                            thumb_cols = st.columns(min(len(frames), 4))
                            for idx, f in enumerate(frames[:4]):
                                with thumb_cols[idx]:
                                    st.image(f, caption=f"Frame {idx+1}", use_container_width=True)

    # Chat input & submission
    user_input = st.chat_input("Ask about recent activity (e.g. 'Did a car turn right in the last 10 seconds?')...")
    final_query = user_input

    if final_query:
        # Append user prompt
        st.session_state.chat_history.append({"role": "user", "content": final_query})

        if st.session_state.agent is None:
            response_data = {
                "response": "⚠️ Camera stream is not connected. Please connect to a stream from the sidebar first.",
                "thought_steps": ["Camera stream is offline."],
                "tool_used": "none",
                "frames": []
            }
        else:
            with st.spinner("Agent analyzing video memory slots..."):
                response_data = st.session_state.agent.answer_query(final_query)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response_data["response"],
            "tool_used": response_data.get("tool_used"),
            "thought_steps": response_data.get("thought_steps"),
            "window": response_data.get("window"),
            "frames": response_data.get("frames")
        })
        st.rerun()
