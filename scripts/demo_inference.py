import argparse
from src.inference.predictor import VideoSLMPredictor


def parse_args():
    parser = argparse.ArgumentParser(description="Run Video-SLM on a single video file")
    parser.add_argument("--video", type=str, required=True, help="Path to video file (.mp4, .avi)")
    parser.add_argument("--question", type=str, required=True, help="Question to ask about the video")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint directory (optional)")
    parser.add_argument("--num_frames", type=int, default=8, help="Number of frames to sample")
    return parser.parse_args()


def main():
    args = parse_args()

    print("Initializing predictor...")
    predictor = VideoSLMPredictor(
        checkpoint_dir=args.checkpoint,
        num_frames=args.num_frames
    )

    print(f"Analyzing '{args.video}' with question: '{args.question}'...")
    answer = predictor.predict(args.video, args.question)
    print("\n--- MODEL RESPONSE ---")
    print(answer)
    print("----------------------\n")


if __name__ == "__main__":
    main()
