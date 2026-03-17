import argparse
import sys
from stabilizer.core import stabilize_video

def main():
    parser = argparse.ArgumentParser(description="Video Stabilizer CLI")
    parser.add_argument("input", help="Path to input video")
    parser.add_argument("output", help="Path to output stabilized video")
    parser.add_argument("--smoothing-radius", type=int, default=30, help="Smoothing window radius")
    parser.add_argument("--mode", choices=['smooth', 'lock'], default='smooth', help="Stabilization mode: smooth or lock")
    parser.add_argument("--mask-center", action="store_true", help="Mask the center 50%% of the screen during tracking")
    args = parser.parse_args()
    print(f"Stabilizing {args.input} -> {args.output}")
    stabilize_video(args.input, args.output, args.smoothing_radius, args.mode, args.mask_center)
    print("Optimization Complete.")

if __name__ == "__main__":
    main()
