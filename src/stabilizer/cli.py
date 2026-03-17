import argparse
import sys

def main():
    parser = argparse.ArgumentParser(description="Video Stabilizer CLI")
    parser.add_argument("input", help="Path to input video")
    parser.add_argument("output", help="Path to output stabilized video")
    parser.add_argument("--smoothing-radius", type=int, default=30, help="Smoothing window radius")
    args = parser.parse_args()
    print(f"Stabilizing {args.input} -> {args.output}")

if __name__ == "__main__":
    main()
