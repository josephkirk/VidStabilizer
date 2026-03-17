# Video Stabilizer

A robust, command-line video stabilization tool built with Python, OpenCV, and `uv`. 

## Features
- **Smooth Mode:** Eliminates jitter while preserving camera panning and zooming using a moving average window.
- **Lock Mode (Global/Static Motion Subtraction):** Locks the background completely for AI Mocap extraction by dynamically computing and negating the cumulative camera motion.
- **Center Masking:** Optionally masks out the center of the frame during feature tracking, preventing the stabilizer from accidentally tracking moving subjects (like dancers) instead of the static background room/walls.

## Usage

```bash
uv run python -m stabilizer.cli input_video.mp4 output_video.mp4 --mode lock --mask-center
```

## Options
- `input`: Path to the input video.
- `output`: Path to the output stabilized video.
- `--mode`: `smooth` or `lock` (default is `smooth`).
- `--mask-center`: Masks the center 50% of the screen horizontally and vertically during tracking.
- `--smoothing-radius`: The smoothing window radius (default is 30, only applicable in `smooth` mode).

## Credits

Created by **Nguyen Phi Hung**.
This code is written by **Antigravity** using the **superpowers** skill.

## License

MIT License. See `LICENSE` for more information.
