# Video Stabilization for AI Mocap Design

## Context
AI Mocap algorithms work best when the background is perfectly static. The original stabilization algorithm (which tracked optical flow and smoothed the trajectory) eliminated jitter, but preserved camera panning and zooming. This design document outlines how we will change the stabilization engine to lock the background completely.

## Architecture & Data Flow

### 1. Global Motion Subtraction
Instead of using a moving average window to smooth a trajectory, the stabilizer will have a `lock` mode that computes the *absolute trajectory* of the camera relative to Frame 0.

- For each frame `i`, the transformation `T_i` represents the cumulative movement from Frame `0` to Frame `i`.
- To "lock" the background, we apply the exact inverse of `T_i` to Frame `i`. This pulls Frame `i` back to the exact coordinate space of Frame 0.

### 2. Masking Foreground (Dancers)
To prevent the optical flow algorithm from accidentally tracking moving subjects instead of the static background, we will introduce a center mask. 
- A boolean flag `--mask-center` will ignore the central 50% width of the frame during the `goodFeaturesToTrack` feature detection phase.
- This ensures that only the static edges of the room (walls, door) are tracked for optical flow.

### 3. Border Handling
With global motion subtraction, the edges of the video will get black bars where the camera panned away or zoomed out.
- The output will retain these black borders by default. This preserves the maximum original resolution and is completely acceptable for AI Mocap ingestion, which only needs to see the humans.

## CLI Changes
Update `argparse` in `cli.py`:
- Add `--mode`: Choices `['smooth', 'lock']`. Default `smooth`.
- Add `--mask-center`: Action `store_true`. Default `False`.

## Testing Plan
- Create a test for the center masking logic.
- Create a test for the inverse transformation of `lock` mode behavior.
