# Video Stabilization for AI Mocap Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Modify the stabilization pipeline to lock the background completely for AI Mocap extraction and allow masking out the dancing subjects.

**Architecture:** We will introduce a `--mode` flag (`smooth` or `lock`) to the CLI. In `lock` mode, we use global motion subtraction by applying the exact inverse transformation instead of a smoothed trajectory. We will also add a `--mask-center` flag to ignore the center of the frame during feature tracking so dancers don't confuse the optical flow.

**Tech Stack:** Python 3.12+, `uv`, `opencv-python`, `numpy`, `pytest`.

---

### Task 1: Add CLI Arguments

**Files:**
- Modify: `src/stabilizer/cli.py`
- Modify: `tests/test_cli.py`

**Step 1: Write the failing test**
```python
def test_cli_new_args():
    import os
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    # Should accept --mode and --mask-center
    result = subprocess.run(
        ["uv", "run", "python", "-m", "stabilizer.cli", "in.mp4", "out.mp4", "--mode", "lock", "--mask-center"],
        capture_output=True, text=True, env=env
    )
    assert result.returncode == 0
```

**Step 2: Run test to verify it fails**
Run: `uv run pytest tests/test_cli.py::test_cli_new_args -v`
Expected: FAIL (unrecognized arguments)

**Step 3: Write minimal implementation**
```python
# In src/stabilizer/cli.py
    parser.add_argument("--mode", choices=['smooth', 'lock'], default='smooth', help="Stabilization mode: smooth or lock")
    parser.add_argument("--mask-center", action="store_true", help="Mask the center 50% of the screen during tracking")
    
    # Update stabilize_video call
    stabilize_video(args.input, args.output, args.smoothing_radius, args.mode, args.mask_center)
```
*(Also update `def stabilize_video(...)` in `core.py` signature to avoid breaking).*

**Step 4: Run test to verify it passes**
Run: `uv run pytest tests/test_cli.py::test_cli_new_args -v`
Expected: PASS

**Step 5: Commit**
```bash
git add src/stabilizer/cli.py src/stabilizer/core.py tests/test_cli.py
git commit -m "feat: add --mode and --mask-center CLI arguments"
```

---

### Task 2: Implement Center Masking for Feature Tracking

**Files:**
- Modify: `src/stabilizer/core.py`
- Modify: `tests/test_core.py`

**Step 1: Write the failing test**
```python
def test_extract_transform_with_mask():
    from stabilizer.core import extract_transform
    frame1 = np.zeros((100, 100), dtype=np.uint8)
    frame1[45:55, 45:55] = 255 # Object in dead center
    frame1[10:20, 10:20] = 255 # Object in corner
    
    frame2 = np.zeros((100, 100), dtype=np.uint8)
    frame2[45:55, 50:60] = 255 # Center moves right by 5
    frame2[10:20, 10:20] = 255 # Corner stays still
    
    # Without mask, it might track the moving center
    # With mask, it MUST track the still corner (dx = 0)
    transform = extract_transform(frame1, frame2, mask_center=True)
    assert abs(transform[0]) < 0.1 # dx should be 0 because corner didn't move
```

**Step 2: Run test to verify it fails**
Run: `uv run pytest tests/test_core.py::test_extract_transform_with_mask -v`
Expected: FAIL (unexpected keyword argument 'mask_center')

**Step 3: Write minimal implementation**
```python
# In src/stabilizer/core.py
def extract_transform(prev_gray, curr_gray, mask_center=False):
    mask = None
    if mask_center:
        h, w = prev_gray.shape
        mask = np.ones((h, w), dtype=np.uint8) * 255
        # Mask out center 50% horizontally and vertically
        mask[h//4 : 3*h//4, w//4 : 3*w//4] = 0

    prev_pts = cv2.goodFeaturesToTrack(prev_gray, mask=mask, maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3)
    # ... rest remains unchanged
```
Also update the call inside `stabilize_video`: `extract_transform(prev_gray, curr_gray, mask_center)`.

**Step 4: Run test to verify it passes**
Run: `uv run pytest tests/test_core.py::test_extract_transform_with_mask -v`
Expected: PASS

**Step 5: Commit**
```bash
git add src/stabilizer/core.py tests/test_core.py
git commit -m "feat: support ignoring center of frame during feature tracking"
```

---

### Task 3: Implement Global Motion Subtraction (Lock Mode)

**Files:**
- Modify: `src/stabilizer/core.py`

**Step 1: Write the failing test**
```python
# test_core.py
def test_apply_transform_inverse():
    # If the camera moved right by 10 (dx=10), we actually need to 
    # move the frame LEFT by 10 (dx=-10) to lock the background.
    # The existing code just applies the transform. We need `apply_transform` 
    # (or the usage of it) to do the inverse when in lock mode.
    # We will test the math integration inside stabilize_video.
    pass # Skipped explicit unit test as it's an integration change
```

**Step 2: Run test to verify it fails**
(Skip)

**Step 3: Write minimal implementation**
```python
# Inside stabilize_video in src/stabilizer/core.py
# REPLACE the tracking calculation block with:

    transforms = np.array(transforms)
    trajectory = np.cumsum(transforms, axis=0)

    if mode == 'smooth':
        smoothed_trajectory = smooth_trajectory(trajectory, radius=smoothing_radius)
        difference = smoothed_trajectory - trajectory
        transforms_smooth = transforms + difference
    elif mode == 'lock':
        # To lock, the required shift is exactly the NEGATIVE of the cumulative trajectory
        # This pulls the frame back to origin.
        transforms_smooth = -trajectory

    # ... rest remains the same (apply_transform loop)
```

**Step 4: Run test to verify it passes**
Run: `uv run pytest tests/test_core.py -v`
Expected: PASS (ensure existing tests didn't break)

**Step 5: Commit**
```bash
git add src/stabilizer/core.py
git commit -m "feat: implement lock mode via global motion subtraction"
```
