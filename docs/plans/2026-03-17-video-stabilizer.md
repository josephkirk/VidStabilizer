# Video Stabilizer CLI Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a robust, command-line video stabilization tool using Python, OpenCV, and `uv` for dependency management.

**Architecture:** The application will be structured around a core stabilization pipeline that reads a video, computes inter-frame optical flow to extract rigid transformations, accumulates them to form a trajectory, smooths the trajectory using a moving average window, and applies the smoothed transformations to the original frames before writing to an output file. The CLI will be built using `argparse` to handle input/output paths and stabilization parameters.

**Tech Stack:** Python 3.12+, `uv` (project manager), `opencv-python` (cv2 for video processing and optical flow), `numpy` (matrix operations), `pytest` (testing).

---

### Task 1: Project Setup and Test Environment Initialization

**Files:**
- Create: `pyproject.toml`
- Create: `tests/conftest.py`

**Step 1: Write the failing test**

```python
# No test to write for pure configuration, but we will script the initialization.
# For TDD, we verify our environment can run a basic test.
def test_environment_setup():
    import numpy
    import cv2
    assert cv2.__version__ is not None
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/conftest.py -v`
Expected: FAIL (pytest not found, or cv2 module not found)

**Step 3: Write minimal implementation**

Execute `uv` initialization and add dependencies.

```bash
uv init
uv add opencv-python numpy
uv add --dev pytest
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/conftest.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git init
git add pyproject.toml tests/conftest.py .python-version
git commit -m "build: initialize project with uv and add opencv/numpy/pytest dependencies"
```

---

### Task 2: CLI Bones and Entry Point

**Files:**
- Create: `src/stabilizer/cli.py`
- Create: `tests/test_cli.py`

**Step 1: Write the failing test**

```python
import subprocess

def test_cli_help():
    result = subprocess.run(["python", "-m", "stabilizer.cli", "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "Video Stabilizer" in result.stdout
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL (No module named stabilizer)

**Step 3: Write minimal implementation**

```python
# src/stabilizer/cli.py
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
```
And add `__init__.py` files to make `src/stabilizer` a package.

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_cli.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/stabilizer tests/test_cli.py
git commit -m "feat: setup CLI parsing with argparse"
```

---

### Task 3: Transformation Extraction Layer

**Files:**
- Create: `src/stabilizer/core.py`
- Create: `tests/test_core.py`

**Step 1: Write the failing test**

```python
import numpy as np
from stabilizer.core import extract_transform

def test_extract_transform():
    # Create two dummy frames where the second is shifted right by 5 pixels
    frame1 = np.zeros((100, 100), dtype=np.uint8)
    frame1[40:60, 40:60] = 255
    
    frame2 = np.zeros((100, 100), dtype=np.uint8)
    frame2[40:60, 45:65] = 255
    
    # Extract translation
    transform = extract_transform(frame1, frame2)
    assert transform is not None
    assert len(transform) == 3 # dx, dy, da
    assert abs(transform[0] - 5.0) < 1.0 # dx should be approx 5
    assert abs(transform[1]) < 1.0 # dy should be approx 0
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_core.py -v`
Expected: FAIL (ImportError: cannot import name 'extract_transform')

**Step 3: Write minimal implementation**

```python
# src/stabilizer/core.py
import cv2
import numpy as np

def extract_transform(prev_gray, curr_gray):
    # Find features in previous frame
    prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3)
    if prev_pts is None:
        return [0.0, 0.0, 0.0]
        
    # Calculate optical flow (i.e. track feature points)
    curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
    
    # Filter only valid points
    idx = np.where(status==1)[0]
    prev_pts = prev_pts[idx]
    curr_pts = curr_pts[idx]
    
    if len(prev_pts) < 3 or len(curr_pts) < 3:
        return [0.0, 0.0, 0.0]
        
    # Estimate partial 2D affine transformation
    m, inliers = cv2.estimateAffinePartialIn2D(prev_pts, curr_pts)
    if m is None:
        return [0.0, 0.0, 0.0]
        
    # Extract translatoin
    dx = m[0, 2]
    dy = m[1, 2]
    
    # Extract rotation angle
    da = np.arctan2(m[1, 0], m[0, 0])
    
    return [dx, dy, da]
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_core.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/stabilizer/core.py tests/test_core.py
git commit -m "feat: implement optical flow transform extraction"
```

---

### Task 4: Trajectory Smoothing

**Files:**
- Modify: `src/stabilizer/core.py`
- Modify: `tests/test_core.py`

**Step 1: Write the failing test**

```python
from stabilizer.core import smooth_trajectory

def test_smooth_trajectory():
    # Simulated jittery trajectory
    # format: [[x, y, a], ...]
    trajectory = np.array([
        [0.0, 0.0, 0.0],
        [10.0, -5.0, 0.1],
        [-10.0, 5.0, -0.1],
        [5.0, -2.0, 0.05],
        [-5.0, 2.0, -0.05]
    ])
    
    # Smooth with radius 2 (window size 5)
    smoothed = smooth_trajectory(trajectory, radius=2)
    assert smoothed.shape == trajectory.shape
    # Check that amplitude of the middle point is reduced
    assert abs(smoothed[2, 0]) < 10.0
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_core.py::test_smooth_trajectory -v`
Expected: FAIL (ImportError: cannot import name 'smooth_trajectory')

**Step 3: Write minimal implementation**

```python
# In src/stabilizer/core.py
def smooth_trajectory(trajectory, radius):
    smoothed_trajectory = np.copy(trajectory)
    # Filter window size
    for i in range(len(trajectory)):
        start = max(0, i - radius)
        end = min(len(trajectory), i + radius + 1)
        # Average over the window
        smoothed_trajectory[i] = np.mean(trajectory[start:end], axis=0)
    return smoothed_trajectory
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_core.py::test_smooth_trajectory -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/stabilizer/core.py tests/test_core.py
git commit -m "feat: implement trajectory moving average smoothing"
```

---

### Task 5: Frame Transformation and Full Pipeline Synthesis

**Files:**
- Modify: `src/stabilizer/core.py`
- Modify: `src/stabilizer/cli.py`

**Step 1: Write the failing test**

```python
# In tests/test_core.py
from stabilizer.core import apply_transform

def test_apply_transform():
    frame = np.ones((100, 100, 3), dtype=np.uint8) * 255
    # Move frame by 10 pixels right and 5 down. No rotation.
    dx, dy, da = 10.0, 5.0, 0.0
    transformed = apply_transform(frame, dx, dy, da)
    assert transformed.shape == frame.shape
    # Ensure that empty regions are black
    assert np.all(transformed[0:5, 0:5] == 0)
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_core.py::test_apply_transform -v`
Expected: FAIL (ImportError: cannot import name 'apply_transform')

**Step 3: Write minimal implementation**

```python
# In src/stabilizer/core.py
def apply_transform(frame, dx, dy, da):
    h, w = frame.shape[:2]
    # Reconstruct transformation matrix
    m = np.zeros((2, 3), np.float32)
    m[0, 0] = np.cos(da)
    m[0, 1] = -np.sin(da)
    m[1, 0] = np.sin(da)
    m[1, 1] = np.cos(da)
    m[0, 2] = dx
    m[1, 2] = dy
    
    return cv2.warpAffine(frame, m, (w, h))

def stabilize_video(input_path, output_path, smoothing_radius=30):
    cap = cv2.VideoCapture(input_path)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
    _, prev = cap.read()
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    
    transforms = []
    
    # Pass 1: Extract transformations
    for _ in range(n_frames - 1):
        success, curr = cap.read()
        if not success:
            break
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        
        transform = extract_transform(prev_gray, curr_gray)
        transforms.append(transform)
        prev_gray = curr_gray

    if not transforms:
        return
        
    transforms = np.array(transforms)
    
    # Calculate trajectory (cumulative sum of transforms)
    trajectory = np.cumsum(transforms, axis=0)
    
    # Smooth trajectory
    smoothed_trajectory = smooth_trajectory(trajectory, radius=smoothing_radius)
    
    # Calculate new transforms
    difference = smoothed_trajectory - trajectory
    transforms_smooth = transforms + difference

    # Reset stream to first frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    # Pass 2: Apply transformations
    for i in range(n_frames - 1):
        success, frame = cap.read()
        if not success:
            break
            
        dx, dy, da = transforms_smooth[i]
        stabilized_frame = apply_transform(frame, dx, dy, da)
        out.write(stabilized_frame)
        
    cap.release()
    out.release()
```

And update `src/stabilizer/cli.py` to call `stabilize_video`.

```python
# In src/stabilizer/cli.py
from stabilizer.core import stabilize_video

def main():
    parser = argparse.ArgumentParser(description="Video Stabilizer CLI")
    parser.add_argument("input", help="Path to input video")
    parser.add_argument("output", help="Path to output stabilized video")
    parser.add_argument("--smoothing-radius", type=int, default=30, help="Smoothing window radius")
    args = parser.parse_args()
    print(f"Stabilizing {args.input} -> {args.output} with radius {args.smoothing_radius}")
    stabilize_video(args.input, args.output, args.smoothing_radius)
    print("Optimization Complete.")
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_core.py::test_apply_transform -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/stabilizer tests
git commit -m "feat: implement full stabilization pipeline and wire to CLI"
```
