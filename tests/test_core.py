import numpy as np
from stabilizer.core import extract_transform

def test_extract_transform():
    # Create two dummy frames where the second is shifted right by 5 pixels
    frame1 = np.zeros((100, 100), dtype=np.uint8)
    frame1[30:70, 30:70] = 255
    
    frame2 = np.zeros((100, 100), dtype=np.uint8)
    frame2[30:70, 35:75] = 255
    
    # Extract translation
    transform = extract_transform(frame1, frame2)
    assert transform is not None
    assert len(transform) == 3 # dx, dy, da
    assert abs(transform[0] - 5.0) < 1.0 # dx should be approx 5
    assert abs(transform[1]) < 1.0 # dy should be approx 0

def test_smooth_trajectory():
    from stabilizer.core import smooth_trajectory
    trajectory = np.array([
        [0.0, 0.0, 0.0],
        [10.0, -5.0, 0.1],
        [-10.0, 5.0, -0.1],
        [5.0, -2.0, 0.05],
        [-5.0, 2.0, -0.05]
    ])
    smoothed = smooth_trajectory(trajectory, radius=2)
    assert smoothed.shape == trajectory.shape
    assert abs(smoothed[2, 0]) < 10.0

def test_apply_transform():
    from stabilizer.core import apply_transform
    frame = np.ones((100, 100, 3), dtype=np.uint8) * 255
    # Move frame by 10 pixels right and 5 down. No rotation.
    dx, dy, da = 10.0, 5.0, 0.0
    transformed = apply_transform(frame, dx, dy, da)
    assert transformed.shape == frame.shape
    # Ensure that empty regions are black
    assert np.all(transformed[0:5, 0:5] == 0)


