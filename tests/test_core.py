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
    assert len(transform) == 4 # dx, dy, da, ds_log
    assert abs(transform[0] - 5.0) < 1.0 # dx should be approx 5
    assert abs(transform[1]) < 1.0 # dy should be approx 0
    assert abs(transform[3]) < 0.1 # ds_log should be approx 0.0

def test_smooth_trajectory():
    from stabilizer.core import smooth_trajectory
    trajectory = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [10.0, -5.0, 0.1, 0.1],
        [-10.0, 5.0, -0.1, -0.1],
        [5.0, -2.0, 0.05, 0.05],
        [-5.0, 2.0, -0.05, -0.05]
    ])
    smoothed = smooth_trajectory(trajectory, radius=2)
    assert smoothed.shape == trajectory.shape
    assert abs(smoothed[2, 0]) < 10.0

def test_apply_transform():
    from stabilizer.core import apply_transform
    frame = np.ones((100, 100, 3), dtype=np.uint8) * 255
    # Move frame by 10 pixels right and 5 down. No rotation. Scale of 1.0
    dx, dy, da, ds = 10.0, 5.0, 0.0, 1.0
    transformed = apply_transform(frame, dx, dy, da, ds)
    assert transformed.shape == frame.shape
    # Ensure that empty regions are black
    assert np.all(transformed[0:5, 0:5] == 0)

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


