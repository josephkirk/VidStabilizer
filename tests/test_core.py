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
