import os
import subprocess
import cv2
import numpy as np
import pytest

def test_stabilization_quality():
    input_video = "sample.mp4"
    output_video = "sample_stabilized.mp4"
    
    if not os.path.exists(input_video):
        pytest.skip(f"{input_video} not found in the current directory.")
        
    # Run the stabilizer in lock mode with mask-center
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    result = subprocess.run([
        "uv", "run", "python", "-m", "stabilizer.cli", 
        input_video, output_video, 
        "--mode", "lock", 
        "--mask-center"
    ], capture_output=True, text=True, env=env)
    
    assert result.returncode == 0, f"Stabilization failed: {result.stderr}"
    assert os.path.exists(output_video)
    
    cap = cv2.VideoCapture(output_video)
    success, prev = cap.read()
    assert success
    
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    
    total_frames = 0
    stable_frames_count = 0
    
    while True:
        success, curr = cap.read()
        if not success:
            break
            
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        
        # We need to compute identical features. To ensure we ignore the dancers 
        # (who move relative to the background), we should apply a mask just like our stabilizer does
        h, w = prev_gray.shape
        mask = np.ones((h, w), dtype=np.uint8) * 255
        mask[h//4 : 3*h//4, w//4 : 3*w//4] = 0
        
        prev_pts = cv2.goodFeaturesToTrack(prev_gray, mask=mask, maxCorners=200, qualityLevel=0.01, minDistance=30)
        
        if prev_pts is not None and len(prev_pts) > 0:
            curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
            
            idx = np.where(status == 1)[0]
            if len(idx) > 0:
                p0 = prev_pts[idx]
                p1 = curr_pts[idx]
                
                # Calculate distance
                dists = np.linalg.norm((p1 - p0).reshape(-1, 2), axis=1)
                
                # A feature is identical if it moves less than a small threshold (e.g. 1 pixel)
                # We can be a bit forgiving because of subpixel interpolation, say 2.0 pixels
                stable_features = np.sum(dists < 2.0)
                stable_ratio = stable_features / len(p0)
                
                # We expect more than 40% identical features across variations
                assert stable_ratio >= 0.40, f"Frame {total_frames+1}: Only {stable_ratio*100:.1f}% features are stable (must be >= 40%)"
        
        total_frames += 1
        prev_gray = curr_gray
        
    cap.release()
