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
    m, inliers = cv2.estimateAffinePartial2D(prev_pts, curr_pts)
    if m is None:
        return [0.0, 0.0, 0.0]
        
    # Extract translatoin
    dx = m[0, 2]
    dy = m[1, 2]
    
    # Extract rotation angle
    da = np.arctan2(m[1, 0], m[0, 0])
    
    return [dx, dy, da]

def smooth_trajectory(trajectory, radius):
    smoothed_trajectory = np.copy(trajectory)
    for i in range(len(trajectory)):
        start = max(0, i - radius)
        end = min(len(trajectory), i + radius + 1)
        smoothed_trajectory[i] = np.mean(trajectory[start:end], axis=0)
    return smoothed_trajectory

