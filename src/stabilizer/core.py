import cv2
import numpy as np

def extract_transform(prev_gray, curr_gray, mask_center=False):
    mask = None
    if mask_center:
        h, w = prev_gray.shape
        mask = np.ones((h, w), dtype=np.uint8) * 255
        # Mask out center 50% horizontally and vertically
        mask[h//4 : 3*h//4, w//4 : 3*w//4] = 0

    # Find features in previous frame
    prev_pts = cv2.goodFeaturesToTrack(prev_gray, mask=mask, maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3)
    if prev_pts is None:
        return [0.0, 0.0, 0.0, 0.0]
        
    # Calculate optical flow (i.e. track feature points)
    curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
    
    # Filter only valid points
    idx = np.where(status==1)[0]
    prev_pts = prev_pts[idx]
    curr_pts = curr_pts[idx]
    
    if len(prev_pts) < 3 or len(curr_pts) < 3:
        return [0.0, 0.0, 0.0, 0.0]
        
    # Estimate partial 2D affine transformation
    m, inliers = cv2.estimateAffinePartial2D(prev_pts, curr_pts)
    if m is None:
        return [0.0, 0.0, 0.0, 0.0]
        
    # Extract translatoin
    dx = m[0, 2]
    dy = m[1, 2]
    
    # Extract rotation angle
    da = np.arctan2(m[1, 0], m[0, 0])
    
    # Extract scale
    ds = np.sqrt(m[0, 0]**2 + m[1, 0]**2)
    
    return [dx, dy, da, np.log(ds)]

def smooth_trajectory(trajectory, radius):
    smoothed_trajectory = np.copy(trajectory)
    for i in range(len(trajectory)):
        start = max(0, i - radius)
        end = min(len(trajectory), i + radius + 1)
        smoothed_trajectory[i] = np.mean(trajectory[start:end], axis=0)
    return smoothed_trajectory

def apply_transform(frame, dx, dy, da, ds):
    h, w = frame.shape[:2]
    # Reconstruct transformation matrix
    m = np.zeros((2, 3), np.float32)
    m[0, 0] = ds * np.cos(da)
    m[0, 1] = ds * -np.sin(da)
    m[1, 0] = ds * np.sin(da)
    m[1, 1] = ds * np.cos(da)
    m[0, 2] = dx
    m[1, 2] = dy
    
    return cv2.warpAffine(frame, m, (w, h))

def stabilize_video(input_path, output_path, smoothing_radius=30, mode='smooth', mask_center=False):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error opening video file {input_path}")
        return

    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
    success, prev = cap.read()
    if not success:
        return
        
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    
    transforms = []
    
    # Pass 1: Extract transformations
    for _ in range(n_frames - 1):
        success, curr = cap.read()
        if not success:
            break
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        
        transform = extract_transform(prev_gray, curr_gray, mask_center)
        transforms.append(transform)
        prev_gray = curr_gray

    if not transforms:
        cap.release()
        out.release()
        return
        
    transforms = np.array(transforms)
    
    # Calculate trajectory (cumulative sum of transforms)
    # prepend [0, 0, 0, 0] so absolute trajectory starts at 0 for frame 0
    trajectory = np.vstack((np.zeros((1, 4), dtype=transforms.dtype), np.cumsum(transforms, axis=0)))
    
    if mode == 'smooth':
        # Smooth trajectory
        smoothed_trajectory = smooth_trajectory(trajectory, radius=smoothing_radius)
        
        # Calculate new transforms relative to absolute position
        transforms_smooth = smoothed_trajectory - trajectory
    elif mode == 'lock':
        # Apply exact opposite of cumulative trajectory to lock background
        transforms_smooth = -trajectory

    # Reset stream to first frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    # Pass 2: Apply transformations to all frames
    for i in range(n_frames):
        success, frame = cap.read()
        if not success:
            break
            
        dx, dy, da, ds_log = transforms_smooth[i]
        stabilized_frame = apply_transform(frame, dx, dy, da, np.exp(ds_log))
        out.write(stabilized_frame)
        
    cap.release()
    out.release()


