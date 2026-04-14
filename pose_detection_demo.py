import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Pose detection mode
pose_mode = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def draw_connections(frame, results):
    """Draw skeleton connections between keypoints"""
    if not results.pose_landmarks:
        return frame
    
    # Draw landmarks with custom style
    mp_drawing.draw_landmarks(
        frame,
        results.pose_landmarks,
        mp_pose.POSE_CONNECTIONS,
        landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
    )
    
    return frame

def draw_angle_info(frame, results):
    """Calculate and display angles for key joints"""
    if not results.pose_landmarks:
        return frame
    
    landmarks = results.pose_landmarks.landmark
    h, w, _ = frame.shape
    
    def get_angle(p1, p2, p3):
        """Calculate angle between three points"""
        # Convert to numpy arrays
        a = np.array([p1.x, p1.y])
        b = np.array([p2.x, p2.y])
        c = np.array([p3.x, p3.y])
        
        # Calculate vectors
        ba = a - b
        bc = c - b
        
        # Calculate angle
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        angle = np.arccos(cosine_angle)
        return np.degrees(angle)
    
    # Calculate key angles
    try:
        # Right elbow angle
        right_elbow = get_angle(
            landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER],
            landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW],
            landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]
        )
        
        # Left elbow angle
        left_elbow = get_angle(
            landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER],
            landmarks[mp_pose.PoseLandmark.LEFT_ELBOW],
            landmarks[mp_pose.PoseLandmark.LEFT_WRIST]
        )
        
        # Right knee angle
        right_knee = get_angle(
            landmarks[mp_pose.PoseLandmark.RIGHT_HIP],
            landmarks[mp_pose.PoseLandmark.RIGHT_KNEE],
            landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE]
        )
        
        # Left knee angle
        left_knee = get_angle(
            landmarks[mp_pose.PoseLandmark.LEFT_HIP],
            landmarks[mp_pose.PoseLandmark.LEFT_KNEE],
            landmarks[mp_pose.PoseLandmark.LEFT_ANKLE]
        )
        
        # Display angles on screen
        y_offset = 30
        cv2.putText(frame, f'Right Elbow: {int(right_elbow)}°', (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f'Left Elbow: {int(left_elbow)}°', (10, y_offset + 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f'Right Knee: {int(right_knee)}°', (10, y_offset + 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f'Left Knee: {int(left_knee)}°', (10, y_offset + 75), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    except:
        pass
    
    return frame

def main():
    print("=" * 50)
    print("MediaPipe Pose Detection Demo")
    print("=" * 50)
    print("Controls:")
    print("  - Press 'ESC' or 'q' to quit")
    print("  - Press 's' to save screenshot")
    print("  - Press 'a' to toggle angle display")
    print("=" * 50)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    show_angles = True
    screenshot_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame")
            break
        
        # Flip frame horizontally for mirror view
        frame = cv2.flip(frame, 1)
        
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame with MediaPipe Pose
        results = pose_mode.process(rgb_frame)
        
        # Draw pose connections
        if results.pose_landmarks:
            frame = draw_connections(frame, results)
            if show_angles:
                frame = draw_angle_info(frame, results)
        
        # Add title bar
        cv2.putText(frame, 'MediaPipe Pose Detection', (frame.shape[1] - 280, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show frame
        cv2.imshow('Pose Detection Demo', frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):  # ESC or q
            break
        elif key == ord('s'):  # Save screenshot
            screenshot_count += 1
            filename = f'screenshot_{screenshot_count}.png'
            cv2.imwrite(filename, frame)
            print(f"Screenshot saved: {filename}")
        elif key == ord('a'):  # Toggle angles
            show_angles = not show_angles
            print(f"Angle display: {'ON' if show_angles else 'OFF'}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    pose_mode.close()
    print("Demo ended successfully")

if __name__ == "__main__":
    main()
