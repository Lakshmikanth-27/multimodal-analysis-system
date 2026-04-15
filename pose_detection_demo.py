import cv2
import mediapipe as mp
import numpy as np
import math
from collections import deque

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Gesture smoothing buffer size (number of frames to average)
GESTURE_SMOOTHING_FRAMES = 5


def calculate_angle(a, b, c):
    """
    Calculate the angle between three points (a-b-c)
    Returns angle in degrees
    """
    a = np.array(a)  # First point
    b = np.array(b)  # Mid point
    c = np.array(c)  # End point

    radians = math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / math.pi)

    if angle > 180.0:
        angle = 360 - angle

    return angle


def detect_gesture(angles):
    """
    Detect gesture based on joint angles.
    Input: dictionary of joint angles
    Output: gesture label (string)
    """
    if not angles:
        return "No Detection"

    # Safe access to angles with default values
    l_elbow = angles.get('L Elbow', 180)
    r_elbow = angles.get('R Elbow', 180)
    l_shoulder = angles.get('L Shoulder', 90)
    r_shoulder = angles.get('R Shoulder', 90)
    l_knee = angles.get('L Knee', 180)
    r_knee = angles.get('R Knee', 180)
    neck_head = angles.get('Neck-Head', 15)

    # Gesture detection rules
    # Check for "Hands Up" first (both shoulders raised)
    if l_shoulder > 140 and r_shoulder > 140:
        return "Hands Up"

    # Check for bicep flex (one arm flexed)
    if l_elbow < 60:
        return "Left Bicep Flex"

    if r_elbow < 60:
        return "Right Bicep Flex"

    # Check for standing straight
    if l_knee > 160 and r_knee > 160:
        return "Standing Straight"

    # Check for looking up
    if neck_head > 25:
        return "Looking Up"

    return "No Detection"


def map_action(gesture):
    """
    Map gesture to human-readable action description.
    """
    action_map = {
        "Left Bicep Flex": "User is exercising (left arm)",
        "Right Bicep Flex": "User is exercising (right arm)",
        "Hands Up": "User raised both hands",
        "Standing Straight": "User is standing straight",
        "Looking Up": "User is looking upward",
        "No Detection": "No specific gesture detected"
    }
    return action_map.get(gesture, "Unknown gesture")


def smooth_gesture(gesture_history):
    """
    Get the most common gesture in the history buffer to avoid flickering.
    """
    if not gesture_history:
        return "No Detection"

    # Count occurrences of each gesture
    gesture_counts = {}
    for gesture in gesture_history:
        gesture_counts[gesture] = gesture_counts.get(gesture, 0) + 1

    # Return the most common gesture
    return max(gesture_counts, key=gesture_counts.get)


def main():
    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Gesture smoothing buffer
    gesture_history = deque(maxlen=GESTURE_SMOOTHING_FRAMES)

    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame.")
                break

            # Flip the image horizontally for a later selfie-view display
            frame = cv2.flip(frame, 1)

            # Convert the BGR image to RGB
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False

            # Process the image with MediaPipe Pose
            results = pose.process(image)

            # Convert back to BGR for OpenCV
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # Initialize angles and gesture
            angles = {}
            gesture = "No Detection"
            action = "No specific gesture detected"

            # Draw pose landmarks and calculate angles
            if results.pose_landmarks:
                # Draw landmarks
                mp_drawing.draw_landmarks(
                    image,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
                )

                landmarks = results.pose_landmarks.landmark
                h, w, _ = image.shape

                # Get landmark coordinates
                def get_coords(landmark):
                    return [int(landmark.x * w), int(landmark.y * h)]

                try:
                    # Left side angles
                    left_shoulder = get_coords(landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER])
                    left_elbow = get_coords(landmarks[mp_pose.PoseLandmark.LEFT_ELBOW])
                    left_wrist = get_coords(landmarks[mp_pose.PoseLandmark.LEFT_WRIST])
                    left_hip = get_coords(landmarks[mp_pose.PoseLandmark.LEFT_HIP])
                    left_knee = get_coords(landmarks[mp_pose.PoseLandmark.LEFT_KNEE])
                    left_ankle = get_coords(landmarks[mp_pose.PoseLandmark.LEFT_ANKLE])

                    # Right side angles
                    right_shoulder = get_coords(landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER])
                    right_elbow = get_coords(landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW])
                    right_wrist = get_coords(landmarks[mp_pose.PoseLandmark.RIGHT_WRIST])
                    right_hip = get_coords(landmarks[mp_pose.PoseLandmark.RIGHT_HIP])
                    right_knee = get_coords(landmarks[mp_pose.PoseLandmark.RIGHT_KNEE])
                    right_ankle = get_coords(landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE])

                    # Nose and face landmarks for head angles
                    nose = get_coords(landmarks[mp_pose.PoseLandmark.NOSE])
                    left_eye = get_coords(landmarks[mp_pose.PoseLandmark.LEFT_EYE])
                    right_eye = get_coords(landmarks[mp_pose.PoseLandmark.RIGHT_EYE])
                    left_ear = get_coords(landmarks[mp_pose.PoseLandmark.LEFT_EAR])
                    right_ear = get_coords(landmarks[mp_pose.PoseLandmark.RIGHT_EAR])

                    # Calculate angles
                    angles['L Elbow'] = calculate_angle(left_shoulder, left_elbow, left_wrist)
                    angles['R Elbow'] = calculate_angle(right_shoulder, right_elbow, right_wrist)
                    angles['L Shoulder'] = calculate_angle(left_hip, left_shoulder, left_elbow)
                    angles['R Shoulder'] = calculate_angle(right_hip, right_shoulder, right_elbow)
                    angles['L Knee'] = calculate_angle(left_hip, left_knee, left_ankle)
                    angles['R Knee'] = calculate_angle(right_hip, right_knee, right_ankle)
                    angles['L Hip'] = calculate_angle(left_shoulder, left_hip, left_knee)
                    angles['R Hip'] = calculate_angle(right_shoulder, right_hip, right_knee)

                    # Neck to Head angle (using midpoint of shoulders to nose)
                    neck = [(left_shoulder[0] + right_shoulder[0]) // 2,
                            (left_shoulder[1] + right_shoulder[1]) // 2]
                    head_top = nose

                    # Create a vertical reference line from neck
                    neck_vertical_ref = [neck[0], neck[1] - 100]  # Virtual point above neck
                    angles['Neck-Head'] = calculate_angle(
                        neck_vertical_ref,
                        neck,
                        head_top
                    )

                    # Head Turn angle (using eye alignment relative to shoulder line)
                    mid_eyes = [(left_eye[0] + right_eye[0]) // 2,
                               (left_eye[1] + right_eye[1]) // 2]
                    mid_ears = [(left_ear[0] + right_ear[0]) // 2,
                               (left_ear[1] + right_ear[1]) // 2]

                    # Calculate head turn as deviation from center
                    head_center = [(nose[0] + mid_ears[0]) // 2,
                                  (nose[1] + mid_ears[1]) // 2]
                    angles['Head Turn'] = calculate_angle(
                        [nose[0] - 100, nose[1]],  # Horizontal reference
                        nose,
                        head_center
                    )

                    # Display angles on the image
                    y_offset = 30
                    x_offset = 10
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.6
                    font_color = (0, 255, 0)
                    thickness = 2

                    cv2.putText(image, "Joint Angles:", (x_offset, y_offset),
                               font, 0.7, (255, 255, 255), thickness + 1)
                    y_offset += 30

                    for joint, angle in angles.items():
                        text = f"{joint}: {int(angle)}°"
                        cv2.putText(image, text, (x_offset, y_offset),
                                   font, font_scale, font_color, thickness)
                        y_offset += 25

                    # Draw angles near joints on the body
                    # Left elbow angle
                    cv2.putText(image, f"{int(angles['L Elbow'])}°",
                               tuple(np.array(left_elbow) + [10, -10]),
                               font, 0.5, (0, 0, 255), 2)

                    # Right elbow angle
                    cv2.putText(image, f"{int(angles['R Elbow'])}°",
                               tuple(np.array(right_elbow) + [10, -10]),
                               font, 0.5, (0, 0, 255), 2)

                    # Left knee angle
                    cv2.putText(image, f"{int(angles['L Knee'])}°",
                               tuple(np.array(left_knee) + [10, -10]),
                               font, 0.5, (255, 0, 0), 2)

                    # Right knee angle
                    cv2.putText(image, f"{int(angles['R Knee'])}°",
                               tuple(np.array(right_knee) + [10, -10]),
                               font, 0.5, (255, 0, 0), 2)

                except Exception as e:
                    print(f"Error calculating angles: {e}")

            # Detect gesture from angles
            raw_gesture = detect_gesture(angles)

            # Add to gesture history for smoothing
            gesture_history.append(raw_gesture)

            # Get smoothed gesture
            gesture = smooth_gesture(gesture_history)
            action = map_action(gesture)

            # Display gesture and action results
            gesture_color = (0, 255, 255) if gesture != "No Detection" else (128, 128, 128)

            # Create background panel for gesture display
            panel_height = 80
            panel_y = image.shape[0] - panel_height - 10
            cv2.rectangle(image, (10, panel_y), (450, panel_y + panel_height), (0, 0, 0), cv2.FILLED)
            cv2.rectangle(image, (10, panel_y), (450, panel_y + panel_height), gesture_color, 2)

            # Display gesture
            cv2.putText(image, f"Gesture: {gesture}", (20, panel_y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, gesture_color, 2)

            # Display action
            cv2.putText(image, f"Action: {action}", (20, panel_y + 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Display quit instruction
            cv2.putText(image, "Press 'q' to quit", (10, image.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            # Show the image
            cv2.imshow('Pose Detection with Joint Angles', image)

            # Break loop on 'q' key press
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
