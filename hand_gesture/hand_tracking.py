import cv2
import mediapipe as mp
from web_capture.capture import WebcamCapture

def main():
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    
    try:
        # Initialize MediaPipe Hands
        with mp_hands.Hands(
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5) as hands, \
            WebcamCapture() as webcam:
            
            print("Press 'q' to quit.")

            while True:
                frame = webcam.read_frame()
                if frame is None:
                    print("Error: Can't receive frame (stream end?). Exiting ...")
                    break
                    
                # Flip the image horizontally for a later selfie-view display
                # Convert the BGR image to RGB.
                image = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
                
                # To improve performance, optionally mark the image as not writeable to
                # pass by reference.
                image.flags.writeable = False
                results = hands.process(image)

                # Draw the hand annotations on the image.
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            image,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS)

                cv2.imshow('MediaPipe Hand Tracking', image)

                if cv2.waitKey(5) & 0xFF == ord('q'):
                    break
                    
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
