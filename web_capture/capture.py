import cv2

class WebcamCapture:
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        self.cap = None

    def __enter__(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise IOError("Could not open webcam.")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()

    def read_frame(self):
        if not self.cap:
             raise RuntimeError("Webcam not initialized. Use context manager.")
        
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        return cv2.resize(frame, (self.width, self.height))

def main():
    try:
        with WebcamCapture() as webcam:
            print("Press 'q' to quit.")
            while True:
                frame = webcam.read_frame()
                if frame is None:
                    print("Error: Can't receive frame (stream end?). Exiting ...")
                    break

                cv2.imshow('Webcam Capture', frame)

                if cv2.waitKey(1) == ord('q'):
                    break
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
