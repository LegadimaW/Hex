import cv2
import mediapipe as mp

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

# Load images
img_pointer = cv2.imread("thinking.jpg")
img_fist = cv2.imread("baby-covering-mouth.jpg")  # Make sure this is PNG or JPG

if img_pointer is None:
    print("Warning: thinking.jpg not found!")
if img_fist is None:
    print("Warning: tuff-baby.png not found!")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

def is_index_up(landmarks):
    return landmarks[8].y < landmarks[6].y

def is_fist(landmarks):
    return (landmarks[8].y > landmarks[6].y and
            landmarks[12].y > landmarks[10].y and
            landmarks[16].y > landmarks[14].y and
            landmarks[20].y > landmarks[18].y)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    gesture = None
    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            landmarks = handLms.landmark

            if is_index_up(landmarks):
                gesture = "pointer"
            elif is_fist(landmarks):
                gesture = "fist"

    # 🔥 ACTIONS
    h_frame, w_frame, _ = frame.shape
    #raise your pointer finger 
    if gesture == "pointer" and img_pointer is not None:
        # top-left corner
        h_slice, w_slice = 400, 500
        h_img, w_img, _ = img_pointer.shape
        resized_pointer = cv2.resize(img_pointer, (w_slice, h_slice))
        frame[0:h_slice, 0:w_slice] = resized_pointer
    #do a fist
    elif gesture == "fist" and img_fist is not None:
        # top-right corner, safe for any resolution
        h_slice, w_slice = 400, 400
        x_start, y_start = 500, 0
        x_end = min(x_start + 400, w_frame)
        y_end = min(y_start + 400, h_frame)

        slice_w = x_end - x_start
        slice_h = y_end - y_start

        resized_fist = cv2.resize(img_fist, (slice_w, slice_h))
        frame[0:h_slice, 0:w_slice] = resized_fist

    # Show frame
    cv2.imshow("Hand Gesture App", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()