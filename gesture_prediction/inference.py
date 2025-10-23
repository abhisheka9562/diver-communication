import cv2
import torch
from transformer_model import GestureTransformer
from feature_extractor import extract_features_from_frame

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
model = GestureTransformer(num_classes=10).to(device)
model.load_state_dict(torch.load('saved_models/transformer_model.pth', map_location=device))
model.eval()

gesture_labels =  ['backwards', 'boat', 'carry', 'down', 'four', 'here', 'mosaic', 'num_delimiter', 'one', 'photo', 'three', 'two', 'up']

def predict_gesture(frame):
    features = extract_features_from_frame(frame)
    with torch.no_grad():
        output = model(features)
        predicted_idx = torch.argmax(output, dim=1).item()
    return gesture_labels[predicted_idx]

def run_inference(source=0):
    cap = cv2.VideoCapture(source)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        cv2.waitKey(1000)  # 1 FPS

        gesture = predict_gesture(frame)
        cv2.putText(frame, gesture, (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1.5, (0, 0, 255), 4)

        cv2.imshow('Gesture Prediction', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # For webcam use: run_inference(0)
    run_inference(0)
