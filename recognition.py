import cv2
from pathlib import Path
from vector_math import cosine_similarity
from database import init_db, add_face, load_faces, delete_face

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
THRESHOLD = 0.5


def load_yunet():
    return cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (640, 480), 0.9, 0.3, 5000)


def load_sface():
    return cv2.FaceRecognizerSF.create(str(SFACE_PATH), "")


def detect_faces(frame, detector):
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    return faces


def draw_faces(frame, faces):
    for face in faces:
        x, y, w, h = face[:4].astype(int)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        landmarks = face[4:14].astype(int).reshape((5, 2))
        for point in landmarks:
            cv2.circle(frame, tuple(point), 4, (0, 0, 255), -1)


def align_face(frame, face, recognizer):
    return recognizer.alignCrop(frame, face)


def get_embedding(face, recognizer):
    return recognizer.feature(face).flatten()


def recognize_face(current_embedding, known_faces):
    best_name = "UNKNOWN"
    best_similarity = -1.0

    for name, embedding in known_faces:
        similarity = cosine_similarity(embedding, current_embedding)
        if similarity > best_similarity:
            best_similarity = similarity
            best_name = name
    if best_similarity < THRESHOLD:
        best_name = "UNKNOWN"
    return best_name, best_similarity

def main():
    detector = load_yunet()
    recognizer = load_sface()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open camera.")

    init_db()
    known_faces = load_faces()
    print(f"Loaded {len(known_faces)}")

    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                break

            faces = detect_faces(frame, detector)
            current_embedding = None
            if faces is not None and len(faces) == 1:
                aligned_face = align_face(frame, faces[0], recognizer)
                current_embedding = get_embedding(aligned_face, recognizer)
                if known_faces:
                    name, similarity = recognize_face(current_embedding, known_faces)
                    if name != "UNKNOWN":
                        color = (0, 255, 0)
                    else:
                        color = (0, 0, 255)

                    cv2.putText(
                        frame, f"{name}: {similarity:.3f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
                    )

            if faces is not None:
                draw_faces(frame, faces)

            cv2.imshow("Face Recognition", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                if current_embedding is not None:
                    name = input("ENTER NAME: ").strip()
                    if name and name != "UNKNOWN":
                        add_face(name, current_embedding)
                        known_faces = load_faces()
                        print(f"Added {name} to database.")
                    else:
                        print("Invalid name.")
                else:
                    print("Exactly one face must be detected to save.")
    finally:
        camera.release()
        cv2.destroyAllWindows()






if __name__ == "__main__":
    main()
