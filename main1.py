import os
import face_recognition as fr
import cv2
import numpy as np

known_face_encodings = []
known_face_names = []

image_folder = "images"

for filename in os.listdir(image_folder):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        image_path = os.path.join(image_folder, filename)
        image = fr.load_image_file(image_path)
        encodings = fr.face_encodings(image)

        if len(encodings) > 0:
            known_face_encodings.append(encodings[0])
            known_face_names.append(os.path.splitext(filename)[0])
        else:
            print(f"Face not found in {filename}")

video_cap = cv2.VideoCapture(0)
print("Video capturing... Press 'q' to exit.")

while True:
    ret, frame = video_cap.read()
    if not ret:
        break

    small_img = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_img = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)

    face_locations = fr.face_locations(rgb_img)
    face_encodings = fr.face_encodings(rgb_img, face_locations)

    for face_location, face_encoding in zip(face_locations, face_encodings):
        matches = fr.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"

        if len(known_face_encodings) > 0:
            face_dist = fr.face_distance(known_face_encodings, face_encoding)
            best_match_index = np.argmin(face_dist)

            if matches[best_match_index]:
                name = known_face_names[best_match_index]

        top, right, bottom, left = [v * 4 for v in face_location]

        cv2.rectangle(frame, (left, top), (right, bottom), (255, 0, 0), 3)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (255, 0, 0), cv2.FILLED)
        cv2.putText(frame, name, (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 1.0, (128, 128, 128), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_cap.release()
cv2.destroyAllWindows()
