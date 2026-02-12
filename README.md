#  Real-Time Face Recognition System

A real-time Face Recognition system built using Python, OpenCV, and the face_recognition library.  
The system detects and identifies known faces from a live webcam feed.

---

##  Features

- Real-time face detection using webcam  
- Face encoding and comparison  
- Displays name label for recognized faces  
- Marks unknown faces as "Unknown"  
- Optimized performance using frame resizing  

---

## Tech Stack

- Python  
- OpenCV  
- face_recognition  
- NumPy  

---

##  Project Structure

face-recognition/
│
├── images/              
├── main.py              
├── requirements.txt     
└── README.md

---

## Installation & Setup

### Install dependencies

pip install -r requirements.txt

### Run the project

python main.py

Press 'q' to exit the webcam window.

---

##  How It Works

1. Loads known images from the images folder.
2. Generates face encodings.
3. Captures live video from webcam.
4. Detects faces in each frame.
5. Compares detected faces with stored encodings.
6. Displays bounding box with the recognized name.

---

##  License

This project is licensed under the MIT License.

