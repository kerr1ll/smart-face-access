# Smart Face Access

A computer vision project for real-time face detection and recognition using Python and OpenCV.

The goal of this project is to develop a smart access control system based on facial recognition.

## Current features

- Real-time webcam video processing
- Face detection using the Viola–Jones algorithm
- Haar Cascade Classifier
- FPS monitoring
- Inference time measurement
- Modular code structure
- Cross-platform model loading

## Technologies

- Python 3.12
- OpenCV
- NumPy
- Git

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python main.py
```

Press Q to exit.

## Roadmap

- [x] Real-time face detection
- [x] Performance monitoring
- [x] Code refactoring
- [ ] Neural network-based face recognition
- [ ] Local face database
- [ ] Known and unknown face classification
- [ ] Liveness detection
- [ ] Access control interface
- [ ] Electronic lock integration

## Project status

Under development.


## Stage 2 — Face Recognition

### Implemented features
- Real-time face detection using YuNet.
- Facial landmark detection.
- Face alignment using SFace.
- Extraction of 128-dimensional face embeddings.
- Face comparison using cosine similarity.
- Threshold-based face verification.

### Controls
- S — Save reference face.
- Q — Exit application.

### Run face recognition
python recognition.py

### Preliminary testing
- Average cosine similarity: 0.783
- Maximum similarity: 0.95
- Minimum similarity: 0.60
- Recognition threshold: 0.5
- Successful genuine comparisons: 7/7
- False Rejection Rate: 0% (7 tests)
- False Acceptance Rate: not evaluated

The recognition threshold is experimental.