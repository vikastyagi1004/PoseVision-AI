
# PoseVision-AI

A real-time human pose estimation and movement analysis system using Computer Vision and Deep Learning.

## Features

- Real-time human body detection
- 33 body landmark tracking
- Joint angle calculation
- Automatic exercise repetition counting
- Bicep curl, squat and push-up monitoring
- Posture analysis and correction feedback
- Activity recognition
- Gesture detection
- Live FPS monitoring
- Interactive Streamlit dashboard

## Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy
- Streamlit

## Model

MediaPipe Pose Landmarker Lite is used for real-time human pose estimation on CPU.

Fitness monitoring, posture analysis, activity recognition and gesture detection use rule-based analysis of body landmarks and joint angles.

## Installation

pip install -r requirements.txt

## Run Application

python -m streamlit run app.py

## Applications

- Fitness monitoring
- Human movement analysis
- Gesture recognition
- Posture monitoring
- Human-computer interaction

## Limitations

- Requires sufficient lighting and body visibility.
- Performance depends on camera quality and hardware.
- Activity recognition uses predefined rules.
- Supports single-person tracking.

## Future Improvements

- Multi-person tracking
- Deep learning-based activity classification
- Exercise history and analytics
- Improved gesture recognition

## Developer

Vikas Tyagi
B.Tech Computer Science and Engineering
