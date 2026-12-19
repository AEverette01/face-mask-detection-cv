# Real-Time Face Mask Detection System (`face-mask-detection-cv`)

A real-time computer vision web application built with **Python**, **OpenCV**, **Keras/TensorFlow**, and **Streamlit** to detect faces in live video streams, classify mask compliance, and log violations.

## Features
* **Real-Time Video Processing:** Ingests live webcam/video streams frame by frame via OpenCV.
* **Face Detection:** Uses OpenCV Haar Cascades to locate faces and draw bounding boxes.
* **Mask Classification:** Runs a trained Keras/TensorFlow CNN model on detected face regions to classify `Mask` vs. `No Mask`.
* **Violation Logging:** Automatically records mask-compliance violations with timestamps for review and auditing.
* **Interactive Web Interface:** Built with Streamlit for easy launching, live visual feedback, and monitoring.

## Tech Stack
* **Language:** Python
* **Computer Vision:** OpenCV (`cv2`), Haar Cascades
* **Deep Learning:** Keras, TensorFlow
* **Data & Numerics:** NumPy
* **Web UI:** Streamlit

