import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
import numpy as np
import tempfile
import cv2
import os

# Load Models
facemodel = cv2.CascadeClassifier("face.xml")
maskmodel = load_model('mask.h5')

st.title("Face Mask Detection System")
choice = st.sidebar.selectbox("MY MENU", ("HOME", "IMAGE", "VIDEO", "CAMERA"))

# CAMERA STREAM 
if choice == "CAMERA":
    # User input for camera source (0 for webcam or a URL for IP camera)
    k = st.text_input("Enter 0 to open web cam or write url for opening ip camera")
    btn = st.button("Start Camera")
    window = st.empty()
    
    if btn:
        # Convert '0' string to integer for local webcam compatibility
        source = 0 if k == '0' else k 
        vid = cv2.VideoCapture(int(k))
        i = 1
        
        # Stop button setup
        stop_btn = st.button("Stop camera")
        
        while vid.isOpened():
            flag, frame = vid.read()
            
            if flag:
                # Detect faces in the live stream
                face = facemodel.detectMultiScale(frame)
                
                for (x, y, l, w) in face:
                    # Process and save detected faces
                    crop_face1 = frame[y:y+w, x:x+l]
                    cv2.imwrite('temp.jpg', crop_face1)
                    
                    # Prepare image for the mask model
                    crop_face = load_img('temp.jpg', target_size=(150, 150, 3))
                    crop_face = img_to_array(crop_face)
                    crop_face = np.expand_dims(crop_face, axis=0)
                    
                    # Model prediction
                    pred = maskmodel.predict(crop_face)[0][0]
                    
                    if pred == 1:
                        # Red box for No Mask
                        cv2.rectangle(frame, (x, y), (x+l, y+w), (0, 0, 255), 4)
                        # Save violation image to project data folder
                        path = "C:/project/data/" + str(i) + ".jpg"
                        cv2.imwrite(path, crop_face1)
                        i = i + 1
                    else:
                        # Green box for Mask Detected
                        cv2.rectangle(frame, (x, y), (x+l, y+w), (0, 255, 0), 4)
                
                # Display the processed frame
                window.image(frame, channels='BGR')
            
            # Break loop if stop button is clicked (handled via rerun in Streamlit)
            if stop_btn:
                vid.release()
                st.rerun() # Updated from experimental_rerun()
                break

        vid.release()