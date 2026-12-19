import cv2
import numpy as np
from keras.models import load_model
from keras.utils import img_to_array

# Load pre-trained models
facemodel = cv2.CascadeClassifier("face.xml")
maskmodel = load_model('mask.h5')

# Initialize video capture (0 for webcam, or path to a file)
vid = cv2.VideoCapture('mask2.mp4')
i = 1

while vid.isOpened():
    flag, frame = vid.read()
    
    if flag:
        # Detect faces in the current frame
        face = facemodel.detectMultiScale(frame)
        
        for (x, y, l, w) in face:
            # 1. Crop the face from the frame
            crop_face1 = frame[y:y+w, x:x+l]
            
            # 2. Preprocess the image for the Keras model
            # Resize directly in memory instead of writing to/reading from 'temp.jpg'
            crop_face = cv2.resize(crop_face1, (150, 150))
            crop_face = img_to_array(crop_face)
            crop_face = np.expand_dims(crop_face, axis=0)
            
            # 3. Predict mask vs no mask
            pred = maskmodel.predict(crop_face)[0][0]
            
            # 4. Handle prediction results
            if pred == 1:
                # No Mask detected (Red Box)
                cv2.rectangle(frame, (x, y), (x+l, y+w), (0, 0, 255), 4)
                
                # Save the image of the person without a mask
                path = "C:/project/data/" + str(i) + ".jpg"
                cv2.imwrite(path, crop_face1)
                i += 1
            else:
                # Mask detected (Green Box)
                cv2.rectangle(frame, (x, y), (x+l, y+w), (0, 255, 0), 4)
        
        # Display the result
        cv2.namedWindow("mywindow", cv2.WINDOW_NORMAL)
        cv2.imshow("mywindow", frame)
        
        # Break loop if 'x' is pressed
        k = cv2.waitKey(15)
        if k == ord('x'):
            break
    else:
        # End of video or error reading frame
        break

# Cleanup
vid.release()
cv2.destroyAllWindows()
