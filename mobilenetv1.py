#!/usr/bin/env python
# coding: utf-8

# In[1]:


pip install tensorflow opencv-python


# In[1]:


import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet import MobileNet, preprocess_input, decode_predictions
from IPython.display import display, clear_output
import time
import urllib.request

# Load MobileNetV1
model = MobileNet(weights='imagenet')

# Replace with your IP Webcam URL (use /shot.jpg endpoint)
url = 'http://192.168.17.200:8080/shot.jpg'  # Replace with your phone's IP

print("Connecting to mobile camera stream. Stop the kernel to exit.")

while True:
    try:
        # Capture frame from URL
        img_resp = urllib.request.urlopen(url)
        img_np = np.array(bytearray(img_resp.read()), dtype=np.uint8)
        frame = cv2.imdecode(img_np, -1)

        # Preprocess for MobileNet
        img = cv2.resize(frame, (224, 224))
        img_array = np.expand_dims(img, axis=0)
        img_preprocessed = preprocess_input(img_array)

        # Predict
        preds = model.predict(img_preprocessed)
        label, confidence = decode_predictions(preds, top=1)[0][0][1:3]

        # Display prediction on image
        cv2.putText(frame, f"{label}: {confidence:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Show in notebook
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        clear_output(wait=True)
        display(img_pil)

        # Optional delay
        time.sleep(0.5)

    except KeyboardInterrupt:
        print("Stopped by user.")
        break
    except Exception as e:
        print("Error:", e)
        break


# In[ ]:




