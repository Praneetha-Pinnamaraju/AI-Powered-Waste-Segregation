import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

model = tf.keras.models.load_model("model/waste_classifier.h5")

class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

img_path = "test_image.jpg"  

img = image.load_img(img_path, target_size=(224, 224))  
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array /= 255.0  

prediction = model.predict(img_array)
predicted_class = class_names[np.argmax(prediction)]

print(f"Predicted class: {predicted_class}")
