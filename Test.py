import tkinter as tk
from tkinter import filedialog
import os
import pandas as pd
import numpy as np
import cv2
import pickle



'''================================================================================
                               IMAGE SELECTION 
================================================================================'''

image_root = "Dataset/derm_images"
meta_path = "Dataset/meta.csv"

IMG_SIZE = 128
df = pd.read_csv(meta_path)

meta_columns = [
    'seven_point_score',
    'pigment_network',
    'streaks',
    'pigmentation',
    'regression_structures',
    'dots_and_globules',
    'blue_whitish_veil',
    'vascular_structures',
    'level_of_diagnostic_difficulty',
    'elevation',
    'location',
    'sex',
    'management']

label_column = 'diagnosis'
image_column = 'derm'



with open("features/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)



with open("features/meta_encoders.pkl", "rb") as f:
    meta_encoders = pickle.load(f)



def select_image():
    root = tk.Tk()
    root.withdraw()
    print("=================== Select the Image file ===========================")
    file_path = filedialog.askopenfilename(
        initialdir=image_root,
        filetypes=[("Image files", "*.jpg *.png *.jpeg")],
        title="Select Image")

    return file_path



def process_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32)
    img = np.expand_dims(img, axis=0)
    return img



def get_meta_for_image(img_path):
    filename = os.path.basename(img_path)
    row = df[df[image_column].astype(str).str.contains(filename)]
    if row.empty:
        raise ValueError(f"Metadata not found for {filename}")

    row = row.iloc[0]

    meta = []
    for col in meta_columns:
        value = row[col]

        if pd.isna(value):
            value = "unknown"

        value = str(value)
        le = meta_encoders[col]

        if value in le.classes_:
            encoded = le.transform([value])[0]
        else:
            encoded = 0

        meta.append(encoded)

    meta = np.array(meta, dtype=np.float32)
    meta = np.expand_dims(meta, axis=0)

    return meta



img_path = select_image()
image = process_image(img_path)
meta  = get_meta_for_image(img_path)


'''====================================================================================
                               IMAGE DENOISING
===================================================================================='''

from AAdGF import denoise_ct_images
pre_process_images_array = denoise_ct_images(image)


'''================================================================================
                              IMAGE FEATURE EXTRACTION
================================================================================'''

from AADF_ViT import load_features
image_feature_extraction_array = load_features(pre_process_images_array)


'''================================================================================
                               METADATA FEATURE EXTRACTION
================================================================================'''

from GDAR_AE import load_gdar_features
metedata_features_array = load_gdar_features(meta)


'''=================================================================================
                                 FEATURE FUSION
=================================================================================='''
from WSA import extract_fused_features
fused_features_array  = extract_fused_features(image_feature_extraction_array, metedata_features_array)




'''================================================================================
                                  CLASSIFICATION 
================================================================================='''

from KD_OBD_RMT import KD_OBD_RMT_test_model1
pro_KD_OBD_RMT = KD_OBD_RMT_test_model1(fused_features_array)

label = pro_KD_OBD_RMT[0]


class_names = [
    'basal cell carcinoma', 'blue nevus', 'clark nevus',
    'combined nevus', 'congenital nevus', 'dermal nevus',
    'dermatofibroma', 'lentigo', 'melanoma',
    'melanoma (0.76 to 1.5 mm)', 'melanoma (in situ)',
    'melanoma (less than 0.76 mm)', 'melanoma (more than 1.5 mm)',
    'melanoma metastasis', 'melanosis', 'miscellaneous',
    'recurrent nevus', 'reed or spitz nevus',
    'seborrheic keratosis', 'vascular lesion']

print("\n================================================")
print("              PREDICTION RESULT                 ")
print("================================================\n")
print()
print()

if label == 0:
    print("Predicted Class : basal cell carcinoma")

elif label == 1:
    print("Predicted Class: blue nevus")

elif label == 2:
    print("Predicted Class: clark nevus")

elif label == 3:
    print("Predicted Class: combined nevus")

elif label == 4:
    print("Predicted Class: congenital nevus")

elif label == 5:
    print("Predicted Class: dermal nevus")

elif label == 6:
    print("Predicted Class: dermatofibroma")

elif label == 7:
    print("Predicted Class: lentigo")

elif label == 8:
    print("Predicted Class: melanoma")

elif label == 9:
    print("Predicted Class: melanoma (0.76 to 1.5 mm)")

elif label == 10:
    print("Predicted Class: melanoma (in situ)")

elif label == 11:
    print("Predicted Class: melanoma (less than 0.76 mm)")

elif label == 12:
    print("Predicted Class: melanoma (more than 1.5 mm)")

elif label == 13:
    print("Predicted Class: melanoma metastasis")

elif label == 14:
    print("Predicted Class: melanosis")

elif label == 15:
    print("Predicted Class: miscellaneous")

elif label == 16:
    print("Predicted Class: recurrent nevus")

elif label == 17:
    print("Predicted Class: reed or spitz nevus")

elif label == 18:
    print("Predicted Class: seborrheic keratosis")

elif label == 19:
    print("Predicted Class: vascular lesion")

else:
    print("Invalid Class Label")
    
    
 
print()
print()
    

    
'''=======================================================================================
                                   PERFORMANCE ANALYSIS
========================================================================================'''


from Main import test_main
y_test,prd_pro,prd_DGSNLA,prd_EVit_Dens,prd_ID_resnet,prd_resnet_lstm,prd_dl_pcmnet = test_main()    
    
    
    
from Performance import plot
plot(y_test,prd_pro,prd_DGSNLA,prd_EVit_Dens,prd_ID_resnet,prd_resnet_lstm,prd_dl_pcmnet)    
    
    
    
    
    
    
    
    

    
    
    
    
    