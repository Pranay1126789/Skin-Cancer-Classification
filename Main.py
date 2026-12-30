import os
import cv2
import glob
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split



def train_main():
            
        '''=====================================================================================
                                           Read the dataset 
        ======================================================================================'''
        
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
            'management'
        ]
        
        label_column = 'diagnosis'
        image_column = 'derm'
        
        
        image_paths = glob.glob(os.path.join(image_root, "**", "*.*"), recursive=True)
        
        valid_ext = (".jpg", ".jpeg", ".png")
        image_paths = [p for p in image_paths if p.lower().endswith(valid_ext)]

        image_paths = sorted(list(set(image_paths)))
    
        csv_lookup = {}
        
        for idx, row in df.iterrows():
            derm_path = str(row[image_column])
            filename = os.path.basename(derm_path).lower()
    
            variants = [
                filename,
                filename.replace("nel", "nll"),
                filename.replace("nel", "nml"),
            ]
        
            for v in variants:
                csv_lookup[v] = row
        

        Images_list = []
        Label_list  = []
        Meta_list   = []
        
        not_found = 0
        corrupt = 0
        
        for img_path in image_paths:
        
            filename = os.path.basename(img_path).lower()
        
            row = csv_lookup.get(filename, None)
        
            if row is None:
                not_found += 1
                continue
        
            img = cv2.imread(img_path)
            if img is None:
                corrupt += 1
                continue
        
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        
            label = row[label_column]
        
            meta = []
            for col in meta_columns:
                value = row[col]
        
                if pd.isna(value):
                    value = "unknown"
        
                meta.append(str(value))
        
            Images_list.append(img)
            Label_list.append(label)
            Meta_list.append(meta)
        
       
        label_encoder = LabelEncoder()
        Labels_array = label_encoder.fit_transform(Label_list)
        
        Meta_list = np.array(Meta_list, dtype=object)
        
        Meta_array = np.zeros((Meta_list.shape[0], Meta_list.shape[1]), dtype=np.float32)
        meta_encoders = {}
        
        for i, col in enumerate(meta_columns):
        
            le = LabelEncoder()
            column_data = Meta_list[:, i]
        
            encoded = le.fit_transform(column_data)
        
            Meta_array[:, i] = encoded
            meta_encoders[col] = le
        
        
        # with open("features/meta_encoders.pkl", "wb") as f:
        #     pickle.dump(meta_encoders, f)
        
        
        Images_array = np.array(Images_list, dtype=np.float32)
        
        
        
        # np.save("features/Images_array.npy", Images_array)
        # np.save("features/Labels_array.npy", Labels_array)
        # np.save("features/Meta_array.npy", Meta_array)
        
        
        
        Images_array = np.load("features/Images_array.npy")
        Labels_array = np.load("features/Labels_array.npy")
        Meta_array   = np.load("features/Meta_array.npy")
        
        
        
        '''=============================================================================================
                                         Data Augmentation (For each class 1000 data)
        =============================================================================================='''
        
        datagen = ImageDataGenerator(
            rotation_range=25,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.2,
            shear_range=0.15,
            horizontal_flip=True,
            fill_mode='nearest')
        
        TARGET_PER_CLASS = 1000
        
        aug_images = []
        aug_labels = []
        aug_meta   = []
        
        classes = np.unique(Labels_array)
        
        for cls in classes:
            idx = np.where(Labels_array == cls)[0]
            class_images = Images_array[idx]
            class_meta   = Meta_array[idx]
            
            current_count = len(class_images)
            aug_images.extend(class_images)
            aug_labels.extend([cls]*current_count)
            aug_meta.extend(class_meta)
            
            needed = TARGET_PER_CLASS - current_count
            
            if needed <= 0:
                print("Already >= 1000, skipping augmentation")
                continue
            
            i = 0
            gen = datagen.flow(class_images, batch_size=1)
            
            while i < needed:
                batch = next(gen)
                aug_images.append(batch[0])
                aug_labels.append(cls)
                aug_meta.append(class_meta[i % current_count])
                i += 1
            
        
        aug_images = np.array(aug_images)
        aug_labels = np.array(aug_labels)
        aug_meta   = np.array(aug_meta)
        
        
        
        # np.save("features/Images_array_aug.npy", aug_images)
        # np.save("features/Labels_array_aug.npy", aug_labels)
        # np.save("features/Meta_array_aug.npy", aug_meta)
        
        
        
        aug_images_array = np.load("features/Images_array_aug.npy")
        aug_labels_array = np.load("features/Labels_array_aug.npy")
        aug_meta_array = np.load("features/Meta_array_aug.npy")
        
        
        
        '''=====================================================================================
              Apply Preprocessing using Antistrophic Adaptive Gaussian filter (AAdGF) 
                                         for Image data 
        ======================================================================================'''
        
        from AAdGF import denoise_ct_images
        pre_process_images_array = denoise_ct_images(aug_images_array)
        
        
        
        # np.save("features/pre_process_images_array.npy", pre_process_images_array)
        pre_process_images_array = np.load("features/pre_process_images_array.npy")
        

        '''================================================================================================
                Apply Feature Extraction using Axial Absolute dual feed Vision transformer (AADF-ViT)
                                                  for image data 
        ================================================================================================='''
        from AADF_ViT import build_AADF_ViT,save_model,load_features
        
        
        model = build_AADF_ViT()
        # save_model(model)
        
        image_feature_extraction_array = load_features(pre_process_images_array)
        
        
        # np.save("features/image_feature_extraction_array.npy", image_feature_extraction_array)
        image_feature_extraction_array = np.load("features/image_feature_extraction_array.npy")
        
        
        
        '''=============================================================================================================
                 Apply Feature Extraction using Gated dual attention enclosed ResNXt based Autoencoder (GDAR-AE)
                                                    for Metadata
        =============================================================================================================='''
        
        from GDAR_AE import build_gdar_model,save_model,load_gdar_features
        
        model = build_gdar_model()
        # save_model(model)
        
        metedata_features_array = load_gdar_features(aug_meta_array)
        
        
        
        # np.save("features/metedata_features_array.npy", metedata_features_array)
        metedata_features_array = np.load("features/metedata_features_array.npy")
        
        
        
        '''=========================================================================================
                    Apply Fusion the image and metadata using Weighted soft attention layer 
        =========================================================================================='''
        
        from WSA import build_feature_extractor,extract_fused_features
        
        model = build_feature_extractor()
        # model.save("features/fusion_feature_extractor_model.h5")
        
        
        
        fused_features = extract_fused_features(
                image_feature_extraction_array,
                metedata_features_array,
                batch_size=1)
         
         
         
        # np.save("features/fused_features.npy", fused_features)
        fused_features_array = np.load("features/fused_features.npy")
        
        
        '''=========================================================================================
                               Training Section : Training 80% , Testing 20%
        =========================================================================================='''
        X_train, X_test, y_train, y_test = train_test_split(
            fused_features_array,
            aug_labels_array,
            test_size=0.2,
            random_state=42,
            shuffle=True)
        
        
        
        # np.save("features/X_train.npy",X_train)
        # np.save("features/X_test.npy",X_test)
        # np.save("features/y_train.npy",y_train)
        # np.save("features/y_test.npy",y_test)
        
        
        
        X_train = np.load("features/X_train.npy")
        X_test = np.load("features/X_test.npy")
        y_train = np.load("features/y_train.npy")
        y_test = np.load("features/y_test.npy")
        
        
        
        '''===========================================================================================
                    Train the model using Knowledge distillation based Optimized Bidirectional 
                    Depthwise layer enclosed Rotary embedding based Mask Transformer (KD-OBD-RMT) 
        ============================================================================================'''
        
        from KD_OBD_RMT import KD_OBD_RMT_train_model
        
        model_KD_OBD_RMT = KD_OBD_RMT_train_model(X_train, X_test, y_train, y_test)
        # model_KD_OBD_RMT.save("features/model_KD_OBD_RMT.h5")
        
        
        '''============================================================================================
                       Existing Models : DGSNLA, EViT-Dens169, ID-ResNetV2, ResNet-LSTM , DL-PCMNet
        ============================================================================================='''
        
        from Existing import DGSNLA_train_model,EViT_Dens169_train_model,ID_resnet_train_model,resnet_lstm_train_model,dl_pcmnet_train_model
        
        model_DGSNLA = DGSNLA_train_model(X_train, X_test, y_train, y_test)
        # model_DGSNLA.save("features/model_DGSNLA.keras")
        
        model_EVit_Dens = EViT_Dens169_train_model(X_train, X_test, y_train, y_test)
        # model_EVit_Dens.save("features/model_EVit_Dens.keras")
        
        model_ID_resnet = ID_resnet_train_model(X_train, X_test, y_train, y_test)
        # model_ID_resnet.save("features/model_ID_resnet.keras")
        
        model_resnet_lstm = resnet_lstm_train_model(X_train, X_test, y_train, y_test)
        # model_resnet_lstm.save("features/model_resnet_lstm.keras")
        
        model_dl_pcmnet = dl_pcmnet_train_model(X_train, X_test, y_train, y_test)
        # model_dl_pcmnet.save("features/model_dl_pcmnet.keras")
        
        return  model_KD_OBD_RMT,model_DGSNLA,model_EVit_Dens,model_ID_resnet,model_resnet_lstm,model_dl_pcmnet





'''========================================================================================
                   Testing Section : Test KD_OBD_RMT and deep learning models   
========================================================================================'''

from KD_OBD_RMT import KD_OBD_RMT_test_model
from Existing import DGSNLA_test_model,EViT_Dens169_test_model,ID_resnet_test_model,resnet_lstm_test_model,dl_pcmnet_test_model


def test_main():
    
    X_test = np.load("features/X_test.npy")
    y_test = np.load("features/y_test.npy")
    
    
    prd_pro = KD_OBD_RMT_test_model(X_test)
    
    prd_DGSNLA = DGSNLA_test_model(X_test)
    
    prd_EVit_Dens = EViT_Dens169_test_model(X_test)
    
    prd_ID_resnet = ID_resnet_test_model(X_test)
    
    prd_resnet_lstm = resnet_lstm_test_model(X_test)
    
    prd_dl_pcmnet = dl_pcmnet_test_model(X_test)
    
    
    return y_test,prd_pro,prd_DGSNLA,prd_EVit_Dens,prd_ID_resnet,prd_resnet_lstm,prd_dl_pcmnet






