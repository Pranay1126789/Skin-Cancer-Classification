import numpy as np
import cv2
import pywt



def estimate_sigma(image):
    return np.median(np.abs(image - np.median(image))) / 0.6745


def anisotropic_gaussian_filter(image, sigma=1.0):
    ksize = int(6 * sigma) + 1
    if ksize % 2 == 0:
        ksize += 1

    return cv2.GaussianBlur(image, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)


def haar_dwt_denoise(image, wavelet='haar', threshold_ratio=0.02):

    coeffs2 = pywt.dwt2(image, wavelet)
    LL, (LH, HL, HH) = coeffs2

    threshold = threshold_ratio * np.max(np.abs(LL))

    LH = pywt.threshold(LH, threshold, mode='soft')
    HL = pywt.threshold(HL, threshold, mode='soft')
    HH = pywt.threshold(HH, threshold, mode='soft')

    reconstructed = pywt.idwt2((LL, (LH, HL, HH)), wavelet)

    return reconstructed



def denoise_ct_images(Images_array, use_estimated_sigma=False):

    denoised_images = []

    for img in Images_array:
        img = img.astype(np.float32) / 255.0
        if img.ndim == 3:
            b, g, r = cv2.split(img)

            channels = [b, g, r]
            denoised_channels = []

            for ch in channels:
                if use_estimated_sigma:
                    sigma = estimate_sigma(ch)
                else:
                    sigma = 0.15
                agf = anisotropic_gaussian_filter(ch, sigma)
                dwt = haar_dwt_denoise(agf)
                dwt = dwt - np.min(dwt)
                dwt = dwt / (np.max(dwt) + 1e-8)
                denoised_channels.append(dwt)
            denoised_img = cv2.merge(denoised_channels)

        else:
            ch = img

            if use_estimated_sigma:
                sigma = estimate_sigma(ch)
            else:
                sigma = 0.15
            agf = anisotropic_gaussian_filter(ch, sigma)
            dwt = haar_dwt_denoise(agf)
            dwt = dwt - np.min(dwt)
            dwt = dwt / (np.max(dwt) + 1e-8)
            denoised_img = dwt
        denoised_img = (denoised_img * 255).astype(np.uint8)
        denoised_images.append(denoised_img)

    return np.array(denoised_images)