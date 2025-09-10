import numpy as np ##1.26.3
import cv2 ##4.8.1.78

## 1.3.2
from skimage.feature import graycomatrix, graycoprops
from skimage import img_as_ubyte
from skimage.measure import label, regionprops

## 1.11.3
from scipy.stats import skew
from scipy.stats import kurtosis

import warnings
warnings.filterwarnings('ignore')


def features_extraction_1(image: np.ndarray, mask: np.ndarray) -> list:
    """"
    Extract features from the lesion image and its mask.
    Features include asymmetry, border irregularity, color variegation,
    diameter, and texture features.
    Args:
        image (numpy.ndarray): The input image of the lesion.
        mask (numpy.ndarray): The binary mask of the lesion.
    Returns:
        list: A list of extracted features.
    """
    feature_list=[]
    gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    
    binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)[1]
    
    
    lesion_region_BGR = max(regionprops(label(binary_mask), intensity_image=image), key=lambda x: x.area)


    # 1] ASYMMETRY
    area_total = lesion_region_BGR.area
    img_mask = lesion_region_BGR.image

    horizontal_flip = np.fliplr(img_mask)
    diff_horizontal = img_mask * ~horizontal_flip
    vertical_flip = np.flipud(img_mask)
    diff_vertical = img_mask * ~vertical_flip
    diff_horizontal_area = np.count_nonzero(diff_horizontal)
    diff_vertical_area = np.count_nonzero(diff_vertical)
    
    asymm_idx = 0.5 * ((diff_horizontal_area / area_total) + (diff_vertical_area / area_total))
    ecc = lesion_region_BGR.eccentricity
    
    try:
        axis_ratio = lesion_region_BGR.major_axis_length / lesion_region_BGR.minor_axis_length 
    except ZeroDivisionError:
        axis_ratio = np.nan
    
    feature_list.append(asymm_idx)
    feature_list.append(ecc)
    feature_list.append(axis_ratio)
    
    # 2] Border irregularity as seen in the paper
    BI_index = (lesion_region_BGR.perimeter ** 2) / (4 * np.pi * area_total)
    feature_list.append(BI_index)

    # 3] Color variegation:
    sliced = image[lesion_region_BGR.slice]
    lesion_b = sliced[:, :, 0]
    lesion_g = sliced[:, :, 1]
    lesion_r = sliced[:, :, 2]

    C_r = np.std(lesion_r) / np.max(lesion_r)
    C_g = np.std(lesion_g) / np.max(lesion_g)
    C_b = np.std(lesion_b) / np.max(lesion_b)
    feature_list.append(C_r)
    feature_list.append(C_g)
    feature_list.append(C_b)
    
        
    # 4] Diameter:
    eq_diameter = lesion_region_BGR.equivalent_diameter
    feature_list.append(eq_diameter)
    

    # 5] Texture:
    glcm = graycomatrix(image=img_as_ubyte(gray_img), distances=[1],
                                angles=[0, np.pi/4, np.pi/2, np.pi * 3/2],
                                symmetric=True, normed=True)

    correlation = np.mean(graycoprops(glcm, prop='correlation'))
    homogeneity = np.mean(graycoprops(glcm, prop='homogeneity'))
    energy = np.mean(graycoprops(glcm, prop='energy'))
    contrast = np.mean(graycoprops(glcm, prop='contrast'))
    
    
    feature_list.append(correlation)
    feature_list.append(homogeneity)
    feature_list.append(energy)
    feature_list.append(contrast)
    return feature_list


###################### FEATURES EXTRACTION 2 ######################

def GLCM(image : np.ndarray, channel : int=3, bit_depth : int=8) -> list:
    """ Extract GLCM features from an image.

    Args:
        image (np.ndarray): Input image (grayscale or RGB).
        channel (int, optional): Number of channel. Defaults to 3.
        bit_depth (int, optional): Bit depth. Defaults to 8.

    Returns:
        list: List of GLCM features.
    """
    if (channel==3):  
        GLCM_0  = graycomatrix(image[:,:,0],  [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=2**bit_depth)
        GLCM_1  = graycomatrix(image[:,:,1],  [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=2**bit_depth)
        GLCM_2  = graycomatrix(image[:,:,2],  [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=2**bit_depth)
        contrast_0  = graycoprops(GLCM_0,  'contrast').mean()
        contrast_1  = graycoprops(GLCM_1,  'contrast').mean()
        contrast_2  = graycoprops(GLCM_2,  'contrast').mean()
        dissim_0    = graycoprops(GLCM_0,  'dissimilarity').mean()
        dissim_1    = graycoprops(GLCM_1,  'dissimilarity').mean()
        dissim_2    = graycoprops(GLCM_2,  'dissimilarity').mean()
        correl_0    = graycoprops(GLCM_0,  'correlation').mean()
        correl_1    = graycoprops(GLCM_1,  'correlation').mean()
        correl_2    = graycoprops(GLCM_2,  'correlation').mean()
        homo_0      = graycoprops(GLCM_0,  'homogeneity').mean()
        homo_1      = graycoprops(GLCM_1,  'homogeneity').mean()
        homo_2      = graycoprops(GLCM_2,  'homogeneity').mean()
        return [ contrast_0, dissim_0, correl_0, homo_0, contrast_1, dissim_1,
                 correl_1, homo_1, contrast_2, dissim_2, correl_2, homo_2 ]
    
    elif (channel==1):
        GLCM_0  = graycomatrix(image,  [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=2**bit_depth)
        contrast_0  = graycoprops(GLCM_0,  'contrast').mean()
        dissim_0    = graycoprops(GLCM_0,  'dissimilarity').mean()
        correl_0    = graycoprops(GLCM_0,  'correlation').mean()
        homo_0      = graycoprops(GLCM_0,  'homogeneity').mean()
        return [ contrast_0, dissim_0, correl_0, homo_0 ]
    
    else:
        assert False, "ERROR: The function supports only 1 or 3-channel image formats."

def color_moments(image : np.ndarray, channel : int =3) -> tuple:
    """ This computes the color moments of an image

    Args:
        image (np.ndarray): input image
        channel (int, optional): nb of channel. Defaults to 3.

    Returns:
        list: _description_
    """
    if (channel==3):        
        mean_0 = np.mean(image[:,:,0])
        mean_1 = np.mean(image[:,:,1])
        mean_2 = np.mean(image[:,:,2])
        std_0  = np.std(image[:,:,0])
        std_1  = np.std(image[:,:,1])
        std_2  = np.std(image[:,:,2])
        skew_0 = skew(image[:,:,0].reshape(-1))
        skew_1 = skew(image[:,:,1].reshape(-1))
        skew_2 = skew(image[:,:,2].reshape(-1))
        kurt_0 = kurtosis(image[:,:,0].reshape(-1))
        kurt_1 = kurtosis(image[:,:,1].reshape(-1))
        kurt_2 = kurtosis(image[:,:,2].reshape(-1))
        return mean_0, std_0, skew_0, kurt_0, mean_1, std_1, skew_1, kurt_1, mean_2, std_2, skew_2, kurt_2
    
    elif (channel==1):        
        mean_0 = np.mean(image)
        std_0  = np.std(image)
        skew_0 = skew(image.reshape(-1))
        return mean_0, std_0, skew_0
    
    else:
        assert False, "ERROR: The function supports only 1 or 3-channel image formats."
    


def features_extraction_2(image : np.ndarray, mask : np.ndarray) -> list:
    """ It extracts supplementary features from the lesion image and its mask.

    Args:
        image (np.ndarray): Input image of the lesion.
        mask (np.ndarray): Binary mask of the lesion.

    Returns:
        list: A list of extracted features.
    """
    feature_list=[]
    
    image_RGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_HSV = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    image_YCrCb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    image_LAB = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    
    binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)[1]
    
    
    lesion_region_BGR = max(regionprops(label(binary_mask), intensity_image=image), key=lambda x: x.area)

    # 1] ASYMMETRY
    area_total = lesion_region_BGR.area
    img_mask = lesion_region_BGR.image

    horizontal_flip = np.fliplr(img_mask)
    diff_horizontal = img_mask * ~horizontal_flip

    vertical_flip = np.flipud(img_mask)
    diff_vertical = img_mask * ~vertical_flip

    diff_horizontal_area = np.count_nonzero(diff_horizontal)
    diff_vertical_area = np.count_nonzero(diff_vertical)
    asymm_idx = 0.5 * ((diff_horizontal_area / area_total) + (diff_vertical_area / area_total))
    ecc = lesion_region_BGR.eccentricity
    try:
        axis_ratio = lesion_region_BGR.major_axis_length / lesion_region_BGR.minor_axis_length 
    except ZeroDivisionError:
        axis_ratio = np.nan
    
    feature_list.append(asymm_idx)
    feature_list.append(ecc)
    feature_list.append(axis_ratio)
    
    # 2] Border irregularity:
    BI_index = (lesion_region_BGR.perimeter ** 2) / (4 * np.pi * area_total)
    feature_list.append(BI_index)
    
    # 3] Texture:
    glcm_rgb = GLCM(image_RGB[lesion_region_BGR.slice], channel=3, bit_depth=8)
    glcm_hsv = GLCM(image_HSV[lesion_region_BGR.slice], channel=3, bit_depth=8)
    glcm_YCrCb = GLCM(image_YCrCb[lesion_region_BGR.slice], channel=3, bit_depth=8)
    glcm_lab = GLCM(image_LAB[lesion_region_BGR.slice], channel=3, bit_depth=8)
    
    feature_list.extend(glcm_rgb)
    feature_list.extend(glcm_hsv)
    feature_list.extend(glcm_YCrCb)
    feature_list.extend(glcm_lab)
    
    glcm = graycomatrix(image=img_as_ubyte(gray_img), distances=[1],
                                angles=[0, np.pi/4, np.pi/2, np.pi * 3/2],
                                symmetric=True, normed=True)

    correlation = np.mean(graycoprops(glcm, prop='correlation'))
    homogeneity = np.mean(graycoprops(glcm, prop='homogeneity'))
    energy = np.mean(graycoprops(glcm, prop='energy'))
    contrast = np.mean(graycoprops(glcm, prop='contrast'))
    
    # 4] Diameter:
    eq_diameter = lesion_region_BGR.equivalent_diameter
    feature_list.append(eq_diameter)
    
    # 5] Color variegation:
    mean_R, std_R, skew_R, kurt_R, mean_G,  std_G,  skew_G,  kurt_G,  mean_B,  std_B,  skew_B,  kurt_B   = color_moments(image_RGB[lesion_region_BGR.slice], channel=3)
    mean_H, std_H, skew_H, kurt_H, mean_S,  std_S,  skew_S,  kurt_S,  mean_V,  std_V,  skew_V,  kurt_V   = color_moments(image_HSV[lesion_region_BGR.slice], channel=3)
    mean_Y, std_Y, skew_Y, kurt_Y, mean_Cr, std_Cr, skew_Cr, kurt_Cr, mean_Cb, std_Cb, skew_Cb, kurt_Cb  = color_moments(image_YCrCb[lesion_region_BGR.slice], channel=3)
    mean_l, std_l, skew_l, kurt_l, mean_u,  std_u,  skew_u,  kurt_u,  mean_v,  std_v,  skew_v,  kurt_v   = color_moments(image_LAB[lesion_region_BGR.slice], channel=3)
    
    feature_list.extend([mean_R, std_R, skew_R, kurt_R, mean_G,  std_G,  skew_G,  kurt_G,  mean_B,  std_B,  skew_B,  kurt_B,])
    feature_list.extend([mean_H, std_H, skew_H, kurt_H, mean_S,  std_S,  skew_S,  kurt_S,  mean_V,  std_V,  skew_V,  kurt_V,])
    feature_list.extend([mean_Y, std_Y, skew_Y, kurt_Y, mean_Cr, std_Cr, skew_Cr, kurt_Cr, mean_Cb, std_Cb, skew_Cb, kurt_Cb])
    feature_list.extend([mean_l, std_l, skew_l, kurt_l, mean_u,  std_u,  skew_u,  kurt_u,  mean_v,  std_v,  skew_v,  kurt_v])
        
    return feature_list
