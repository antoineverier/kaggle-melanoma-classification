# Librairies utilisées pour le projet

import pandas as pd ##1.3.5
import numpy as np ##1.26.3
import matplotlib.pyplot as plt ##3.8.0
import os 
import cv2 ##4.8.1.78
from tqdm import tqdm  ##4.66.1


def hair_remove(image : np.ndarray) -> np.ndarray:
    """ Function that allows to remove hair from an image
    from Stackoverflow
    Args:
        image (np.ndarray): image from which we want to remove hair

    Returns:
        np.ndarray: image without hair
    """
    # convert image to grayScale
    grayScale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # kernel for morphologyEx
    kernel = cv2.getStructuringElement(1,(17,17))
    
    # apply MORPH_BLACKHAT to grayScale image
    blackhat = cv2.morphologyEx(grayScale, cv2.MORPH_BLACKHAT, kernel)
    
    # apply thresholding to blackhat
    _,threshold = cv2.threshold(blackhat,10,255,cv2.THRESH_BINARY)
    
    # inpaint with original image and threshold image
    final_image = cv2.inpaint(image,threshold,1,cv2.INPAINT_TELEA)
    
    return final_image

def remove_boarder_effect_blue(img : np.ndarray, n_bins: int = 10, dilate_size: int = 15) -> np.ndarray:
    """Function that allows to remove the boarder effect in an image

    Args:
        img (ndarray): image from which we want to remove the boarder effect
        n_bins (int, optional): Defaults to 10.
        dilate_size (int, optional): Defaults to 15.

    Returns:
        ndarray: _description_
    """
    # the very boarder of the image have very low values, we therefore set the boarder value identical to their inner neighbor
    img[0, :, 2] = img[1, :, 2]
    img[-1, :, 2] = img[-2, :, 2]
    img[:, 0, 2] = img[:, 1, 2]
    img[:, -1, 2] = img[:, -2, 2]

    # create n_bins bins for the blue channel
    # and class the pixels in the blue channel into these n_bins bins
    img_copy = img.copy()
    img_copy[:, :, 2] = np.digitize(img_copy[:, :, 2], np.linspace(0, 255, n_bins))

    # get the part with the lowest bin
    mask = img_copy[:, :, 2] == 1

    # use morphological operations
    # first remove small dots
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((dilate_size, dilate_size), np.uint8))
    # then dilate the mask
    mask = cv2.dilate(mask, np.ones((dilate_size, dilate_size), np.uint8), iterations=1)

    # make this part of the blue channel in the original image to max value 255
    img = cv2.inpaint(img, mask, 1, cv2.INPAINT_TELEA)

    return img

def retrieve_mask(img : np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ Function that allows to retrieve a mask from an image

    Args:
        img (np.ndarray): image from which we want to retrieve a mask

    Returns:
        tuple[np.ndarray, np.ndarray]: image with contour, mask
    
    """
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (17, 17), 32)
    _ ,thresh = cv2.threshold(blur,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    cv2.drawContours(img, cnt, -1, (0, 0, 255), 3)
    return img,thresh

def principal_connex_composant(mask : np.ndarray) -> np.ndarray:
    """ Function that allows to extract the principal connected component from a mask

    Args:
        mask (array (0 or 1)): mask of the image

    Returns:
        array (0 or 1): mask of the principal connected component
    """
    # Find connected components
    _, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    
    # Calculate center of the image
    rows, cols = mask.shape[:2]
    center_x, center_y = cols // 2, rows // 2

    # Find the connected component closest to the center
    min_distance = float('inf')
    selected_component = None
    for label in range(1, stats.shape[0]):
        centroid_x, centroid_y = centroids[label]
        distance = np.sqrt((centroid_x - center_x)**2 + (centroid_y - center_y)**2)
        if distance < min_distance:
            min_distance = distance
            selected_component = label

    # Extract the selected component
    selected_component_mask = np.where(labels == selected_component, 255, 0).astype(np.uint8)
    return selected_component_mask


def segmentation_process(filepath : str) -> np.ndarray:
    """ Function that allows to perform the segmentation process on an image

    Args:
        filepath (str): path to the image

    Returns:
        np.ndarray: mask of the segmented image
    """
    imread = cv2.imread(filepath)
    
    imread = cv2.cvtColor(imread, cv2.COLOR_BGR2RGB)
    
    imread = remove_boarder_effect_blue(imread)
    
    imread = hair_remove(imread)
    
    _,thresh = retrieve_mask(imread)
    
    thresh = principal_connex_composant(thresh)
    
    return thresh

def main():
    
    # Filepath containing images to process
    path = 'Train/Train/'
    
    for filename in tqdm(os.listdir(path)):
        if filename.endswith('.jpg'):
            filepath = os.path.join(path, filename)
            mask = segmentation_process(filepath)
            cv2.imwrite(f'Train/Segmentation/{filename[:-4]}.jpg', mask)
    
    
    ###################################################################################
    
    path = 'Test/Test/'
    for filename in tqdm(os.listdir(path)):
        if filename.endswith('.jpg'):
            filepath = os.path.join(path, filename)
            mask = segmentation_process(filepath)
            cv2.imwrite(f'Test/Segmentation/{filename[:-4]}.jpg', mask)


if __name__ == '__main__':
    main()
    
    
    ## Allow to replace my segmentation by the ground truth segmentation
    for file in tqdm(os.listdir("Train/Train_seg/")):
        mask = cv2.imread(f'Train/Train_seg/{file}', cv2.IMREAD_GRAYSCALE)
        file = file[:-8]
        cv2.imwrite(f'Train/Segmentation/{file}.jpg', mask)
        
    for file in tqdm(os.listdir("Test/Test_seg/")):
        mask = cv2.imread(f'Test/Test_seg/{file}', cv2.IMREAD_GRAYSCALE)
        file = file[:-8]
        cv2.imwrite(f'Test/Segmentation/{file}.jpg', mask)

