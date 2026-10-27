#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Machine Vision (376.081)
Exercise 2: Interest Points and Descriptors
Clara Haider, Matthias Hirschmanner 2026
Automation & Control Institute, TU Wien

Tutors: machinevision@acin.tuwien.ac.at
"""

from pathlib import Path

import cv2
import numpy as np

from harris_corner import harris_corner
from descriptors import compute_descriptors
from helper_functions import *

if __name__ == '__main__':

    save_image = False  # Enables saving of matches image
    use_matplotlib = False  # Enables saving of matches image
    img_path_1 = 'boat/boat1.jpg'  # Try different images
    img_path_2 = 'boat/boat2.jpg'

    # parameters <<< try different settings!
    sigma1 = 0.8
    sigma2 = 1.5
    threshold = 0.01
    k = 0.04
    patch_size = 100

    # Load images
    current_path = Path(__file__).parent
    img_gray_1 = cv2.imread(str(current_path.joinpath(img_path_1)), cv2.IMREAD_GRAYSCALE)
    img_gray_1_int = img_gray_1.copy()
    if img_gray_1 is None:
        raise FileNotFoundError("Couldn't load image " + str(current_path.joinpath(img_path_1)))

    img_gray_2 = cv2.imread(str(current_path.joinpath(img_path_2)), cv2.IMREAD_GRAYSCALE)
    img_gray_2_int = img_gray_2.copy()

    if img_gray_2 is None:
        raise FileNotFoundError("Couldn't load image " + str(current_path.joinpath(img_path_2)))

    # Convert images from uint8 with range [0,255] to float32 with range [0,1]
    img_gray_1 = img_gray_1.astype(np.float32) / 255.
    img_gray_2 = img_gray_2.astype(np.float32) / 255.

    ### test rotation invariance - E1.1
    # angle = 0
    # img_gray_2 = img_gray_1.copy()
    # img_gray_2_int = (img_gray_2 * 255).astype(np.uint8)
    # img_gray_1 = rotate_bound(img_gray_1, angle)
    # img_gray_1_int = (img_gray_1 * 255).astype(np.uint8)

    
    ### test scale invariance - E1.2
    # img_gray_2 = img_gray_1.copy()
    # img_gray_2_int = (img_gray_2 * 255).astype(np.uint8)
    # img_gray_1 = cv2.resize(img_gray_1, None, fx=0.33, fy=0.33, interpolation=cv2.INTER_AREA)
    # img_gray_1_int = (img_gray_1 * 255).astype(np.uint8)

    # Harris corner detector
    keypoints_1 = harris_corner(img_gray_1,
                                sigma1=sigma1,
                                sigma2=sigma2,
                                k=k,
                                threshold=threshold)

    # Draw the keypoints
    keypoints_img_1 = np.zeros(shape=img_gray_1.shape, dtype=np.uint8)
    keypoints_img_1 = cv2.drawKeypoints(img_gray_1_int, keypoints_1, keypoints_img_1)
    show_image(keypoints_img_1, "Harris Corners", save_image=save_image, use_matplotlib=use_matplotlib)

    # Create descriptors
    filtered_keypoints_1, descriptors_1 = compute_descriptors(img_gray_1, keypoints_1, patch_size)

    # Harris corner detector for the second image
    keypoints_2 = harris_corner(img_gray_2,
                                sigma1=sigma1,
                                sigma2=sigma2,
                                k=k,
                                threshold=threshold)
    filtered_keypoints_2, descriptors_2 = compute_descriptors(img_gray_2, keypoints_2, patch_size)

    # FLANN (Fast Library for Approximate Nearest Neighbors) parameters
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)  # or pass empty dictionary
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    # For each keypoint in img_gray_1 get the 2 best matches
    matches = flann.knnMatch(descriptors_1.astype(np.float32), descriptors_2.astype(np.float32), k=2)

    filtered_matches = filter_matches(matches)

    matches_img = cv2.drawMatches(img_gray_1_int,
                                  filtered_keypoints_1,
                                  img_gray_2_int,
                                  filtered_keypoints_2,
                                  filtered_matches,
                                  None)

    show_image(matches_img, "Harris Matches", save_image=save_image, use_matplotlib=use_matplotlib)
