#!/usr/bin/env python
# -*- coding: utf-8 -*-

""" Descriptor function

Author: Marius Adamske
MatrNr: 12618651
"""
from typing import List, Tuple

import numpy as np
import cv2

def compute_descriptors(img: np.ndarray,
                        keypoints: List[cv2.KeyPoint],
                        patch_size: int) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
    """ Calculate a descriptor on patches of the image, centred on the locations of the KeyPoints.

    Calculate a descriptor vector for each keypoint in the list. KeyPoints that are too close to the border to include
    the whole patch are filtered out. The descriptors are returned as a k x m matrix with k being the number of filtered
    KeyPoints and m being the length of a descriptor vector (patch_size**2). The descriptor at row i of
    the descriptors array is the descriptor for the KeyPoint filtered_keypoint[i].
    Support both odd and even patch sizes. Each extracted patch must contain exactly patch_size rows and patch_size
    columns. For even patch sizes, either consistent centring convention is acceptable.
    If no keypoints remain, return an empty keypoint list and a descriptor array with shape (0, patch_size**2)
    for the basic patch descriptor. Do not modify the input image, input keypoint list, or keypoint objects.

    :param img: Grayscale input image
    :type img: np.ndarray with shape (height, width) with dtype = np.float32 and values in the range [0., 1.]

    :param keypoints: List of keypoints at which to compute the descriptors
    :type keypoints: List[cv2.KeyPoint]

    :param patch_size: Width and height of each image patch in pixels.
    :type patch_size: int

    :return: (filtered_keypoints, descriptors):
        filtered_keypoints: List of the filtered keypoints.
            Locations too close to the image boundary to cut out the image patch should not be contained.
        descriptors: k x m matrix containing the patch descriptors.
            Each row vector stores the descriptor vector of the respective corner.
            with k being the number of descriptors and m being the length of a descriptor (usually patch_size**2).
            The descriptor at row i belongs to the KeyPoint at filtered_keypoints[i]
    :rtype: (List[cv2.KeyPoint], np.ndarray)
    """
    ######################################################
    width_x = img.shape[1]
    height_y = img.shape[0]

    # get location of corners
    points = np.array([kp.pt for kp in keypoints], dtype=int)

    # exlude points which are too close to border
    # // operator for floor division (odd patch_size)
    dist = patch_size // 2

    # create boolean mask for which point is in boundaries
    # for even patch_size we use as convention: check patch_size//2 pixels to left and top, 
    # and patch_size//2 - 1 pixels to right and bottom
    mask = np.all((points >= dist) & 
                  (points - dist + patch_size <= [width_x, height_y]), axis=1)


    # filter out unvalid points
    points = points[mask]
    filtered_keypoints = np.array(keypoints, dtype=object)[mask].tolist()

    # define descriptor array
    descriptors = np.zeros(shape=(len(points), patch_size ** 2)).astype(np.float32)    

    # build patches
    for i, point in enumerate(points):
        patch = np.zeros((patch_size, patch_size)).astype(np.float32)

        if patch_size % 2 == 0: # even
            patch = img[point[1]-dist:point[1]+dist, point[0]-dist:point[0]+dist]
        else: # odd, endposition is excluded, therefore +1
            patch = img[point[1]-dist:point[1]+dist+1, point[0]-dist:point[0]+dist+1]

        descriptors[i] = patch.flatten()

    ######################################################
    return filtered_keypoints, descriptors
