#!/usr/bin/env python
# -*- coding: utf-8 -*-

""" Corner detection with the Harris corner detector

Author: Marius Adamske
MatrNr: 12618651
"""
import numpy as np
import cv2

from typing import List

from helper_functions import non_max


def harris_corner(img: np.ndarray,
                  sigma1: float,
                  sigma2: float,
                  k: float,
                  threshold: float) -> List[cv2.KeyPoint]:
    """ Detect corners using the Harris corner detector

    In this function, corners in a grayscale image are detected using the Harris corner detector.
    They are returned in a list of OpenCV KeyPoints (https://docs.opencv.org/4.x/d2/d29/classcv_1_1KeyPoint.html).
    Each KeyPoint includes the attributes pt (position), size, angle, and response.
    Use the OpenCV coordinate convention (x, y), where x is the column and y is the row.
    Set size to 1, store the gradient direction in angle, and store the normalized Harris response in response.

    :param img: Grayscale input image
    :type img: np.ndarray with shape (height, width) with dtype = np.float32 and values in the range [0., 1.]

    :param sigma1: Sigma for the first Gaussian filtering
    :type sigma1: float

    :param sigma2: Sigma for the second Gaussian filtering
    :type sigma2: float

    :param k: Coefficient for harris formula
    :type k: float

    :param threshold: Minimum value of the normalized Harris response (R) for a corner to be detected.
    :type threshold: float

    :return: keypoints:
        corners: List of cv2.KeyPoints containing all detected corners after thresholding and non-maxima suppression.
            Each keypoint has the attribute pt[x, y], size, angle, response.
                pt: The (x, y) position of the detected corner in the OpenCV coordinate convention.
                size: The size of the relevant region around the keypoint. Not relevant for Harris and is set to 1.
                angle: The direction of the gradient in degree. Relative to image coordinate system (clockwise).
                response: Normalized Harris response at the detected corner.
    :rtype: List[cv2.KeyPoint]

    """
    
    ######################################################
    # Write your own code here

    # Code from exercise sheet:
    # Produces an array with ( kernel_width x 1)
    kernel_1 = cv2.getGaussianKernel(int(2 * np.ceil(3 * sigma1) +1) , sigma1)
    kernel_2 = cv2.getGaussianKernel(int(2 * np.ceil(3 * sigma2) +1) , sigma2)

    # Code from exercise sheet:
    # Produces an Gaussian kernel of shape ( kernel_width x kernel_width )
    gauss_1 = np.outer(kernel_1 , kernel_1.transpose())
    gauss_2 = np.outer(kernel_2 , kernel_2.transpose())

    # Compute gaussian derivatives
    # x = column therfore axis=1, y = row therefore axis=0
    gauss_dx_1 = np.gradient(gauss_1, axis=1)
    gauss_dy_1 = np.gradient(gauss_1, axis=0)

    # Compute Image derivatives by convolving img with derivatives of gaussian (x and y)
    # filter2D computes correlation instead of convolution
    # convolution flips the kernel, since the derivative of gaussian changes sign across the kernel, 
    # flipping leads to negation, therefore the result must be negated
    I_x = -cv2.filter2D(img, -1, gauss_dx_1)
    I_y = -cv2.filter2D(img, -1, gauss_dy_1)

    # Compute gradient direction - atan2 gives radient
    theta = np.atan2(I_y, I_x)

    # convert to degree
    theta = 180 * theta / np.pi
    theta = theta % 360

    # Compute elements of autocorrelation matrix M analog to lecture notes
    M_xx = cv2.filter2D(I_x ** 2, -1, gauss_2)
    M_xy = cv2.filter2D(I_x * I_y, -1, gauss_2)
    M_yy = cv2.filter2D(I_y ** 2, -1, gauss_2)

    M_det = M_xx * M_yy - M_xy ** 2
    M_trace = M_xx + M_yy

    # Compute 'Cornerness" R analog to lecture notes
    R = M_det - k * M_trace ** 2

    # normalize R if there is any Corner with R > 0
    if np.max(R) <= 0:
          return []
    else:
         R /= np.max(R)

    # find local maximas
    local_max = non_max(R)

    # compute corners (all local maxima where R > threshold)
    corners = local_max * (R > threshold)

    # get (x, y) position (index) of detected corners
    row, column = np.where(corners > 0)
    points = np.array((row, column)).T

    # create List of cv2.KeyPoints
    # x = column of points and y = row of points because of opposite definitions from np and opencv
    keypoints = [cv2.KeyPoint(float(p[1]), float(p[0]), 1, theta[tuple(p)], R[tuple(p)]) for p in points]

    ######################################################
    return keypoints
