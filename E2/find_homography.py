#!/usr/bin/env python3
# -*- coding: utf-8 -*-

""" Find the projective transformation matrix (homography) between from a source image to a target image.

Author: Marius Adamske
MatrNr: 12618651
"""

import numpy as np
from typing import Tuple

def find_homography_ransac(source_points: np.ndarray,
                           target_points: np.ndarray,
                           confidence: float,
                           inlier_threshold: float) -> Tuple[np.ndarray, np.ndarray, int]:
    """Return estimated transformation matrix of source_points in the target image given matching points

    Return the projective transformation matrix for homogeneous coordinates. Estimate the source-to-target homography
    using RANSAC and the implemented least-squares solver. Requires at least 4 matching points

    :param source_points: Array of points. Each row holds one point from the source (object) image [x, y]
    :type source_points: np.ndarray with shape (n, 2)

    :param target_points: Array of points. Each row holds one point from the target (scene) image [x, y].
    :type target_points: np.ndarray with shape (n, 2)

    :param confidence: Desired probability of drawing at least one all-inlier sample during RANSAC,
        expressed as a value between 0 and 1.
    :type confidence: float

    :param inlier_threshold: Maximum Euclidean distance in target-image pixels between a transformed source point
        and its corresponding target point.
    :type inlier_threshold: float

    :return: (homography, inliers, num_iterations)
        homography: Homography H mapping source points to target points, represented as a floating-point array
            with shape (3, 3) and H[2, 2] = 1.
        inliers: Is True if the point at the index is an inlier. Boolean array with shape (n,)
        num_iterations: The number of iterations that were needed for the sample consensus
    :rtype: Tuple[np.ndarray, np.ndarray, int]
    """
    ######################################################
    # Write your own code here
    best_suggested_homography = np.eye(3)
    best_inliers = np.full(shape=len(target_points), fill_value=False, dtype=bool)

    N = len(source_points)
    m = 4
    inliner, num_iterations = 0, 0
    epsilon = m / N

    # define helper function to calculate inliers
    # expand source points to homogeneous coordinates with shape (n, 3)
    source_homogene = np.column_stack((
        source_points, np.ones(N)
    ))
    def calcuate_inliers(H) -> np.ndarray:
        # apply H to all points in source space
        # analog to the formula in the exercise sheet

        # calculate transformed points with loop for understanding
        # transformed_points = np.array([
        #     (
        #         (H[0, 0]*p[0] + H[0, 1]*p[1] + H[0, 2]) / (H[2, 0]*p[0] + H[2, 1]*p[1] + H[2, 2]),
        #         (H[1, 0]*p[0] + H[1, 1]*p[1] + H[1, 2]) / (H[2, 0]*p[0] + H[2, 1]*p[1] + H[2, 2])
        #     )
        #     for p in source_points
        # ])

        # calculate transformed points with vectorization for performance
        # points are stored as rows, therefore use H.T to apply H to each point
        projected_points = source_homogene @ H.T
        # divide x and y by w, and keep only x and y coordinates
        transformed_points = projected_points[:, :2] / projected_points[:, 2:3]


        # calculate euclidean distance between transformed source points and target points
        euclid_dist = np.linalg.norm(transformed_points - target_points, axis=1)

        # determine inliers
        inliers = euclid_dist < inlier_threshold

        return inliers

    ## RANSAC algorithm
    while (1 - epsilon ** m) ** num_iterations >= 1 - confidence:
       
        # sample minimal set m
        sample_indices = np.random.choice(N, m, replace=False)
        source_sample = source_points[sample_indices]
        target_sample = target_points[sample_indices]

        # estimate homography
        H = find_homography_leastsquares(source_sample, target_sample)

        # calculate inliers
        inliers = calcuate_inliers(H)
        num_inliers = np.sum(inliers)

        if num_inliers > inliner:
            inliner = num_inliers
            best_inliers = inliers
            best_suggested_homography = H
            epsilon = inliner / N
            
        num_iterations += 1

    # refine homography and inliers using best inliers found with RANSAC
    H_refined = find_homography_leastsquares(source_points[best_inliers], target_points[best_inliers])
    refined_inliers = calcuate_inliers(H_refined)

    # refined return values
    best_suggested_homography, best_inliers = H_refined, refined_inliers
    
    ######################################################
    return best_suggested_homography, best_inliers, num_iterations


def find_homography_leastsquares(source_points: np.ndarray, target_points: np.ndarray) -> np.ndarray:
    """Return projective transformation matrix of source_points in the target image given matching points

    Return the homography mapping source points to their corresponding target points. Solve the linear system derived
    in the exercise description in the least-squares sense, using all provided correspondences.
    Requires at least four correspondences in a non-degenerate configuration.

    :param source_points: Array of points. Each row holds one point from the source image (object image) as [x, y]
    :type source_points: np.ndarray with shape (n, 2)

    :param target_points: Array of points. Each row holds one point from the target image (scene image) as [x, y].
    :type target_points: np.ndarray with shape (n, 2)

    :return: Homography H mapping source points to target points, represented
        as a floating-point array with shape (3, 3) and H[2, 2] = 1.
    :rtype: np.ndarray with shape (3, 3)
    """
    ######################################################
    # Write your own code here
    homography = np.eye(3)

    # build matrix A along to exercise sheet
    A = np.zeros((len(source_points) * 2, 8))

    # build A with loop for understanding
    # for i in range(len(source_points)):
    #     x, y = source_points[i]
    #     x_, y_ = target_points[i]

    #     A[2*i] = [x, y, 1, 0, 0, 0, -x_*x, -x_*y]
    #     A[2*i +1] = [0, 0, 0, x, y, 1, -y_*x, -y_*y]

    # build A with vectorization for performance
    # slicing: start:stop:stepsize
    A[0::2, 0:2] = source_points
    A[0::2, 2:3] = 1
    A[1::2, 3:5] = source_points
    A[1::2, 5:6] = 1

    A[0::2, 6:8] = -target_points[:, 0:1] * source_points
    A[1::2, 6:8] = -target_points[:, 1:2] * source_points


    # build vector b along to exercise sheet
    b = target_points.flatten()

    # solve linear szstem with least squares
    h = np.linalg.lstsq(A, b, rcond=None)[0]
    h = np.append(h, 1)  # append h22 = 1

    # reshape h to 3x3 matrix
    homography = h.reshape((3, 3))
    ######################################################
    return homography
