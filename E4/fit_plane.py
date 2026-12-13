#!/usr/bin/env python3
# -*- coding: utf-8 -*-

""" Fit Plane in pointcloud

Author: FILL IN
MatrNr: FILL IN
"""

from typing import Tuple

import copy

import numpy as np
import open3d as o3d


def fit_plane(pcd: o3d.geometry.PointCloud,
              confidence: float,
              inlier_threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """ Find dominant plane in pointcloud with sample consensus.

    Detect a plane in the input pointcloud using sample consensus. The number of iterations is chosen adaptively.
    The concrete error function is given as an parameter.

    :param pcd: The (down-sampled) pointcloud in which to detect the dominant plane
    :type pcd: o3d.geometry.PointCloud (http://www.open3d.org/docs/release/python_api/open3d.geometry.PointCloud.html)

    :param confidence: Desired probability of drawing at least one all-inlier sample during the run (e.g., 0.85 for 85%).
    :type confidence: float

    :param inlier_threshold: Max. distance of a point from the plane to be considered an inlier (in meters)
    :type inlier_threshold: float

    :return: (best_plane, best_inliers)
        best_plane: Array with the coefficients of the plane equation ax+by+cz+d=0 (shape = (4,))
        best_inliers: Boolean array with the same length as pcd.points. Is True if the point at the index is an inlier
    :rtype: tuple (np.ndarray[a,b,c,d], np.ndarray)
    """
    ######################################################
    # Write your own code here
    points = np.asarray(pcd.points)
    best_plane = np.array([0., 0., 1., 0.])
    best_inliers = np.full(points.shape[0], False)

    # downsample
    pcd_down = pcd.voxel_down_sample(voxel_size=0.05)

    # segment plane with Open3D
    #plane_model, inliers = pcd_down.segment_plane(distance_treshold=inlier_threshold,
    #                                              ransac_n=3,
    #                                              num_iterations=1000)

    # using ransac method from E2
    N = len(points)
    m = 3
    num_best_inliers, num_iterations = 0, 0
    epsilon = m / N

    # Define helper function to calculate inliers
    def calculate_inliers(plane) -> np.ndarray:

        normal = plane[:3]
        d = plane[3]

        # Calculate perpendicular distances to plane
        distances = np.abs(points @ normal + d) / np.linalg.norm(normal)

        # Determine inliers
        inliers = distances < inlier_threshold

        return inliers

    ## RANSAC algorithm
    while (1 - epsilon ** m) ** num_iterations >= 1 - confidence:

        # Sample minimal set m
        sample_indices = np.random.choice(N, m, replace=False)
        p1, p2, p3 = points[sample_indices]

        num_iterations += 1

        # Estimate plane from 3 points
        v1 = p2 - p1
        v2 = p3 - p1

        normal = np.cross(v1, v2)

        # Skip collinear points
        if np.linalg.norm(normal) < 1e-12:
            continue

        normal = normal / np.linalg.norm(normal)

        # Calculate d from plane equation
        d = -np.dot(normal, p1)

        plane = np.append(normal, d)

        # Calculate inliers
        inliers = calculate_inliers(plane)
        num_inliers = np.sum(inliers)

        if num_inliers > num_best_inliers:
            num_best_inliers = num_inliers
            best_inliers = inliers
            best_plane = plane
            epsilon = num_best_inliers / N

    # Refine plane using best inliers found with RANSAC
    inlier_points = points[best_inliers]

    # Least squares with d = -1
    A = inlier_points
    b = np.ones(len(inlier_points))

    normal, _, _, _ = np.linalg.lstsq(A, b, rcond=None)

    plane_refined = np.append(normal, -1.)

    # Normalize plane coefficients
    plane_refined = plane_refined / np.linalg.norm(normal)

    # Ensure positive z-component of normal
    if plane_refined[2] < 0:
        plane_refined = -plane_refined

    # Recalculate inliers using refined plane
    refined_inliers = calculate_inliers(plane_refined)

    # Refined return values
    best_plane, best_inliers = plane_refined, refined_inliers

    return best_plane, best_inliers
