#!/usr/bin/env python3
# -*- coding: utf-8 -*-

""" Find clusters of pointcloud

Author: Marius Adamske
MatrNr: 12618651
"""

from typing import Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import distance
from scipy.stats import anderson
import matplotlib.pyplot as plt
from helper_functions import plot_clustering_results, silhouette_score


def kmeans(points: np.ndarray,
           n_clusters: int,
           n_iterations: int,
           max_singlerun_iterations: int,
           centers_in: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
    """ Find clusters in the provided data coming from a pointcloud using the k-means algorithm.

    :param points: The (down-sampled) points of the pointcloud to be clustered.
    :type points: np.ndarray with shape=(n_points, 3)

    :param n_clusters: The number of clusters to form as well as the number of centroids to generate.
    :type n_clusters: int

    :param n_iterations: Number of time the k-means algorithm will be run with different centroid seeds.
        The final results will be the best output of n_iterations consecutive runs in terms of inertia.
    :type n_iterations: int

    :param max_singlerun_iterations: Maximum number of iterations of the k-means algorithm for a single run.
    :type max_singlerun_iterations: int

    :param centers_in: Start centers of the k-means algorithm.  If centers_in = None, the centers are randomly sampled
        from input data for each iteration.
    :type centers_in: np.ndarray with shape = (n_clusters, 3) or None

    :return: (best_centers, best_labels)
        best_centers: Array with the centers of the calculated clusters (shape = (n_retained_clusters, 3) and dtype=np.float32)
        best_labels: Array with a different label for each cluster for each point (shape = (n_points), ) and dtype=int)
            The label i corresponds with the center in best_centers[i] and therefore are in the range [0, len(best_centers) - 1]
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    ######################################################
    # Write your own code here
    centers = np.zeros(shape=(n_clusters, 3), dtype=np.float32)
    labels = np.zeros(shape=(len(points),), dtype=int)

    best_inertia = np.inf
    best_centers = np.zeros(shape=(n_clusters, 3), dtype=np.float32)
    best_labels = np.zeros(shape=(len(points),), dtype=int)

    for i in range(n_iterations):

        # Init centers
        if centers_in is not None:
            centers = centers_in.copy()
        else:
            # Init random - Forgy (without replacement)
            sample_indices = np.random.choice(len(points), n_clusters, replace=False)
            centers = points[sample_indices]

        # Initialize previous labels
        labels_old = np.full(len(points), -1, dtype=int)

        for j in range(max_singlerun_iterations):

            # Calculate squared Euclidean distances
            distances = distance.cdist(points, centers, metric='sqeuclidean')

            # Assign each point to the nearest cluster center
            labels = np.argmin(distances, axis=1)

            # Discard empty clusters and remap labels
            valid_centers, labels = np.unique(labels, return_inverse=True)

            # Recalculate cluster centers
            centers = np.array([points[labels == k].mean(axis=0) for k in range(len(valid_centers))])

            # Check for convergence
            if np.array_equal(labels, labels_old):
                break

            labels_old = labels.copy()

        # Calculate inertia using updated centers
        inertia = np.sum((points - centers[labels]) ** 2)

        # Update best result
        if inertia < best_inertia:
            best_inertia = inertia
            best_centers = centers.copy()
            best_labels = labels.copy()

    return best_centers, best_labels



def iterative_kmeans(points: np.ndarray,
                     max_n_clusters: int,
                     n_iterations: int,
                     max_singlerun_iterations: int) -> Tuple[np.ndarray, np.ndarray]:
    """ Applies the k-means algorithm multiple times and returns the best result in terms of silhouette score.

    This algorithm runs the k-means algorithm for all number of clusters until max_n_clusters. The silhouette score is
    calculated for each solution. The clusters with the highest silhouette score are returned.

    :param points: The (down-sampled) points of the pointcloud that should be clustered
    :type points: np.ndarray with shape=(n_points, 3)

    :param max_n_clusters: The maximum number of clusters that is tested.
    :type max_n_clusters: int

    :param n_iterations: Number of time each k-means algorithm will be run with different centroid seeds.
        The final results will be the best output of n_iterations consecutive runs in terms of inertia.
    :type n_iterations: int

    :param max_singlerun_iterations: Maximum number of iterations of each k-means algorithm for a single run.
    :type max_singlerun_iterations: int

    :return: (best_centers, best_labels)
        best_centers: Array with the centers of the calculated clusters (shape = (n_clusters, 3) and dtype=np.float32)
        best_labels: Array with a different label for each cluster for each point (shape = (n_points),) and dtype=int)
            The label i corresponds with the center in best_centers[i] and therefore are in the range [0, n_clusters-1]
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    ######################################################
    # Write your own code here
    best_centers = np.zeros(shape=(max_n_clusters, 3), dtype=np.float32)
    best_labels = np.zeros(shape=(len(points),), dtype=int)
    best_score = -np.inf

    for k in range(2, max_n_clusters + 1):

        # Run k-means with k clusters
        centers, labels = kmeans(points, k, n_iterations, max_singlerun_iterations)

        # Skip results with less than two remaining clusters
        if len(centers) < 2:
            continue

        # Calculate silhouette score
        score = silhouette_score(points, centers, labels)

        # Update best result
        if score > best_score:
            best_score = score
            best_centers = centers.copy()
            best_labels = labels.copy()

    if best_score == -np.inf:
        raise ValueError("No valid clustering found.")

    return best_centers, best_labels


def gmeans(points: np.ndarray,
           tolerance: float,
           max_singlerun_iterations: int) -> Tuple[np.ndarray, np.ndarray]:
    """ Find clusters in the provided data coming from a pointcloud using the g-means algorithm.

    The algorithm was proposed by Hamerly, Greg, and Charles Elkan. "Learning the k in k-means." Advances in neural
    information processing systems 16 (2003).

    :param points: The (down-sampled) points of the pointcloud to be clustered
    :type points: np.ndarray with shape=(n_points, 3)
    :param tolerance: Factor applied to the largest Anderson-Darling critical value. A larger value makes it easier to retain the parent cluster.
    :type tolerance: float
    :param max_singlerun_iterations: Maximum number of iterations of the k-means algorithm for a single run.
    :type max_singlerun_iterations: int

    :return: (best_centers, best_labels)
        best_centers: Array with the centers of the calculated clusters (shape = (n_clusters, 3) and dtype=np.float32)
        best_labels: Array with a different label for each cluster for each point (shape = (n_points,) and dtype=int)
            The label i corresponds with the center in best_centers[i] and therefore are in the range [0, n_clusters-1]
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    ######################################################
    # Write your own code here
    labels = np.zeros(shape=(len(points),), dtype=int)

    # First center
    centers = np.array([points.mean(axis=0)], dtype=np.float32)

    # Step 2-8
    k = 1

    while True:

        centers, labels = kmeans(points, n_clusters=k, n_iterations=1, max_singlerun_iterations=max_singlerun_iterations, centers_in=centers)

        new_centers = []
        split_occurred = False

        # Init children clusters
        for cluster in np.unique(labels):

            points_in = points[labels == cluster]

            # Skip clusters with too few points
            if len(points_in) < 3:
                new_centers.append(centers[cluster])
                continue

            # Eigenvector and eigenvalue of cluster
            cov = np.cov(points_in, rowvar=False)
            eigenvalues, eigenvectors = np.linalg.eigh(cov)

            idx = np.argmax(eigenvalues)
            lam = eigenvalues[idx]
            s = eigenvectors[:, idx]

            # Skip clusters without spatial variance
            if lam <= 0:
                new_centers.append(centers[cluster])
                continue

            # Initialize child centers
            c_1 = centers[cluster] + s * np.sqrt(2 * lam / np.pi)
            c_2 = centers[cluster] - s * np.sqrt(2 * lam / np.pi)

            # Run local k-means with two child centers
            centers_child, labels_child = kmeans(points_in, n_clusters=2, n_iterations=1, max_singlerun_iterations=max_singlerun_iterations, centers_in=np.array([c_1, c_2]))

            # Check if both child clusters survived
            if len(centers_child) < 2:
                new_centers.append(centers[cluster])
                continue

            # Project points onto the vector between child centers
            v = centers_child[0] - centers_child[1]

            if np.linalg.norm(v) == 0:
                new_centers.append(centers[cluster])
                continue

            x_projected = np.dot(points_in, v) / np.linalg.norm(v) ** 2

            # Skip projections without variance
            if np.std(x_projected) == 0:
                new_centers.append(centers[cluster])
                continue

            # Perform the Anderson-Darling test for normality with the projected points
            estimation, critical, _ = anderson(x_projected)

            if estimation <= critical[-1] * tolerance:
                # Keep parent center
                new_centers.append(centers[cluster])
            else:
                # Replace parent center with updated child centers
                new_centers.extend(centers_child)
                split_occurred = True

        # Check for convergence
        if not split_occurred:
            break

        # Update centers and number of clusters
        centers = np.array(new_centers, dtype=np.float32)
        k = len(centers)

    return centers.astype(np.float32), labels


def dbscan(points: np.ndarray,
           eps: float = 0.05,
           min_samples: int = 10) -> np.ndarray:
    """ Find clusters in the provided data coming from a pointcloud using the DBSCAN algorithm.

    The algorithm was proposed in Ester, Martin, et al. "A density-based algorithm for discovering clusters in large
    spatial databases with noise." kdd. Vol. 96. No. 34. 1996.

    :param points: The (down-sampled) points of the pointcloud to be clustered
    :type points: np.ndarray with shape=(n_points, 3)

    :param eps: The maximum distance between two samples for one to be considered as in the neighborhood of the other.
    :type eps: float

    :param min_samples: Minimum number of points in a core point's neighborhood, including the point itself.
    :type min_samples: int

    :return: Labels array with a different label for each cluster for each point (shape = (n_points,) and dtype=int)
            The label -1 is assigned to points that are considered to be noise.
    :rtype: np.ndarray
    """
    ######################################################
    # Write your own code here
    labels = np.zeros(shape=(len(points),), dtype=int)
    new_label = 0

    # Helper function to retrieve neighborhood
    def get_neighborhood(i):
        distances = np.linalg.norm(points - points[i], axis=1)
        return np.where(distances <= eps)[0]

    for i, point in enumerate(points):

        # Skip already visited points
        if labels[i] != 0:
            continue

        # Retrieve all points in an epsilon-neighborhood
        neighborhood = get_neighborhood(i)

        # Mark noise points
        if len(neighborhood) < min_samples:
            labels[i] = -1
            continue

        # Start a new cluster
        new_label += 1
        labels[i] = new_label

        # Initialize points for cluster expansion
        neighbors = list(neighborhood)

        # Iteratively expand the cluster
        for p in neighbors:

            # Previously marked noise can become a border point
            if labels[p] == -1:
                labels[p] = new_label
                continue

            # Skip already visited points
            if labels[p] != 0:
                continue

            # Assign point to current cluster
            labels[p] = new_label

            # Retrieve neighborhood of current point
            neighborhood_p = get_neighborhood(p)

            # Expand cluster only if p is a core point
            if len(neighborhood_p) >= min_samples:
                neighbors.extend(neighborhood_p)

    # Convert cluster labels to start at zero, keep noise at -1
    labels[labels > 0] -= 1

    return labels
