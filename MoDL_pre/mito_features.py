"""
mito_core.py
Shared, extracted logic for per-image mitochondrial morphology analysis.
"""

import os
import numpy as np
import pandas as pd
import cv2
from scipy.ndimage import morphology
from skimage import io as skio
from skimage import measure
from skimage.morphology import thin, convex_hull_image
from skimage.measure import regionprops
from scipy.stats import kurtosis, skew

MIN_MITO_AREA_PX = 16

IMAGE_EXTENSIONS = ('.jpg', '.png', '.tif', '.tiff')

DEFAULT_IMAGE_SUMMARY_FILENAME = "Distinct image test.csv"
DEFAULT_MITO_RAW_FILENAME = "Distinct mitochondria test.tsv"

CELL_SUMMARY_COLUMNS = [
    'cell_name', 'cell_mean_mito_area_(pixels_squared)',
    'cell_median_mito_area_(pixels_squared)',
    'cell_std_mito_area_(pixels_squared)', 'cell_mean_mito_eccentricity',
    'cell_median_mito_eccentricity', 'cell_std_mito_eccentricity',
    'cell_mean_mito_equi_diameter_(pixels)', 'cell_median_mito_equi_diameter_(pixels)',
    'cell_std_mito_equi_diameter_(pixels)', 'cell_mean_mito_euler_number',
    'cell_std_mito_euler_number',
    'cell_mean_mito_extent',
    'cell_median_mito_extent', 'cell_std_mito_extent',
    'cell_mean_mito_major_axis_(pixels)',
    'cell_median_mito_major_axis_(pixels)', 'cell_std_mito_major_axis_(pixels)',
    'cell_mean_mito_minor_axis_(pixels)',
    'cell_median_mito_minor_axis_(pixels)', 'cell_std_mito_minor_axis_(pixels)',
    'cell_mean_mito_orientation_(degrees)',
    'cell_median_mito_orientation_(degrees)', 'cell_std_mito_orientation_(degrees)',
    'cell_mean_mito_perimeter_(pixels)',
    'cell_median_mito_perimeter_(pixels)', 'cell_std_mito_perimeter_(pixels)',
    'cell_mean_mito_solidity',
    'cell_median_mito_solidity', 'cell_std_mito_solidity',
    'cell_mean_mito_centroid_x_(pixels)',
    'cell_median_mito_centroid_x_(pixels)', 'cell_std_mito_centroid_x_(pixels)',
    'cell_mean_mito_centroid_y_(pixels)',
    'cell_median_mito_centroid_y_(pixels)', 'cell_std_mito_centroid_y_(pixels)',
    'cell_mean_mito_distance_(pixels)',
    'cell_median_mito_distance_(pixels)', 'cell_std_mito_distance_(pixels)',
    'cell_mean_mito_weighted_cent_x_(pixels)',
    'cell_median_mito_weighted_cent_x_(pixels)',
    'cell_std_mito_weighted_cent_x_(pixels)',
    'cell_mean_mito_weighted_cent_y_(pixels)',
    'cell_median_mito_weighted_cent_y_(pixels)',
    'cell_std_mito_weighted_cent_y_(pixels)',
    'cell_mean_mito_weighted_distance_(pixels)',
    'cell_median_mito_weighted_distance_(pixels)',
    'cell_std_mito_weighted_distance_(pixels)',
    'cell_mean_mito_form_factor', 'cell_median_mito_form_factor',
    'cell_std_mito_form_factor', 'cell_mean_mito_roundness',
    'cell_median_mito_roundness',
    'cell_std_mito_roundness', 'cell_mean_mito_branch_count',
    'cell_std_mito_branch_count', 'cell_mean_mito_mean_branch_length_(pixels)',
    'cell_median_mito_mean_branch_length_(pixels)',
    'cell_std_mito_mean_branch_length_(pixels)',
    'cell_mean_mito_total_branch_length_(pixels)',
    'cell_median_mito_total_branch_length_(pixels)',
    'cell_std_mito_total_branch_length_(pixels)',
    'cell_mean_mito_median_branch_length_(pixels)',
    'cell_median_mito_median_branch_length_(pixels)',
    'cell_std_mito_median_branch_length_(pixels)',
    'cell_mean_mito_std_branch_length_(pixels)',
    'cell_std_mito_std_branch_length_(degrees)',
    'cell_mean_mito_mean_branch_angle_(degrees)',
    'cell_median_mito_mean_branch_angle_(degrees)',
    'cell_std_mito_mean_branch_angle_(degrees)',
    'cell_mean_mito_median_branch_angle_(degrees)',
    'cell_median_mito_median_branch_angle_(degrees)',
    'cell_std_mito_median_branch_angle_(degrees)',
    'cell_mean_mito_std_branch_angle_(degrees)',
    'cell_std_mito_std_branch_angle_(degrees)',
    'cell_mean_mito_total_density_(pixels)', 'cell_median_mito_total_density_(pixels)',
    'cell_std_mito_total_density', 'cell_mean_mito_average_density_(pixels)',
    'cell_median_mito_average_density_(pixels)',
    'cell_std_mito_average_density_(pixels)',
    'cell_mean_mito_median_density_(pixels)', 'cell_median_mito_median_density',
    'cell_std_mito_median_density_(pixels)', 'cell_kurtosis_x',
    'cell_weighted_kurtosis_x',
    'cell_kurtosis_y', 'cell_weighted_kurtosis_y', 'cell_kurtosis_squared',
    'cell_weighted_kurtosis_squared', 'cell_skewness_x', 'cell_weighted_skewness_x',
    'cell_skewness_y', 'cell_weighted_skewness_y', 'cell_skewness_squared',
    'cell_weighted_skewness_squared', 'cell_network_orientation_(degrees)',
    'cell_network_major_axis_(pixels)',
    'cell_network_minor_axis_(pixels)', 'cell_network_eccentricity',
    'cell_network_effective_extent', 'cell_network_effective_solidity',
    'cell_network_fractal_dimension',
]

# Long-format per-mitochondrion schema, shared by both scripts as of this
# revision. `mito_centroid_x`/`_y` here are the *scaled* coordinates
# (== the unscaled row/col pixel values whenever scale == 1, as in both
# current call sites); row_px/col_px are kept explicitly for clarity and
# for any consumer that wants the unscaled pixel location.
MITO_RAW_COLUMNS = [
    'cell_name', 'resize_factor', 'mito_id', 'mito_area', 'mito_eccentricity',
    'mito_equi_diameter', 'mito_euler_number', 'mito_extent', 'mito_major_axis',
    'mito_minor_axis', 'mito_orientation', 'mito_perimeter', 'mito_solidity',
    'mito_centroid_row_px', 'mito_centroid_col_px', 'mito_centroid_x', 'mito_centroid_y',
    'mito_distance', 'mito_weighted_cent_x', 'mito_weighted_cent_y', 'mito_weighted_distance',
    'mito_form_factor', 'mito_roundness', 'mito_branch_count', 'mito_total_branch_length',
    'mito_mean_branch_length', 'mito_median_branch_length', 'mito_std_branch_length',
    'mito_mean_branch_angle', 'mito_median_branch_angle', 'mito_std_branch_angle',
    'mito_total_density', 'mito_average_density', 'mito_median_density',
]

_VALID_INTERSECTION_PATTERNS = [
    [0, 1, 0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 1, 0, 0, 1], [1, 0, 0, 1, 0, 1, 0, 0],
    [0, 1, 0, 0, 1, 0, 1, 0], [0, 0, 1, 0, 0, 1, 0, 1], [1, 0, 0, 1, 0, 0, 1, 0],
    [0, 1, 0, 0, 1, 0, 0, 1], [1, 0, 1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 0, 1, 0, 1],
    [0, 1, 0, 1, 0, 0, 0, 1], [0, 1, 0, 1, 0, 1, 0, 0], [0, 0, 0, 1, 0, 1, 0, 1],
    [1, 0, 1, 0, 0, 0, 1, 0], [1, 0, 1, 0, 1, 0, 0, 0], [0, 0, 1, 0, 1, 0, 1, 0],
    [1, 0, 0, 0, 1, 0, 1, 0], [1, 0, 0, 1, 1, 1, 0, 0], [0, 0, 1, 0, 0, 1, 1, 1],
    [1, 1, 0, 0, 1, 0, 0, 1], [0, 1, 1, 1, 0, 0, 1, 0], [1, 0, 1, 1, 0, 0, 1, 0],
    [1, 0, 1, 0, 0, 1, 1, 0], [1, 0, 1, 1, 0, 1, 1, 0], [0, 1, 1, 0, 1, 0, 1, 1],
    [1, 1, 0, 1, 1, 0, 1, 0], [1, 1, 0, 0, 1, 0, 1, 0], [0, 1, 1, 0, 1, 0, 1, 0],
    [0, 0, 1, 0, 1, 0, 1, 1], [1, 0, 0, 1, 1, 0, 1, 0], [1, 0, 1, 0, 1, 1, 0, 1],
    [1, 0, 1, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 0, 0, 1], [0, 1, 0, 0, 1, 0, 1, 1],
    [0, 1, 1, 0, 1, 0, 0, 1], [1, 1, 0, 1, 0, 0, 1, 0], [0, 1, 0, 1, 1, 0, 1, 0],
    [0, 0, 1, 0, 1, 1, 0, 1], [1, 0, 1, 0, 0, 1, 0, 1], [1, 0, 0, 1, 0, 1, 1, 0],
    [1, 0, 1, 1, 0, 1, 0, 0],
]


def load_and_skeletonize_image(file_path):
    image = skio.imread(file_path)
    binary_image = image > 0
    skeleton = morphology.skeletonize(binary_image)
    return skeleton


def eight_neighbors(x, y, image):
    return [image[x, y - 1], image[x - 1, y - 1], image[x - 1, y], image[x - 1, y + 1],
            image[x, y + 1], image[x + 1, y + 1], image[x + 1, y], image[x + 1, y - 1]]


def getSkeletonIntersection(skeleton):
    image = skeleton.copy()
    image = image / 255
    intersections = []
    for x in range(1, len(image) - 1):
        for y in range(1, len(image[x]) - 1):
            if image[x][y] == 1:
                neighbours = eight_neighbors(x, y, image)
                if neighbours in _VALID_INTERSECTION_PATTERNS:
                    intersections.append((y, x))

    for point1 in intersections:
        for point2 in intersections:
            if (((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2) < 10 ** 2) and (point1 != point2):
                intersections.remove(point2)

    return list(set(intersections))


def _branch_metrics_for_object(label_mask):
    try:
        skel = thin(label_mask)
        skel = 255 * skel
        branch_points = getSkeletonIntersection(skel)

        bp = np.zeros(shape=(label_mask.shape[0], label_mask.shape[1]), dtype=np.uint8)
        for yi, xi in branch_points:
            bp[xi, yi] = 255

        kernel_bp = np.ones((3, 3), np.uint8)
        dilated_bp = cv2.dilate(bp, kernel_bp, iterations=1)

        branch_length_matrix = skel - dilated_bp
        branch_matrix = branch_length_matrix > 0

        branch_labels = measure.label(np.array(branch_matrix), connectivity=2)
        number_branches = branch_labels.max()
        branch_props = regionprops(branch_labels)

        dist_transform = cv2.distanceTransform(label_mask, cv2.DIST_L2, 5)

        branch_length = [(p.area + 4) for p in branch_props]
        branch_angle = [p.orientation for p in branch_props]

        if len(branch_length) == 1:
            branch_length[0] = None  # filled in by caller with major_axis_length

        branch_angle = np.multiply(branch_angle, (180 / np.pi))

        return dict(
            number_branches=number_branches,
            branch_length=branch_length,
            branch_angle=branch_angle,
            dist_transform=dist_transform,
            ok=True,
        )
    except Exception:
        return dict(number_branches=0, branch_length=[], branch_angle=[],
                    dist_transform=None, ok=False)


def analyze_single_image(file_path, scale=1, min_mito_area=MIN_MITO_AREA_PX):
    img = cv2.imread(file_path)
    img = img[:, :, 0]

    mito_labels = measure.label(np.array(img), connectivity=2)
    mito_props = regionprops(mito_labels)

    mito_area, mito_eccentricity, mito_equi_diameter, mito_euler_number = [], [], [], []
    mito_extent, mito_major_axis, mito_minor_axis, mito_orientation = [], [], [], []
    mito_perimeter, mito_solidity = [], []
    mito_centroid_row_px, mito_centroid_col_px = [], []
    mito_branch_count, mito_total_branch_length = [], []
    mito_mean_branch_length, mito_median_branch_length, mito_std_branch_length = [], [], []
    mito_mean_branch_angle, mito_median_branch_angle, mito_std_branch_angle = [], [], []
    mito_total_density, mito_average_density, mito_median_density = [], [], []

    for prop in mito_props:
        if prop.area <= min_mito_area:
            continue

        mito_area.append(prop.area)
        mito_eccentricity.append(prop.eccentricity)
        mito_equi_diameter.append(prop.equivalent_diameter)
        mito_euler_number.append(prop.euler_number)
        mito_extent.append(prop.extent)
        mito_major_axis.append(prop.major_axis_length)
        mito_minor_axis.append(prop.minor_axis_length)
        mito_orientation.append(prop.orientation)
        mito_perimeter.append(prop.perimeter)
        mito_solidity.append(prop.solidity)
        mito_centroid_row_px.append(prop.centroid[0])
        mito_centroid_col_px.append(prop.centroid[1])

        if prop.label == 0:
            continue

        minr, minc, maxr, maxc = prop.bbox
        pad = 1
        minr = max(minr - pad, 0)
        minc = max(minc - pad, 0)
        maxr = min(maxr + pad, img.shape[0])
        maxc = min(maxc + pad, img.shape[1])
        label_mask = np.zeros((maxr - minr, maxc - minc), dtype="uint8")
        label_mask[mito_labels[minr:maxr, minc:maxc] == prop.label] = 255

        branch = _branch_metrics_for_object(label_mask)
        branch_length = branch['branch_length']
        if len(branch_length) == 1 and branch_length[0] is None:
            branch_length[0] = prop.major_axis_length
        branch_angle = branch['branch_angle']
        dist_transform = branch['dist_transform']

        mito_branch_count.append(branch['number_branches'])
        mito_total_branch_length.append(np.sum(branch_length) if branch_length else 0)
        mito_mean_branch_length.append(np.mean(branch_length) if branch_length else 0)
        mito_median_branch_length.append(np.median(branch_length) if branch_length else 0)
        mito_std_branch_length.append(np.std(branch_length) if branch_length else 0)
        mito_mean_branch_angle.append(np.mean(branch_angle) if len(branch_angle) else 0)
        mito_median_branch_angle.append(np.median(branch_angle) if len(branch_angle) else 0)
        mito_std_branch_angle.append(np.std(branch_angle) if len(branch_angle) else 0)

        if dist_transform is not None:
            positive = dist_transform[dist_transform > 0]
            mito_total_density.append(np.sum(positive))
            mito_average_density.append(np.mean(positive))
            mito_median_density.append(np.median(positive))
        else:
            mito_total_density.append(0)
            mito_average_density.append(0)
            mito_median_density.append(0)

    mito_area = np.multiply(np.power(scale, 2), mito_area)
    mito_equi_diameter = np.multiply(scale, mito_equi_diameter)
    mito_major_axis = np.multiply(scale, mito_major_axis)
    mito_minor_axis = np.multiply(scale, mito_minor_axis)
    mito_perimeter = np.multiply(scale, mito_perimeter)
    mito_centroid_x = np.multiply(scale, mito_centroid_row_px)
    mito_centroid_y = np.multiply(scale, mito_centroid_col_px)

    mito_distance = np.sqrt(np.power(mito_centroid_x, 2) + np.power(mito_centroid_y, 2))
    mito_weighted_cent_x = np.divide(np.multiply(mito_centroid_x, mito_area), np.sum(mito_area))
    mito_weighted_cent_y = np.divide(np.multiply(mito_centroid_y, mito_area), np.sum(mito_area))
    mito_weighted_distance = np.sqrt(np.power(mito_weighted_cent_x, 2) + np.power(mito_weighted_cent_y, 2))
    mito_form_factor = (np.divide(np.power(mito_perimeter, 2), mito_area)) / (4 * np.pi)
    mito_roundness = (4 / np.pi) * np.divide(mito_area, np.power(mito_major_axis, 2))

    mito_total_branch_length = np.multiply(scale, mito_total_branch_length)
    mito_mean_branch_length = np.multiply(scale, mito_mean_branch_length)
    mito_median_branch_length = np.multiply(scale, mito_median_branch_length)
    mito_std_branch_length = np.multiply(scale, mito_std_branch_length)
    mito_total_density = np.multiply(scale, mito_total_density)
    mito_average_density = np.multiply(scale, mito_average_density)
    mito_median_density = np.multiply(scale, mito_median_density)

    per_mito = dict(
        mito_area=mito_area, mito_eccentricity=mito_eccentricity,
        mito_equi_diameter=mito_equi_diameter, mito_euler_number=mito_euler_number,
        mito_extent=mito_extent, mito_major_axis=mito_major_axis,
        mito_minor_axis=mito_minor_axis, mito_orientation=mito_orientation,
        mito_perimeter=mito_perimeter, mito_solidity=mito_solidity,
        mito_centroid_row_px=mito_centroid_row_px, mito_centroid_col_px=mito_centroid_col_px,
        mito_centroid_x=mito_centroid_x, mito_centroid_y=mito_centroid_y,
        mito_distance=mito_distance,
        mito_weighted_cent_x=mito_weighted_cent_x, mito_weighted_cent_y=mito_weighted_cent_y,
        mito_weighted_distance=mito_weighted_distance,
        mito_form_factor=mito_form_factor, mito_roundness=mito_roundness,
        mito_branch_count=mito_branch_count,
        mito_total_branch_length=mito_total_branch_length,
        mito_mean_branch_length=mito_mean_branch_length,
        mito_median_branch_length=mito_median_branch_length,
        mito_std_branch_length=mito_std_branch_length,
        mito_mean_branch_angle=mito_mean_branch_angle,
        mito_median_branch_angle=mito_median_branch_angle,
        mito_std_branch_angle=mito_std_branch_angle,
        mito_total_density=mito_total_density,
        mito_average_density=mito_average_density,
        mito_median_density=mito_median_density,
    )

    def _m(x):
        return np.mean(x)

    def _md(x):
        return np.median(x)

    def _s(x):
        return np.std(x)

    cell = {
        'cell_mean_mito_area_(pixels_squared)': _m(mito_area),
        'cell_median_mito_area_(pixels_squared)': _md(mito_area),
        'cell_std_mito_area_(pixels_squared)': _s(mito_area),
        'cell_mean_mito_eccentricity': _m(mito_eccentricity),
        'cell_median_mito_eccentricity': _md(mito_eccentricity),
        'cell_std_mito_eccentricity': _s(mito_eccentricity),
        'cell_mean_mito_equi_diameter_(pixels)': _m(mito_equi_diameter),
        'cell_median_mito_equi_diameter_(pixels)': _md(mito_equi_diameter),
        'cell_std_mito_equi_diameter_(pixels)': _s(mito_equi_diameter),
        'cell_mean_mito_euler_number': _m(mito_euler_number),
        'cell_std_mito_euler_number': _s(mito_euler_number),
        'cell_mean_mito_extent': _m(mito_extent),
        'cell_median_mito_extent': _md(mito_extent),
        'cell_std_mito_extent': _s(mito_extent),
        'cell_mean_mito_major_axis_(pixels)': _m(mito_major_axis),
        'cell_median_mito_major_axis_(pixels)': _md(mito_major_axis),
        'cell_std_mito_major_axis_(pixels)': _s(mito_major_axis),
        'cell_mean_mito_minor_axis_(pixels)': _m(mito_minor_axis),
        'cell_median_mito_minor_axis_(pixels)': _md(mito_minor_axis),
        'cell_std_mito_minor_axis_(pixels)': _s(mito_minor_axis),
        'cell_mean_mito_orientation_(degrees)': _m(mito_orientation),
        'cell_median_mito_orientation_(degrees)': _md(mito_orientation),
        'cell_std_mito_orientation_(degrees)': _s(mito_orientation),
        'cell_mean_mito_perimeter_(pixels)': _m(mito_perimeter),
        'cell_median_mito_perimeter_(pixels)': _md(mito_perimeter),
        'cell_std_mito_perimeter_(pixels)': _s(mito_perimeter),
        'cell_mean_mito_solidity': _m(mito_solidity),
        'cell_median_mito_solidity': _md(mito_solidity),
        'cell_std_mito_solidity': _s(mito_solidity),
        'cell_mean_mito_centroid_x_(pixels)': _m(mito_centroid_x),
        'cell_median_mito_centroid_x_(pixels)': _md(mito_centroid_x),
        'cell_std_mito_centroid_x_(pixels)': _s(mito_centroid_x),
        'cell_mean_mito_centroid_y_(pixels)': _m(mito_centroid_y),
        'cell_median_mito_centroid_y_(pixels)': _md(mito_centroid_y),
        'cell_std_mito_centroid_y_(pixels)': _s(mito_centroid_y),
        'cell_mean_mito_distance_(pixels)': _m(mito_distance),
        'cell_median_mito_distance_(pixels)': _md(mito_distance),
        'cell_std_mito_distance_(pixels)': _s(mito_distance),
        'cell_mean_mito_weighted_cent_x_(pixels)': _m(mito_weighted_cent_x),
        'cell_median_mito_weighted_cent_x_(pixels)': _md(mito_weighted_cent_x),
        'cell_std_mito_weighted_cent_x_(pixels)': _s(mito_weighted_cent_x),
        'cell_mean_mito_weighted_cent_y_(pixels)': _m(mito_weighted_cent_y),
        'cell_median_mito_weighted_cent_y_(pixels)': _md(mito_weighted_cent_y),
        'cell_std_mito_weighted_cent_y_(pixels)': _s(mito_weighted_cent_y),
        'cell_mean_mito_weighted_distance_(pixels)': _m(mito_weighted_distance),
        'cell_median_mito_weighted_distance_(pixels)': _md(mito_weighted_distance),
        'cell_std_mito_weighted_distance_(pixels)': _s(mito_weighted_distance),
        'cell_mean_mito_form_factor': _m(mito_form_factor),
        'cell_median_mito_form_factor': _md(mito_form_factor),
        'cell_std_mito_form_factor': _s(mito_form_factor),
        'cell_mean_mito_roundness': _m(mito_roundness),
        'cell_median_mito_roundness': _md(mito_roundness),
        'cell_std_mito_roundness': _s(mito_roundness),
        'cell_mean_mito_branch_count': _m(mito_branch_count),
        'cell_std_mito_branch_count': _s(mito_branch_count),
        'cell_mean_mito_mean_branch_length_(pixels)': _m(mito_mean_branch_length),
        'cell_median_mito_mean_branch_length_(pixels)': _md(mito_mean_branch_length),
        'cell_std_mito_mean_branch_length_(pixels)': _s(mito_mean_branch_length),
        'cell_mean_mito_total_branch_length_(pixels)': _m(mito_total_branch_length),
        'cell_median_mito_total_branch_length_(pixels)': _md(mito_total_branch_length),
        'cell_std_mito_total_branch_length_(pixels)': _s(mito_total_branch_length),
        'cell_mean_mito_median_branch_length_(pixels)': _m(mito_median_branch_length),
        'cell_median_mito_median_branch_length_(pixels)': _md(mito_median_branch_length),
        'cell_std_mito_median_branch_length_(pixels)': _s(mito_median_branch_length),
        'cell_mean_mito_std_branch_length_(pixels)': _m(mito_std_branch_length),
        'cell_std_mito_std_branch_length_(degrees)': _s(mito_std_branch_length),
        'cell_mean_mito_mean_branch_angle_(degrees)': _m(mito_mean_branch_angle),
        'cell_median_mito_mean_branch_angle_(degrees)': _md(mito_mean_branch_angle),
        'cell_std_mito_mean_branch_angle_(degrees)': _s(mito_mean_branch_angle),
        'cell_mean_mito_median_branch_angle_(degrees)': _m(mito_median_branch_angle),
        'cell_median_mito_median_branch_angle_(degrees)': _md(mito_median_branch_angle),
        'cell_std_mito_median_branch_angle_(degrees)': _s(mito_median_branch_angle),
        'cell_mean_mito_std_branch_angle_(degrees)': _m(mito_std_branch_angle),
        'cell_std_mito_std_branch_angle_(degrees)': _s(mito_std_branch_angle),
        'cell_mean_mito_total_density_(pixels)': _m(mito_total_density),
        'cell_median_mito_total_density_(pixels)': _md(mito_total_density),
        'cell_std_mito_total_density': _s(mito_total_density),
        'cell_mean_mito_average_density_(pixels)': _m(mito_average_density),
        'cell_median_mito_average_density_(pixels)': _md(mito_average_density),
        'cell_std_mito_average_density_(pixels)': _s(mito_average_density),
        'cell_mean_mito_median_density_(pixels)': _m(mito_median_density),
        'cell_median_mito_median_density': _md(mito_median_density),
        'cell_std_mito_median_density_(pixels)': _s(mito_median_density),
    }

    cell['cell_kurtosis_x'] = kurtosis(mito_centroid_x)
    cell['cell_weighted_kurtosis_x'] = kurtosis(mito_weighted_cent_x)
    cell['cell_kurtosis_y'] = kurtosis(mito_centroid_y)
    cell['cell_weighted_kurtosis_y'] = kurtosis(mito_weighted_cent_y)
    cell['cell_kurtosis_squared'] = cell['cell_kurtosis_x'] ** 2 + cell['cell_kurtosis_y'] ** 2
    cell['cell_weighted_kurtosis_squared'] = (cell['cell_weighted_kurtosis_x'] ** 2
                                               + cell['cell_weighted_kurtosis_y'] ** 2)
    cell['cell_skewness_x'] = skew(mito_centroid_x)
    cell['cell_weighted_skewness_x'] = skew(mito_weighted_cent_x)
    cell['cell_skewness_y'] = skew(mito_centroid_y)
    cell['cell_weighted_skewness_y'] = skew(mito_weighted_cent_y)
    cell['cell_skewness_squared'] = cell['cell_skewness_x'] ** 2 + cell['cell_skewness_y'] ** 2
    cell['cell_weighted_skewness_squared'] = (cell['cell_weighted_skewness_x'] ** 2
                                               + cell['cell_weighted_skewness_y'] ** 2)

    chull = convex_hull_image(img)
    cell_labels = measure.label(np.array(chull), connectivity=2)
    cell_props = regionprops(cell_labels)[0]

    cell['cell_network_orientation_(degrees)'] = cell_props.orientation * 180 / np.pi
    cell['cell_network_major_axis_(pixels)'] = np.multiply(scale, cell_props.major_axis_length)
    cell['cell_network_minor_axis_(pixels)'] = np.multiply(scale, cell_props.minor_axis_length)
    cell['cell_network_eccentricity'] = cell_props.eccentricity

    cell_scaled_area = np.multiply(np.power(scale, 2), cell_props.area)
    cell['cell_network_effective_extent'] = (np.sum(mito_area) / cell_scaled_area) * cell_props.extent
    cell['cell_network_effective_solidity'] = np.sum(mito_area) / cell_scaled_area

    pixels = np.argwhere(img > 0)
    Lx, Ly = img.shape[1], img.shape[0]
    scales = np.logspace(0.01, 1, num=10, endpoint=False, base=2)
    Ns = []
    for scale1 in scales:
        H, _ = np.histogramdd(pixels, bins=(np.arange(0, Lx, scale1), np.arange(0, Ly, scale1)))
        Ns.append(np.sum(H > 0))
    coeffs = np.polyfit(np.log(scales), np.log(Ns), 1)
    cell['cell_network_fractal_dimension'] = -coeffs[0]

    cell['cell_name'] = os.path.basename(file_path)

    return {'per_mito': per_mito, 'cell': cell}


def iter_image_files(directory_path):
    for file in os.listdir(directory_path):
        if file.lower().endswith(IMAGE_EXTENSIONS):
            yield file, os.path.join(directory_path, file)


def _per_mito_long_frame(file, resize_factor, per_mito):
    n = len(per_mito['mito_area'])
    return pd.DataFrame({
        'cell_name': [file] * n,
        'resize_factor': [resize_factor] * n,
        'mito_id': range(n),
        'mito_area': per_mito['mito_area'],
        'mito_eccentricity': per_mito['mito_eccentricity'],
        'mito_equi_diameter': per_mito['mito_equi_diameter'],
        'mito_euler_number': per_mito['mito_euler_number'],
        'mito_extent': per_mito['mito_extent'],
        'mito_major_axis': per_mito['mito_major_axis'],
        'mito_minor_axis': per_mito['mito_minor_axis'],
        'mito_orientation': per_mito['mito_orientation'],
        'mito_perimeter': per_mito['mito_perimeter'],
        'mito_solidity': per_mito['mito_solidity'],
        'mito_centroid_row_px': per_mito['mito_centroid_row_px'],
        'mito_centroid_col_px': per_mito['mito_centroid_col_px'],
        'mito_centroid_x': per_mito['mito_centroid_x'],
        'mito_centroid_y': per_mito['mito_centroid_y'],
        'mito_distance': per_mito['mito_distance'],
        'mito_weighted_cent_x': per_mito['mito_weighted_cent_x'],
        'mito_weighted_cent_y': per_mito['mito_weighted_cent_y'],
        'mito_weighted_distance': per_mito['mito_weighted_distance'],
        'mito_form_factor': per_mito['mito_form_factor'],
        'mito_roundness': per_mito['mito_roundness'],
        'mito_branch_count': per_mito['mito_branch_count'],
        'mito_total_branch_length': per_mito['mito_total_branch_length'],
        'mito_mean_branch_length': per_mito['mito_mean_branch_length'],
        'mito_median_branch_length': per_mito['mito_median_branch_length'],
        'mito_std_branch_length': per_mito['mito_std_branch_length'],
        'mito_mean_branch_angle': per_mito['mito_mean_branch_angle'],
        'mito_median_branch_angle': per_mito['mito_median_branch_angle'],
        'mito_std_branch_angle': per_mito['mito_std_branch_angle'],
        'mito_total_density': per_mito['mito_total_density'],
        'mito_average_density': per_mito['mito_average_density'],
        'mito_median_density': per_mito['mito_median_density'],
    }, columns=MITO_RAW_COLUMNS)


def assemble_measurement_dataframes(input_directory, scale=1):
    files = list(iter_image_files(input_directory))
    total_file_count = len(files)

    cell_rows = []
    raw_frames = []

    for idx, (file, file_path) in enumerate(files, start=1):
        print("Test", file, f'Test [{np.round(100 * (idx / total_file_count), 2)}%]')
        try:
            result = analyze_single_image(file_path, scale=scale)
            cell_rows.append(result['cell'])
            raw_frames.append(_per_mito_long_frame(file, scale, result['per_mito']))
        except Exception:
            print("Cann't test {0}".format(file))

    database = pd.DataFrame(cell_rows, columns=CELL_SUMMARY_COLUMNS)
    database_raw = (pd.concat(raw_frames, ignore_index=True)
                     if raw_frames else pd.DataFrame(columns=MITO_RAW_COLUMNS))
    return database, database_raw


def write_measurement_outputs(output_directory, database, database_raw,
                               image_filename=DEFAULT_IMAGE_SUMMARY_FILENAME,
                               mito_filename=DEFAULT_MITO_RAW_FILENAME):
    os.makedirs(output_directory, exist_ok=True)
    database.to_csv(os.path.join(output_directory, image_filename), sep=',', index=False)
    database_raw.to_csv(os.path.join(output_directory, mito_filename), sep='\t', index=False)


def run_measurement(input_directory, output_directory=None, scale=1):
    """End-to-end: analyze every image in `input_directory` and write the
    resulting cell-level and per-mitochondrion tables to `output_directory`.
    Returns (database, database_raw) for callers that want the in-memory tables.
    """
    if output_directory is None:
        output_directory = input_directory
    database, database_raw = assemble_measurement_dataframes(input_directory, scale=scale)
    write_measurement_outputs(output_directory, database, database_raw)
    print('Test has been completed')
    return database, database_raw

