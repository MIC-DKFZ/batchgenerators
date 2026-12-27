# Copyright 2021 Division of Medical Image Computing, German Cancer Research Center (DKFZ)
# and Applied Computer Vision Lab, Helmholtz Imaging Platform
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from builtins import range

import numpy as np
from scipy.ndimage import map_coordinates
from batchgenerators.augmentations.utils import create_zero_centered_coordinate_mesh, elastic_deform_coordinates, \
    interpolate_img, \
    rotate_coords_2d, rotate_coords_3d, scale_coords, resize_segmentation, resize_multichannel_image, \
    elastic_deform_coordinates_2, \
    get_organ_gradient_field, ignore_anatomy, sample_factor_around_one
from batchgenerators.augmentations.crop_and_pad_augmentations import crop


def augment_rot90(sample_data, sample_seg, num_rot=(1, 2, 3), axes=(0, 1, 2)):
    """

    :param sample_data:
    :param sample_seg:
    :param num_rot: rotate by 90 degrees how often? must be tuple -> nom rot randomly chosen from that tuple
    :param axes: around which axes will the rotation take place? two axes are chosen randomly from axes. Axes that
    sample_data does not have are ignored, so the default also works for 2D data
    :return:
    """
    axes = [i for i in axes if i < sample_data.ndim - 1]
    num_rot = np.random.choice(num_rot)
    axes = np.random.choice(axes, size=2, replace=False)
    axes.sort()
    axes = [i + 1 for i in axes]
    sample_data = np.rot90(sample_data, num_rot, axes)
    if sample_seg is not None:
        sample_seg = np.rot90(sample_seg, num_rot, axes)
    return sample_data, sample_seg


def augment_resize(sample_data, sample_seg, target_size, order=3, order_seg=1, *, seg_tiebreak='nearest'):
    """
    Reshapes data (and seg) to target_size
    :param sample_data: np.ndarray or list/tuple of np.ndarrays, must be (c, x, y(, z))) (if list/tuple then each entry
    must be of this shape!)
    :param target_size: int or list/tuple of int
    :param order: interpolation order for data (see skimage.transform.resize)
    :param order_seg: interpolation order for seg (see skimage.transform.resize)
    :param cval_seg: cval for segmentation (see skimage.transform.resize)
    :param sample_seg: can be None, if not None then it will also be resampled to target_size. Can also be list/tuple of
    np.ndarray (just like data). Must also be (c, x, y(, z))
    :return:
    """
    dimensionality = len(sample_data.shape) - 1
    if not isinstance(target_size, (list, tuple)):
        target_size_here = [target_size] * dimensionality
    else:
        assert len(target_size) == dimensionality, "If you give a tuple/list as target size, make sure it has " \
                                                   "the same dimensionality as data!"
        target_size_here = list(target_size)

    sample_data = resize_multichannel_image(sample_data, target_size_here, order)

    if sample_seg is not None:
        target_seg = np.ones([sample_seg.shape[0]] + target_size_here)
        for c in range(sample_seg.shape[0]):
            target_seg[c] = resize_segmentation(sample_seg[c], target_size_here, order_seg,
                                                seg_tiebreak=seg_tiebreak)
    else:
        target_seg = None

    return sample_data, target_seg


def augment_zoom(sample_data, sample_seg, zoom_factors, order=3, order_seg=1, *, seg_tiebreak='nearest'):
    """
    zooms data (and seg) by factor zoom_factors
    :param sample_data: np.ndarray or list/tuple of np.ndarrays, must be (c, x, y(, z))) (if list/tuple then each entry
    must be of this shape!)
    :param zoom_factors: int or list/tuple of int (multiplication factor for the input size)
    :param order: interpolation order for data (see skimage.transform.resize)
    :param order_seg: interpolation order for seg (see skimage.transform.resize)
    :param cval_seg: cval for segmentation (see skimage.transform.resize)
    :param sample_seg: can be None, if not None then it will also be zoomed by zoom_factors. Can also be list/tuple of
    np.ndarray (just like data). Must also be (c, x, y(, z))
    :return:
    """

    dimensionality = len(sample_data.shape) - 1
    shape = np.array(sample_data.shape[1:])
    if not isinstance(zoom_factors, (list, tuple)):
        zoom_factors_here = np.array([zoom_factors] * dimensionality)
    else:
        assert len(zoom_factors) == dimensionality, "If you give a tuple/list as target size, make sure it has " \
                                                    "the same dimensionality as data!"
        zoom_factors_here = np.array(zoom_factors)
    target_shape_here = list(np.round(shape * zoom_factors_here).astype(int))

    sample_data = resize_multichannel_image(sample_data, target_shape_here, order)

    if sample_seg is not None:
        target_seg = np.ones([sample_seg.shape[0]] + target_shape_here)
        for c in range(sample_seg.shape[0]):
            target_seg[c] = resize_segmentation(sample_seg[c], target_shape_here, order_seg,
                                                seg_tiebreak=seg_tiebreak)
    else:
        target_seg = None

    return sample_data, target_seg


def augment_mirroring(sample_data, sample_seg=None, axes=(0, 1, 2)):
    if (len(sample_data.shape) != 3) and (len(sample_data.shape) != 4):
        raise Exception(
            "Invalid dimension for sample_data and sample_seg. sample_data and sample_seg should be either "
            "[channels, x, y] or [channels, x, y, z]")
    if 0 in axes and np.random.uniform() < 0.5:
        sample_data[:, :] = sample_data[:, ::-1]
        if sample_seg is not None:
            sample_seg[:, :] = sample_seg[:, ::-1]
    if 1 in axes and np.random.uniform() < 0.5:
        sample_data[:, :, :] = sample_data[:, :, ::-1]
        if sample_seg is not None:
            sample_seg[:, :, :] = sample_seg[:, :, ::-1]
    if 2 in axes and len(sample_data.shape) == 4:
        if np.random.uniform() < 0.5:
            sample_data[:, :, :, :] = sample_data[:, :, :, ::-1]
            if sample_seg is not None:
                sample_seg[:, :, :, :] = sample_seg[:, :, :, ::-1]
    return sample_data, sample_seg


def augment_channel_translation(data, const_channel=0, max_shifts=None):
    if max_shifts is None:
        max_shifts = {'z': 2, 'y': 2, 'x': 2}

    shape = data.shape

    trans_channels = [i for i in range(shape[1]) if i != const_channel]
    trans_data = data[:, trans_channels]

    # iterate the batch dimension
    for j in range(shape[0]):

        slice = trans_data[j]

        ixs = {}
        pad = {}

        if len(shape) == 5:
            dims = ['z', 'y', 'x']
        else:
            dims = ['y', 'x']

        # iterate the image dimensions, randomly draw shifts/translations
        for i, v in enumerate(dims):
            rand_shift = np.random.choice(list(range(-max_shifts[v], max_shifts[v] + 1)))

            if rand_shift > 0:
                ixs[v] = {'lo': 0, 'hi': -rand_shift}
                pad[v] = {'lo': rand_shift, 'hi': 0}
            else:
                ixs[v] = {'lo': abs(rand_shift), 'hi': shape[2 + i]}
                pad[v] = {'lo': 0, 'hi': abs(rand_shift)}

        # shift and pad so as to retain the original image shape
        if len(shape) == 5:
            slice = slice[:, ixs['z']['lo']:ixs['z']['hi'], ixs['y']['lo']:ixs['y']['hi'],
                    ixs['x']['lo']:ixs['x']['hi']]
            slice = np.pad(slice, ((0, 0), (pad['z']['lo'], pad['z']['hi']), (pad['y']['lo'], pad['y']['hi']),
                                   (pad['x']['lo'], pad['x']['hi'])),
                           mode='constant', constant_values=(0, 0))
        if len(shape) == 4:
            slice = slice[:, ixs['y']['lo']:ixs['y']['hi'], ixs['x']['lo']:ixs['x']['hi']]
            slice = np.pad(slice, ((0, 0), (pad['y']['lo'], pad['y']['hi']), (pad['x']['lo'], pad['x']['hi'])),
                           mode='constant', constant_values=(0, 0))

        trans_data[j] = slice

    # the constant channel keeps its position
    data_return = data.copy()
    data_return[:, trans_channels] = trans_data
    return data_return


def _border_mode_to_np_pad(border_mode, border_cval, dtype):
    """
    Translates a border mode of scipy.ndimage.map_coordinates into mode and kwargs for np.pad. border_cval is converted
    to dtype the way interpolate_img does it.
    """
    if border_mode in ('constant', 'grid-constant'):
        return 'constant', {'constant_values': np.array(border_cval, dtype=float).astype(dtype)}
    return {'nearest': 'edge', 'reflect': 'symmetric', 'grid-mirror': 'symmetric', 'mirror': 'reflect',
            'wrap': 'wrap', 'grid-wrap': 'wrap'}[border_mode], {}


def _crop_and_pad(data, seg, patch_size, patch_center_dist_from_border, random_crop, border_mode_data, border_cval_data,
                  border_mode_seg, border_cval_seg):
    """
    Crops samples that are not transformed. What lies outside the image is filled as it is for the transformed samples.
    """
    if random_crop:
        margins = [dist - size // 2 for dist, size in zip(patch_center_dist_from_border, patch_size)]
    else:
        margins = 0
    pad_mode, pad_kwargs = _border_mode_to_np_pad(border_mode_data, border_cval_data, data.dtype)
    pad_mode_seg, pad_kwargs_seg = 'constant', {}
    if seg is not None:
        pad_mode_seg, pad_kwargs_seg = _border_mode_to_np_pad(border_mode_seg, border_cval_seg, seg.dtype)
    return crop(data, seg, patch_size, margins, 'random' if random_crop else 'center', pad_mode=pad_mode,
                pad_kwargs=pad_kwargs, pad_mode_seg=pad_mode_seg, pad_kwargs_seg=pad_kwargs_seg)


def augment_spatial(data, seg, patch_size, patch_center_dist_from_border=30,
                    do_elastic_deform=True, alpha=(0., 1000.), sigma=(10., 13.),
                    do_rotation=True, angle_x=(0, 2 * np.pi), angle_y=(0, 2 * np.pi), angle_z=(0, 2 * np.pi),
                    do_scale=True, scale=(0.75, 1.25), border_mode_data='nearest', border_cval_data=0, order_data=3,
                    border_mode_seg='constant', border_cval_seg=0, order_seg=0, random_crop=True, p_el_per_sample=1,
                    p_scale_per_sample=1, p_rot_per_sample=1, independent_scale_for_each_axis=False,
                    p_rot_per_axis: float = 1, p_independent_scale_per_axis: int = 1,
                    *, seg_tiebreak: str = 'nearest'):
    dim = len(patch_size)
    seg_result = None
    if seg is not None:
        if dim == 2:
            seg_result = np.zeros((seg.shape[0], seg.shape[1], patch_size[0], patch_size[1]), dtype=np.float32)
        else:
            seg_result = np.zeros((seg.shape[0], seg.shape[1], patch_size[0], patch_size[1], patch_size[2]),
                                  dtype=np.float32)

    if dim == 2:
        data_result = np.zeros((data.shape[0], data.shape[1], patch_size[0], patch_size[1]), dtype=np.float32)
    else:
        data_result = np.zeros((data.shape[0], data.shape[1], patch_size[0], patch_size[1], patch_size[2]),
                               dtype=np.float32)

    if not isinstance(patch_center_dist_from_border, (list, tuple, np.ndarray)):
        patch_center_dist_from_border = dim * [patch_center_dist_from_border]

    for sample_id in range(data.shape[0]):
        coords = create_zero_centered_coordinate_mesh(patch_size)
        modified_coords = False

        if do_elastic_deform and np.random.uniform() < p_el_per_sample:
            a = np.random.uniform(alpha[0], alpha[1])
            s = np.random.uniform(sigma[0], sigma[1])
            coords = elastic_deform_coordinates(coords, a, s)
            modified_coords = True

        if do_rotation and np.random.uniform() < p_rot_per_sample:

            if np.random.uniform() <= p_rot_per_axis:
                a_x = np.random.uniform(angle_x[0], angle_x[1])
            else:
                a_x = 0

            if dim == 3:
                if np.random.uniform() <= p_rot_per_axis:
                    a_y = np.random.uniform(angle_y[0], angle_y[1])
                else:
                    a_y = 0

                if np.random.uniform() <= p_rot_per_axis:
                    a_z = np.random.uniform(angle_z[0], angle_z[1])
                else:
                    a_z = 0

                coords = rotate_coords_3d(coords, a_x, a_y, a_z)
            else:
                coords = rotate_coords_2d(coords, a_x)
            modified_coords = True

        if do_scale and np.random.uniform() < p_scale_per_sample:
            if independent_scale_for_each_axis and np.random.uniform() < p_independent_scale_per_axis:
                sc = [sample_factor_around_one(scale) for _ in range(dim)]
            else:
                sc = sample_factor_around_one(scale)

            coords = scale_coords(coords, sc)
            modified_coords = True

        # now find a nice center location 
        if modified_coords:
            for d in range(dim):
                if random_crop:
                    ctr = np.random.uniform(patch_center_dist_from_border[d],
                                            data.shape[d + 2] - patch_center_dist_from_border[d])
                else:
                    ctr = data.shape[d + 2] / 2. - 0.5
                coords[d] += ctr
            for channel_id in range(data.shape[1]):
                data_result[sample_id, channel_id] = interpolate_img(data[sample_id, channel_id], coords, order_data,
                                                                     border_mode_data, cval=border_cval_data)
            if seg is not None:
                for channel_id in range(seg.shape[1]):
                    seg_result[sample_id, channel_id] = interpolate_img(seg[sample_id, channel_id], coords, order_seg,
                                                                        border_mode_seg, cval=border_cval_seg,
                                                                        is_seg=True, seg_tiebreak=seg_tiebreak)
        else:
            if seg is None:
                s = None
            else:
                s = seg[sample_id:sample_id + 1]
            d, s = _crop_and_pad(data[sample_id:sample_id + 1], s, patch_size, patch_center_dist_from_border, random_crop,
                                 border_mode_data, border_cval_data, border_mode_seg, border_cval_seg)
            data_result[sample_id] = d[0]
            if seg is not None:
                seg_result[sample_id] = s[0]
    return data_result, seg_result


def augment_spatial_2(data, seg, patch_size, patch_center_dist_from_border=30,
                      do_elastic_deform=True, deformation_scale=(0, 0.25),
                      do_rotation=True, angle_x=(0, 2 * np.pi), angle_y=(0, 2 * np.pi), angle_z=(0, 2 * np.pi),
                      do_scale=True, scale=(0.75, 1.25), border_mode_data='nearest', border_cval_data=0, order_data=3,
                      border_mode_seg='constant', border_cval_seg=0, order_seg=0, random_crop=True, p_el_per_sample=1,
                      p_scale_per_sample=1, p_rot_per_sample=1, independent_scale_for_each_axis=False,
                      p_rot_per_axis: float = 1, p_independent_scale_per_axis: float = 1,
                      *, seg_tiebreak: str = 'nearest'):
    """

    :param data:
    :param seg:
    :param patch_size:
    :param patch_center_dist_from_border:
    :param do_elastic_deform:
    :param magnitude: this determines how large the magnitude of the deformation is relative to the patch_size.
    0.125 = 12.5%% of the patch size (in each dimension).
    :param sigma: this determines the scale of the deformation. small values = local deformations,
    large values = large deformations.
    :param do_rotation:
    :param angle_x:
    :param angle_y:
    :param angle_z:
    :param do_scale:
    :param scale:
    :param border_mode_data:
    :param border_cval_data:
    :param order_data:
    :param border_mode_seg:
    :param border_cval_seg:
    :param order_seg:
    :param random_crop:
    :param p_el_per_sample:
    :param p_scale_per_sample:
    :param p_rot_per_sample:
    :param clip_to_safe_magnitude:
    :return:


    """
    dim = len(patch_size)
    seg_result = None
    if seg is not None:
        if dim == 2:
            seg_result = np.zeros((seg.shape[0], seg.shape[1], patch_size[0], patch_size[1]), dtype=np.float32)
        else:
            seg_result = np.zeros((seg.shape[0], seg.shape[1], patch_size[0], patch_size[1], patch_size[2]),
                                  dtype=np.float32)

    if dim == 2:
        data_result = np.zeros((data.shape[0], data.shape[1], patch_size[0], patch_size[1]), dtype=np.float32)
    else:
        data_result = np.zeros((data.shape[0], data.shape[1], patch_size[0], patch_size[1], patch_size[2]),
                               dtype=np.float32)

    if not isinstance(patch_center_dist_from_border, (list, tuple, np.ndarray)):
        patch_center_dist_from_border = dim * [patch_center_dist_from_border]

    for sample_id in range(data.shape[0]):
        coords = create_zero_centered_coordinate_mesh(patch_size)
        modified_coords = False

        if np.random.uniform() < p_el_per_sample and do_elastic_deform:
            mag = []
            sigmas = []

            # one scale per case, scale is in percent of patch_size
            def_scale = np.random.uniform(deformation_scale[0], deformation_scale[1])

            for d in range(len(data[sample_id].shape) - 1):
                # transform relative def_scale in pixels
                sigmas.append(def_scale * patch_size[d])

                # define max magnitude and min_magnitude
                max_magnitude = sigmas[-1] * (1 / 2)
                min_magnitude = sigmas[-1] * (1 / 8)

                # the magnitude needs to depend on the scale, otherwise not much is going to happen most of the time.
                # we want the magnitude to be high, but not higher than max_magnitude (otherwise the deformations
                # become very ugly). Let's sample mag_real with a gaussian
                # mag_real = np.random.normal(max_magnitude * (2 / 3), scale=max_magnitude / 3)
                # clip to make sure we stay reasonable
                # mag_real = np.clip(mag_real, 0, max_magnitude)

                mag_real = np.random.uniform(min_magnitude, max_magnitude)

                mag.append(mag_real)
            # print(np.round(sigmas, decimals=3), np.round(mag, decimals=3))
            coords = elastic_deform_coordinates_2(coords, sigmas, mag)
            modified_coords = True

        if do_rotation and np.random.uniform() < p_rot_per_sample:

            if np.random.uniform() <= p_rot_per_axis:
                a_x = np.random.uniform(angle_x[0], angle_x[1])
            else:
                a_x = 0

            if dim == 3:
                if np.random.uniform() <= p_rot_per_axis:
                    a_y = np.random.uniform(angle_y[0], angle_y[1])
                else:
                    a_y = 0

                if np.random.uniform() <= p_rot_per_axis:
                    a_z = np.random.uniform(angle_z[0], angle_z[1])
                else:
                    a_z = 0

                coords = rotate_coords_3d(coords, a_x, a_y, a_z)
            else:
                coords = rotate_coords_2d(coords, a_x)
            modified_coords = True

        if do_scale and np.random.uniform() < p_scale_per_sample:
            if independent_scale_for_each_axis and np.random.uniform() < p_independent_scale_per_axis:
                sc = [sample_factor_around_one(scale) for _ in range(dim)]
            else:
                sc = sample_factor_around_one(scale)

            coords = scale_coords(coords, sc)
            modified_coords = True

        # now find a nice center location
        if modified_coords:
            # recenter coordinates
            coords_mean = coords.mean(axis=tuple(range(1, len(coords.shape))), keepdims=True)
            coords -= coords_mean

            for d in range(dim):
                if random_crop:
                    ctr = np.random.uniform(patch_center_dist_from_border[d],
                                            data.shape[d + 2] - patch_center_dist_from_border[d])
                else:
                    ctr = data.shape[d + 2] / 2. - 0.5
                coords[d] += ctr
            for channel_id in range(data.shape[1]):
                data_result[sample_id, channel_id] = interpolate_img(data[sample_id, channel_id], coords, order_data,
                                                                     border_mode_data, cval=border_cval_data)
            if seg is not None:
                for channel_id in range(seg.shape[1]):
                    seg_result[sample_id, channel_id] = interpolate_img(seg[sample_id, channel_id], coords, order_seg,
                                                                        border_mode_seg, cval=border_cval_seg,
                                                                        is_seg=True, seg_tiebreak=seg_tiebreak)
        else:
            if seg is None:
                s = None
            else:
                s = seg[sample_id:sample_id + 1]
            d, s = _crop_and_pad(data[sample_id:sample_id + 1], s, patch_size, patch_center_dist_from_border, random_crop,
                                 border_mode_data, border_cval_data, border_mode_seg, border_cval_seg)
            data_result[sample_id] = d[0]
            if seg is not None:
                seg_result[sample_id] = s[0]
    return data_result, seg_result


def augment_transpose_axes(data_sample, seg_sample, axes=(0, 1, 2)):
    """

    :param data_sample: c,x,y(,z)
    :param seg_sample: c,x,y(,z)
    :param axes: list/tuple. Axes that data_sample does not have are ignored, so the default also works for 2D data
    :return:
    """
    # need list to allow shuffle; +1 to accomodate for color channel
    axes = [i + 1 for i in axes if i < data_sample.ndim - 1]

    static_axes = list(range(len(data_sample.shape)))
    for i in axes: static_axes[i] = -1
    np.random.shuffle(axes)

    ctr = 0
    for j, i in enumerate(static_axes):
        if i == -1:
            static_axes[j] = axes[ctr]
            ctr += 1

    data_sample = data_sample.transpose(*static_axes)
    if seg_sample is not None:
        seg_sample = seg_sample.transpose(*static_axes)
    return data_sample, seg_sample

def augment_anatomy_informed(data, seg,
                             active_organs, dilation_ranges, directions_of_trans, modalities,
                             spacing_ratio=0.3125/3.0, blur=32, anisotropy_safety= True,
                             max_annotation_value=1, replace_value=0):
    if sum(active_organs) > 0:
        data_shape = data.shape
        coords = create_zero_centered_coordinate_mesh(data_shape[-3:])

        for organ_idx, active in reversed(list(enumerate(active_organs))):
            if active:
                dil_magnitude = np.random.uniform(low=dilation_ranges[organ_idx][0], high=dilation_ranges[organ_idx][1])

                t, u, v = get_organ_gradient_field(seg == organ_idx + 2,
                                                   spacing_ratio=spacing_ratio,
                                                   blur=blur)

                if directions_of_trans[organ_idx][0]:
                    coords[0, :, :, :] = coords[0, :, :, :] + t * dil_magnitude * spacing_ratio
                if directions_of_trans[organ_idx][1]:
                    coords[1, :, :, :] = coords[1, :, :, :] + u * dil_magnitude
                if directions_of_trans[organ_idx][2]:
                    coords[2, :, :, :] = coords[2, :, :, :] + v * dil_magnitude

        for d in range(3):
            ctr = data.shape[d+1] / 2  # !!!
            coords[d] += ctr - 0.5  # !!!

        if anisotropy_safety:
            coords[0, 0, :, :][coords[0, 0, :, :] < 0] = 0.0
            coords[0, 1, :, :][coords[0, 1, :, :] < 0] = 0.0
            coords[0, -1, :, :][coords[0, -1, :, :] > (data_shape[-3] - 1)] = data_shape[-3] - 1
            coords[0, -2, :, :][coords[0, -2, :, :] > (data_shape[-3] - 1)] = data_shape[-3] - 1


        for modality in modalities:
            data[modality, :, :, :] = map_coordinates(data[modality, :, :, :], coords, order=1, mode='constant')

        seg[:, :, :] = ignore_anatomy(seg[:, :, :], max_annotation_value=max_annotation_value, replace_value=replace_value)
        seg[:, :, :] = map_coordinates(seg[:, :, :], coords, order=0, mode='constant')

    else:
        seg[:, :, :] = ignore_anatomy(seg[:, :, :], max_annotation_value=max_annotation_value, replace_value=replace_value)

    return data, seg


def augment_misalign(data, seg, data_size,
                     im_channels_2_misalign=[0, ],
                     label_channels_2_misalign=[0, ],
                     do_squeeze=False,
                     sq_x=[1.0, 1.0], sq_y=[0.9, 1.1], sq_z=[1.0, 1.0],
                     p_sq_per_sample=0.1, p_sq_per_dir=1.0,
                     do_rotation=False,
                     angle_x=(-0 / 360. * 2 * np.pi, 0 / 360. * 2 * np.pi),
                     angle_y=(-0 / 360. * 2 * np.pi, 0 / 360. * 2 * np.pi),
                     angle_z=(-15 / 360. * 2 * np.pi, 15 / 360. * 2 * np.pi),
                     p_rot_per_sample=0.1, p_rot_per_axis=1.0,
                     tr_x=[-32, 32], tr_y=[-32, 32], tr_z=[-2, 2],
                     p_transl_per_sample=0.1, p_transl_per_dir=1.0,
                     do_transl=False,
                     border_mode_data='constant', border_cval_data=0,
                     border_mode_seg='constant', border_cval_seg=0,
                     order_data=3, order_seg=0, *, seg_tiebreak='nearest'):

    dim = len(data_size)

    for sample_id in range(data.shape[0]):

        if do_squeeze and np.random.uniform() < p_sq_per_sample:
            coords = create_zero_centered_coordinate_mesh(data_size)
            sq = []
            if dim == 3:
                if np.random.uniform() <= p_sq_per_dir:
                    sq.append(np.random.uniform(sq_z[0], sq_z[1]))
                else:
                    sq.append(1.0)

            if np.random.uniform() <= p_sq_per_dir:
                sq.append(np.random.uniform(sq_y[0], sq_y[1]))
            else:
                sq.append(1.0)

            if np.random.uniform() <= p_sq_per_dir:
                sq.append(np.random.uniform(sq_x[0], sq_x[1]))
            else:
                sq.append(1.0)
            coords = scale_coords(coords, sq)
            for d in range(dim):
                ctr = data.shape[d + 2] / 2. - 0.5
                coords[d] += ctr

            for channel_id in range(data.shape[1]):
                if channel_id in im_channels_2_misalign:
                    data[sample_id, channel_id] = interpolate_img(data[sample_id, channel_id], coords, order_data,
                                                                  border_mode_data, cval=border_cval_data)
            if seg is not None:
                for channel_id in range(seg.shape[1]):
                    if channel_id in label_channels_2_misalign:
                        seg[sample_id, channel_id] = interpolate_img(seg[sample_id, channel_id], coords, order_seg,
                                                                     border_mode_seg, cval=border_cval_seg,
                                                                     is_seg=True, seg_tiebreak=seg_tiebreak)

        if do_rotation and np.random.uniform() < p_rot_per_sample:
            coords = create_zero_centered_coordinate_mesh(data_size)
            if np.random.uniform() <= p_rot_per_axis:
                a_z = np.random.uniform(angle_z[0], angle_z[1])
            else:
                a_z = 0
            if dim == 3:
                if np.random.uniform() <= p_rot_per_axis:
                    a_y = np.random.uniform(angle_y[0], angle_y[1])
                else:
                    a_y = 0
                if np.random.uniform() <= p_rot_per_axis:
                    a_x = np.random.uniform(angle_x[0], angle_x[1])
                else:
                    a_x = 0
                coords = rotate_coords_3d(coords, a_z, a_y, a_x)
            else:
                coords = rotate_coords_2d(coords, a_z)
            for d in range(dim):
                ctr = data.shape[d + 2] / 2. - 0.5
                coords[d] += ctr

            for channel_id in range(data.shape[1]):
                if channel_id in im_channels_2_misalign:
                    data[sample_id, channel_id] = interpolate_img(data[sample_id, channel_id], coords, order_data,
                                                                  border_mode_data, cval=border_cval_data)
            if seg is not None:
                for channel_id in range(seg.shape[1]):
                    if channel_id in label_channels_2_misalign:
                        seg[sample_id, channel_id] = interpolate_img(seg[sample_id, channel_id], coords, order_seg,
                                                                     border_mode_seg, cval=border_cval_seg,
                                                                     is_seg=True, seg_tiebreak=seg_tiebreak)

        if do_transl and np.random.uniform() < p_transl_per_sample:
            coords = create_zero_centered_coordinate_mesh(data_size)
            tr = []
            if dim == 3:
                if np.random.uniform() <= p_transl_per_dir:
                    tr.append(np.random.uniform(tr_z[0], tr_z[1]))
                else:
                    tr.append(0.0)

            if np.random.uniform() <= p_transl_per_dir:
                tr.append(np.random.uniform(tr_y[0], tr_y[1]))
            else:
                tr.append(0.0)

            if np.random.uniform() <= p_transl_per_dir:
                tr.append(np.random.uniform(tr_x[0], tr_x[1]))
            else:
                tr.append(0.0)

            for d in range(dim):
                ctr = data.shape[d + 2] / 2. - 0.5 + tr[d]
                coords[d] += ctr

            for channel_id in range(data.shape[1]):
                if channel_id in im_channels_2_misalign:
                    data[sample_id, channel_id] = interpolate_img(data[sample_id, channel_id], coords, order_data,
                                                                  border_mode_data, cval=border_cval_data)
            if seg is not None:
                for channel_id in range(seg.shape[1]):
                    if channel_id in label_channels_2_misalign:
                        seg[sample_id, channel_id] = interpolate_img(seg[sample_id, channel_id], coords, order_seg,
                                                                     border_mode_seg, cval=border_cval_seg,
                                                                     is_seg=True, seg_tiebreak=seg_tiebreak)
    return data, seg
