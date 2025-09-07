
# --- image_processing_fm9gv.py (fixed: safer tensor conversion, fewer prints) ---
from typing import Optional, Union, Dict, Any, List

import torch
import math
import PIL.Image
import numpy as np
from PIL import Image
import PIL
from transformers.utils import TensorType, requires_backends, is_torch_dtype, is_torch_device
from transformers.image_processing_utils import BaseImageProcessor, BatchFeature
from transformers.image_transforms import to_channel_dimension_format
from transformers.image_utils import (
    ImageInput,
    make_list_of_images,
    valid_images,
    is_torch_tensor,
    is_batched,
    to_numpy_array,
    infer_channel_dimension_format,
    ChannelDimension,
)


def recursive_converter(converter, value, depth=0, max_depth=100):
    if depth > max_depth:
        raise RuntimeError("Too deep nesting in image input data")
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, list):
        return [recursive_converter(converter, v, depth + 1, max_depth) for v in value]
    return converter(value)


class FM9GVBatchFeature(BatchFeature):
    def __init__(self, data: Optional[Dict[str, Any]] = None, tensor_type: Optional[Union[str, TensorType]] = None):
        super().__init__(data)
        self.convert_to_tensors(tensor_type=tensor_type)

    def convert_to_tensors(self, tensor_type: Optional[Union[str, TensorType]] = None):
        if tensor_type is None:
            return self
        is_tensor, as_tensor = self._get_is_as_tensor_fns(tensor_type)

        def conv_value(value):
            if is_tensor(value):
                return value
            try:
                return as_tensor(value)
            except Exception:
                return value  # leave as-is if not convertible

        new_data = {}
        for key, value in self.items():
            new_data[key] = recursive_converter(conv_value, value, depth=0)
        self.data = new_data
        return self

    def to(self, *args, **kwargs) -> "FM9GVBatchFeature":
        requires_backends(self, ["torch"])
        import torch

        def cast_tensor(v):
            if torch.is_floating_point(v):
                return v.to(*args, **kwargs)
            elif device is not None:
                return v.to(device=device)
            else:
                return v

        new_data = {}
        device = kwargs.get("device")
        if device is None and len(args) > 0:
            arg = args[0]
            if is_torch_dtype(arg):
                pass
            elif isinstance(arg, str) or is_torch_device(arg) or isinstance(arg, int):
                device = arg
            else:
                raise ValueError(f"Attempting to cast a BatchFeature to type {str(arg)}. This is not supported.")
        for k, v in self.items():
            new_data[k] = recursive_converter(cast_tensor, v)
        self.data = new_data
        return self


class FM9GVImageProcessor(BaseImageProcessor):
    model_input_names = ["pixel_values"]

    def __init__(self, max_slice_nums=1, scale_resolution=448, patch_size=16, **kwargs):
        super().__init__(**kwargs)
        self.max_slice_nums = max_slice_nums
        self.scale_resolution = scale_resolution
        self.patch_size = patch_size
        self.use_image_id = kwargs.pop("use_image_id", True)
        self.image_feature_size = kwargs.pop("image_feature_size", 64)
        self.im_start_token = kwargs.pop("im_start", "<image>")
        self.im_end_token = kwargs.pop("im_end", "</image>")
        self.slice_start_token = kwargs.pop("slice_start", "<slice>")
        self.slice_end_token = kwargs.pop("slice_end", "</slice>")
        self.unk_token = kwargs.pop("unk", "<unk>")
        self.im_id_start = kwargs.pop("im_id_start", "<image_id>")
        self.im_id_end = kwargs.pop("im_id_end", "</image_id>")
        self.slice_mode = kwargs.pop("slice_mode", True)
        self.mean = np.array(kwargs.pop("norm_mean", [0.5, 0.5, 0.5]))
        self.std = np.array(kwargs.pop("norm_std", [0.5, 0.5, 0.5]))
        self.version = kwargs.pop("version", 2.0)

    # ---- Helpers copied/trimmed for completeness (slicing disabled by default) ----
    def ensure_divide(self, length, patch_size):
        return max(round(length / patch_size) * patch_size, patch_size)

    def to_pil_image(self, image, rescale=None) -> PIL.Image.Image:
        if isinstance(image, PIL.Image.Image):
            return image
        if is_torch_tensor(image):
            image = image.numpy()
        if isinstance(image, np.ndarray):
            if rescale is None:
                rescale = isinstance(image.flat[0], np.floating)
            if image.ndim == 3 and image.shape[0] in [1, 3]:
                image = image.transpose(1, 2, 0)
            if rescale:
                image = image * 255
            image = image.astype(np.uint8)
            return PIL.Image.fromarray(image)
        return image

    def preprocess(
        self,
        images: Union[Image.Image, List[Image.Image], List[List[Image.Image]]],
        do_pad: Optional[bool] = True,
        max_slice_nums: int = None,
        return_tensors: Optional[Union[str, TensorType]] = None,
        **kwargs
    ) -> FM9GVBatchFeature:
        if isinstance(images, Image.Image):
            images_list = [[images]]
        elif isinstance(images[0], Image.Image):
            images_list = [images]
        else:
            images_list = images

        new_images_list = []
        image_sizes_list = []
        tgt_sizes_list = []

        for _images in images_list:
            if _images is None or len(_images) == 0:
                new_images_list.append([])
                image_sizes_list.append([])
                tgt_sizes_list.append([])
                continue
            if not valid_images(_images):
                raise ValueError("Invalid image type.")
            _images = [self.to_pil_image(image).convert("RGB").resize((224, 224)) for image in _images]
            image_sizes = [image.size for image in _images]

            new_images = []
            for image in _images:
                image_array = np.array(image).astype(np.float32) / 255.0
                # normalize
                image_array = (image_array - self.mean) / self.std
                image_array = to_channel_dimension_format(image_array, ChannelDimension.FIRST, input_channel_dim='HWC')
                new_images.append(image_array)
                H_patches = image_array.shape[1] // self.patch_size
                W_patches = image_array.shape[2] // self.patch_size
            new_images_list.append(new_images)
            image_sizes_list.append(image_sizes)
            tgt_sizes_current = []
            for _ in _images:
                tgt_sizes_current.append(np.array([H_patches, W_patches], dtype=np.int32))
            tgt_sizes_list.append(tgt_sizes_current)

        image_bounds_list = [[(0, len(new_images) - 1)] for new_images in new_images_list]

        return FM9GVBatchFeature(
            data={
                "pixel_values": new_images_list,
                "image_sizes": image_sizes_list,
                "tgt_sizes": tgt_sizes_list,
                "image_bound": image_bounds_list,
            },
            tensor_type=return_tensors,
        )


from transformers import AutoImageProcessor
AutoImageProcessor.register("FM9GVImageProcessor", FM9GVImageProcessor)
