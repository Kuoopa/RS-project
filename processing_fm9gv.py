
# --- processing_fm9gv.py (fixed: input_ids long, quieter logs) ---
from typing import List, Optional, Union
import torch
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils_base import PreTokenizedInput, TextInput
from transformers.utils import TensorType
from image_processing_fm9gv import FM9GVBatchFeature


class FM9GVProcessor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def __init__(self, image_processor=None, tokenizer=None):
        super().__init__(image_processor, tokenizer)
        self.version = getattr(image_processor, "version", "unknown")
        for k in ["im_start_id", "im_end_id", "slice_start_id", "slice_end_id"]:
            try:
                setattr(self.tokenizer, k, None)
            except Exception:
                pass

    def __call__(
        self,
        text: Union[TextInput, PreTokenizedInput, List[TextInput], List[PreTokenizedInput]],
        images=None,
        max_length: Optional[int] = None,
        do_pad: Optional[bool] = True,
        max_slice_nums: int = None,
        use_image_id: bool = None,
        return_tensors: Optional[Union[str, TensorType]] = TensorType.PYTORCH,
        **kwargs,
    ) -> FM9GVBatchFeature:
        image_inputs = None
        image_bound = []

        if images is not None:
            image_inputs = self.image_processor(
                images, do_pad=do_pad, padding=True, max_slice_nums=max_slice_nums, return_tensors=return_tensors
            )

            if isinstance(image_inputs.get("tgt_sizes"), list) and len(image_inputs["tgt_sizes"]) == 1:
                if isinstance(image_inputs["tgt_sizes"][0], torch.Tensor):
                    image_inputs["tgt_sizes"] = image_inputs["tgt_sizes"][0]

            image_bound = self._generate_image_bound(images)

        return self._convert_images_texts_to_inputs(
            image_inputs,
            text,
            max_slice_nums=max_slice_nums,
            use_image_id=use_image_id,
            max_length=max_length,
            image_bound=image_bound,
            **kwargs,
        )

    def _generate_image_bound(self, images):
        if images is None:
            return []
        flat = []
        if isinstance(images, list):
            for it in images:
                if isinstance(it, list):
                    flat.extend(it)
                else:
                    flat.append(it)
        else:
            flat = [images]
        feat = int(getattr(self.image_processor, "image_feature_size", 64))
        bounds = [(0, feat) for _ in flat]
        return bounds

    def _convert_images_texts_to_inputs(
        self,
        images,
        texts: Union[str, List[str]],
        truncation=None,
        max_length=None,
        max_slice_nums=None,
        use_image_id=None,
        return_tensors=None,
        image_bound=None,
        **kwargs,
    ):
        assert images is not None, "images 预处理结果不能为空"
        images, image_sizes, tgt_sizes = images["pixel_values"], images["image_sizes"], images["tgt_sizes"]

        input_ids_list = []
        image_bounds_list = []

        if isinstance(texts, (str, bytes)):
            texts = [texts]

        feat = int(getattr(self.image_processor, "image_feature_size", 64))
        pad_id = getattr(self.tokenizer, "pad_token_id", 0) or 0

        for index, text in enumerate(texts):
            n_imgs = len(image_sizes[index])
            prefix = [pad_id] * (n_imgs * feat) if n_imgs > 0 else []
            text_ids = self.tokenizer.encode(text)
            if max_length is not None:
                keep = max(0, max_length - len(prefix))
                text_ids = text_ids[:keep]
            ids_tensor = torch.tensor(prefix + text_ids, dtype=torch.long)  # long for embeddings
            input_ids_list.append(ids_tensor)
            bounds = [(i * feat, (i + 1) * feat) for i in range(n_imgs)] if n_imgs > 0 else []
            image_bounds_list.append(bounds)

        for i, b in enumerate(image_bounds_list):
            image_bounds_list[i] = torch.tensor(b, dtype=torch.long) if len(b) else torch.zeros((0, 2), dtype=torch.long)

        padded_input_ids, padding_lengths = self.pad(input_ids_list, padding_side="left")
        attention_mask = torch.ones_like(padded_input_ids, dtype=torch.bool)
        for i, length in enumerate(padding_lengths):
            if image_bounds_list[i].numel() > 0:
                image_bounds_list[i] = image_bounds_list[i] + length
            attention_mask[i, :length] = False

        return FM9GVBatchFeature(
            data={
                "input_ids": padded_input_ids,
                "attention_mask": attention_mask,
                "pixel_values": images,
                "image_sizes": image_sizes,
                "image_bound": image_bounds_list,
                "tgt_sizes": tgt_sizes,
            }
        )

    @property
    def model_input_names(self):
        tokenizer_input_names = self.tokenizer.model_input_names
        image_processor_input_names = self.image_processor.model_input_names
        return list(dict.fromkeys(tokenizer_input_names + image_processor_input_names))

    def pad(self, inputs, max_length=None, padding_value=0, padding_side="left"):
        if isinstance(inputs[0], list):
            assert isinstance(inputs[0][0], torch.Tensor)
            items = [tr for it in inputs for tr in it]
        else:
            assert isinstance(inputs[0], torch.Tensor)
            items = inputs

        batch_size = len(items)
        shape = items[0].shape
        dim = len(shape)
        assert dim <= 2
        if max_length is None:
            max_length = 0
        max_length = max(max_length, max(item.shape[-1] for item in items))
        min_length = min(item.shape[-1] for item in items)
        dtype = items[0].dtype

        if dim == 0:
            return torch.stack([item for item in items], dim=0), [0]
        elif dim == 1:
            if max_length == min_length:
                return torch.stack([item for item in items], dim=0), [0] * batch_size
            tensor = torch.zeros((batch_size, max_length), dtype=dtype) + padding_value
        else:
            tensor = torch.zeros((batch_size, max_length, shape[-1]), dtype=dtype) + padding_value

        padding_length = []
        for i, item in enumerate(items):
            if dim == 1:
                if padding_side == "left":
                    tensor[i, -len(item) :] = item.clone()
                else:
                    tensor[i, : len(item)] = item.clone()
            elif dim == 2:
                if padding_side == "left":
                    tensor[i, -len(item) :, :] = item.clone()
                else:
                    tensor[i, : len(item), :] = item.clone()
            padding_length.append(tensor.shape[-1] - len(item))

        return tensor, padding_length
