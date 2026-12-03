# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
Implement base data transfer protocol between any two functions, modules.
We can subclass Protocol to define more detailed batch info with specific keys
"""

import copy
import io
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import ray
import torch
from numpy.typing import NDArray
from tensordict import TensorDict
from torch.distributed import ProcessGroup
from torch.utils.data import DataLoader

from .utils.py_functional import union_two_dict
from .utils.device import get_device_id


try:
    import tensordict

    tensordict.set_lazy_legacy(False).set()
except Exception:
    pass


__all__ = ["DataProto", "union_tensor_dict"]


def pad_dataproto_to_divisor(data: "DataProto", size_divisor: int, padding_strategy: str = "repeat") -> Tuple["DataProto", int]:
    """Pad a DataProto to size divisible by size_divisor

    Args:
        data (DataProto): the unpadded DataProto
        size_divisor (int): size divisor
        padding_strategy (str): Strategy for padding samples
            - "repeat": Repeat first samples sequentially (default)
            - "random": Randomly sample from existing data

    Returns:
        data (DataProto): the padded DataProto
        pad_size (int)
    """
    assert isinstance(data, DataProto), "data must be a DataProto"
    assert padding_strategy in ["repeat", "random"], f"Invalid padding_strategy: {padding_strategy}"

    if len(data) % size_divisor != 0:
        pad_size = size_divisor - len(data) % size_divisor
        padding_protos = []
        remaining_pad = pad_size

        if padding_strategy == "repeat":
            # Original behavior: repeat first samples sequentially
            while remaining_pad > 0:
                take_size = min(remaining_pad, len(data))
                padding_protos.append(data[:take_size])
                remaining_pad -= take_size
        else:  # random
            # Random sampling: randomly select samples to pad
            import numpy as np
            random_indices = np.random.choice(len(data), size=pad_size, replace=True)
            for idx in random_indices:
                padding_protos.append(data[idx:idx+1])

        data_padded = DataProto.concat([data] + padding_protos)
    else:
        pad_size = 0
        data_padded = data

    return data_padded, pad_size

def unpad_dataproto(data: "DataProto", pad_size: int) -> "DataProto":
    if pad_size != 0:
        data = data[:-pad_size]

    return data


def union_tensor_dict(tensor_dict1: TensorDict, tensor_dict2: TensorDict) -> TensorDict:
    """Union two tensordicts."""
    if tensor_dict1.batch_size != tensor_dict2.batch_size:
        raise ValueError(
            f"Two tensor dict must have identical batch size. Got {tensor_dict1.batch_size} and {tensor_dict2.batch_size}"
        )

    for key in tensor_dict2.keys():
        if key in tensor_dict1 and not torch.equal(tensor_dict1[key], tensor_dict2[key]):
            raise ValueError(f"Key already exists: {key}.")

        tensor_dict1[key] = tensor_dict2[key]

    return tensor_dict1


def union_numpy_dict(tensor_dict1: Dict[str, NDArray], tensor_dict2: Dict[str, NDArray]) -> Dict[str, NDArray]:
    for key in tensor_dict2.keys():
        if key in tensor_dict1:
            assert isinstance(tensor_dict2[key], np.ndarray)
            assert isinstance(tensor_dict1[key], np.ndarray)
            if not np.all(tensor_dict1[key] == tensor_dict2[key]):
                raise ValueError(f"Key already exists: {key}.")

        tensor_dict1[key] = tensor_dict2[key]

    return tensor_dict1


def batch_collate(features: List[Dict[str, Any]]) -> Dict[str, List[Any]]:
    if len(features) == 0:
        return {}

    batch_features = defaultdict(list)
    for feature in features:
        for key, value in feature.items():
            batch_features[key].append(value)

    return batch_features


def fold_batch_dim(data: "DataProto", new_batch_size: int):
    """
    Fold a batch dim from [bsz, xxx] into [new_bsz, bsz // new_bsz, xxx]
    """
    batch_size = data.batch.batch_size[0]

    assert batch_size % new_batch_size == 0

    tensor: TensorDict = data.batch
    non_tensor = data.non_tensor_batch

    tensor = tensor.view(new_batch_size, -1)
    tensor.auto_batch_size_(batch_dims=1)

    for key, val in non_tensor.items():
        non_tensor[key] = np.reshape(val, newshape=(new_batch_size, -1, *val.shape[1:]))

    return DataProto(batch=tensor, non_tensor_batch=non_tensor, meta_info=data.meta_info)


def collate_fn(data_items: list["DataProtoItem"]):
    batch = []
    non_tensor_batch = []
    for data in data_items:
        batch.append(data.batch)
        non_tensor_batch.append(data.non_tensor_batch)

    batch = torch.stack(batch).contiguous()
    non_tensor_batch = batch_collate(non_tensor_batch)
    non_tensor_batch = {key: np.array(value, dtype=object) for key, value in non_tensor_batch.items()}
    return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)


@dataclass
class DataProtoItem:
    batch: Optional[TensorDict] = None
    non_tensor_batch: Dict[str, NDArray] = field(default_factory=dict)
    meta_info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DataProto:
    """
    A DataProto is a data structure that aims to provide a standard protocol for data exchange between functions.
    It contains a batch (TensorDict) and a meta_info (Dict). The batch is a TensorDict https://pytorch.org/tensordict/.
    TensorDict allows you to manipulate a dictionary of Tensors like a single Tensor. Ideally, the tensors with the
    same batch size should be put inside batch.
    """

    batch: Optional[TensorDict] = None
    non_tensor_batch: Dict[str, NDArray] = field(default_factory=dict)
    meta_info: Dict[str, Any] = field(default_factory=dict)
    # Failure handling metadata removed

    def __post_init__(self):
        self.check_consistency()  # perform necessary checking

    def __len__(self) -> int:
        if self.batch is not None:
            return self.batch.batch_size[0]
        elif self.non_tensor_batch is not None and len(self.non_tensor_batch) > 0:
            random_key = list(self.non_tensor_batch.keys())[0]
            return self.non_tensor_batch[random_key].shape[0]
        else:
            return 0

    # def __getitem__(self, item: Union[int, slice]) -> Union["DataProto", "DataProtoItem"]:
    #     tensor_data = self.batch[item]
    #     non_tensor_data = {key: val[item] for key, val in self.non_tensor_batch.items()}
    #     return_type = DataProto if isinstance(item, slice) else DataProtoItem
    #     return return_type(batch=tensor_data, non_tensor_batch=non_tensor_data, meta_info=self.meta_info)

    def __getitem__(self, item: Union[int, slice, List[int], torch.Tensor]) -> Union["DataProto", "DataProtoItem"]:
        if isinstance(item, (int, slice)):
            tensor_data = self.batch[item]
            non_tensor_data = {key: val[item] for key, val in self.non_tensor_batch.items()}
            return_type = DataProto if isinstance(item, slice) else DataProtoItem
            return return_type(batch=tensor_data, non_tensor_batch=non_tensor_data, meta_info=self.meta_info)
        elif isinstance(item, (list, torch.Tensor)):
            indices = torch.tensor(item) if isinstance(item, list) else item
            new_dp = self.select(deepcopy=True)  # 复制一个副本
            new_dp.reorder(indices)
            return new_dp
        else:
            raise TypeError(f"Unsupported index type: {type(item)}")

    def __getstate__(self) -> Tuple[bytes, Dict[str, NDArray], Dict[str, Any]]:
        buffer = io.BytesIO()
        if self.batch is not None:
            self.batch: TensorDict = self.batch.contiguous()
            self.batch: TensorDict = self.batch.consolidate()

        torch.save(self.batch, buffer)
        buffer_bytes = buffer.getvalue()
        return buffer_bytes, self.non_tensor_batch, self.meta_info

    def __setstate__(self, data) -> None:
        # Accept historical 3- or 4-tuple state, ignore extra entries
        if len(data) == 3:
            batch_deserialized_bytes, non_tensor_batch, meta_info = data
        elif len(data) == 4:
            batch_deserialized_bytes, non_tensor_batch, meta_info, _ignored = data
        else:
            raise ValueError(f"Invalid serialization data format. Expected 3 or 4 elements, got {len(data)}")
        
        batch_deserialized = io.BytesIO(batch_deserialized_bytes)
        batch = torch.load(batch_deserialized, weights_only=False, map_location="cpu")
        self.batch = batch
        self.non_tensor_batch = non_tensor_batch
        self.meta_info = meta_info
        # No failure metadata retained

    def save_to_disk(self, filepath: str) -> None:
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load_from_disk(filepath: str) -> "DataProto":
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            return data

    def print_size(self, prefix: str = "") -> None:
        size_of_tensordict = 0
        for tensor in self.batch.values():
            if isinstance(tensor, torch.Tensor):
                size_of_tensordict += tensor.element_size() * tensor.numel()

        size_of_numpy_array = 0
        for value in self.non_tensor_batch.values():
            size_of_numpy_array += value.nbytes

        size_of_numpy_array /= 1024**3
        size_of_tensordict /= 1024**3

        message = f"Size of tensordict: {size_of_tensordict} GB, size of non_tensor_batch: {size_of_numpy_array} GB."
        print({prefix}, {message})

    def check_consistency(self):
        """Check the consistency of the DataProto. Mainly for batch and non_tensor_batch
        We expose this function as a public one so that user can call themselves directly
        """
        # Skip consistency check if explicitly requested via meta_info flag
        # This is useful when mixing per-sample tensors (in batch) with aggregated scalars (in non_tensor_batch)
        # e.g., old_log_probs (batch_size=85) with metrics like actor/pg_loss (length=1)
        if self.meta_info.get("skip_consistency_check", False):
            return

        if self.batch is not None:
            assert len(self.batch.batch_size) == 1, "only support num_batch_dims=1"

        if self.batch is not None and len(self.non_tensor_batch) != 0:
            # TODO: we can actually lift this restriction if needed
            assert len(self.batch.batch_size) == 1, "only support num_batch_dims=1 when non_tensor_batch is not empty."

            batch_size = self.batch.batch_size[0]
            for key, val in self.non_tensor_batch.items():
                # print(f"key: {key}, val: {val}, len val: {len(val)}")
                assert len(val) == batch_size, f"key {key} length {len(val)} is not equal to batch size {batch_size}."

    @classmethod
    def from_single_dict(
        cls,
        data: Dict[str, Union[torch.Tensor, NDArray]],
        meta_info: Optional[Dict[str, Any]] = None,
    ) -> "DataProto":
        tensors = {}
        non_tensors = {}
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                tensors[key] = value
            elif isinstance(value, np.ndarray):
                non_tensors[key] = value
            else:
                import logging
                logging.error(f"Unsupported type for key '{key}': {type(value)}")
                logging.error(f"Value content: {value}")
                raise ValueError(f"Unsupported type in data {type(value)} for key '{key}'")

        return DataProto.from_dict(tensors=tensors, non_tensors=non_tensors, meta_info=meta_info)

    @classmethod
    def from_dict(
        cls,
        tensors: Dict[str, torch.Tensor],
        non_tensors: Dict[str, NDArray] = None,
        meta_info: Optional[Dict[str, Any]] = None,
        num_batch_dims: int = 1,
    ) -> "DataProto":
        """Create a DataProto from a dict of tensors. This assumes that
        1. All the tensor in tensors have the same dim0
        2. Only dim0 is the batch dim
        """
        # assert len(tensors) > 0, "tensors must not be empty"
        assert num_batch_dims > 0, "num_batch_dims must be greater than zero"
        if non_tensors is not None:
            assert num_batch_dims == 1, "only support num_batch_dims=1 when non_tensors is not None."

        meta_info = meta_info or {}
        non_tensors = non_tensors or {}
        assert isinstance(non_tensors, dict), "non_tensors should be a dictionary."

        # get and check batch size
        batch_size = None
        pivot_key = None
        for key, tensor in tensors.items():
            if batch_size is None:
                batch_size = tensor.shape[:num_batch_dims]
                pivot_key = key
            else:
                current_batch = tensor.shape[:num_batch_dims]
                assert batch_size == current_batch, (
                    f"Not all the tensor in tensors have the same batch size with batch_dims={num_batch_dims}. "
                    f"Got {pivot_key} has {batch_size}, {key} has {current_batch}"
                )

        tensor_dict = TensorDict(source=tensors, batch_size=batch_size)
        return cls(batch=tensor_dict, non_tensor_batch=non_tensors, meta_info=meta_info)

    @classmethod
    def from_serialized_dict(cls, data_dict: Dict[str, Any]) -> "DataProto":
        """Create a DataProto from a serialized dictionary (output of to_dict()).

        Args:
            data_dict: Dictionary containing serialized DataProto data
            
        Returns:
            DataProto: Reconstructed DataProto instance
        """
        # Reconstruct tensors from lists
        tensors = {}
        if "batch" in data_dict and data_dict["batch"]:
            for key, tensor_list in data_dict["batch"].items():
                tensors[key] = torch.tensor(tensor_list)
        
        # Reconstruct non-tensor arrays
        non_tensors = {}
        if "non_tensor_batch" in data_dict and data_dict["non_tensor_batch"]:
            for key, arr_list in data_dict["non_tensor_batch"].items():
                non_tensors[key] = np.array(arr_list)
        
        # Extract meta_info
        meta_info = data_dict.get("meta_info", {})
        
        # Create DataProto using existing from_dict method
        data_proto = cls.from_dict(tensors=tensors, non_tensors=non_tensors, meta_info=meta_info)
        
        return data_proto

    def to(self, device: torch.device) -> "DataProto":
        """move the batch to device

        Args:
            device (torch.device, str): torch device

        Returns:
            DataProto: the current DataProto

        """
        if self.batch is not None:
            self.batch = self.batch.to(device)

        # Handle tensors in non_tensor_batch, particularly multi_modal_inputs
        for key, value in self.non_tensor_batch.items():
            if isinstance(value, torch.Tensor):
                self.non_tensor_batch[key] = value.to(device)
            elif isinstance(value, np.ndarray) and len(value) > 0:
                # Handle multi_modal_inputs: array of dictionaries containing tensors
                if key == "multi_modal_inputs":
                    for i, item in enumerate(value):
                        if isinstance(item, dict):
                            for sub_key, sub_value in item.items():
                                if isinstance(sub_value, torch.Tensor):
                                    value[i][sub_key] = sub_value.to(device)

        return self

    def select(
        self,
        batch_keys: Optional[List[str]] = None,
        non_tensor_batch_keys: Optional[List[str]] = None,
        meta_info_keys: Optional[List[str]] = None,
        deepcopy: bool = False,
    ) -> "DataProto":
        """Select a subset of the DataProto via batch_keys and meta_info_keys

        Args:
            batch_keys (list, optional): a list of strings indicating the keys in batch to select
            meta_info_keys (list, optional): a list of keys indicating the meta info to select

        Returns:
            DataProto: the DataProto with the selected batch_keys and meta_info_keys
        """
        # TODO (zhangchi.usc1992) whether to copy
        if batch_keys is not None:
            batch_keys = tuple(batch_keys)
            sub_batch = self.batch.select(*batch_keys)
        else:
            sub_batch = self.batch

        if non_tensor_batch_keys is not None:
            non_tensor_batch = {k: v for k, v in self.non_tensor_batch.items() if k in non_tensor_batch_keys}
        else:
            non_tensor_batch = self.non_tensor_batch

        if deepcopy:
            non_tensor_batch = copy.deepcopy(non_tensor_batch)

        if meta_info_keys is not None:
            sub_meta_info = {k: v for k, v in self.meta_info.items() if k in meta_info_keys}
        else:
            sub_meta_info = self.meta_info

        if deepcopy:
            sub_meta_info = copy.deepcopy(sub_meta_info)

        return DataProto(batch=sub_batch, non_tensor_batch=non_tensor_batch, meta_info=sub_meta_info)

    def pop(
        self,
        batch_keys: Optional[List[str]] = None,
        non_tensor_batch_keys: Optional[List[str]] = None,
        meta_info_keys: Optional[List[str]] = None,
    ) -> "DataProto":
        """Pop a subset of the DataProto via `batch_keys` and `meta_info_keys`

        Args:
            batch_keys (list, optional): a list of strings indicating the keys in batch to pop
            meta_info_keys (list, optional): a list of keys indicating the meta info to pop

        Returns:
            DataProto: the DataProto with the poped batch_keys and meta_info_keys
        """
        assert batch_keys is not None
        non_tensor_batch_keys = non_tensor_batch_keys or []
        meta_info_keys = meta_info_keys or []

        tensors = {}
        for key in batch_keys:
            tensors[key] = self.batch.pop(key)

        non_tensors = {}
        for key in non_tensor_batch_keys:
            non_tensors[key] = self.non_tensor_batch.pop(key)

        meta_info = {}
        for key in meta_info_keys:
            meta_info[key] = self.meta_info.pop(key)

        return DataProto.from_dict(tensors=tensors, non_tensors=non_tensors, meta_info=meta_info)

    def rename(
        self, old_keys: Optional[Union[str, List[str]]] = None, new_keys: Optional[Union[str, List[str]]] = None
    ) -> "DataProto":
        """
        Note that this function only rename the key in the batch
        """

        def validate_input(keys):
            if keys is not None:
                if isinstance(keys, str):
                    keys = [keys]
                elif isinstance(keys, list):
                    pass
                else:
                    raise TypeError(f"keys must be a list or a string, but got {type(keys)}")
            return keys

        old_keys = validate_input(old_keys)
        new_keys = validate_input(new_keys)

        if len(new_keys) != len(old_keys):
            raise ValueError(
                f"new_keys and old_keys must have the same length, but got {len(new_keys)} and {len(old_keys)}"
            )

        self.batch.rename_key_(tuple(old_keys), tuple(new_keys))

        return self

    def union(self, other: "DataProto") -> "DataProto":
        """Union with another DataProto. Union batch and meta_info separately.
        Throw an error if
        - there are conflict keys in batch and they are not equal
        - the batch size of two data batch is not the same
        - there are conflict keys in meta_info and they are not the same.

        Args:
            other (DataProto): another DataProto to union

        Returns:
            DataProto: the DataProto after union
        """
        self.batch = union_tensor_dict(self.batch, other.batch)
        self.non_tensor_batch = union_numpy_dict(self.non_tensor_batch, other.non_tensor_batch)
        self.meta_info = union_two_dict(self.meta_info, other.meta_info)
        return self

    def make_iterator(
        self, mini_batch_size: int, epochs: int, seed: int = None, dataloader_kwargs: Dict[str, Any] = None
    ):
        """Make an iterator from the DataProto. This is built upon that TensorDict can be used as a normal Pytorch
        dataset. See https://pytorch.org/tensordict/tutorials/data_fashion for more details.

        Args:
            mini_batch_size (int): mini-batch size when iterating the dataset. We require that
                ``batch.batch_size[0] % mini_batch_size == 0``
            epochs (int): number of epochs when iterating the dataset.
            dataloader_kwargs: internally, it returns a DataLoader over the batch.
                The dataloader_kwargs is the kwargs passed to the DataLoader

        Returns:
            Iterator: an iterator that yields a mini-batch data at a time. The total number of iteration steps is
            ``self.batch.batch_size * epochs // mini_batch_size``
        """
        assert self.batch.batch_size[0] % mini_batch_size == 0, f"{self.batch.batch_size[0]} % {mini_batch_size} != 0"
        # we can directly create a dataloader from TensorDict
        if dataloader_kwargs is None:
            dataloader_kwargs = {}

        if seed is not None:
            generator = torch.Generator()
            generator.manual_seed(seed)
        else:
            generator = None

        assert isinstance(dataloader_kwargs, Dict)
        train_dataloader = DataLoader(
            dataset=self, batch_size=mini_batch_size, collate_fn=collate_fn, generator=generator, **dataloader_kwargs
        )

        def get_data():
            for _ in range(epochs):
                for d in train_dataloader:
                    d.meta_info = self.meta_info
                    yield d

        return iter(get_data())

    def chunk(self, chunks: int) -> List["DataProto"]:
        """Split the batch among dim=0 into chunks. The meta_info is passed to each DataProto after split.

        Args:
            chunks (int): the number of chunks to split on dim=0

        Returns:
            List[DataProto]: a list of DataProto after splitting
        """
        # Unified branch - supports unequal chunks for all cases
        # Calculate chunk sizes: all full-size except last which gets remainder
        # e.g., len=7, chunks=3 -> [3, 3, 1] (not [3, 2, 2] from torch.chunk)
        import math
        total_size = len(self)
        base_size = math.ceil(total_size / chunks)
        chunk_sizes = []
        remaining = total_size
        for _ in range(chunks):
            size = min(base_size, remaining)
            chunk_sizes.append(size)
            remaining -= size

        # Split batch using calculated chunk_sizes
        batch_lst = []
        if self.batch is not None:
            start_idx = 0
            for chunk_size in chunk_sizes:
                end_idx = start_idx + chunk_size
                batch_lst.append(self.batch[start_idx:end_idx])
                start_idx = end_idx
        else:
            batch_lst = [None for _ in range(chunks)]

        # Split non_tensor_batch using the same chunk_sizes for consistency
        non_tensor_batch_lst = [{} for _ in range(chunks)]
        for key, value in self.non_tensor_batch.items():
            assert isinstance(value, np.ndarray)
            start_idx = 0
            for i, chunk_size in enumerate(chunk_sizes):
                end_idx = start_idx + chunk_size
                non_tensor_batch_lst[i][key] = value[start_idx:end_idx]
                start_idx = end_idx

        output = []
        for i in range(chunks):
            output.append(
                DataProto(batch=batch_lst[i], non_tensor_batch=non_tensor_batch_lst[i], meta_info=self.meta_info)
            )

        return output

    def split(self, split_size: int) -> List["DataProto"]:
        import math
        # Use ceiling division to ensure all chunks are at most split_size
        chunks = math.ceil(len(self) / split_size)
        return self.chunk(chunks)

    @staticmethod
    def concat(data: List["DataProto"]) -> "DataProto":
        """Concat a list of DataProto. The batch is concatenated among dim=0.
        The meta_info is assumed to be identical and will use the first one.

        Args:
            data (List[DataProto]): list of DataProto

        Returns:
            DataProto: concatenated DataProto
        """
        batch_lst = [batch.batch for batch in data]
        # Fix: Use explicit None check to avoid TensorDict boolean conversion error
        if batch_lst[0] is not None:
            new_batch = torch.cat(batch_lst, dim=0)
        else:
            new_batch = None

        non_tensor_batch = batch_collate([d.non_tensor_batch for d in data])
        for key, value in non_tensor_batch.items():
            non_tensor_batch[key] = np.concatenate(value, axis=0)

        return DataProto(batch=new_batch, non_tensor_batch=non_tensor_batch, meta_info=data[0].meta_info)

    def reorder(self, indices: torch.Tensor) -> None:
        """
        Note that this operation is in-place
        """
        indices_np = indices.detach().numpy()
        self.batch = self.batch[indices]
        self.non_tensor_batch = {key: val[indices_np] for key, val in self.non_tensor_batch.items()}

    def repeat(self, repeat_times: int = 2, interleave: bool = True) -> "DataProto":
        """
        Repeat the batch data a specified number of times.

        Args:
            repeat_times (int): Number of times to repeat the data.
            interleave (bool): Whether to interleave the repeated data.

        Returns:
            DataProto: A new DataProto with repeated data.
        """
        if self.batch is not None:
            if interleave:
                # Interleave the data
                repeated_tensors = {
                    key: tensor.repeat_interleave(repeat_times, dim=0) for key, tensor in self.batch.items()
                }
            else:
                # Stack the data
                repeated_tensors = {
                    key: tensor.unsqueeze(0).expand(repeat_times, *tensor.shape).reshape(-1, *tensor.shape[1:])
                    for key, tensor in self.batch.items()
                }

            repeated_batch = TensorDict(
                source=repeated_tensors,
                batch_size=(self.batch.batch_size[0] * repeat_times,),
            )
        else:
            repeated_batch = None

        repeated_non_tensor_batch = {}
        for key, value in self.non_tensor_batch.items():
            if interleave:
                repeated_non_tensor_batch[key] = np.repeat(value, repeat_times, axis=0)
            else:
                repeated_non_tensor_batch[key] = np.tile(value, (repeat_times,) + (1,) * (value.ndim - 1))

        return DataProto(
            batch=repeated_batch,
            non_tensor_batch=repeated_non_tensor_batch,
            meta_info=self.meta_info,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert the DataProto to a dictionary suitable for JSON serialization."""
        output_dict = {}

        if self.batch is not None:
            output_dict["batch"] = {key: tensor.tolist() for key, tensor in self.batch.items()}
        else:
            output_dict["batch"] = {}

        if self.non_tensor_batch:
            output_dict["non_tensor_batch"] = {key: arr.tolist() for key, arr in self.non_tensor_batch.items()}
        else:
            output_dict["non_tensor_batch"] = {}

        output_dict["meta_info"] = self.meta_info if self.meta_info is not None else {}

        return output_dict



@dataclass
class DataProtoFuture:
    """
    DataProtoFuture aims to eliminate actual data fetching on driver. By doing so, the driver doesn't have to wait
    for data so that asynchronous execution becomes possible.
    DataProtoFuture contains a list of futures from another WorkerGroup of size world_size.
    - collect_fn is a Callable that reduces the list of futures to a DataProto
    - dispatch_fn is a Callable that partitions the DataProto into a list of DataProto of size world_size and then select

    Potential issue: we can optimize dispatch_fn(collect_fn) such that only needed data is fetched on destination
    - DataProtoFuture only supports directly passing from the output of a method to another input. You can't perform any
    operation on the DataProtoFuture in driver.
    """

    collect_fn: Callable
    futures: List[ray.ObjectRef]
    dispatch_fn: Callable = None

    @staticmethod
    def concat(data: List[ray.ObjectRef]) -> "DataProtoFuture":
        output = DataProtoFuture(collect_fn=DataProto.concat, futures=data)
        return output

    def chunk(self, chunks: int) -> List["DataProtoFuture"]:
        from functools import partial

        arg_future_lst = []
        for i in range(chunks):
            # note that we can't directly pass i and chunks
            def dispatch_fn(x, i, chunks):
                return x.chunk(chunks=chunks)[i]

            arg_future = DataProtoFuture(
                collect_fn=self.collect_fn, dispatch_fn=partial(dispatch_fn, i=i, chunks=chunks), futures=self.futures
            )
            arg_future_lst.append(arg_future)
        return arg_future_lst

    def get(self):
        outputs = ray.get(self.futures)  # dp_size.
        for output in outputs:
            assert isinstance(output, DataProto)

        outputs = self.collect_fn(outputs)  # select dp, concat
        if self.dispatch_fn is not None:
            outputs = self.dispatch_fn(outputs)  # split in batch dim, select using dp

        return outputs


def count_valid_groups(
    data_proto: "DataProto",
    min_reward_std: float = 0.01,
    expert_hashmap=None,
) -> tuple:
    """
    Count valid groups (tasks with meaningful reward variance for learning).

    A group is defined by unique task_id. A group is "valid" if:
    1. The reward standard deviation is >= min_reward_std AND has at least one success (reward > 0), OR
    2. All traces in the group failed (reward <= 0) AND expert_hashmap has a trace for this task
       (because trace replacement will make it valid by replacing one failed trace with expert).

    Note: Groups with only negative/zero rewards (e.g., [-0.5, 0, 0, -0.5]) are invalid even if
    std is satisfied, because there's no successful trace to learn from.

    Args:
        data_proto: DataProto with rewards tensor and task_id in non_tensor_batch
        min_reward_std: Minimum reward standard deviation to be considered valid (default: 0.01)
        expert_hashmap: Optional ExpertHashMap to check for available expert traces

    Returns:
        Tuple of (num_valid_groups, total_groups)
    """
    task_ids = data_proto.non_tensor_batch.get("task_id", [])
    if hasattr(task_ids, 'tolist'):
        task_ids = task_ids.tolist()

    # Convert to numpy array for efficient masking
    task_ids_array = np.array(task_ids)
    task_id_set = set(task_ids)
    num_valid = 0

    rewards = data_proto.batch["rewards"]

    for task_id in task_id_set:
        task_mask = task_ids_array == task_id
        task_rewards = rewards[task_mask]

        if len(task_rewards) > 1:
            reward_list = task_rewards.tolist()
            reward_std = task_rewards.std().item()
            has_success = any(r > 0 for r in reward_list)
            all_trace_failed = all(r <= 0 for r in reward_list)

            if reward_std >= min_reward_std and has_success:
                # Valid: has variance AND at least one success to learn from
                num_valid += 1
            elif all_trace_failed and expert_hashmap is not None and expert_hashmap.has_expert_trace(task_id):
                # Valid: all failed but has expert trace for replacement
                # After trace replacement, one trace will get reward=1.0, making std > 0
                num_valid += 1

    return num_valid, len(task_id_set)


def filter_valid_groups(data_proto: "DataProto", min_reward_std: float = 0.01) -> "DataProto":
    """
    Filter DataProto to keep only valid groups (tasks with meaningful reward variance for learning).

    NOTE: This function should be called AFTER trace replacement, when rewards
    have already been updated (failed traces replaced with expert get reward=1.0).

    A group is defined by unique task_id. A group is "valid" if:
    1. The reward standard deviation is >= min_reward_std, AND
    2. There is at least one successful trace (reward > 0)

    Groups with only negative/zero rewards are filtered out even if std is satisfied.

    Args:
        data_proto: DataProto with rewards tensor and task_id in non_tensor_batch
        min_reward_std: Minimum reward standard deviation to be considered valid (default: 0.01)

    Returns:
        New DataProto containing only trajectories from valid groups
    """
    import torch

    task_ids = data_proto.non_tensor_batch.get("task_id", [])
    if hasattr(task_ids, 'tolist'):
        task_ids = task_ids.tolist()

    # Convert to numpy array for efficient masking
    task_ids_array = np.array(task_ids)
    task_id_set = set(task_ids)

    rewards = data_proto.batch["rewards"]

    # Find valid task_ids
    valid_task_ids = set()
    invalid_task_ids = set()
    for task_id in task_id_set:
        task_mask = task_ids_array == task_id
        task_rewards = rewards[task_mask]
        if len(task_rewards) > 1:
            reward_list = task_rewards.tolist()
            reward_std = task_rewards.std().item()
            has_success = any(r > 0 for r in reward_list)

            if reward_std >= min_reward_std and has_success:
                valid_task_ids.add(task_id)
            else:
                invalid_task_ids.add(task_id)
        else:
            # Single trajectory groups are invalid (can't compute std)
            invalid_task_ids.add(task_id)

    if not valid_task_ids:
        # No valid groups, return empty DataProto
        raise ValueError(f"No valid groups found (all {len(task_id_set)} groups have reward std < {min_reward_std})")

    # Create mask for valid trajectories
    valid_mask = np.isin(task_ids_array, list(valid_task_ids))
    valid_indices = np.where(valid_mask)[0]

    # Filter batch tensors
    filtered_batch = {}
    new_batch_size = len(valid_indices)
    for key, tensor in data_proto.batch.items():
        if isinstance(tensor, torch.Tensor):
            filtered_batch[key] = tensor[valid_indices]
        else:
            filtered_batch[key] = tensor

    # Convert to TensorDict with correct batch_size
    from tensordict import TensorDict
    filtered_batch = TensorDict(source=filtered_batch, batch_size=[new_batch_size])

    # Filter non_tensor_batch
    filtered_non_tensor_batch = {}
    batch_size = len(task_ids)
    for key, value in data_proto.non_tensor_batch.items():
        if isinstance(value, np.ndarray):
            # Only filter if length matches batch_size (per-trajectory data)
            if len(value) == batch_size:
                filtered_non_tensor_batch[key] = value[valid_indices]
            else:
                filtered_non_tensor_batch[key] = value
        elif isinstance(value, list):
            # Only filter if length matches batch_size (per-trajectory data)
            if len(value) == batch_size:
                filtered_non_tensor_batch[key] = [value[i] for i in valid_indices]
            elif key == "off_policy_indices":
                # Special case: off_policy_indices is a list of replaced trace indices
                # Need to remap to new indices after filtering
                valid_indices_list = valid_indices.tolist() if hasattr(valid_indices, 'tolist') else list(valid_indices)
                valid_set = set(valid_indices_list)
                old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(valid_indices_list)}
                filtered_non_tensor_batch[key] = [old_to_new[idx] for idx in value if idx in valid_set]
            else:
                filtered_non_tensor_batch[key] = value
        else:
            filtered_non_tensor_batch[key] = value

    # Preserve meta_info and ensure skip_consistency_check is set
    # (required because off_policy_indices has different length than batch_size)
    meta_info = dict(data_proto.meta_info) if data_proto.meta_info else {}
    meta_info["skip_consistency_check"] = True

    return DataProto(
        batch=filtered_batch,
        non_tensor_batch=filtered_non_tensor_batch,
        meta_info=meta_info
    )


def split_by_valid_groups(
    data_proto: "DataProto",
    num_groups: int,
    min_reward_std: float = 0.01,
    expert_hashmap=None,  # For prediction: groups that WILL become valid after trace replacement
) -> tuple:
    """
    Split DataProto into two parts: first with num_groups valid groups (FIFO), remainder in second.

    FIFO order: Uses first appearance order of task_ids in the data.
    Prediction: Uses same logic as count_valid_groups() - groups with expert traces available
                are considered valid even if currently all failed.

    Args:
        data_proto: DataProto with rewards tensor and task_id in non_tensor_batch
        num_groups: Number of valid groups to include in first part
        min_reward_std: Minimum reward std to be considered valid (default: 0.01)
        expert_hashmap: Optional ExpertHashMap for prediction (groups that will become valid)

    Returns:
        Tuple of (selected_batch, remaining_batch)
        - selected_batch: DataProto with exactly num_groups valid groups
        - remaining_batch: DataProto with remaining trajectories (None if empty)
    """
    task_ids = data_proto.non_tensor_batch.get("task_id", [])
    if hasattr(task_ids, 'tolist'):
        task_ids = task_ids.tolist()

    task_ids_array = np.array(task_ids)
    rewards = data_proto.batch["rewards"]

    # Get unique task_ids in FIFO order (first appearance)
    seen = set()
    ordered_task_ids = []
    for tid in task_ids:
        if tid not in seen:
            seen.add(tid)
            ordered_task_ids.append(tid)

    # Identify valid task_ids using SAME logic as count_valid_groups()
    valid_task_ids = []

    for task_id in ordered_task_ids:
        task_mask = task_ids_array == task_id
        task_rewards = rewards[task_mask]

        if len(task_rewards) > 1:
            reward_list = task_rewards.tolist()
            reward_std = task_rewards.std().item()
            has_success = any(r > 0 for r in reward_list)
            all_trace_failed = all(r <= 0 for r in reward_list)

            if reward_std >= min_reward_std and has_success:
                # Criterion 1: reward std >= threshold AND has at least one success
                valid_task_ids.append(task_id)
            elif all_trace_failed and expert_hashmap is not None and expert_hashmap.has_expert_trace(task_id):
                # Criterion 2: all trace failed + expert trace available (PREDICTION)
                # After trace replacement, one trace will get reward=1.0, making std > 0
                valid_task_ids.append(task_id)

    # Select first num_groups valid task_ids
    selected_valid = valid_task_ids[:num_groups]
    remaining_valid = valid_task_ids[num_groups:]

    # For selected batch: include all trajectories from selected valid groups
    # For remaining batch: include all trajectories from remaining valid groups
    selected_mask = np.isin(task_ids_array, selected_valid)
    remaining_mask = np.isin(task_ids_array, remaining_valid)

    selected_indices = np.where(selected_mask)[0]
    remaining_indices = np.where(remaining_mask)[0]

    # Build selected batch
    selected_batch = _slice_data_proto(data_proto, selected_indices)

    # Build remaining batch (may be empty)
    if len(remaining_indices) > 0:
        remaining_batch = _slice_data_proto(data_proto, remaining_indices)
    else:
        remaining_batch = None

    return selected_batch, remaining_batch


def _slice_data_proto(data_proto: "DataProto", indices: np.ndarray) -> "DataProto":
    """
    Helper to slice a DataProto by indices.

    Handles special cases:
    - Keys with length != batch_size are preserved as-is
    - off_policy_indices requires index remapping
    - meta_info is preserved with skip_consistency_check=True
    """
    import torch
    from tensordict import TensorDict

    new_batch_size = len(indices)
    batch_size = len(data_proto.batch["rewards"])  # Original batch size

    # Filter batch tensors
    filtered_batch = {}
    for key, tensor in data_proto.batch.items():
        if isinstance(tensor, torch.Tensor):
            filtered_batch[key] = tensor[indices]
        else:
            filtered_batch[key] = tensor
    filtered_batch = TensorDict(source=filtered_batch, batch_size=[new_batch_size])

    # Filter non_tensor_batch (handle special cases)
    filtered_non_tensor = {}
    for key, value in data_proto.non_tensor_batch.items():
        if isinstance(value, np.ndarray):
            # Only filter if length matches batch_size (per-trajectory data)
            if len(value) == batch_size:
                filtered_non_tensor[key] = value[indices]
            else:
                filtered_non_tensor[key] = value
        elif isinstance(value, list):
            # Only filter if length matches batch_size (per-trajectory data)
            if len(value) == batch_size:
                filtered_non_tensor[key] = [value[i] for i in indices]
            elif key == "off_policy_indices":
                # Special case: off_policy_indices is a list of replaced trace indices
                # Need to remap to new indices after filtering
                indices_list = indices.tolist() if hasattr(indices, 'tolist') else list(indices)
                valid_set = set(indices_list)
                old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(indices_list)}
                filtered_non_tensor[key] = [old_to_new[idx] for idx in value if idx in valid_set]
            else:
                filtered_non_tensor[key] = value
        else:
            filtered_non_tensor[key] = value

    # Preserve meta_info and ensure skip_consistency_check is set
    meta_info = dict(data_proto.meta_info) if data_proto.meta_info else {}
    meta_info["skip_consistency_check"] = True

    return DataProto(
        batch=filtered_batch,
        non_tensor_batch=filtered_non_tensor,
        meta_info=meta_info
    )


def allgather_dict_tensors(
    tensors: Union[Dict[str, torch.Tensor], TensorDict], size: int, group: ProcessGroup, dim: int = 0
) -> Union[Dict[str, torch.Tensor], TensorDict]:
    """
    TODO: optimize this.
    - We can use async ops
    - We can use only one allgather
    """
    if isinstance(tensors, TensorDict):
        is_tensor_dict = True
        tensors_as_dict = tensors.to_dict()
    else:
        tensors_as_dict = tensors
        is_tensor_dict = False

    output = {}
    sorted_keys = sorted(tensors_as_dict.keys())
    for key in sorted_keys:
        val = tensors_as_dict[key]
        output[key] = [torch.empty_like(val) for _ in range(size)]
        torch.distributed.all_gather(output[key], val, group=group, async_op=False)
        output[key] = torch.cat(output[key], dim=dim)

    if is_tensor_dict:
        output = TensorDict(source=output, batch_size=tensors.batch_size[0] * size)

    return output


def all_gather_data_proto(data: DataProto, process_group):
    # Note that this is an inplace operator just like torch.distributed.all_gather
    group_size = torch.distributed.get_world_size(group=process_group)
    assert isinstance(data, DataProto)
    prev_device = data.batch.device
    data.batch = data.batch.to(get_device_id())
    data.batch = allgather_dict_tensors(data.batch.contiguous(), size=group_size, group=process_group, dim=0)
    data.batch = data.batch.to(prev_device)
    # all gather non_tensor_batch
    all_non_tensor_batch = [None for _ in range(group_size)]
    torch.distributed.all_gather_object(all_non_tensor_batch, data.non_tensor_batch, group=process_group)
    data.non_tensor_batch = {k: np.concatenate([d[k] for d in all_non_tensor_batch]) for k in data.non_tensor_batch}
