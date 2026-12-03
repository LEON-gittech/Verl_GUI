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
"""Utils for tokenization."""

import warnings

__all__ = ["hf_tokenizer", "hf_processor", "get_tokenizer", "get_processor"]


def set_pad_token_id(tokenizer):
    """Set pad_token_id to eos_token_id if it is None.

    Args:
        tokenizer (transformers.PreTrainedTokenizer): The tokenizer to be set.

    """
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        warnings.warn(f"tokenizer.pad_token_id is None. Now set to {tokenizer.eos_token_id}", stacklevel=1)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        warnings.warn(f"tokenizer.pad_token is None. Now set to {tokenizer.eos_token}", stacklevel=1)


def hf_tokenizer(name_or_path, correct_pad_token=True, correct_gemma2=True, **kwargs):
    """Create a huggingface pretrained tokenizer which correctness handles eos and pad tokens.

    Args:

        name (str): The name of the tokenizer.
        correct_pad_token (bool): Whether to correct the pad token id.
        correct_gemma2 (bool): Whether to correct the gemma2 tokenizer.

    Returns:

        transformers.PreTrainedTokenizer: The pretrained tokenizer.

    """
    import os
    from transformers import AutoTokenizer

    # Convert relative paths to absolute paths to avoid HuggingFace validation errors
    # HuggingFace validates paths as repo IDs before checking local existence
    if isinstance(name_or_path, str) and (name_or_path.startswith('../') or name_or_path.startswith('./')):
        name_or_path = os.path.abspath(name_or_path)
        warnings.warn(f"Converted relative path to absolute: {name_or_path}", stacklevel=1)

    # Set use_fast=True to ensure fast tokenization and consistent behavior
    if 'use_fast' not in kwargs:
        kwargs['use_fast'] = True

    if correct_gemma2 and isinstance(name_or_path, str) and "gemma-2-2b-it" in name_or_path:
        # the EOS token in gemma2 is ambiguious, which may worsen RL performance.
        # https://huggingface.co/google/gemma-2-2b-it/commit/17a01657f5c87135bcdd0ec7abb4b2dece04408a
        warnings.warn(
            "Found gemma-2-2b-it tokenizer. Set eos_token and eos_token_id to <end_of_turn> and 107.", stacklevel=1
        )
        kwargs["eos_token"] = "<end_of_turn>"
        kwargs["eos_token_id"] = 107
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, **kwargs)
    if correct_pad_token:
        set_pad_token_id(tokenizer)
    return tokenizer


def hf_processor(name_or_path, **kwargs):
    """Create a huggingface processor to process multimodal data.

    Args:
        name_or_path (str): The name of the processor.

    Returns:
        transformers.ProcessorMixin: The pretrained processor.
    """
    import os
    from transformers import AutoProcessor

    # Convert relative paths to absolute paths to avoid HuggingFace validation errors
    if isinstance(name_or_path, str) and (name_or_path.startswith('../') or name_or_path.startswith('./')):
        name_or_path = os.path.abspath(name_or_path)
        warnings.warn(f"Converted relative path to absolute: {name_or_path}", stacklevel=1)

    # Set use_fast=True to avoid deprecation warning and ensure consistent behavior
    if 'use_fast' not in kwargs:
        kwargs['use_fast'] = True

    try:
        processor = AutoProcessor.from_pretrained(name_or_path, **kwargs)
    except Exception as e:
        processor = None
        # TODO(haibin.lin): try-catch should be removed after adding transformer version req to setup.py to avoid
        # silent failure
        warnings.warn(f"Failed to create processor: {e}. This may affect multimodal processing", stacklevel=1)
    # Avoid load tokenizer, see:
    # https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/auto/processing_auto.py#L344
    if processor is not None and "Processor" not in processor.__class__.__name__:
        processor = None
    return processor


# Wrapper functions for backward compatibility with Verl-GUI
def get_tokenizer(name_or_path, **kwargs):
    """Wrapper function for hf_tokenizer to maintain backward compatibility.
    
    Args:
        name_or_path (str): The name or path of the tokenizer.
        **kwargs: Additional arguments passed to hf_tokenizer.
        
    Returns:
        transformers.PreTrainedTokenizer: The pretrained tokenizer.
    """
    return hf_tokenizer(name_or_path, **kwargs)


def get_processor(name_or_path, **kwargs):
    """Wrapper function for hf_processor to maintain backward compatibility.
    
    Args:
        name_or_path (str): The name or path of the processor.
        **kwargs: Additional arguments passed to hf_processor.
        
    Returns:
        transformers.ProcessorMixin: The pretrained processor.
    """
    return hf_processor(name_or_path, **kwargs)
