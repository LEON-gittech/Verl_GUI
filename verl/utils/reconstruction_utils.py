"""
Utility functions for obs_messages reconstruction (converting base64 images to pixel_values).
"""

from typing import List, Dict, Any
import torch


def reconstruct_multi_modal_inputs_batch(
    obs_messages_batch: List[List[Dict[str, Any]]],
    processor
) -> List[Dict[str, torch.Tensor]]:
    """
    Reconstruct multi_modal_inputs from obs_messages using processor.

    This method converts base64-encoded images in obs_messages back to pixel_values
    that can be fed to the vision-language model.

    Args:
        obs_messages_batch: List of conversation histories with base64-encoded images.
                            Shape: [batch_size, num_messages_per_conversation]
        processor: Qwen2VL processor instance for image processing

    Returns:
        List of multi_modal_inputs dicts (one per sample in batch)
        Each dict contains: {
            "pixel_values": torch.Tensor,
            "image_grid_thw": torch.Tensor,
            ...
        }
    """
    if processor is None:
        raise RuntimeError("Processor not initialized. Cannot reconstruct obs_messages.")

    # Import qwen_vl_utils here to avoid forcing dependency
    from qwen_vl_utils import process_vision_info

    multi_modal_inputs_list = []

    for obs_messages in obs_messages_batch:
        # Extract PIL Images from obs_messages using qwen_vl_utils
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            obs_messages, return_video_kwargs=True
        )

        # Get prompt using processor's chat template
        prompt = processor.apply_chat_template(
            obs_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # Process images and prompt to get model inputs
        # This returns pixel_values, image_grid_thw, etc.
        model_inputs = processor(
            image_inputs,
            [prompt],
            add_special_tokens=False,
            return_tensors="pt"
        )

        # Remove input_ids and attention_mask (already have them in data)
        model_inputs.pop('input_ids', None)
        model_inputs.pop('attention_mask', None)

        # Store remaining multi-modal inputs (pixel_values, image_grid_thw, etc.)
        multi_modal_inputs_list.append(dict(model_inputs))

    return multi_modal_inputs_list
