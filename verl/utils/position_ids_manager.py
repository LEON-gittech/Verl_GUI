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
Position IDs管理器 - 统一处理3D Position IDs的维度转换和连续性保证
基于最新版VERL的设计模式，系统性解决tensor连续性问题
"""

import logging
from typing import Optional, Tuple, Dict, Any
import torch

logger = logging.getLogger(__name__)


class PositionIDsManager:
    """
    Position IDs管理器
    
    统一处理Qwen2.5VL的3D position IDs转换、连续性保证和缓存管理
    解决Ulysses序列并行中的tensor连续性问题
    """
    
    def __init__(self, enable_cache: bool = True, debug: bool = False):
        self.enable_cache = enable_cache
        self.debug = debug
        self._cache: Dict[str, torch.Tensor] = {}
        
        if self.debug:
            logger.info("PositionIDsManager initialized with cache=%s, debug=%s", 
                       enable_cache, debug)
    
    def clear_cache(self):
        """清空缓存"""
        self._cache.clear()
        if self.debug:
            logger.info("PositionIDsManager cache cleared")
    
    def _get_cache_key(self, position_ids: torch.Tensor) -> str:
        """生成缓存键"""
        return f"shape_{position_ids.shape}_device_{position_ids.device}_dtype_{position_ids.dtype}"
    
    def _debug_tensor_info(self, tensor: torch.Tensor, name: str):
        """调试tensor信息"""
        if self.debug:
            logger.info("%s: shape=%s, contiguous=%s, device=%s, dtype=%s",
                       name, tensor.shape, tensor.is_contiguous(), tensor.device, tensor.dtype)
    
    def detect_qwen2vl_3d_position_ids(self, position_ids: torch.Tensor) -> bool:
        """
        检测是否为Qwen2.5VL的3D position IDs
        
        Args:
            position_ids: 输入的position IDs tensor
            
        Returns:
            bool: 是否为3D position IDs (MRoPE格式)
        """
        return position_ids.dim() == 3 and position_ids.size(0) == 3
    
    def normalize_position_ids_format(
        self, 
        position_ids: torch.Tensor,
        target_format: str = "verl_standard"
    ) -> torch.Tensor:
        """
        标准化position IDs格式
        
        Args:
            position_ids: 输入position IDs
            target_format: 目标格式
                - "verl_standard": (3, batch_size, seq_len) - VERL标准格式
                - "huggingface": (batch_size, 3, seq_len) - HuggingFace格式
                - "2d_compatible": (batch_size, seq_len) - 2D兼容格式
                
        Returns:
            标准化后的position IDs tensor
        """
        if not self.detect_qwen2vl_3d_position_ids(position_ids):
            # 非3D position IDs，直接返回连续版本
            result = position_ids.contiguous()
            self._debug_tensor_info(result, f"normalize_non_3d_{target_format}")
            return result
        
        # 检查缓存
        cache_key = f"{self._get_cache_key(position_ids)}_{target_format}"
        if self.enable_cache and cache_key in self._cache:
            if self.debug:
                logger.info("Cache hit for %s", cache_key)
            return self._cache[cache_key]
        
        self._debug_tensor_info(position_ids, "input_3d")
        
        if target_format == "verl_standard":
            # VERL标准格式: (3, batch_size, seq_len)
            if position_ids.shape[0] == 3:
                # 已经是VERL格式
                result = position_ids.contiguous()
            else:
                # 从HuggingFace格式转换: (batch_size, 3, seq_len) -> (3, batch_size, seq_len)
                result = position_ids.transpose(0, 1).contiguous()
                
        elif target_format == "huggingface":
            # HuggingFace格式: (batch_size, 3, seq_len)
            if position_ids.shape[0] == 3:
                # 从VERL格式转换: (3, batch_size, seq_len) -> (batch_size, 3, seq_len)
                result = position_ids.transpose(0, 1).contiguous()
            else:
                # 已经是HuggingFace格式
                result = position_ids.contiguous()
                
        elif target_format == "2d_compatible":
            # 2D兼容格式: 提取第一个维度作为标准position IDs
            if position_ids.shape[0] == 3:
                # VERL格式: (3, batch_size, seq_len) -> (batch_size, seq_len)
                result = position_ids[0].contiguous()
            else:
                # HuggingFace格式: (batch_size, 3, seq_len) -> (batch_size, seq_len)
                result = position_ids[:, 0, :].contiguous()
        else:
            raise ValueError(f"Unsupported target format: {target_format}")
        
        # 缓存结果
        if self.enable_cache:
            self._cache[cache_key] = result
        
        self._debug_tensor_info(result, f"output_{target_format}")
        return result
    
    def prepare_for_ulysses_communication(
        self, 
        position_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        为Ulysses序列并行通信准备position IDs
        
        确保tensor连续性，解决all_gather等分布式操作的问题
        
        Args:
            position_ids: 输入position IDs
            
        Returns:
            准备好的position IDs tensor (保证连续性)
        """
        if self.detect_qwen2vl_3d_position_ids(position_ids):
            # 3D position IDs: 转换为VERL标准格式并确保连续性
            result = self.normalize_position_ids_format(position_ids, "verl_standard")
        else:
            # 2D position IDs: 直接确保连续性
            result = position_ids.contiguous()
        
        # 验证连续性
        if not result.is_contiguous():
            logger.warning("Position IDs not contiguous after preparation, forcing contiguous")
            result = result.contiguous()
        
        self._debug_tensor_info(result, "ulysses_ready")
        return result
    
    def prepare_for_flash_attention(
        self, 
        position_ids: torch.Tensor,
        sp_size: int = 1
    ) -> torch.Tensor:
        """
        为Flash Attention准备position IDs
        
        Args:
            position_ids: 输入position IDs
            sp_size: 序列并行大小
            
        Returns:
            准备好的position IDs tensor
        """
        if sp_size <= 1:
            # 无序列并行，直接返回连续版本
            return position_ids.contiguous()
        
        if self.detect_qwen2vl_3d_position_ids(position_ids):
            # 3D position IDs在序列并行环境下需要特殊处理
            # 这里先转换为标准格式，具体的通信在flash attention中处理
            result = self.normalize_position_ids_format(position_ids, "2d_compatible")
        else:
            result = position_ids.contiguous()
        
        self._debug_tensor_info(result, "flash_attention_ready")
        return result
    
    def validate_tensor_properties(
        self, 
        position_ids: torch.Tensor,
        expected_properties: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        验证tensor属性
        
        Args:
            position_ids: 要验证的tensor
            expected_properties: 期望的属性字典
            
        Returns:
            验证结果字典
        """
        properties = {
            'shape': position_ids.shape,
            'device': position_ids.device,
            'dtype': position_ids.dtype,
            'is_contiguous': position_ids.is_contiguous(),
            'requires_grad': position_ids.requires_grad,
            'is_3d_mrope': self.detect_qwen2vl_3d_position_ids(position_ids)
        }
        
        validation_result = {
            'properties': properties,
            'valid': True,
            'issues': []
        }
        
        # 基本验证
        if not position_ids.is_contiguous():
            validation_result['issues'].append("Tensor is not contiguous")
            validation_result['valid'] = False
        
        if position_ids.dim() not in [2, 3]:
            validation_result['issues'].append(f"Unexpected dimension: {position_ids.dim()}")
            validation_result['valid'] = False
        
        # 期望属性验证
        if expected_properties:
            for key, expected_value in expected_properties.items():
                if key in properties and properties[key] != expected_value:
                    validation_result['issues'].append(
                        f"{key} mismatch: expected {expected_value}, got {properties[key]}"
                    )
                    validation_result['valid'] = False
        
        if self.debug:
            logger.info("Validation result: %s", validation_result)
        
        return validation_result


# 全局单例实例
_position_ids_manager = None


def get_position_ids_manager(
    enable_cache: bool = True, 
    debug: bool = False
) -> PositionIDsManager:
    """获取全局Position IDs管理器实例"""
    global _position_ids_manager
    if _position_ids_manager is None:
        _position_ids_manager = PositionIDsManager(enable_cache=enable_cache, debug=debug)
    return _position_ids_manager


def prepare_position_ids_for_ulysses(position_ids: torch.Tensor) -> torch.Tensor:
    """便捷函数：为Ulysses序列并行准备position IDs"""
    manager = get_position_ids_manager()
    return manager.prepare_for_ulysses_communication(position_ids)


def prepare_position_ids_for_flash_attention(
    position_ids: torch.Tensor, 
    sp_size: int = 1
) -> torch.Tensor:
    """便捷函数：为Flash Attention准备position IDs"""
    manager = get_position_ids_manager()
    return manager.prepare_for_flash_attention(position_ids, sp_size)