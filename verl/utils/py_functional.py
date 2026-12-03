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
Contain small python utility functions
"""

import importlib.util
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Union, Optional, Tuple

import numpy as np
import yaml
from yaml import Dumper
import socket
import tempfile
import zipfile
import glob


def is_sci_notation(number: float) -> bool:
    pattern = re.compile(r"^[+-]?\d+(\.\d*)?[eE][+-]?\d+$")
    return bool(pattern.match(str(number)))


def float_representer(dumper: Dumper, number: Union[float, np.float32, np.float64]):
    if is_sci_notation(number):
        value = str(number)
        if "." not in value and "e" in value:
            value = value.replace("e", ".0e", 1)
    else:
        value = str(round(number, 3))

    return dumper.represent_scalar("tag:yaml.org,2002:float", value)


yaml.add_representer(float, float_representer)
yaml.add_representer(np.float32, float_representer)
yaml.add_representer(np.float64, float_representer)


@lru_cache
def is_package_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def union_two_dict(dict1: Dict[str, Any], dict2: Dict[str, Any]) -> Dict[str, Any]:
    """Union two dict. Will throw an error if there is an item not the same object with the same key."""
    for key in dict2.keys():
        if key in dict1:
            assert dict1[key] == dict2[key], f"{key} in dict1 and dict2 are not the same object"

        dict1[key] = dict2[key]

    return dict1


def append_to_dict(data: Dict[str, List[Any]], new_data: Dict[str, Any]) -> None:
    """Append dict to a dict of list."""
    for key, val in new_data.items():
        if key not in data:
            data[key] = []

        data[key].append(val)


def unflatten_dict(data: Dict[str, Any], sep: str = "/") -> Dict[str, Any]:
    unflattened = {}
    for key, value in data.items():
        pieces = key.split(sep)
        pointer = unflattened
        for piece in pieces[:-1]:
            if piece not in pointer:
                pointer[piece] = {}

            pointer = pointer[piece]

        pointer[pieces[-1]] = value

    return unflattened


def flatten_dict(data: Dict[str, Any], parent_key: str = "", sep: str = "/") -> Dict[str, Any]:
    flattened = {}
    for key, value in data.items():
        new_key = parent_key + sep + key if parent_key else key
        if isinstance(value, dict):
            flattened.update(flatten_dict(value, new_key, sep=sep))
        else:
            flattened[new_key] = value

    return flattened


def convert_dict_to_str(data: Dict[str, Any]) -> str:
    return yaml.dump(data, indent=2)


def get_hostname_and_ip():
    """Returns the hostname and IP address of the current machine."""
    hostname = socket.gethostname()
    try:
        ip_address = socket.gethostbyname(hostname)
    except socket.gaierror:
        ip_address = "127.0.0.1" # Fallback for environments without a resolvable hostname
    return hostname, ip_address


def get_from_dict(data_dict: Dict, map_list: List[str]) -> Any:
    for k in map_list:
        data_dict = data_dict[k]


# Create zip file with all Python files
def create_python_package_zip():
    """
    Create a zip file containing all Python files in the current directory
    while preserving the directory structure.
    Special handling for OSWorld: includes ALL files, not just .py files.
    """
    # Get current working directory
    current_dir = os.getcwd()

    # Create temporary zip file
    zip_filename = os.path.join(tempfile.gettempdir(), 'async_verl_package.zip')

    print(f"Creating package zip file from: {current_dir}")
    print(f"Zip file location: {zip_filename}")

    # Directories to exclude from any packaging
    exclude_dirs = {'__pycache__', '.git', '.pytest_cache', 'node_modules', '.venv', 'venv'}

    with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # 1. Add all Python files from non-OSWorld directories
        for py_file in glob.glob(os.path.join(current_dir, '**/*.py'), recursive=True):
            # Skip if file doesn't exist (broken symlinks, etc.)
            if not os.path.isfile(py_file):
                continue

            rel_path = os.path.relpath(py_file, current_dir)

            # Skip if in OSWorld directory (handled separately)
            if rel_path.startswith('OSWorld/') or rel_path.startswith('OSWorld\\'):
                continue

            # Skip excluded directories
            if any(excl in rel_path.split(os.sep) for excl in exclude_dirs):
                continue

            zipf.write(py_file, rel_path)

        # 2. Add ALL files from OSWorld directory
        osworld_path = os.path.join(current_dir, 'OSWorld')
        if os.path.exists(osworld_path):
            print(f"Adding OSWorld directory (all files)...")
            osworld_file_count = 0

            for root, dirs, files in os.walk(osworld_path):
                # Remove excluded directories from dirs list (modifies in-place)
                dirs[:] = [d for d in dirs if d not in exclude_dirs]

                for file in files:
                    # Skip compiled Python files and hidden files
                    if file.endswith('.pyc') or file.startswith('.'):
                        continue

                    file_path = os.path.join(root, file)
                    if os.path.isfile(file_path):
                        rel_path = os.path.relpath(file_path, current_dir)
                        zipf.write(file_path, rel_path)
                        osworld_file_count += 1

            print(f"  Added {osworld_file_count} files from OSWorld")
        else:
            print(f"  Warning: OSWorld directory not found at {osworld_path}")

    print(f"Package zip created successfully: {zip_filename}")
    return zip_filename