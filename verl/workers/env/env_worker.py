import ast
import base64
import copy
import datetime
import logging
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from io import BytesIO

# Fix sys.path before importing desktop_env (must be before import)
# Ray's working_dir is at pwd, OSWorld is in pwd/OSWorld
# We need to add OSWorld/ to sys.path so 'desktop_env' is a top-level package
# This mimics what 'pip install -e .' does (registers desktop_env package)
_cwd = os.getcwd()
_osworld_path = os.path.join(_cwd, 'OSWorld')

if os.path.exists(_osworld_path):
    if _osworld_path not in sys.path:
        sys.path.insert(0, _osworld_path)
        print(f"[EnvWorker Init] Added {_osworld_path} to sys.path (position 0 to override installed packages)")
    else:
        print(f"[EnvWorker Init] {_osworld_path} already in sys.path")
else:
    print(f"[EnvWorker Init] WARNING: OSWorld not found at {_osworld_path}, will use installed package")
    print(f"[EnvWorker Init] Current working directory: {_cwd}")
    print(f"[EnvWorker Init] Directory contents: {os.listdir(_cwd)[:10]}")

import ray
import requests
import torch
from filelock import FileLock

# Import as 'desktop_env' directly (not OSWorld.desktop_env)
# because OSWorld/ is now in sys.path
from desktop_env.desktop_env import DesktopEnv

# Note: desktop_env location verification moved to EnvWorker.__init__()
# to avoid running on GPU nodes that don't need it

from qwen_vl_utils import process_vision_info

# Suppress Docker provider INFO logs
logging.getLogger("desktopenv.providers.docker.DockerProvider").setLevel(logging.WARNING)
logging.getLogger("desktopenv.providers.docker.DockerVMManager").setLevel(logging.WARNING)


uitars_system_prompt = """You are a GUI agent. You are given a task and your action history, with screenshots. You need to perform the next action to complete the task.

## Output Format
```
Thought: ...
Action: ...
```

## Action Space

click(start_box='<|box_start|>(x1,y1)<|box_end|>')
left_double(start_box='<|box_start|>(x1,y1)<|box_end|>')
right_single(start_box='<|box_start|>(x1,y1)<|box_end|>')
drag(start_box='<|box_start|>(x1,y1)<|box_end|>', end_box='<|box_start|>(x3,y3)<|box_end|>')
hotkey(key='')
type(content='xxx') # Use escape characters \\', \\\", and \\n in content part to ensure we can parse the content in normal python string format. If you want to submit your input, use \\n at the end of content. 
scroll(start_box='<|box_start|>(x1,y1)<|box_end|>', direction='down or up or right or left')
wait() #Sleep for 5s and take a screenshot to check for any changes.
finished(content='xxx') # Use escape characters \\', \\", and \\n in content part to ensure we can parse the content in normal python string format.

## Note
- Use English in `Thought` and `Action` part.
- Write a small plan and finally summarize your next action (with its target element) in one sentence in `Thought` part.

## User Instruction
{instruction}
"""

# OpenCUA L2 system prompt (Thought + Action + Code format)
# Coordinates: qwen25 (uses smart_resize with factor=28, min_pixels=3136, max_pixels=12845056)
opencua_system_prompt = """You are a GUI agent. You are given a task, a screenshot of the screen and your previous interactions with the computer. You need to predict the next action to take to complete the task.

## General Instructions
You can use the mouse, keyboard, and other functionalities of the computer. When the mouse is moved or a button is clicked at a certain coordinate, the coordinates are pixel-based, measured from the top-left corner of the screen to the bottom-right, with only positive values allowed.

## Output Format
```
# Step N:
## Thought:
{thought}
## Action:
{action}
## Code:
```python
{code}
```
```

## Thought Guidelines
Think step by step:
- Describe which elements you see on the screen.
- Describe what action you should perform.
- Explain why you chose this particular action over alternatives.
- If you encounter any issues or errors, explain how you plan to handle them.

## Action Space
Action must be one of:
- `type`: Type a string using the keyboard.
- `key`: Press a single key like 'enter', 'backspace', 'ctrl+c', etc.
- `click`: Click at coordinates (x, y).
- `double_click`: Double-click at coordinates (x, y).
- `right_click`: Right-click at coordinates (x, y).
- `scroll_down`: Scroll down at current position.
- `scroll_up`: Scroll up at current position.
- `drag`: Drag from (x1, y1) to (x2, y2).
- `wait`: Wait for the screen to update.
- `terminate`: Complete or fail the task.

## Code Instructions
You MUST use `pyautogui` for keyboard and mouse actions.
- `pyautogui.click(x, y)` - click at position
- `pyautogui.doubleClick(x, y)` - double click
- `pyautogui.rightClick(x, y)` - right click
- `pyautogui.write('text')` - type text (ASCII only)
- `pyautogui.typewrite('text')` - type text character by character
- `pyautogui.press('key')` - press a single key
- `pyautogui.hotkey('ctrl', 'c')` - press key combination
- `pyautogui.scroll(clicks, x, y)` - scroll (negative=down, positive=up)
- `pyautogui.moveTo(x, y)` - move mouse
- `pyautogui.drag(xOffset, yOffset)` - drag relative
- `computer.wait()` - wait for screen update
- `computer.terminate(status="success")` - task completed successfully
- `computer.terminate(status="failure")` - task failed

## User Instruction
{instruction}
"""

FINISH_WORD = "finished"
WAIT_WORD = "wait"
ENV_FAIL_WORD = "error_env"
CALL_USER = "call_user"

IMAGE_FACTOR = 28
MIN_PIXELS = 100 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28
MAX_RATIO = 200

# qwen25 coordinate constants for OpenCUA
QWEN25_FACTOR = 28
QWEN25_MIN_PIXELS = 3136  # 56 * 56
QWEN25_MAX_PIXELS = 12845056  # 14 * 14 * 4 * 1280 ≈ 1.28M


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 56 * 56,
    max_pixels: int = 14 * 14 * 4 * 1280,
):
    """Rescales dimensions so that:
    1. Both dimensions are divisible by 'factor'.
    2. Total pixels is within [min_pixels, max_pixels].
    3. Aspect ratio is maintained as closely as possible.

    Used for qwen25 coordinate system in OpenCUA.
    """
    h_bar = max(1, round(height / factor)) * factor
    w_bar = max(1, round(width / factor)) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(1, math.floor(height / beta / factor)) * factor
        w_bar = max(1, math.floor(width / beta / factor)) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


# 定义一个函数来解析每个 action
def parse_action(action_str):
    try:
        # 解析字符串为 AST 节点
        node = ast.parse(action_str, mode='eval')

        # 确保节点是一个表达式
        if not isinstance(node, ast.Expression):
            raise ValueError("Not an expression")

        # 获取表达式的主体
        call = node.body

        # 确保主体是一个函数调用
        if not isinstance(call, ast.Call):
            raise ValueError("Not a function call")

        # 获取函数名
        if isinstance(call.func, ast.Name):
            func_name = call.func.id
        elif isinstance(call.func, ast.Attribute):
            func_name = call.func.attr
        else:
            func_name = None

        # 获取关键字参数
        kwargs = {}
        for kw in call.keywords:
            key = kw.arg
            # 处理不同类型的值，这里假设都是常量
            if isinstance(kw.value, ast.Constant):
                value = kw.value.value
            elif isinstance(kw.value, ast.Str):  # 兼容旧版本 Python
                value = kw.value.s
            else:
                value = None
            kwargs[key] = value

        return {
            'function': func_name,
            'args': kwargs
        }

    except Exception as e:
        print(f"Failed to parse action '{action_str}': {e}")
        return None

def escape_single_quotes(text):
    # 匹配未转义的单引号（不匹配 \\'）
    pattern = r"(?<!\\)'"
    return re.sub(pattern, r"\\'", text)


def round_by_factor(number: int, factor: int) -> int:
    """Returns the closest integer to 'number' that is divisible by 'factor'."""
    return round(number / factor) * factor


def ceil_by_factor(number: int, factor: int) -> int:
    """Returns the smallest integer greater than or equal to 'number' that is divisible by 'factor'."""
    return math.ceil(number / factor) * factor


def floor_by_factor(number: int, factor: int) -> int:
    """Returns the largest integer less than or equal to 'number' that is divisible by 'factor'."""
    return math.floor(number / factor) * factor

def linear_resize(
    height: int, width: int, factor: int = IMAGE_FACTOR, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS
) -> tuple[int, int]:
    if width * height > max_pixels:
        """
        如果图片超过/低于像素限制，则计算一个缩放因子resize_factor，使图片的像素数缩小到等于或小于max_pixels。这个缩放因子是通过开平方根计算的，确保纵横比保持不变,这样原始的相对坐标可以不经转换直接复用
        """
        resize_factor = math.sqrt(max_pixels / (width * height))
        width, height = int(width * resize_factor), int(height * resize_factor)
    if width * height < min_pixels:
        resize_factor = math.sqrt(min_pixels / (width * height))
        width, height = math.ceil(width * resize_factor), math.ceil(height * resize_factor)

    return height, width

def smart_resize(
    height: int, width: int, factor: int = IMAGE_FACTOR, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS
) -> tuple[int, int]:
    """
    Rescales the image so that the following conditions are met:

    1. Both dimensions (height and width) are divisible by 'factor'.

    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].

    3. The aspect ratio of the image is maintained as closely as possible.
    """
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar



def parse_action_to_structure_output(text, factor, origin_resized_height, origin_resized_width, model_type, max_pixels=16384*28*28, min_pixels=100*28*28):
    text = text.strip()
    if model_type == "qwen25vl":
        smart_resize_height, smart_resize_width = smart_resize(origin_resized_height, origin_resized_width, factor=IMAGE_FACTOR, min_pixels=min_pixels, max_pixels=max_pixels)

    # 正则表达式匹配 Action 字符串
    if text.startswith("Thought:"):
        thought_pattern = r"Thought: (.+?)(?=\s*Action:|$)"
        thought_hint = "Thought: "
    elif text.startswith("Reflection:"):
        thought_pattern = r"Reflection: (.+?)Action_Summary: (.+?)(?=\s*Action:|$)"
        thought_hint = "Reflection: "
    elif text.startswith("Action_Summary:"):
        thought_pattern = r"Action_Summary: (.+?)(?=\s*Action:|$)"
        thought_hint = "Action_Summary: "
    else:
        thought_pattern = r"Thought: (.+?)(?=\s*Action:|$)"
        thought_hint = "Thought: "
    reflection, thought = None, None
    thought_match = re.search(thought_pattern, text, re.DOTALL)
    if thought_match:
        if len(thought_match.groups()) == 1:
            thought = thought_match.group(1).strip()
        elif len(thought_match.groups()) == 2:
            thought = thought_match.group(2).strip()
            reflection = thought_match.group(1).strip()
    assert "Action:" in text
    action_str = text.split("Action:")[-1]

    tmp_all_action = action_str.split("\n\n")
    all_action = []
    for action_str in tmp_all_action:
        if "type(content" in action_str:
            # 正则表达式匹配 content 中的字符串并转义单引号
            def escape_quotes(match):
                content = match.group(1)  # 获取 content 的值
                return content

            # 使用正则表达式进行替换
            pattern = r"type\(content='(.*?)'\)"  # 匹配 type(content='...')
            content = re.sub(pattern, escape_quotes, action_str)

            # 处理字符串
            action_str = escape_single_quotes(content)
            action_str = "type(content='" + action_str + "')"
        elif "finished(content" in action_str:
            def escape_quotes(match):
                content = match.group(1)  # 获取 content 的值
                return content

            # 使用正则表达式进行替换
            pattern = r"finished\(content='(.*?)'\)"  # 匹配 type(content='...')
            content = re.sub(pattern, escape_quotes, action_str)

            # 处理字符串
            action_str = escape_single_quotes(content)
            action_str = "finished(content='" + action_str + "')"

        all_action.append(action_str)

    parsed_actions = [parse_action(action.replace("\n","\\n").lstrip()) for action in all_action]
    actions = []
    for action_instance, raw_str in zip(parsed_actions, all_action):
        if action_instance == None:
            print(f"Action can't parse: {raw_str}")
            raise ValueError(f"Action can't parse: {raw_str}")
        action_type = action_instance["function"]
        params = action_instance["args"]

        # import pdb; pdb.set_trace()
        action_inputs = {}
        for param_name, param in params.items():
            if param == "": continue
            param = param.lstrip()  # 去掉引号和多余的空格
            # 处理start_box或者end_box参数格式 '<bbox>x1 y1 x2 y2</bbox>'
            action_inputs[param_name.strip()] = param

            if "start_box" in param_name or "end_box" in param_name:
                ori_box = param
                # Remove parentheses and split the string by commas
                numbers = ori_box.replace("(", "").replace(")", "").split(",")

                # Convert to float and scale by 1000
                # Qwen2.5vl output absolute coordinates, qwen2vl output relative coordinates
                if model_type == "qwen25vl":
                    float_numbers = []
                    for num_idx, num in enumerate(numbers):
                        num = float(num)
                        if (num_idx + 1) % 2 == 0:
                            float_numbers.append(float(num/smart_resize_height))
                        else:
                            float_numbers.append(float(num/smart_resize_width))
                else:
                    float_numbers = [float(num) / factor for num in numbers]

                if len(float_numbers) == 2:
                    float_numbers = [float_numbers[0], float_numbers[1], float_numbers[0], float_numbers[1]]
                action_inputs[param_name.strip()] = str(float_numbers)

        # import pdb; pdb.set_trace()
        actions.append({
            "reflection": reflection,
            "thought": thought,
            "action_type": action_type,
            "action_inputs": action_inputs,
            "text": text
        })
    return actions

def parsing_response_to_pyautogui_code(responses, image_height: int, image_width:int, input_swap:bool=True) -> str:
    '''
    将M模型的输出解析为OSWorld中的action，生成pyautogui代码字符串
    参数:
        response: 包含模型输出的字典，结构类似于：
        {
            "action_type": "hotkey",
            "action_inputs": {
                "hotkey": "v ctrl",
                "start_box": None,
                "end_box": None
            }
        }
    返回:
        生成的pyautogui代码字符串
    '''

    pyautogui_code = "import pyautogui\nimport time\n"
    if isinstance(responses, dict):
        responses = [responses]
    for response_id, response in enumerate(responses):
        if "observation" in response:
            observation = response["observation"]
        else:
            observation = ""

        if "thought" in response:
            thought = response["thought"]
        else:
            thought = ""

        if response_id == 0:
            pyautogui_code += f"'''\nObservation:\n{observation}\n\nThought:\n{thought}\n'''\n"
        else:
            pyautogui_code += "\ntime.sleep(1)\n"

        action_dict = response
        action_type = action_dict.get("action_type")
        action_inputs = action_dict.get("action_inputs", {})

        if action_type == "hotkey":
            # Parsing hotkey action
            if "key" in action_inputs:
                hotkey = action_inputs.get("key", "")
            else:
                hotkey = action_inputs.get("hotkey", "")

            if hotkey == "arrowleft":
                hotkey = "left"

            elif hotkey == "arrowright":
                hotkey = "right"

            elif hotkey == "arrowup":
                hotkey = "up"

            elif hotkey == "arrowdown":
                hotkey = "down"

            if hotkey:
                # Handle other hotkeys
                keys = hotkey.split()  # Split the keys by space
                convert_keys = []
                for key in keys:
                    if key == "space":
                        key = ' '
                    convert_keys.append(key)
                pyautogui_code += f"\npyautogui.hotkey({', '.join([repr(k) for k in convert_keys])})"

        elif action_type == "press":
            # Parsing press action
            if "key" in action_inputs:
                key_to_press = action_inputs.get("key", "")
            else:
                key_to_press = action_inputs.get("press", "")

            if hotkey == "arrowleft":
                hotkey = "left"

            elif hotkey == "arrowright":
                hotkey = "right"

            elif hotkey == "arrowup":
                hotkey = "up"

            elif hotkey == "arrowdown":
                hotkey = "down"

            elif hotkey == "space":
                hotkey = " "

            if key_to_press:
                # Simulate pressing a single key
                pyautogui_code += f"\npyautogui.press({repr(key_to_press)})"

        elif action_type == "keyup":
            key_to_up = action_inputs.get("key", "")
            pyautogui_code += f"\npyautogui.keyUp({repr(key_to_up)})"

        elif action_type == "keydown":
            key_to_down = action_inputs.get("key", "")
            pyautogui_code += f"\npyautogui.keyDown({repr(key_to_down)})"

        elif action_type == "type":
            # Parsing typing action using clipboard
            content = action_inputs.get("content", "")
            content = escape_single_quotes(content)
            stripped_content = content
            if content.endswith("\n") or content.endswith("\\n"):
                stripped_content = stripped_content.rstrip("\\n").rstrip("\n")
            if content:
                if input_swap:
                    pyautogui_code += "\nimport pyperclip"
                    pyautogui_code += f"\npyperclip.copy('{stripped_content}')"
                    pyautogui_code += "\npyautogui.hotkey('ctrl', 'v')"
                    pyautogui_code += "\ntime.sleep(0.5)\n"
                    if content.endswith("\n") or content.endswith("\\n"):
                        pyautogui_code += "\npyautogui.press('enter')"
                else:
                    pyautogui_code += f"\npyautogui.write('{stripped_content}', interval=0.1)"
                    pyautogui_code += "\ntime.sleep(0.5)\n"
                    if content.endswith("\n") or content.endswith("\\n"):
                        pyautogui_code += "\npyautogui.press('enter')"


        elif action_type in ["drag", "select"]:
            # Parsing drag or select action based on start and end_boxes
            start_box = action_inputs.get("start_box")
            end_box = action_inputs.get("end_box")
            if start_box and end_box:
                x1, y1, x2, y2 = eval(start_box)  # Assuming box is in [x1, y1, x2, y2]
                sx = round(float((x1 + x2) / 2) * image_width, 3)
                sy = round(float((y1 + y2) / 2) * image_height, 3)
                x1, y1, x2, y2 = eval(end_box)  # Assuming box is in [x1, y1, x2, y2]
                ex = round(float((x1 + x2) / 2) * image_width, 3)
                ey = round(float((y1 + y2) / 2) * image_height, 3)
                pyautogui_code += (
                    f"\npyautogui.moveTo({sx}, {sy})\n"
                    f"\npyautogui.dragTo({ex}, {ey}, duration=1.0)\n"
                )

        elif action_type == "scroll":
            # Parsing scroll action
            start_box = action_inputs.get("start_box")
            if start_box:
                x1, y1, x2, y2 = eval(start_box)  # Assuming box is in [x1, y1, x2, y2]
                x = round(float((x1 + x2) / 2) * image_width, 3)
                y = round(float((y1 + y2) / 2) * image_height, 3)

                # # 先点对应区域，再滚动
                # pyautogui_code += f"\npyautogui.click({x}, {y}, button='left')"
            else:
                x = None
                y = None
            direction = action_inputs.get("direction", "")

            if x == None:
                if "up" in direction.lower():
                    pyautogui_code += "\npyautogui.scroll(5)"
                elif "down" in direction.lower():
                    pyautogui_code += "\npyautogui.scroll(-5)"
            else:
                if "up" in direction.lower():
                    pyautogui_code += f"\npyautogui.scroll(5, x={x}, y={y})"
                elif "down" in direction.lower():
                    pyautogui_code += f"\npyautogui.scroll(-5, x={x}, y={y})"

        elif action_type in ["click", "left_single", "left_double", "right_single", "hover"]:
            # Parsing mouse click actions
            start_box = action_inputs.get("start_box")
            start_box = str(start_box)
            if start_box:
                start_box = eval(start_box)
                if len(start_box) == 4:
                    x1, y1, x2, y2 = start_box  # Assuming box is in [x1, y1, x2, y2]
                elif len(start_box) == 2:
                    x1, y1 = start_box
                    x2 = x1
                    y2 = y1
                x = round(float((x1 + x2) / 2) * image_width, 3)
                y = round(float((y1 + y2) / 2) * image_height, 3)
                if action_type == "left_single" or action_type == "click":
                    pyautogui_code += f"\npyautogui.click({x}, {y}, button='left')"
                elif action_type == "left_double":
                    pyautogui_code += f"\npyautogui.doubleClick({x}, {y}, button='left')"
                elif action_type == "right_single":
                    pyautogui_code += f"\npyautogui.click({x}, {y}, button='right')"
                elif action_type == "hover":
                    pyautogui_code += f"\npyautogui.moveTo({x}, {y})"

        elif action_type in ["finished"]:
            pyautogui_code = "DONE"

        else:
            pyautogui_code += f"\n# Unrecognized action type: {action_type}"

    return pyautogui_code


def add_box_token(input_string):
    # Step 1: Split the string into individual actions
    if "Action: " in input_string and "start_box=" in input_string:
        suffix = input_string.split("Action: ")[0] + "Action: "
        actions = input_string.split("Action: ")[1:]
        processed_actions = []
        for action in actions:
            action = action.strip()
            # Step 2: Extract coordinates (start_box or end_box) using regex
            coordinates = re.findall(r"(start_box|end_box)='\((\d+),\s*(\d+)\)'", action)

            updated_action = action  # Start with the original action
            for coord_type, x, y in coordinates:
                # Convert x and y to integers
                updated_action = updated_action.replace(f"{coord_type}='({x},{y})'", f"{coord_type}='<|box_start|>({x},{y})<|box_end|>'")
            processed_actions.append(updated_action)

        # Step 5: Reconstruct the final string
        final_string = suffix + "\n\n".join(processed_actions)
    else:
        final_string = input_string
    return final_string


import verl.utils.torch_functional as VF

from ...models.transformers.qwen2_vl import get_rope_index
from ...utils.tokenizer import get_processor, get_tokenizer


@ray.remote(num_cpus=1)
class EnvWorker():
    system_prompt = uitars_system_prompt


    ground_prompt = r"""Output only the coordinate of one point in your response. What element matches the following task: """

    def __init__(self, worker_idx, max_steps=15, config=None):
        self.worker_idx = worker_idx

        # Check if we should use new desktop_env API (check early to decide path validation)
        use_new_api = getattr(config.env, 'use_new_desktop_env', True)

        # Verify desktop_env is loaded from Ray working_dir (not installed package)
        # Only check on EnvWorker nodes (CPU nodes with docker), not GPU nodes
        # Skip this check when use_new_desktop_env is enabled (may use pip-installed package)
        import desktop_env
        _desktop_env_file = getattr(desktop_env, '__file__', None)
        if _desktop_env_file:
            if use_new_api:
                # When using new desktop_env API, we allow pip-installed package
                print(f"[EnvWorker {worker_idx}] ✓ desktop_env loaded from: {_desktop_env_file} (use_new_desktop_env=True, skipping Ray workdir check)")
            else:
                # Check it's from Ray working_dir (not site-packages)
                # Ray working_dir pattern: /tmp/ray/session_*/runtime_resources/working_dir_files/_ray_pkg_*/OSWorld/desktop_env
                is_from_ray_workdir = '/tmp/ray/session_' in _desktop_env_file and '/OSWorld/desktop_env' in _desktop_env_file
                is_from_site_packages = 'site-packages' in _desktop_env_file or '.venv' in _desktop_env_file

                assert is_from_ray_workdir and not is_from_site_packages, \
                    f"desktop_env loaded from wrong location!\n" \
                    f"  Expected: Ray working_dir with /OSWorld/desktop_env\n" \
                    f"  Actual:   {_desktop_env_file}\n" \
                    f"  is_from_ray_workdir: {is_from_ray_workdir}\n" \
                    f"  is_from_site_packages: {is_from_site_packages}\n" \
                    f"  This means OSWorld code updates won't be used. Check sys.path configuration."
                print(f"[EnvWorker {worker_idx}] ✓ desktop_env loaded from Ray working_dir: {_desktop_env_file}")
        else:
            print(f"[EnvWorker {worker_idx}] ⚠ Warning: Could not verify desktop_env location (no __file__ attribute)")

        self.step_timeout = 60
        self.config = config
        self.keepalive_thread = None
        self.keepalive_active = False
        self.screenshot_failed = False  # Track screenshot failures

        # Check if reconstruction mode is enabled
        self.use_reconstruction = getattr(config.worker.rollout, 'use_obs_messages_reconstruction', False)
        if self.use_reconstruction:
            print(f"[EnvWorker {worker_idx}] Reconstruction mode enabled - will skip process_message()")

        self.tokenizer = get_tokenizer(
            config.worker.actor.model.model_path,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
        )
        self.processor = get_processor(
            config.worker.actor.model.model_path,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
        )

        # 图像处理参数 - 从config中获取
        self.max_pixels = getattr(config.data, 'max_pixels', 921600)  # 默认921600
        self.min_pixels = getattr(config.data, 'min_pixels', 256)    # 默认256

        # Agent type: 'uitars' (default) or 'opencua'
        self.agent_type = getattr(config.worker.rollout, 'agent_type', 'uitars')
        self.model = self.agent_type  # For compatibility with model_type references

        # Select system prompt based on agent type
        if self.agent_type == 'opencua':
            EnvWorker.system_prompt = opencua_system_prompt
            print(f'[EnvWorker {worker_idx}] Using OpenCUA agent (qwen25 coordinates, L2 CoT)')
        else:
            EnvWorker.system_prompt = uitars_system_prompt
            print(f'[EnvWorker {worker_idx}] Using UI-TARS agent')

        print('Start to create desktop_env.')

        # Note: docker_vm_data symlink is now handled by DockerVMManager
        # use_new_api was already set earlier for path validation

        if use_new_api:
            # New API: symlink setup automatic, no provider_kwargs needed
            # Resource allocation (8G RAM, 8 cores) is now default in new version
            # Proxy configuration from config (disable_proxy=True means enable_proxy=False)
            disable_proxy = getattr(config.env, 'disable_proxy', True)
            enable_proxy = not disable_proxy

            self.env = DesktopEnv(
                provider_name="docker",
                action_space="pyautogui",
                screen_size=(1920, 1080),
                cache_dir=f"cache_dirs/cache_{self.worker_idx%8}",
                headless=True,
                os_type="Ubuntu",
                require_a11y_tree=False,
                enable_proxy=enable_proxy,  # Controlled by config.env.disable_proxy
                client_password="password",  # New parameter in updated desktop_env
            )
        else:
            # Old API: use provider_kwargs parameter
            provider_kwargs = {
                'privileged': True  # Enable privileged mode to bypass cgroup constraints
            }

            self.env = DesktopEnv(
                provider_name="docker",
                action_space="pyautogui",
                screen_size=(1920, 1080),
                cache_dir=f"cache_dirs/cache_{self.worker_idx%8}",
                headless=True,
                os_type="Ubuntu",
                require_a11y_tree=False,
                provider_kwargs=provider_kwargs,
            )

        # Set enable_recording from config (used by lib_run_single.py)
        self.env.enable_recording = getattr(config.env, 'enable_recording', False)

        self.is_init = False
        self.is_done = False
        self.max_steps = max_steps
        # self.parser = Qwen2VLParser()


        self.action_parse_res_factor = 1000
        self.model_type = "qwen25vl"
        # 注释掉硬编码的max_pixels和min_pixels，使用config中的值
        # self.max_pixels = 16384*28*28
        # self.min_pixels = 100*28*28

        self.instruction = None
        self.task_config = None
        self.step_counter = 0
        self.history_images = []
        self.history_messages = []

        self.reset_train_tensors()

        # Performance monitoring - 默认关闭，按需启用
        self._performance_monitoring_enabled = False
        self._current_monitored_task_id = None
        self._local_performance_logger = None

    def enable_performance_monitoring(self, task_id: str):
        """为特定task启用性能监控"""
        self._performance_monitoring_enabled = True
        self._current_monitored_task_id = task_id

        # 初始化performance logger - 不绑定filepath
        from verl.utils.performance_logger import PerformanceLogger
        self._local_performance_logger = PerformanceLogger()

        # 注册到decorator系统
        from verl.utils.performance_decorators import set_performance_logger
        set_performance_logger("default", self._local_performance_logger)

    def disable_performance_monitoring(self):
        """禁用性能监控"""
        self._performance_monitoring_enabled = False
        self._current_monitored_task_id = None
        self._local_performance_logger = None

        # 清理decorator注册
        from verl.utils.performance_decorators import set_performance_logger
        set_performance_logger("default", None)
    
    def get_worker_info(self):
        """Get basic information about this worker for verification."""
        return {
            "worker_type": "EnvWorker",
            "worker_idx": self.worker_idx,
            "is_init": self.is_init,
            "max_steps": self.max_steps
        }

    def reset_train_tensors(self):
        # for training
        self.input_ids = torch.zeros((0,), dtype=torch.int64)
        self.labels = torch.full((0,), -100, dtype=torch.int64)
        self.attention_mask = torch.zeros((0, ), dtype=torch.int64)

        self.pixel_values = None
        self.image_grid_thw = None
    
    def start_keepalive(self):
        """Start keepalive thread to prevent screen lock during model inference"""
        if self.keepalive_active:
            return
        
        self.keepalive_active = True
        
        def keepalive_loop():
            while self.keepalive_active:
                try:
                    # Send a harmless command to keep container active
                    if hasattr(self.env, 'controller'):
                        # Move mouse slightly to prevent screen lock
                        self.env.controller.execute_python_command("import pyautogui; pyautogui.moveRel(1, 0); pyautogui.moveRel(-1, 0)")
                except Exception as e:
                    print(f"Keepalive error in worker {self.worker_idx}: {e}")
                
                # Wait 30 seconds before next keepalive
                for _ in range(30):
                    if not self.keepalive_active:
                        break
                    time.sleep(1)
        
        self.keepalive_thread = threading.Thread(target=keepalive_loop)
        self.keepalive_thread.daemon = True
        self.keepalive_thread.start()
    
    def stop_keepalive(self):
        """Stop the keepalive thread"""
        if not self.keepalive_active:
            return
        
        self.keepalive_active = False
        if self.keepalive_thread:
            self.keepalive_thread.join(timeout=2)
            self.keepalive_thread = None
    

    def load_content(self, content):
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            return ''.join([self.load_content(c) for c in content])

        if isinstance(content, dict):
            if "text" in content:
                return content["text"]
            elif "image" in content:
                return "<|vision_start|><|image_pad|><|vision_end|>"

        raise ValueError(f"Unknown content type: {content}")

    def process_image(self, image):
        """处理图像大小，与OSWorldDataset中的ImageProcessMixin.process_image保持一致"""
        import math
        from PIL import Image
        from io import BytesIO
        
        # 处理不同的图像输入格式
        if isinstance(image, dict):
            image = Image.open(BytesIO(image["bytes"]))
        elif isinstance(image, bytes):
            image = Image.open(BytesIO(image))
        elif isinstance(image, str):
            image = Image.open(image)

        original_pixels = image.width * image.height
        
        # 如果图像过大，缩小到max_pixels
        if original_pixels > self.max_pixels:
            resize_factor = math.sqrt(self.max_pixels / original_pixels)
            width, height = int(image.width * resize_factor), int(image.height * resize_factor)
            image = image.resize((width, height))
            # print(f"    Resized from {image.width}x{image.height} to {width}x{height} (factor: {resize_factor:.3f})")

        # 如果图像过小，放大到min_pixels
        if (image.width * image.height) < self.min_pixels:
            resize_factor = math.sqrt(self.min_pixels / (image.width * image.height))
            width, height = int(image.width * resize_factor), int(image.height * resize_factor)
            image = image.resize((width, height))
            # print(f"    Resized from {image.width}x{image.height} to {width}x{height} (factor: {resize_factor:.3f})")

        # 确保图像是RGB模式
        if image.mode != "RGB":
            image = image.convert("RGB")

        return image

    def _get_screenshot_with_retry(self, max_retries: int = 3, timeout: int = 60) -> bytes:
        """Get screenshot from environment with retry on corruption.

        Args:
            max_retries: Maximum number of retry attempts
            timeout: Timeout in seconds for each screenshot attempt

        Returns:
            Screenshot bytes

        Raises:
            RuntimeError: If all retries fail or timeout
        """
        for attempt in range(max_retries):
            try:
                # Wrap screenshot call with timeout to prevent indefinite hangs
                executor = ThreadPoolExecutor(max_workers=1)
                future = executor.submit(self.env.controller.get_screenshot)
                try:
                    screenshot_bytes = future.result(timeout=timeout)
                except FuturesTimeoutError:
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise RuntimeError(f"Screenshot timed out after {timeout}s")
                finally:
                    executor.shutdown(wait=False)

                if screenshot_bytes is None:
                    if attempt < max_retries - 1:
                        print(f"[Worker {self.worker_idx}] Screenshot is None, retry {attempt + 1}/{max_retries}")
                        time.sleep(1)
                        continue
                    else:
                        raise RuntimeError("Failed to get screenshot after retries (None returned)")

                # Validate screenshot data integrity by attempting to open and load it
                from PIL import Image
                test_image = Image.open(BytesIO(screenshot_bytes))
                # Force load to detect corruption early
                test_image.load()

                return screenshot_bytes

            except (OSError, IOError, SyntaxError) as e:
                # PIL errors indicate corrupted image data (including SyntaxError for broken PNG)
                if attempt < max_retries - 1:
                    print(f"[Worker {self.worker_idx}] Screenshot corrupted: {e}, retry {attempt + 1}/{max_retries}")
                    time.sleep(1)
                else:
                    print(f"[Worker {self.worker_idx}] Screenshot still corrupted after {max_retries} retries")
                    raise RuntimeError(f"Failed to get valid screenshot after {max_retries} retries: {e}")

        raise RuntimeError(f"Failed to get screenshot after {max_retries} retries")

    def _resize_and_encode_screenshot(self, screenshot_bytes: bytes) -> str:
        """Resize screenshot to target dimensions and return base64.

        This method resizes images once at capture time to eliminate redundant
        resizing in downstream components (OSWorldDataset and process_message).

        Args:
            screenshot_bytes: Raw screenshot bytes from environment (typically 1920x1080)

        Returns:
            base64-encoded JPEG string of resized image
        """
        import math
        from io import BytesIO
        from PIL import Image
        import base64

        # Decode original screenshot (already validated by _get_screenshot_with_retry)
        image = Image.open(BytesIO(screenshot_bytes))
        original_pixels = image.width * image.height

        # Downscale if needed
        if original_pixels > self.max_pixels:
            resize_factor = math.sqrt(self.max_pixels / original_pixels)
            width = int(image.width * resize_factor)
            height = int(image.height * resize_factor)
            image = image.resize((width, height), Image.LANCZOS)

        # Upscale if needed
        if original_pixels < self.min_pixels:
            resize_factor = math.sqrt(self.min_pixels / original_pixels)
            width = int(image.width * resize_factor)
            height = int(image.height * resize_factor)
            image = image.resize((width, height), Image.LANCZOS)

        # Ensure RGB format
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Re-encode to base64 JPEG
        buffer = BytesIO()
        image.save(buffer, format='JPEG', quality=95)
        resized_bytes = buffer.getvalue()

        return base64.b64encode(resized_bytes).decode('utf-8')

    def process_message(self, message):
        processor = self.processor
        
        # Token追踪：记录处理前的状态
        tokens_before = self.input_ids.shape[0] if self.input_ids.numel() > 0 else 0
        
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            message, return_video_kwargs=True)

        # Images already resized by _resize_and_encode_screenshot() in reset()/step()
        # process_vision_info returns PIL Images that are already at correct dimensions

        input_ids = []
        labels = []
        attention_mask = []

        image_count = 0
        pixel_values = []
        image_grid_thw = []
        
        total_new_tokens = 0
        
        for turn_idx, msg in enumerate(message):
            role = msg['role']
            content = self.load_content(msg['content'])
            prompt = f'<|im_start|>{role}\n' + content + '<|im_end|>\n'

            cur_image_num = prompt.count("<|image_pad|>")
            if cur_image_num > 0:
                result = processor(image_inputs[image_count:image_count+cur_image_num], [prompt], add_special_tokens=False, return_tensors="pt")
                image_count += cur_image_num
            else:
                result = processor(None, [prompt], add_special_tokens=False, return_tensors="pt")

            cur_input_ids = result.pop('input_ids')[0]
            cur_attention_mask = result.pop('attention_mask')[0]
            
            # 收集当前turn的token信息
            cur_tokens = cur_input_ids.shape[0]
            total_new_tokens += cur_tokens
            
            if 'pixel_values' in result: # 10764, 1176
                pixel_values.append(result["pixel_values"])
            if 'image_grid_thw' in result:
                image_grid_thw.append(result["image_grid_thw"])


            input_ids.append(cur_input_ids)
            attention_mask.append(cur_attention_mask)
            if role in ["system", "user"]:
                labels.append(torch.full_like(cur_input_ids, -100))
            else:
                labels.append(cur_input_ids)

        input_ids = torch.cat(input_ids, dim=0)
        labels = torch.cat(labels, dim=0)
        attention_mask = torch.cat(attention_mask, dim=0)

        self.input_ids = torch.cat([self.input_ids, input_ids], dim=0)
        self.labels = torch.cat([self.labels, labels], dim=0)
        self.attention_mask = torch.cat([self.attention_mask, attention_mask], dim=0)

        pixel_values = torch.cat(pixel_values, dim=0) if len(pixel_values) > 0 else None
        image_grid_thw = torch.cat(image_grid_thw, dim=0) if len(image_grid_thw) > 0 else None

        if self.pixel_values is None:
            self.pixel_values = pixel_values
        else:
            if pixel_values is not None:
                self.pixel_values = torch.cat([self.pixel_values, pixel_values], dim=0)

        if self.image_grid_thw is None:
            self.image_grid_thw = image_grid_thw
        else:
            if image_grid_thw is not None:
                self.image_grid_thw = torch.cat([self.image_grid_thw, image_grid_thw], dim=0)

    def get_train_dict(self):
        import logging
        from verl.utils.performance_decorators import performance_context

        # In reconstruction mode, training data is not prepared in EnvWorker
        if self.use_reconstruction:
            raise RuntimeError(
                "get_train_dict() should not be called in reconstruction mode. "
                "Training tensors are prepared in dp_actor during reconstruction from obs_messages."
            )

        # Check if we're in stepwise mode
        use_stepwise_logprob = getattr(self.config.worker.actor, "use_stepwise_logprob", False)
        assert use_stepwise_logprob is False

        # Original 2D path for non-stepwise mode
        # 只有在启用监控时才进行性能追踪
        perf_enabled = self._performance_monitoring_enabled

        with performance_context(
            "post_processing.data_construction.train_dict_parallel",
            "post_processing",
            enabled=perf_enabled
        ):
            # 步骤1: 计算rope position indices (only for non-stepwise)
            with performance_context(
                "post_processing.data_construction.train_dict_parallel.rope_index_computation",
                "post_processing",
                enabled=perf_enabled
            ):
                position_ids = get_rope_index(
                        self.processor,
                        input_ids=self.input_ids,
                        image_grid_thw=self.image_grid_thw,
                        attention_mask=self.attention_mask,
                    )

            # 步骤2: 数据后处理（填充、截断等）
            with performance_context(
                "post_processing.data_construction.train_dict_parallel.postprocess_data",
                "post_processing",
                enabled=perf_enabled
            ):
                # Conditional padding based on enable_dynamic_padding configuration
                if not self.config.worker.rollout.enable_dynamic_padding:
                    # Fixed padding (original behavior)
                    input_ids, attention_mask, position_ids, labels = VF.postprocess_data(
                            input_ids=self.input_ids,
                            attention_mask=self.attention_mask,
                            position_ids=position_ids,
                            max_length=self.config.data.max_prompt_length,
                            pad_token_id=self.tokenizer.pad_token_id,
                            left_pad=True,
                            truncation='right',
                            labels=self.labels
                        )
                else:
                    # Dynamic padding - skip padding, let collate handle it
                    input_ids = self.input_ids
                    attention_mask = self.attention_mask
                    labels = self.labels
                    # position_ids already computed above

                # DEBUG: 在这里也添加调试信息
                logging.info(f"DEBUG: After padding logic - input_ids type: {type(input_ids)}, shape: {input_ids.shape if hasattr(input_ids, 'shape') else 'No shape'}")
                logging.info(f"DEBUG: self.input_ids shape: {self.input_ids.shape if hasattr(self.input_ids, 'shape') else 'No shape'}")

            # 步骤3: 构建输出数据字典
            with performance_context(
                "post_processing.data_construction.train_dict_parallel.dict_construction",
                "post_processing",
                enabled=perf_enabled
            ):
                data = {
                    'input_ids': input_ids,
                    'labels': labels,
                    'position_ids': position_ids,
                    'attention_mask': attention_mask,
                }
                if self.pixel_values is not None:
                    multi_modal_inputs = dict()
                    multi_modal_inputs['pixel_values'] = self.pixel_values
                    multi_modal_inputs['image_grid_thw'] = self.image_grid_thw
                    data['multi_modal_inputs'] = multi_modal_inputs

        return data

    def _replace_libreoffice_urls(self, task_config):
        """Replace Google Drive URLs with HuggingFace URLs for LibreOffice Calc tasks"""
        
        # Check if this is a libreoffice_calc task using snapshot field
        if task_config.get("snapshot") != "libreoffice_calc":
            return task_config
        
        # Deep copy to avoid modifying original
        modified_config = copy.deepcopy(task_config)
        task_id = modified_config.get("id", "")
        
        if "config" in modified_config:
            for config_item in modified_config["config"]:
                if config_item.get("type") == "download":
                    parameters = config_item.get("parameters", {})
                    files = parameters.get("files", [])
                    
                    for file_item in files:
                        # Check for various Google Drive URL formats
                        if "url" in file_item and any(domain in file_item["url"] for domain in ["drive.google.com", "drive.usercontent.google.com", "googleapis.com"]):
                            # Extract filename from path
                            filename = os.path.basename(file_item["path"])
                            
                            # Replace with HuggingFace URL
                            new_url = f"https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache/resolve/main/libreoffice_calc/{task_id}/{filename}"
                            
                            # Log the replacement for debugging
                            print(f"[LibreOffice URL Replace] Task {task_id}: Replacing Google Drive URL with HuggingFace")
                            print(f"  Old: {file_item['url'][:80]}...")
                            print(f"  New: {new_url}")
                            
                            file_item["url"] = new_url
        
        return modified_config



    def _is_googledrive_task(self, task_config) -> bool:
        """Check if task requires Google Drive setup (which can hang without credentials)."""
        config_list = task_config.get("config", [])
        for cfg in config_list:
            if cfg.get("type") == "googledrive":
                return True
        return False

    def reset(self, task_config):
        self.instruction = task_config.get("instruction", None)
        self.task_config = task_config
        self.step_counter = 0
        self.is_done = False
        self.screenshot_failed = False  # Reset screenshot failure flag
        task_id = task_config.get("id", "unknown")

        self.reset_train_tensors()

        # Skip Google Drive tasks - they hang without OAuth credentials
        if self._is_googledrive_task(task_config):
            print(f"[Worker {self.worker_idx}] Skipping Google Drive task {task_id} - OAuth not supported in headless mode")
            self.is_init = True
            self.is_done = True
            return {
                "env_idx": self.worker_idx,
                "obs_messages": None,
                "is_done": True,
                'format_reward': 0.0
            }

        # Timeout for env reset (seconds) - timeout once = failure
        RESET_TIMEOUT = 300  # 5 minutes

        trial_time = 0
        while trial_time < 8:
            try:
                print(f"Env reset attempt {trial_time + 1}/8 for worker {self.worker_idx}, task_id: {task_id}")

                # Wrap env.reset with timeout to prevent indefinite hangs
                # NOTE: Don't use 'with' context manager - it waits for threads on exit!
                executor = ThreadPoolExecutor(max_workers=1)
                future = executor.submit(self.env.reset, task_config)
                try:
                    obs = future.result(timeout=RESET_TIMEOUT)
                except FuturesTimeoutError:
                    # Timeout = immediate failure, no more retries
                    # Use wait=False to avoid blocking, cancel_futures=True to signal cancellation
                    executor.shutdown(wait=False, cancel_futures=True)
                    print(f"[Worker {self.worker_idx}] Env reset TIMEOUT after {RESET_TIMEOUT}s for task {task_id} - marking as failed")
                    self.is_init = True
                    self.is_done = True
                    return {
                        "env_idx": self.worker_idx,
                        "obs_messages": None,
                        "is_done": True,
                        'format_reward': 0.0
                    }
                finally:
                    # Clean shutdown for successful case
                    executor.shutdown(wait=False)

                print(f"Env reset successful on attempt {trial_time + 1} for worker {self.worker_idx}, task_id: {task_id}")
                break

            except Exception as e:
                trial_time += 1
                print(f"Env reset exception on attempt {trial_time}/8 for worker {self.worker_idx}, task_id: {task_id}: {e}")
                if trial_time == 1:
                    # Only print full traceback on first error
                    print(f'Env reset error details for task_id {task_id}: ', traceback.format_exc())

        if trial_time >= 8:
            self.is_init = True
            self.is_done = True
            print(f'Env reset failed after 8 trials for worker {self.worker_idx}, task_id: {task_id}')
            print('Task config: ', task_config)
            return {
                "env_idx": self.worker_idx,
                "obs_messages": None,
                "is_done": self.is_done,
                'format_reward': 0.0
            }

        # self.agent.reset()
        self.is_init = True

        # Get screenshot with retry mechanism and resize
        try:
            screenshot_bytes = self._get_screenshot_with_retry(max_retries=3)
            image_base64 = self._resize_and_encode_screenshot(screenshot_bytes)
        except RuntimeError as e:
            print(f"[Worker {self.worker_idx}] Failed to get valid screenshot in reset: {e}")
            return {
                "env_idx": self.worker_idx,
                "obs_messages": None,
                "is_done": True,
                'format_reward': 0.0
            }

        init_messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "Your are a helpful assistant."
                    }
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": self.system_prompt.format(instruction=self.instruction)
                    }
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": f"data:image/jpeg;base64,{image_base64}",
                        "min_pixels": 3136,
                        "max_pixels": 2116800,
                    }
                ]
            }
        ]

        # Store resized base64 instead of original bytes
        self.history_images = [image_base64]
        self.history_messages = init_messages

        # Skip tokenization in reconstruction mode (will be done in dp_actor)
        if not self.use_reconstruction:
            self.process_message(init_messages)

        # Log successful completion at INFO level
        trials_info = f" (took {trial_time + 1} attempts)" if trial_time > 0 else ""
        
        # since the prediction time can be very long for multienv, we pause the env to avoid automatically locking screen.
        # self.env.pause()
        return {
            'env_idx': self.worker_idx,
            'obs_messages': self.history_messages,
            'is_done': self.is_done,
            'format_reward': 0.0
        }

    def _project_qwen25_coordinates(self, code: str, screen_width: int = 1920, screen_height: int = 1080) -> str:
        """Project qwen25 coordinates to absolute screen coordinates.

        OpenCUA uses qwen25 coordinate system based on smart_resize dimensions.
        This method converts those coordinates to absolute screen pixels.
        """
        # Calculate qwen25 resized dimensions
        resized_h, resized_w = smart_resize(
            height=screen_height,
            width=screen_width,
            factor=QWEN25_FACTOR,
            min_pixels=QWEN25_MIN_PIXELS,
            max_pixels=QWEN25_MAX_PIXELS
        )

        # Pattern to match pyautogui coordinate functions
        # Matches: pyautogui.click(x, y), pyautogui.moveTo(x, y), etc.
        pattern = r'(pyautogui\.(?:click|doubleClick|rightClick|moveTo|dragTo))\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)'

        def project_coords(match):
            func = match.group(1)
            x = float(match.group(2))
            y = float(match.group(3))
            # Project from qwen25 space to screen space
            abs_x = int(x / resized_w * screen_width)
            abs_y = int(y / resized_h * screen_height)
            return f'{func}({abs_x}, {abs_y}'

        return re.sub(pattern, project_coords, code)

    def _parse_opencua_response(self, prediction: str) -> tuple:
        """Parse OpenCUA response format and extract executable code.

        OpenCUA format:
        ```
        # Step N:
        ## Thought:
        {thought}
        ## Action:
        {action}
        ## Code:
        ```python
        {code}
        ```
        ```

        Returns:
            tuple: (actions: List[str], format_reward: float)
                - actions: List of PyAutoGUI code or special actions ['DONE', 'WAIT', 'FAIL']
                - format_reward: 0.0 for valid format, -1.0 for parse errors
        """
        try:
            # Extract code block (```python or ```code or ```)
            code_match = re.search(r'```(?:python|code)?\s*(.*?)\s*```', prediction, re.DOTALL)
            if not code_match:
                print(f'[OpenCUA Parse] No code block found in: {prediction[:200]}...')
                return ['DONE'], -1.0

            code = code_match.group(1).strip()

            # Detect special actions (case-insensitive)
            code_lower = code.lower()
            if 'computer.wait' in code_lower:
                return ['WAIT'], 0.0
            elif 'computer.terminate' in code_lower:
                if 'failure' in code_lower:
                    return ['FAIL'], 0.0
                return ['DONE'], 0.0

            # Project qwen25 coordinates to absolute screen coordinates
            projected_code = self._project_qwen25_coordinates(code)

            return [projected_code], 0.0

        except Exception as e:
            print(f'[OpenCUA Parse] Error parsing response: {e}')
            print(f'[OpenCUA Parse] Prediction was: {prediction[:200]}...')
            return ['DONE'], -1.0

    def step(self, prediction):

        self.is_init = False
        
        # Stop keepalive when we start executing actions
        self.stop_keepalive()

        # 1. parse to structure output, might exception
        # 2. parse to pyautogui code, might excpetion
        # 3. env.step, might timeout
        # 4. check the output format(if format is wrong/timeout/exception, return DONE)

        origin_resized_height = obs_image_height = 1080
        origin_resized_width = obs_image_width = 1920

        # Branch on agent_type for parsing
        if self.agent_type == 'opencua':
            # OpenCUA: direct PyAutoGUI code in markdown code blocks
            actions, format_reward = self._parse_opencua_response(prediction)
        else:
            # UI-TARS: structured action format with box tokens
            try:
                parsed_responses = parse_action_to_structure_output(
                    prediction,
                    self.action_parse_res_factor,
                    origin_resized_height,
                    origin_resized_width,
                    self.model_type,
                    self.max_pixels,
                    self.min_pixels
                )

                actions = []
                for parsed_response in parsed_responses:
                    if "action_type" in parsed_response:
                        if parsed_response["action_type"] == FINISH_WORD:
                            actions = ['DONE']
                            break

                        elif parsed_response["action_type"] == WAIT_WORD:
                            actions = ['WAIT']
                            break

                        elif parsed_response["action_type"] == ENV_FAIL_WORD:
                            actions = ['FAIL']
                            break

                        elif parsed_response["action_type"] == CALL_USER:
                            actions = ['FAIL']
                            break

                    pyautogui_code = parsing_response_to_pyautogui_code(
                        parsed_response,
                        obs_image_height,
                        obs_image_width,
                        False # input_swap = False, don't use pyperclip
                    )
                    actions.append(pyautogui_code)

                format_reward = 0.0
            except:
                print('Parse action error: ', prediction)
                print('Error traceback: ', traceback.format_exc())
                format_reward = -1.0
                actions = ['DONE'] # error output format, stop the trajectory immediately

        action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")

        # self.env.unpause()
        for action in actions:
            try:
                obs, reward, step_done, info = self.env.step(action, pause=0.5)
            except ConnectionError as e:
                # Handle screenshot failure during step
                task_id = self.task_config.get('id', 'unknown')
                print(f"Screenshot failure during step in env {self.worker_idx} for task {task_id}: {e}")
                self.is_done = True
                self.screenshot_failed = True
                format_reward = 0.0
                # Process the last message for training data (skip in reconstruction mode)
                if not self.use_reconstruction:
                    self.process_message(self.history_messages[-1:] if self.history_messages else [])
                return {
                    'env_idx': self.worker_idx,
                    'obs_messages': None,
                    'is_done': self.is_done,
                    'format_reward': format_reward
                }

            if step_done:
                self.is_done = True

            self.step_counter += 1
            if self.step_counter == self.max_steps:
                self.is_done = True

            step_data = {
                "step_num": self.step_counter,
                "action": action,
                "reward": reward,
                "done": step_done,
                "info": info,
                "action_timestamp": action_timestamp,
            }

            # self.env.pause()

        self.history_messages.append({
            "role": "assistant",
            "content": [{
                "type": "text",
                "text": add_box_token(prediction)
            }]
        })
        if not self.is_done:
            # Get screenshot with retry mechanism to handle corruption
            try:
                screenshot_bytes = self._get_screenshot_with_retry(max_retries=3)
                image_base64 = self._resize_and_encode_screenshot(screenshot_bytes)
            except RuntimeError as e:
                print(f"[Worker {self.worker_idx}] Failed to get valid screenshot in step for task {self.task_config['id']}: {e}")
                self.is_done = True
                self.screenshot_failed = True
                format_reward = 0.0
                # Process the last message for training data (skip in reconstruction mode)
                if not self.use_reconstruction:
                    self.process_message(self.history_messages[-1:]) # gpt answer only
                return {
                    'env_idx': self.worker_idx,
                    'obs_messages': None,
                    'is_done': self.is_done,
                    'format_reward': format_reward
                }

            # Store resized base64 instead of original bytes
            self.history_images.append(image_base64)

            self.history_messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": f"data:image/jpeg;base64,{image_base64}",
                        "min_pixels": 3136,
                        "max_pixels": 2116800,
                    }
                ]
            })
            # Skip tokenization in reconstruction mode (will be done in dp_actor)
            if not self.use_reconstruction:
                self.process_message(self.history_messages[-2:]) # gpt answer + next image

            # Restart keepalive for next model inference
            self.start_keepalive()
            
            return {
                'env_idx': self.worker_idx,
                'obs_messages': self.history_messages,
                'is_done': self.is_done,
                'format_reward': format_reward
            }
        else:
            # Skip tokenization in reconstruction mode (will be done in dp_actor)
            if not self.use_reconstruction:
                self.process_message(self.history_messages[-1:]) # gpt answer only

            return {
                'env_idx': self.worker_idx,
                'obs_messages': None,
                'is_done': self.is_done,
                'format_reward': format_reward
            }


    def evaluate(self, timeout: int = 90):
        """
        Evaluate the environment with timeout protection.

        Args:
            timeout: Maximum seconds to wait for evaluation (default: 90s)

        Returns:
            Evaluation result (0.0 on failure or timeout)
        """
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

        # If screenshot failed, return 0 evaluation result
        if self.screenshot_failed:
            print(f"Evaluation returning 0 due to screenshot failure in env {self.worker_idx}")
            return 0.0

        try:
            # Use ThreadPoolExecutor to enforce timeout on evaluation
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self.env.evaluate)
                result = future.result(timeout=timeout)
            return result

        except FuturesTimeoutError:
            print(f"Evaluation timeout ({timeout}s) in env {self.worker_idx}, returning 0.0")
            return 0.0
        except Exception as e:
            print(f"Evaluation error in env {self.worker_idx}: {e}")
            return 0.0

    def get_train_dict_with_metrics(self):
        """
        获取训练数据字典，同时收集performance metrics（仅用于被监控的worker）
        """

        # 先调用原始的get_train_dict方法（包含性能监控）
        train_dict = self.get_train_dict()
        # 如果启用了监控，返回performance metrics
        performance_metrics = None
        if self._performance_monitoring_enabled and self._local_performance_logger:
            performance_metrics = self._local_performance_logger.get_current_data()
        return {
            'train_dict': train_dict,
            'performance_metrics': performance_metrics,
            'was_monitored': self._performance_monitoring_enabled,
            'worker_idx': self.worker_idx
        }



    def get_history_messages(self):
        return self.history_messages

    def get_history_images(self):
        return self.history_images

    def get_done_status(self):
        return self.is_done

    def get_init_status(self):
        return self.is_init

