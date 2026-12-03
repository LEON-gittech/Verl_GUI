import datetime
import json
import logging
import os
import shutil
import time
from wrapt_timeout_decorator import *
from lib_results_logger import log_task_completion

logger = logging.getLogger("desktopenv.experiment")


def run_single_example(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)

    # Reset environment first to get fresh VM IP
    env.reset(task_config=example)

    # Reset agent with fresh VM IP (for snapshot reverts)
    try:
        agent.reset(runtime_logger, vm_ip=env.vm_ip)
    except Exception as e:
        agent.reset(vm_ip=env.vm_ip)

    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation

    # Save step 0 (initial state)
    action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S%f")
    with open(os.path.join(example_result_dir, f"step_reset_{action_timestamp}.png"), "wb") as _f:
        _f.write(obs['screenshot'])
    with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
        f.write(json.dumps({
            "step_num": 0,
            "instruction": instruction,
            "action_timestamp": action_timestamp,
            "action": "reset",
            "reward": 0,
            "done": False,
            "info": {},
            "screenshot_file": f"step_reset_{action_timestamp}.png"
        }))
        f.write("\n")

    done = False
    step_idx = 0
    if getattr(env, 'enable_recording', False):
        if hasattr(env, 'start_recording'):
            env.start_recording()
        elif hasattr(env.controller, 'start_recording'):
            env.controller.start_recording()
    while not done and step_idx < max_steps:
        response, actions = agent.predict(
            instruction,
            obs
        )
        for action in actions:
            # Capture the timestamp before executing the action
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S%f")
            logger.info("Step %d: %s", step_idx + 1, action)
            obs, reward, done, info = env.step(action, args.sleep_after_execution)

            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)
            # Save screenshot and trajectory information
            with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                      "wb") as _f:
                _f.write(obs['screenshot'])
            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps({
                    "step_num": step_idx + 1,
                    "action_timestamp": action_timestamp,
                    "action": action,
                    "response": response,
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png"
                }))
                f.write("\n")
            if done:
                logger.info("The episode is done.")
                break
        step_idx += 1
    time.sleep(20) # Wait for the environment to settle
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    
    # Log task completion to results.json
    log_task_completion(example, result, example_result_dir, args)

    if getattr(env, 'enable_recording', False):
        recording_path = os.path.join(example_result_dir, "recording.mp4")
        if hasattr(env, 'end_recording'):
            env.end_recording(recording_path)
        elif hasattr(env.controller, 'end_recording'):
            env.controller.end_recording(recording_path)


def setup_logger(example, example_result_dir):
    runtime_logger = logging.getLogger(f"desktopenv.example.{example['id']}")
    runtime_logger.setLevel(logging.DEBUG)
    runtime_logger.addHandler(logging.FileHandler(os.path.join(example_result_dir, "runtime.log")))
    return runtime_logger

def run_single_example_human(env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    env.reset(task_config=example)
    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    
    # Save initial screenshot
    with open(os.path.join(example_result_dir, "initial_state.png"), "wb") as _f:
        _f.write(obs['screenshot'])
    
    # Save trajectory information
    with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
        f.write(json.dumps({
            "instruction": instruction,
            "initial_state": "initial_state.png"
        }))
        f.write("\n")
    
    # Evaluate the result
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")



def run_single_example_agi(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    agent.reset(runtime_logger)
    env.reset(task_config=example)
    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    done = False
    step_idx = 0
    env.controller.start_recording()
    while not done and step_idx < max_steps:
        response, actions = agent.predict(
            instruction,
            obs
        )

        done = not response.get('state_correct', False)

        for action in actions:
            # Capture the timestamp before executing the action
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            logger.info("Step %d: %s", step_idx + 1, action)
            obs, reward, done, info, step_info = agent.step(action)

            if not done:
                if not response.get('state_correct', False):
                    done = True

            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)
            # Save screenshot and trajectory information
            with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                      "wb") as _f:
                _f.write(obs['screenshot'])

            # Remove pending checks if they exist which will cause issues with json serialization
            if action.get('pending_checks', None):
                del action['pending_checks']

            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps({
                    "step_num": step_idx + 1,
                    "action_timestamp": action_timestamp,
                    "action": action,
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png"
                }))
                f.write("\n")
            if done:
                logger.info("The episode is done.")
                break
        step_idx += 1
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))


def run_single_example_openaicua(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    agent.reset(runtime_logger)
    env.reset(task_config=example)
    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    done = False
    step_idx = 0
    env.controller.start_recording()
    while not done and step_idx < max_steps:
        response, actions = agent.predict(
            instruction,
            obs
        )

        done = not response.get('state_correct', False)

        for action in actions:
            # Capture the timestamp before executing the action
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            logger.info("Step %d: %s", step_idx + 1, action)
            obs, reward, done, info, step_info = agent.step(action)

            if not done:
                if not response.get('state_correct', False):
                    done = True

            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)
            # Save screenshot and trajectory information
            with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                      "wb") as _f:
                _f.write(obs['screenshot'])

            # Remove pending checks if they exist which will cause issues with json serialization
            if action.get('pending_checks', None):
                del action['pending_checks']

            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps({
                    "step_num": step_idx + 1,
                    "action_timestamp": action_timestamp,
                    "action": action,
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png"
                }))
                f.write("\n")
            if done:
                logger.info("The episode is done.")
                break
        step_idx += 1
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))

def run_single_example_opencua(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    agent.reset(runtime_logger)
    env.reset(task_config=example)
    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    done = False
    step_idx = 0
    env.controller.start_recording()
    while not done and step_idx < max_steps:
        response, actions, info_dict = agent.predict(instruction, obs)

        logger.info(f"Got Action: {actions}")
        # Breack if no actions
        if not actions or len(actions)==0 or actions[0]=="" or actions[0].lower().startswith("error"): 
            break

        for action in actions:
            # Capture the timestamp before executing the action
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            logger.info("Step %d: %s", step_idx + 1, action)
            
            obs, reward, done, info = env.step(action, args.sleep_after_execution)

            logger.info(f"Action {action} executed, reward: {reward}, done: {done}")
            # Save screenshot and trajectory information
            with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                      "wb") as _f:
                _f.write(obs['screenshot'])

            with open(os.path.join(example_result_dir, "traj.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "step_num": step_idx + 1,
                    "action": action,
                    "natural_language_action": info_dict.get("action"),
                    "action_timestamp": action_timestamp,
                    "response": response,
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png"
                }, ensure_ascii=False))
                f.write("\n")
            if done:
                logger.info("The episode is done.")
                break
        step_idx += 1

    time.sleep(20) # Wait for the environment to settle
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))

def run_single_example_autoglm(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    try:
        agent.reset(runtime_logger)
    except Exception as e:
        agent.reset()

    env.reset(task_config=example)
    
    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    done = False
    step_idx = 0
    env.controller.start_recording()
    while not done and step_idx < max_steps:
        response, actions = agent.predict(
            instruction,
            obs
        )
        for action in actions:
            # Capture the timestamp before executing the action
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            logger.info("Step %d: %s", step_idx + 1, action)
            obs, reward, done, info = env.step(action, args.sleep_after_execution)

            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)
            # Save screenshot and trajectory information
            with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                      "wb") as _f:
                _f.write(obs['screenshot'])
            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps({
                    "step_num": step_idx + 1,
                    "action_timestamp": action_timestamp,
                    "action": action,
                    "response": response,
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png"
                }))
                f.write("\n")
                
            if done:
                logger.info("The episode is done.")
                break
        
        # Invalid Action
        if not actions:
            obs = env._get_obs() # update observation
            
        step_idx += 1
    
    if not done: # not completed the task yet
        env.action_history.append('FAIL')
    
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))

def run_single_example_mano(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    agent.reset(runtime_logger)
    env.reset(task_config=example)
    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    done = False
    step_idx = 0
    env.controller.start_recording()
    
    with open(os.path.join(example_result_dir, f"step_0.png"),
      "wb") as _f:
        _f.write(obs['screenshot'])
    while not done and step_idx < max_steps:
        response, actions = agent.predict(
            instruction,
            obs
        )
        if len(actions) > 1:
            if (("pyautogui.hotkey('shift')" in actions[0] or "pyautogui.hotkey('ctrl')" in actions[0]) 
                and "pyautogui.click" in actions[1]):
                hotkey_type = 'shift' if "shift" in actions[0] else 'ctrl'
                action = f"pyautogui.keyDown('{hotkey_type}')\n{actions[1]}\npyautogui.keyUp('{hotkey_type}')"
                actions = [action]  
                
        for action in actions:
            # Capture the timestamp before executing the action
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            logger.info("Step %d: %s", step_idx + 1, action)
            obs, reward, done, info = env.step(action, args.sleep_after_execution)

            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)
            # Save screenshot and trajectory information
            with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                      "wb") as _f:
                _f.write(obs['screenshot'])
            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps({
                    "step_num": step_idx + 1,
                    "action_timestamp": action_timestamp,
                    "action": action,
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png",
                    "response":response
                }))
                f.write("\n")
            if done:
                logger.info("The episode is done.")
                break
        step_idx += 1
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))
    
def run_single_example_uipath(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    runtime_logger = setup_logger(example, example_result_dir)
    try:
        agent.reset(runtime_logger)
    except Exception as e:
        agent.reset()

    env.reset(task_config=example)

    time.sleep(60) # Wait for the environment to be ready
    obs = env._get_obs() # Get the initial observation
    done = False
    step_idx = 0
    env.controller.start_recording()
    while not done and step_idx < max_steps:
        response, actions = agent.predict(
            instruction,
            obs,
            args,
            step_idx
        )
        for action in actions:
            # Capture the timestamp before executing the action
            action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
            logger.info("Step %d: %s", step_idx + 1, action)
            obs, reward, done, info = env.step(action, args.sleep_after_execution)

            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)
            # Save screenshot and trajectory information
            with open(os.path.join(example_result_dir, f"step_{step_idx + 1}_{action_timestamp}.png"),
                      "wb") as _f:
                _f.write(obs['screenshot'])
            with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                f.write(json.dumps({
                    "step_num": step_idx + 1,
                    "action_timestamp": action_timestamp,
                    "action": action,
                    "response": response,
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png"
                }))
                f.write("\n")
            if done:
                logger.info("The episode is done.")
                break
        step_idx += 1
    result = env.evaluate()
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))


def run_single_example_with_retry(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    """Run task with retry on failure using plan injection.

    Simplified logic:
    - First attempt runs in root directory
    - If retry needed: move files to attempt_1/, run retry in root
    - Root always contains latest attempt
    """
    # Log the instruction at the beginning
    logger.info("=" * 60)
    logger.info("[run_single_example_with_retry] Starting execution with retry logic")
    logger.info(f"[Original Instruction]: {instruction}")
    logger.info("=" * 60)

    # Check if retry is enabled
    if not getattr(args, 'enable_retry', False):
        # If retry is not enabled, just run normally
        run_single_example(agent, env, example, max_steps, instruction, args, example_result_dir, scores)
        return

    # First attempt
    task_id = example.get('id', 'unknown')
    logger.info(f"Running first attempt without injection for task {task_id}")

    # Run first attempt in root directory
    temp_scores = []
    run_single_example(agent, env, example, max_steps, instruction, args, example_result_dir, temp_scores)

    # Get result from first attempt (in root)
    first_result = 0.0
    result_file = os.path.join(example_result_dir, "result.txt")
    if os.path.exists(result_file):
        with open(result_file, "r") as f:
            try:
                first_result = float(f.read().strip())
            except:
                first_result = 0.0

    logger.info(f"First attempt result: {first_result}")

    # Check if retry is needed
    retry_threshold = getattr(args, 'retry_threshold', 0.5)
    retry_result = first_result  # Default to first result
    plan_not_found = False  # Track if retry was skipped due to missing plan
    retry_performed = False

    if first_result < retry_threshold:
        # Normal retry mode - first attempt was without plan, now retry with plan
        logger.info(f"Result {first_result} below threshold {retry_threshold}, checking for plan availability")

        # Second attempt - with plan injection
        retry_plan_dir = getattr(args, 'plan_dir', './plan')
        task_id = example.get('id', 'unknown')

        # Extract app name from example or domain
        app_name = None
        if 'app' in example:
            app_name = example['app']
        elif 'domain' in example:
            app_name = example['domain']
        elif 'application' in example:
            app_name = example['application']

        # Create injection handler for retry
        from mm_agents.injection_handler import PromptInjectionHandler
        injection_handler = PromptInjectionHandler(
            injection_method="plan",
            plan_dir_path=retry_plan_dir
        )

        # Check if plan exists before proceeding with retry
        plan_text = injection_handler._load_plan_for_task(task_id, app_name)

        if plan_text is None:
            # No plan found, skip retry to save compute
            logger.info(f"No plan file found for task {task_id} (app: {app_name}) in {retry_plan_dir}")
            logger.info("Skipping retry - no plan available for injection")
            retry_result = first_result
            plan_not_found = True
        else:
            # Plan found, proceed with retry
            logger.info(f"Plan found for task {task_id}, proceeding with retry")

            # Move first attempt files to attempt_1/ subdirectory
            attempt1_dir = os.path.join(example_result_dir, "attempt_1")
            os.makedirs(attempt1_dir, exist_ok=True)

            logger.info(f"Moving first attempt files to {attempt1_dir}")
            for item in os.listdir(example_result_dir):
                if item != "attempt_1":  # Don't move the subdirectory itself
                    src = os.path.join(example_result_dir, item)
                    dst = os.path.join(attempt1_dir, item)
                    shutil.move(src, dst)

            # Inject plan into instruction for retry
            obs_with_metadata = {
                'task_id': task_id,
                'app_name': app_name,
                'current_step': 1
            }
            original_instruction = example["instruction"]
            injected_instruction = injection_handler.inject(original_instruction, obs_with_metadata)
            example["instruction"] = injected_instruction  # Update for retry

            logger.info("=" * 60)
            logger.info(f"[Retry Attempt] Plan injected for task {task_id}")
            logger.info(f"[Injected Instruction]: {injected_instruction[:200]}...")  # Show first 200 chars
            logger.info("=" * 60)

            # Save injection info in root
            injection_info = {
                "attempt": 2,
                "injection_method": "plan",
                "threshold": retry_threshold,
                "first_attempt_score": first_result,
                "plan_dir": retry_plan_dir,
                "task_id": task_id,
                "timestamp": datetime.datetime.now().isoformat()
            }
            with open(os.path.join(example_result_dir, "injection_info.json"), "w") as f:
                json.dump(injection_info, f, indent=2)

            # Reset agent for retry
            runtime_logger = setup_logger(example, example_result_dir)
            if hasattr(agent, 'reset'):
                try:
                    agent.reset(runtime_logger, vm_ip=env.vm_ip)
                except Exception:
                    try:
                        agent.reset(runtime_logger)
                    except Exception:
                        agent.reset(vm_ip=env.vm_ip)

            # Reset environment for retry
            env.reset(task_config=example)

            # Run retry attempt in root directory (overwrites first attempt)
            temp_scores_retry = []
            run_single_example(agent, env, example, max_steps, example["instruction"], args, example_result_dir, temp_scores_retry)

            # Get result from retry attempt (in root)
            retry_result_file = os.path.join(example_result_dir, "result.txt")
            if os.path.exists(retry_result_file):
                with open(retry_result_file, "r") as f:
                    try:
                        retry_result = float(f.read().strip())
                    except:
                        retry_result = 0.0

            logger.info(f"Retry attempt result: {retry_result}")
            retry_performed = True
    else:
        logger.info(f"Result {first_result} meets threshold {retry_threshold}, no retry needed")

    # Use the better score for training
    final_score = max(first_result, retry_result)
    scores.append(final_score)

    logger.info(f"Final score: {final_score} (first: {first_result}, retry: {retry_result})")

    # Save retry summary
    retry_skipped_reason = None
    if first_result < retry_threshold and plan_not_found:
        retry_skipped_reason = "no_plan_available"

    retry_summary = {
        "first_attempt_score": first_result,
        "retry_attempt_score": retry_result if retry_performed else None,
        "final_score": final_score,
        "latest_attempt": "attempt_2" if retry_performed else "attempt_1",
        "retry_performed": retry_performed,
        "retry_skipped_reason": retry_skipped_reason,
        "plan_not_found": plan_not_found,
        "threshold": retry_threshold
    }
    with open(os.path.join(example_result_dir, "retry_summary.json"), "w") as f:
        json.dump(retry_summary, f, indent=2)
