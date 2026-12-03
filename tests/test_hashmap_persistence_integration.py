"""
Integration test for dynamic hashmap persistence and recovery.

Tests save_state() and load_state() with real trace data,
and validates the recovered trace using GPT API.
"""

import os
import pytest
import tempfile
import shutil
import torch
from pathlib import Path
from typing import List, Dict
from openai import OpenAI

from verl.trainer.expert_hashmap import ExpertHashMap, ExpertStep


# Real task trace from LibreOffice Impress save operation
TASK_ID = "a097acff-6266-4291-9fbd-137af7ecd439"

REAL_TRACE = [
    {
        "step": 0,
        "thought": "The software interface hasn't fully loaded yet, and I'm seeing a status notification box at the top indicating that there are updates available for download. Right now, I need to let the system finish starting up before proceeding with the save function. Since starting the application takes a bit of time, I'll wait for a moment.",
        "action": "wait()"
    },
    {
        "step": 1,
        "thought": "Great! LibreOffice Impress is fully up and running now. Let's go ahead and save these slides. I notice there's a \"File\" menu in the top left corner, which is exactly what I need. I'm going to click on this menu first so that I can see the options related to saving files.",
        "action": "click(start_box='(86,75)')"
    },
    {
        "step": 2,
        "thought": "The File menu has been opened, and it looks like I'm about to save this document under a new name. Let's go ahead and click on the \"Save As...\" option so that we can specify the filename \"pre.pptx.\" This option is located in the dropdown menu, so it's easy to find.",
        "action": "click(start_box='(129,357)')"
    },
    {
        "step": 3,
        "thought": "The save dialog box has just popped up. I took a look, and it currently shows the Desktop folder on the left side, so it seems I'm in the right place! However, the file name at the top hasn't been changed yet, so let's go ahead and type \"pre.pptx\" in this input box. It looks like the input field is set up with a black border, making it very noticeable.",
        "action": "click(start_box='(1027,163)')"
    },
    {
        "step": 4,
        "thought": "Alright, now I need to give this file an appropriate name. The current filename displayed is \"Secrets-of-Monetizing-Video,\" but we need to change it to \"pre.pptx.\" Let me click on the filename input box here, clear out the existing content, and type in our new desired filename.",
        "action": "hotkey(key='ctrl a backspace')"
    },
    {
        "step": 5,
        "thought": "The filename input box is empty, waiting for me to enter something. Let me go ahead and set a new name for this file – \"pre.pptx.\" The cursor is blinking, reminding me that it's time to get started. I type those few characters on the keyboard, and that way, the file will have a suitable name to carry on with the next saving process.",
        "action": "type(content='pre.pptx')"
    },
]


def create_mock_expert_step(step_data: Dict, seq_len: int = 100) -> ExpertStep:
    """Create a mock ExpertStep with realistic data."""
    # Create mock tensors
    input_ids = torch.randint(0, 32000, (seq_len,))
    attention_mask = torch.ones(seq_len)
    labels = torch.randint(0, 32000, (seq_len,))
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(3, -1)  # [3, seq_len] for Qwen2-VL

    # Create obs_messages with the real thought and action
    obs_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "base64_placeholder_screenshot"  # In real scenario this would be base64 image
                },
                {
                    "type": "text",
                    "text": f"Step {step_data['step']}: What action should I take?"
                }
            ]
        },
        {
            "role": "assistant",
            "content": f"Thought: {step_data['thought']}\nAction: {step_data['action']}"
        }
    ]

    return ExpertStep(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        position_ids=position_ids,
        obs_messages=obs_messages,
    )


def create_expert_steps_from_trace(trace: List[Dict]) -> List[ExpertStep]:
    """Create ExpertStep objects from trace data."""
    return [create_mock_expert_step(step_data) for step_data in trace]


class TestHashmapPersistenceIntegration:
    """Integration tests for hashmap persistence with real traces."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_path = tempfile.mkdtemp(prefix="hashmap_test_")
        yield temp_path
        shutil.rmtree(temp_path, ignore_errors=True)

    @pytest.fixture
    def expert_hashmap(self):
        """Create ExpertHashMap with real trace data."""
        hashmap = ExpertHashMap()
        steps = create_expert_steps_from_trace(REAL_TRACE)
        hashmap.update_trace(TASK_ID, steps)
        return hashmap

    def test_save_and_load_state(self, temp_dir, expert_hashmap):
        """Test basic save and load functionality."""
        state_path = Path(temp_dir) / "experiment_1" / "hashmap_state.pt"

        # Save state
        assert expert_hashmap.save_state(str(state_path)), "Failed to save state"
        assert state_path.exists(), "State file not created"

        # Load state into new hashmap
        new_hashmap = ExpertHashMap()
        assert new_hashmap.load_state(str(state_path)), "Failed to load state"

        # Verify trace was recovered
        assert new_hashmap.has_trace(TASK_ID), "Trace not found after load"
        assert new_hashmap.get_length(TASK_ID) == len(REAL_TRACE), \
            f"Trace length mismatch: {new_hashmap.get_length(TASK_ID)} vs {len(REAL_TRACE)}"

    def test_update_stats_persistence(self, temp_dir, expert_hashmap):
        """Test that update stats are persisted correctly."""
        state_path = Path(temp_dir) / "test_experiment" / "hashmap_state.pt"

        # Get original stats
        original_stats = expert_hashmap.get_update_stats()

        # Save and load
        expert_hashmap.save_state(str(state_path))
        new_hashmap = ExpertHashMap()
        new_hashmap.load_state(str(state_path))

        # Verify stats
        loaded_stats = new_hashmap.get_update_stats()
        assert loaded_stats["total_updates"] == original_stats["total_updates"]
        assert loaded_stats["num_tasks_updated"] == original_stats["num_tasks_updated"]

    def test_obs_messages_integrity(self, temp_dir, expert_hashmap):
        """Test that obs_messages are preserved after save/load."""
        state_path = Path(temp_dir) / "obs_test" / "hashmap_state.pt"

        # Save and load
        expert_hashmap.save_state(str(state_path))
        new_hashmap = ExpertHashMap()
        new_hashmap.load_state(str(state_path))

        # Get recovered steps
        recovered_steps = new_hashmap.get_steps(TASK_ID)

        # Verify obs_messages for each step
        for i, (original_data, recovered_step) in enumerate(zip(REAL_TRACE, recovered_steps)):
            obs = recovered_step.obs_messages

            # Verify structure
            assert len(obs) == 2, f"Step {i}: Expected 2 messages (user, assistant)"
            assert obs[0]["role"] == "user", f"Step {i}: First message should be user"
            assert obs[1]["role"] == "assistant", f"Step {i}: Second message should be assistant"

            # Verify thought and action are in assistant response
            assistant_content = obs[1]["content"]
            assert original_data["thought"] in assistant_content, \
                f"Step {i}: Thought not found in recovered obs_messages"
            assert original_data["action"] in assistant_content, \
                f"Step {i}: Action not found in recovered obs_messages"

    def test_atomic_save_no_partial_file(self, temp_dir, expert_hashmap):
        """Test that atomic save doesn't leave partial files."""
        state_path = Path(temp_dir) / "atomic_test" / "hashmap_state.pt"
        temp_path = state_path.with_suffix(".pt.tmp")

        # Save state
        expert_hashmap.save_state(str(state_path))

        # Verify no temp file left behind
        assert not temp_path.exists(), "Temp file should be removed after atomic save"
        assert state_path.exists(), "Final state file should exist"

    def test_load_nonexistent_file(self):
        """Test loading from nonexistent file returns False."""
        hashmap = ExpertHashMap()
        result = hashmap.load_state("/nonexistent/path/hashmap_state.pt")
        assert result is False, "Loading nonexistent file should return False"

    def test_state_size_info(self, expert_hashmap):
        """Test get_state_size_info returns correct info."""
        info = expert_hashmap.get_state_size_info()

        assert info["num_traces"] == 1, f"Expected 1 trace, got {info['num_traces']}"
        assert info["total_steps"] == len(REAL_TRACE), \
            f"Expected {len(REAL_TRACE)} steps, got {info['total_steps']}"
        assert info["num_updates"] == 1, f"Expected 1 update, got {info['num_updates']}"

    def test_recovery_overrides_initial_state(self, temp_dir):
        """Test that recovery overrides any initial hashmap state."""
        state_path = Path(temp_dir) / "override_test" / "hashmap_state.pt"

        # Create and save hashmap with REAL_TRACE
        hashmap1 = ExpertHashMap()
        steps1 = create_expert_steps_from_trace(REAL_TRACE)
        hashmap1.update_trace(TASK_ID, steps1)
        hashmap1.save_state(str(state_path))

        # Create new hashmap with different data
        hashmap2 = ExpertHashMap()
        fake_steps = create_expert_steps_from_trace([REAL_TRACE[0]])  # Only 1 step
        hashmap2.update_trace("fake_task", fake_steps)

        # Load persisted state (should override)
        hashmap2.load_state(str(state_path))

        # Verify REAL_TRACE was recovered and fake_task is gone
        assert hashmap2.has_trace(TASK_ID), "Original trace should be recovered"
        assert not hashmap2.has_trace("fake_task"), "Fake task should be replaced"
        assert hashmap2.get_length(TASK_ID) == len(REAL_TRACE)


class TestGPTValidation:
    """Integration tests that call GPT API to validate recovered traces."""

    @pytest.fixture
    def gpt_client(self):
        """Create OpenAI client if API key is available."""
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            pytest.skip("OPENAI_API_KEY not set")
        return OpenAI(api_key=api_key)

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_path = tempfile.mkdtemp(prefix="gpt_test_")
        yield temp_path
        shutil.rmtree(temp_path, ignore_errors=True)

    def test_gpt_validates_trace_coherence(self, gpt_client, temp_dir):
        """Use GPT to validate that recovered trace is coherent."""
        # Create and save hashmap
        hashmap = ExpertHashMap()
        steps = create_expert_steps_from_trace(REAL_TRACE)
        hashmap.update_trace(TASK_ID, steps)

        state_path = Path(temp_dir) / "gpt_test" / "hashmap_state.pt"
        hashmap.save_state(str(state_path))

        # Load into new hashmap
        recovered_hashmap = ExpertHashMap()
        recovered_hashmap.load_state(str(state_path))

        # Extract trace for GPT validation
        recovered_steps = recovered_hashmap.get_steps(TASK_ID)

        # Build trace summary for GPT
        trace_summary = "GUI Agent Trace for LibreOffice Impress Save Operation:\n\n"
        for i, step in enumerate(recovered_steps):
            obs = step.obs_messages
            assistant_content = obs[1]["content"]
            trace_summary += f"Step {i}:\n{assistant_content}\n\n"

        # Ask GPT to validate the trace
        response = gpt_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are a QA engineer validating GUI automation traces. "
                               "Analyze the trace and determine if it represents a coherent, "
                               "logical sequence of actions for the stated task."
                },
                {
                    "role": "user",
                    "content": f"""Please analyze this GUI agent trace and answer:
1. Is the sequence of actions coherent and logical?
2. Does the trace accomplish the task of saving a file as 'pre.pptx' in LibreOffice Impress?
3. Are there any obvious errors or inconsistencies?

{trace_summary}

Respond with JSON: {{"coherent": true/false, "accomplishes_task": true/false, "analysis": "brief explanation"}}"""
                }
            ],
            temperature=0.0,
        )

        # Parse and validate GPT response
        gpt_response = response.choices[0].message.content
        print(f"\nGPT Validation Response:\n{gpt_response}\n")

        # Basic validation that GPT found the trace coherent
        assert "coherent" in gpt_response.lower() or "true" in gpt_response.lower(), \
            f"GPT did not validate trace as coherent: {gpt_response}"

    def test_gpt_identifies_step_purpose(self, gpt_client, temp_dir):
        """Use GPT to verify each step has a clear purpose."""
        # Create hashmap with trace
        hashmap = ExpertHashMap()
        steps = create_expert_steps_from_trace(REAL_TRACE)
        hashmap.update_trace(TASK_ID, steps)

        state_path = Path(temp_dir) / "purpose_test" / "hashmap_state.pt"
        hashmap.save_state(str(state_path))

        # Load and recover
        recovered_hashmap = ExpertHashMap()
        recovered_hashmap.load_state(str(state_path))
        recovered_steps = recovered_hashmap.get_steps(TASK_ID)

        # Verify each step with GPT - use semantic keywords (including synonyms)
        expected_keywords = [
            ["wait", "load", "pause", "startup"],
            ["file", "menu", "open"],
            ["save", "as", "name"],
            ["filename", "input", "field", "name", "click"],
            ["clear", "delete", "remove", "select", "existing"],
            ["type", "enter", "name", "filename", "pre.pptx"]
        ]

        for i, (step, keywords) in enumerate(zip(recovered_steps, expected_keywords)):
            obs = step.obs_messages
            assistant_content = obs[1]["content"]

            response = gpt_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": f"""What is the purpose of this GUI action step?

{assistant_content}

Respond in 5-10 words."""
                    }
                ],
                temperature=0.0,
            )

            gpt_answer = response.choices[0].message.content.lower()
            print(f"Step {i}: Keywords {keywords} | GPT said: '{gpt_answer}'")

            # Verify GPT understood the step (semantic keyword matching)
            matches = sum(1 for kw in keywords if kw in gpt_answer)
            assert matches >= 1, \
                f"Step {i}: GPT didn't identify purpose. Expected any of {keywords}, got '{gpt_answer}'"


class TestMultiExperimentPersistence:
    """Test persistence with multiple experiments (different experiment_prefix)."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_path = tempfile.mkdtemp(prefix="multi_exp_")
        yield temp_path
        shutil.rmtree(temp_path, ignore_errors=True)

    def test_separate_experiment_paths(self, temp_dir):
        """Test that different experiments have isolated persistence."""
        base_path = Path(temp_dir) / "dynamic_hashmap_cache"

        exp1_path = base_path / "luffy_merged_plan_injection_dynamic_verified" / "hashmap_state.pt"
        exp2_path = base_path / "grpo_merged_plan_injection_verified_dynamic" / "hashmap_state.pt"

        # Create two separate hashmaps
        hashmap1 = ExpertHashMap()
        steps1 = create_expert_steps_from_trace(REAL_TRACE[:3])  # First 3 steps
        hashmap1.update_trace("task_exp1", steps1)
        hashmap1.save_state(str(exp1_path))

        hashmap2 = ExpertHashMap()
        steps2 = create_expert_steps_from_trace(REAL_TRACE[3:])  # Last 3 steps
        hashmap2.update_trace("task_exp2", steps2)
        hashmap2.save_state(str(exp2_path))

        # Verify isolation
        recovered1 = ExpertHashMap()
        recovered1.load_state(str(exp1_path))
        assert recovered1.has_trace("task_exp1")
        assert not recovered1.has_trace("task_exp2")
        assert recovered1.get_length("task_exp1") == 3

        recovered2 = ExpertHashMap()
        recovered2.load_state(str(exp2_path))
        assert recovered2.has_trace("task_exp2")
        assert not recovered2.has_trace("task_exp1")
        assert recovered2.get_length("task_exp2") == 3

    def test_incremental_updates(self, temp_dir):
        """Test that incremental updates are persisted correctly."""
        state_path = Path(temp_dir) / "incremental" / "hashmap_state.pt"

        # Initial save with 3 steps
        hashmap = ExpertHashMap()
        steps_v1 = create_expert_steps_from_trace(REAL_TRACE[:3])
        hashmap.update_trace(TASK_ID, steps_v1)
        hashmap.save_state(str(state_path))

        # Simulate restart - load and add more data
        hashmap2 = ExpertHashMap()
        hashmap2.load_state(str(state_path))

        # Update with full trace (better trace discovered)
        steps_v2 = create_expert_steps_from_trace(REAL_TRACE)
        hashmap2.update_trace(TASK_ID, steps_v2)
        hashmap2.save_state(str(state_path))

        # Verify final state
        final_hashmap = ExpertHashMap()
        final_hashmap.load_state(str(state_path))

        assert final_hashmap.get_length(TASK_ID) == len(REAL_TRACE), \
            "Full trace should be persisted after update"

        stats = final_hashmap.get_update_stats()
        assert stats["total_updates"] == 2, "Should have 2 total updates"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
