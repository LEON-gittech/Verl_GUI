"""
Test ROUGE-L computation logic in TraceReplacementService.
"""
import pytest
from rouge_score import rouge_scorer


class TestRougeComputation:
    """Test the ROUGE-L computation used for repetition filtering."""

    def setup_method(self):
        """Initialize ROUGE scorer like TraceReplacementService does."""
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)

    def _compute_rouge_l_similarity(self, text1: str, text2: str) -> float:
        """Replicate the method from TraceReplacementService."""
        if not text1 or not text2:
            return 0.0
        scores = self.rouge_scorer.score(text1, text2)
        return scores['rougeL'].fmeasure

    def test_identical_strings(self):
        """Identical strings should have similarity = 1.0."""
        text = "Thought: I need to click the button.\nAction: click(100, 200)"
        similarity = self._compute_rouge_l_similarity(text, text)
        assert similarity == 1.0, f"Expected 1.0 for identical strings, got {similarity}"

    def test_empty_strings(self):
        """Empty strings should return 0.0."""
        assert self._compute_rouge_l_similarity("", "some text") == 0.0
        assert self._compute_rouge_l_similarity("some text", "") == 0.0
        assert self._compute_rouge_l_similarity("", "") == 0.0

    def test_completely_different_strings(self):
        """Completely different strings should have low similarity."""
        text1 = "apple banana cherry"
        text2 = "xyz uvw rst"
        similarity = self._compute_rouge_l_similarity(text1, text2)
        assert similarity < 0.1, f"Expected low similarity for different strings, got {similarity}"

    def test_partial_overlap(self):
        """Strings with partial overlap should have moderate similarity."""
        text1 = "Thought: I need to click the submit button"
        text2 = "Thought: I need to click the cancel button"
        similarity = self._compute_rouge_l_similarity(text1, text2)
        # Should have high similarity due to shared prefix
        assert 0.5 < similarity < 1.0, f"Expected moderate-high similarity, got {similarity}"
        print(f"Partial overlap similarity: {similarity:.4f}")

    def test_repetitive_agent_responses(self):
        """Test typical repetitive agent responses that should be filtered."""
        # Simulating stuck agent repeating same action
        response1 = """Thought: The page hasn't loaded yet. I'll wait and try again.
Action: wait(2)"""
        response2 = """Thought: The page hasn't loaded yet. I'll wait and try again.
Action: wait(2)"""
        similarity = self._compute_rouge_l_similarity(response1, response2)
        assert similarity == 1.0, f"Identical responses should have similarity 1.0, got {similarity}"

    def test_slightly_different_responses(self):
        """Test responses that are slightly different but essentially same action."""
        response1 = """Thought: I need to click the login button to proceed.
Action: click(450, 320)"""
        response2 = """Thought: I should click the login button to continue.
Action: click(450, 320)"""
        similarity = self._compute_rouge_l_similarity(response1, response2)
        print(f"Slightly different responses similarity: {similarity:.4f}")
        # These are similar but not identical
        assert similarity > 0.7, f"Similar responses should have high similarity, got {similarity}"

    def test_different_actions_same_thought_pattern(self):
        """Test responses with same thought pattern but different actions."""
        response1 = """Thought: I need to interact with the element.
Action: click(100, 200)"""
        response2 = """Thought: I need to interact with the element.
Action: type("hello world")"""
        similarity = self._compute_rouge_l_similarity(response1, response2)
        print(f"Different actions similarity: {similarity:.4f}")
        # Thought is same, action is different
        assert 0.3 < similarity < 0.9, f"Expected moderate similarity, got {similarity}"

    def test_rouge_l_vs_exact_match(self):
        """ROUGE-L should catch near-duplicates that exact match would miss."""
        text1 = "Thought: clicking button Action: click(100, 200)"
        text2 = "Thought: clicking the button Action: click(100, 200)"
        similarity = self._compute_rouge_l_similarity(text1, text2)
        print(f"Near-duplicate similarity: {similarity:.4f}")
        # Should be high but not 1.0 due to extra word
        assert similarity > 0.9, f"Near-duplicates should have very high similarity, got {similarity}"

    def test_threshold_boundary(self):
        """Test that typical threshold (0.9) correctly filters repetitive traces."""
        threshold = 0.9

        # Should be filtered (similarity >= threshold)
        repetitive_pairs = [
            ("Action: wait(2)", "Action: wait(2)"),
            ("Thought: waiting\nAction: wait()", "Thought: waiting\nAction: wait()"),
        ]

        for text1, text2 in repetitive_pairs:
            sim = self._compute_rouge_l_similarity(text1, text2)
            assert sim >= threshold, f"Expected repetitive pair to be filtered: {sim:.4f}"

        # Should NOT be filtered (similarity < threshold)
        valid_pairs = [
            ("Action: click(100, 200)", "Action: type('hello')"),
            ("Thought: open file\nAction: click(50, 50)", "Thought: save file\nAction: click(200, 300)"),
        ]

        for text1, text2 in valid_pairs:
            sim = self._compute_rouge_l_similarity(text1, text2)
            assert sim < threshold, f"Expected valid pair to pass: {sim:.4f}"

    def test_batch_computation_correctness(self):
        """Verify batch of computations produces consistent results."""
        pairs = [
            ("hello world", "hello world"),
            ("foo bar", "baz qux"),
            ("the quick brown fox", "the quick brown dog"),
            ("", "non-empty"),
            ("Action: click(1,2)", "Action: click(1,2)"),
        ]

        expected = [1.0, 0.0, None, 0.0, 1.0]  # None means we just check it's reasonable

        for i, (text1, text2) in enumerate(pairs):
            sim = self._compute_rouge_l_similarity(text1, text2)
            if expected[i] is not None:
                assert abs(sim - expected[i]) < 0.01, f"Pair {i}: expected {expected[i]}, got {sim}"
            else:
                assert 0 <= sim <= 1, f"Pair {i}: similarity out of range: {sim}"
            print(f"Pair {i}: '{text1[:20]}...' vs '{text2[:20]}...' = {sim:.4f}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
