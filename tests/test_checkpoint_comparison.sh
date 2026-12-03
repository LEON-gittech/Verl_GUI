#!/bin/bash

# Script to test checkpoint comparison with configurable parameters
# This script combines functionality from both test_checkpoint_comparison.py and test_checkpoint_l2_distance.py

# Default configuration
CHECKPOINT_PATH="${1:-./checkpoints/global_step_1_merged}"
MODEL_NAME="${2:-Qwen/Qwen2.5-VL-3B-Instruct}"
MODEL_TYPE="${3:-vllm}"  # Options: qwen, vllm
TRANSFORM_KEYS="${4:-hf_to_vllm}"  # Options: none, hf_to_vllm, hf_to_qwen
CALCULATE_L2="${5:-true}"  # Options: true, false
DTYPE="${6:-float32}"  # Options: float16, float32, bfloat16
SAVE_REPORT="${7:-tmp.txt}"  # Optional: path to save report

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}=================================================================================${NC}"
echo -e "${BLUE}Checkpoint Comparison and L2 Distance Test${NC}"
echo -e "${BLUE}=================================================================================${NC}"

echo -e "\n${GREEN}Configuration:${NC}"
echo "  Checkpoint Path: $CHECKPOINT_PATH"
echo "  Model Name: $MODEL_NAME"
echo "  Model Type: $MODEL_TYPE"
echo "  Transform Keys: $TRANSFORM_KEYS"
echo "  Calculate L2: $CALCULATE_L2"
echo "  Dtype: $DTYPE"
if [ -n "$SAVE_REPORT" ]; then
    echo "  Save Report: $SAVE_REPORT"
fi

# Build the command
CMD="python tests/test_checkpoint_comparison.py"
CMD="$CMD $CHECKPOINT_PATH"
CMD="$CMD --model-name $MODEL_NAME"
CMD="$CMD --model-type $MODEL_TYPE"
CMD="$CMD --transform-keys $TRANSFORM_KEYS"
CMD="$CMD --ignore-buffers"  # Always ignore non-trainable buffers

# Add L2 calculation flags if enabled
if [ "$CALCULATE_L2" = "true" ]; then
    CMD="$CMD --calculate-l2"
    CMD="$CMD --dtype $DTYPE"
fi

# Add report saving if specified
if [ -n "$SAVE_REPORT" ]; then
    CMD="$CMD --save-report $SAVE_REPORT"
fi

echo -e "\n${YELLOW}Command to execute:${NC}"
echo "$CMD"
echo ""

# Execute the command
echo -e "${BLUE}=================================================================================${NC}"
echo -e "${BLUE}Starting test...${NC}"
echo -e "${BLUE}=================================================================================${NC}\n"

$CMD
EXIT_CODE=$?

echo -e "\n${BLUE}=================================================================================${NC}"
if [ $EXIT_CODE -eq 0 ]; then
    echo -e "${GREEN}✅ Test completed successfully!${NC}"
    echo -e "${GREEN}   All checkpoint keys match and shapes are compatible.${NC}"
    if [ "$CALCULATE_L2" = "true" ]; then
        echo -e "${GREEN}   L2 distance has been calculated.${NC}"
    fi
else
    echo -e "${RED}❌ Test failed with exit code: $EXIT_CODE${NC}"
    echo -e "${RED}   Check the output above for details.${NC}"
fi
echo -e "${BLUE}=================================================================================${NC}"

# Provide usage examples if no arguments were provided
if [ $# -eq 0 ]; then
    echo -e "\n${YELLOW}Usage Examples:${NC}"
    echo ""
    echo "1. Test with default settings (vLLM model, with L2 calculation):"
    echo "   ./tests/test_checkpoint_comparison.sh"
    echo ""
    echo "2. Test specific checkpoint against vLLM:"
    echo "   ./tests/test_checkpoint_comparison.sh /path/to/checkpoint"
    echo ""
    echo "3. Test against Qwen model without L2:"
    echo "   ./tests/test_checkpoint_comparison.sh /path/to/checkpoint Qwen/Qwen2.5-VL-3B-Instruct qwen hf_to_qwen false"
    echo ""
    echo "4. Test with L2 calculation using bfloat16:"
    echo "   ./tests/test_checkpoint_comparison.sh /path/to/checkpoint Qwen/Qwen2.5-VL-3B-Instruct vllm hf_to_vllm true bfloat16"
    echo ""
    echo "5. Save report to file:"
    echo "   ./tests/test_checkpoint_comparison.sh /path/to/checkpoint Qwen/Qwen2.5-VL-3B-Instruct vllm hf_to_vllm true float32 /tmp/checkpoint_report.txt"
    echo ""
    echo -e "${YELLOW}Arguments:${NC}"
    echo "  \$1: Checkpoint path (default: ./checkpoints/global_step_1_merged)"
    echo "  \$2: Model name (default: Qwen/Qwen2.5-VL-3B-Instruct)"
    echo "  \$3: Model type [qwen|vllm] (default: vllm)"
    echo "  \$4: Transform keys [none|hf_to_vllm|hf_to_qwen] (default: hf_to_vllm)"
    echo "  \$5: Calculate L2 [true|false] (default: true)"
    echo "  \$6: Dtype [float16|float32|bfloat16] (default: float32)"
    echo "  \$7: Save report path (optional)"
fi

exit $EXIT_CODE
