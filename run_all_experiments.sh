#!/bin/bash
# Run all experiments comprehensively with full hybrid verification

set -e

echo "╔═══════════════════════════════════════════════════════════════════════════════╗"
echo "║              COMPREHENSIVE EXPERIMENTS - FULL VERIFICATION SUITE               ║"
echo "╚═══════════════════════════════════════════════════════════════════════════════╝"
echo ""

source venv/bin/activate

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="experiment_logs_${TIMESTAMP}"
mkdir -p "${LOG_DIR}"

echo "Logs will be saved to: ${LOG_DIR}/"
echo ""

# Function to run experiment
run_experiment() {
    local name=$1
    local cmd=$2
    local log_file="${LOG_DIR}/${name}.log"

    echo "Starting: ${name}"
    echo "  Command: ${cmd}"
    echo "  Log: ${log_file}"

    eval "${cmd}" > "${log_file}" 2>&1 &
    local pid=$!
    echo "  PID: ${pid}"
    echo ""

    echo "${pid}" > "${LOG_DIR}/${name}.pid"
}

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "1. MNIST Experiments"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# MNIST Standard Training
run_experiment \
    "mnist_standard_50samples" \
    "python experiments/run_experiment.py --dataset mnist --architecture small_mlp --num-verify-samples 50"

# MNIST Adversarial Training
run_experiment \
    "mnist_adversarial_50samples" \
    "python experiments/run_experiment.py --dataset mnist --architecture small_mlp --adversarial --num-verify-samples 50"

# MNIST Verification-Friendly Architecture
run_experiment \
    "mnist_verification_mlp_50samples" \
    "python experiments/run_experiment.py --dataset mnist --architecture verification_mlp --num-verify-samples 50"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "2. GTSRB Experiments"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# GTSRB Standard Training
run_experiment \
    "gtsrb_standard_30samples" \
    "python experiments/run_experiment.py --dataset gtsrb --architecture medium_cnn --num-verify-samples 30"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "3. ACAS Xu Experiments"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ACAS Xu All Properties
run_experiment \
    "acas_xu_all_properties" \
    "python experiments/run_acas_xu.py --all-properties --num-samples 50"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "All experiments launched!"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "Tracking:"
echo "  Total experiments: 5"
echo "  Log directory: ${LOG_DIR}/"
echo ""
echo "Monitor progress:"
echo "  tail -f ${LOG_DIR}/mnist_standard_50samples.log"
echo "  tail -f ${LOG_DIR}/acas_xu_all_properties.log"
echo ""
echo "Check all running:"
echo "  ps aux | grep 'run_experiment.py\\|run_acas_xu.py'"
echo ""
echo "Wait for all to complete:"
echo "  wait"
echo ""
