"""Monitor running experiments and show progress."""

import os
import time
import subprocess
from pathlib import Path
from datetime import datetime

# Find latest log directory
log_dirs = sorted([d for d in Path('.').glob('experiment_logs_*')])
if not log_dirs:
    print("No experiment logs found!")
    exit(1)

LOG_DIR = log_dirs[-1]

experiments = {
    'MNIST Standard': 'mnist_standard_50samples',
    'MNIST Adversarial': 'mnist_adversarial_50samples',
    'MNIST Verification': 'mnist_verification_mlp_50samples',
    'GTSRB Standard': 'gtsrb_standard_30samples',
    'ACAS Xu': 'acas_xu_all_properties',
}

def check_process(pid_file):
    """Check if process is still running."""
    try:
        with open(pid_file) as f:
            pid = int(f.read().strip())
        os.kill(pid, 0)  # Check if process exists
        return True, pid
    except (OSError, FileNotFoundError, ValueError):
        return False, None

def get_log_status(log_file):
    """Get status from log file."""
    try:
        with open(log_file, 'r') as f:
            lines = f.readlines()

        if not lines:
            return "Starting...", 0

        last_lines = ''.join(lines[-20:])

        # Check completion
        if 'Experiment Complete!' in last_lines:
            return "✅ Complete", 100
        if 'error' in last_lines.lower() or 'exception' in last_lines.lower():
            return "❌ Error", 0

        # Check progress
        for line in reversed(lines[-50:]):
            if 'Epoch' in line and '/' in line:
                try:
                    parts = line.split('Epoch')[1].split('/')[0].strip()
                    current = int(parts)
                    total = 20  # Default epochs
                    progress = int((current / total) * 50)  # Training is ~50% of experiment
                    return f"Training (Epoch {current}/{total})", progress
                except:
                    pass

            if 'Verifying samples:' in line:
                try:
                    parts = line.split('|')[0].strip()
                    if '%' in parts:
                        percent = int(parts.split('%')[0].split()[-1])
                        progress = 50 + int(percent * 0.5)  # Verification is remaining 50%
                        return f"Verifying ({percent}%)", progress
                except:
                    pass

        # Check file size growth (activity indicator)
        file_size = os.path.getsize(log_file)
        if file_size < 1000:
            return "Initializing...", 5
        elif file_size < 100000:
            return "Training...", 25
        else:
            return "Processing...", 50

    except FileNotFoundError:
        return "Waiting...", 0

def print_status():
    """Print current status of all experiments."""
    os.system('clear' if os.name == 'posix' else 'cls')

    print("╔═══════════════════════════════════════════════════════════════════════════════╗")
    print("║                        EXPERIMENT PROGRESS TRACKER                             ║")
    print("╚═══════════════════════════════════════════════════════════════════════════════╝")
    print(f"\nLog Directory: {LOG_DIR}/")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    print("━" * 80)

    running_count = 0
    completed_count = 0

    for name, exp_name in experiments.items():
        pid_file = LOG_DIR / f"{exp_name}.pid"
        log_file = LOG_DIR / f"{exp_name}.log"

        is_running, pid = check_process(pid_file)
        status, progress = get_log_status(log_file)

        # Progress bar
        bar_length = 30
        filled = int(bar_length * progress / 100)
        bar = '█' * filled + '░' * (bar_length - filled)

        # Status icon
        if '✅' in status:
            icon = '✅'
            completed_count += 1
        elif '❌' in status:
            icon = '❌'
        elif is_running:
            icon = '🔄'
            running_count += 1
        else:
            icon = '⏸️'

        print(f"\n{icon} {name:25s}")
        print(f"   [{bar}] {progress:3d}%")
        print(f"   Status: {status}")
        if is_running:
            print(f"   PID: {pid}")

    print("\n" + "━" * 80)
    print(f"\nSummary: {completed_count} completed, {running_count} running, "
          f"{len(experiments) - completed_count - running_count} pending/stopped")

    if completed_count == len(experiments):
        print("\n✅ ALL EXPERIMENTS COMPLETED!")
        return True

    print("\n Press Ctrl+C to stop monitoring (experiments will continue)")
    return False

# Monitor loop
try:
    while True:
        all_done = print_status()
        if all_done:
            break
        time.sleep(10)  # Update every 10 seconds

except KeyboardInterrupt:
    print("\n\nMonitoring stopped (experiments still running in background)")
    print(f"\nTo check logs: tail -f {LOG_DIR}/*.log")
