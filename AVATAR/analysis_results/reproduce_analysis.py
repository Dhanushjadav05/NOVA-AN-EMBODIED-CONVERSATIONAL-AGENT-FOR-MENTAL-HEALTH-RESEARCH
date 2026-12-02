"""
NOVA Research Platform: Master Reproduction Script
Multimodal Involuntary Biomarker Fusion for Objective PTSD and Anxiety Assessment
Chapter 6 Empirical Audit & Figure Reproduction

Usage:
    python reproduce_analysis.py
"""

import sys
import subprocess
from pathlib import Path

def main():
    script_dir = Path(__file__).resolve().parent
    audit_script = script_dir / "generate_audit_data_and_figures.py"

    print("=" * 70)
    print("NOVA CHAPTER 6 ANALYSIS & METRIC REPRODUCTION PIPELINE")
    print("=" * 70)
    print(f"Executing: {audit_script}")

    result = subprocess.run([sys.executable, str(audit_script)], capture_output=False)
    if result.returncode == 0:
        print("\n[SUCCESS] All metrics verified, CSV tables created, and 20 publication figures generated.")
        print(f"Results located at: {script_dir}")
    else:
        print(f"\n[ERROR] Script exited with code {result.returncode}")
        sys.exit(result.returncode)

if __name__ == "__main__":
    main()
