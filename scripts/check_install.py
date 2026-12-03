#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Environment and repository integrity check for Ocean_Engineering_AIS_Anomaly_Manuscript."""

import os
import sys
import importlib

REQUIRED_PKGS = [
    "numpy", "pandas", "scipy", "sklearn",
    "matplotlib", "PIL", "torch", "docx", "yaml",
]

REQUIRED_FILES = [
    "assets/demo.gif",
    "assets/architecture.png",
    "configs/experiment_config.yaml",
    "data/pipeline_summary.json",
    "data/table_test_overall.csv",
    "data/table_ablation_5seed.csv",
    "data/table_real_future_error_analysis.csv",
    "paper/Ocean_Engineering_AIS_Anomaly_Manuscript.pdf",
    "paper/manuscript_ocean_engineering.tex",
    "paper/references.bib",
    "plots/sonuc_1.png",
    "plots/sonuc_2.png",
    "plots/sonuc_3.png",
    "src/run_ais_pipeline.py",
    "src/run_additional_experiments.py",
]


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(f"Python: {sys.version.split()[0]}")
    missing_pkgs = []
    for pkg in REQUIRED_PKGS:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "OK")
            print(f"  [OK] {pkg:12s} ({ver})")
        except ImportError:
            print(f"  [MISSING] {pkg}")
            missing_pkgs.append(pkg)

    missing_files = []
    for rel in REQUIRED_FILES:
        full = os.path.join(repo_root, rel)
        if not os.path.exists(full):
            print(f"  [MISSING FILE] {rel}")
            missing_files.append(rel)

    if not missing_pkgs and not missing_files:
        print("\nALL CHECKS PASSED: Environment and MTA repository assets are ready.")
        sys.exit(0)
    else:
        print(f"\nCHECKS FAILED: missing_pkgs={missing_pkgs}, missing_files={missing_files}")
        sys.exit(1)


if __name__ == "__main__":
    main()
