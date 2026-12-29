"""Run the full pipeline in order. Downloads are skipped when the raw files already exist."""
import pathlib
import subprocess
import sys

STEPS = ["download", "parse_france", "link_osm", "spatial_features", "build_panel", "did", "passthrough", "robustness", "causal_ml", "corsica", "refuel_milp", "refuel_fleet"]
if __name__ == "__main__":
    src = pathlib.Path(__file__).resolve().parent / "src"
    for step in STEPS:
        print(f"== {step}", flush=True)
        subprocess.run([sys.executable, str(src / f"{step}.py")], check=True)
