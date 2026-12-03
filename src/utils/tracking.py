from pathlib import Path
from typing import Any, Dict


class RunLogger:
    """Writes/updates results/runs/<run_id>.json across Colab resumes."""

    def __init__(self, run_id: str, member: str, config: Dict[str, Any], runs_dir: str = "results/runs"):
        self.run_id = run_id
        self.member = member
        self.config = config
        self.runs_dir = Path(runs_dir)

    def update(self, metrics: Dict[str, Any], elapsed_sec: float, peak_vram_mb: float) -> None:
        raise NotImplementedError("Implemented in Phase 1.4")


class CheckpointManager:
    """Handles Drive auto-resume checkpoints and SHA-256 logging to results/checkpoints.csv."""

    def save(self, state: Dict[str, Any], path: str) -> str:
        raise NotImplementedError("Implemented in Phase 1.4")

    def load(self, path: str, device: str = "cpu") -> Dict[str, Any]:
        raise NotImplementedError("Implemented in Phase 1.4")