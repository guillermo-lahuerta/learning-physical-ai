"""Download the shared lerobot/so101-tabletop-mujoco scene for robotics mechanics exercises."""

from pathlib import Path
from huggingface_hub import snapshot_download

REPO_ID = "lerobot/so101-tabletop-mujoco"
REVISION_ID = "e68145d8bd793c27fa2c13e31369a616895c5acb"
LOCAL_DIR = Path(__file__).parent / "assets" / "so101-tabletop-mujoco"

if __name__ == "__main__":
    path = snapshot_download(repo_id=REPO_ID, revision=REVISION_ID, local_dir=LOCAL_DIR)
    print(f"Downloaded {REPO_ID}@{REVISION_ID} to {path}")
