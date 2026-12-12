"""Check local LeRobot v3 episode packing without touching project data."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "test"
        dataset = LeRobotDataset.create(
            repo_id="local/test", root=root, fps=20, use_videos=False,
            features={key: {"dtype": "float32", "shape": (1,), "names": ["x"]}
                      for key in ("action", "observation.state")},
        )
        for episode in range(2):
            for frame in range(3):
                value = np.array([episode * 3 + frame], dtype=np.float32)
                dataset.add_frame({"action": value, "observation.state": value, "task": "test"})
            dataset.save_episode()
        dataset.finalize()
        files = list((root / "data").rglob("*.parquet"))
        assert len(files) == 1, files
        rows = pq.read_table(files[0])
        assert rows["episode_index"].to_pylist() == [0, 0, 0, 1, 1, 1]
        print("OK: 2 episodes, 6 frames, 1 Parquet file")


if __name__ == "__main__":
    main()
