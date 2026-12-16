import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # repo root


@pytest.fixture(scope="session", autouse=True)
def tmp_logs(tmp_path_factory):
    # tests must not write into the real request log
    import os
    os.environ["LOG_DIR"] = str(tmp_path_factory.mktemp("logs"))
    yield os.environ["LOG_DIR"]
