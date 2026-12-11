import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from door_opening_backup.model import MachineModel  # noqa: E402


@pytest.fixture
def model():
    return MachineModel.from_mjcf()
