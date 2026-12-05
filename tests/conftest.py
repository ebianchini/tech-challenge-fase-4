from pathlib import Path

import pytest
from fixtures.generate_synthetic_loans import write_synthetic_loans


@pytest.fixture
def synthetic_loans(tmp_path: Path) -> Path:
    path = tmp_path / "loans.synthetic.csv"
    write_synthetic_loans(path)
    return path
