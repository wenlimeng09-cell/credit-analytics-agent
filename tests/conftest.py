import pytest

from agent import tools
from data import generate_data


@pytest.fixture(scope="session", autouse=True)
def warehouse_path(tmp_path_factory):
    """Share a seeded warehouse across tests, including on a fresh checkout."""
    path = tmp_path_factory.mktemp("warehouse") / "credit_dw.duckdb"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(generate_data, "DB_PATH", path)
        patch.setattr(tools, "_DB", path)
        generate_data.main()
        yield path
