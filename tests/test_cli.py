import sys

import pytest

from metaadapt import cli


def test_version(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["metaadapt", "--version"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert "1.0.0" in capsys.readouterr().out
