import argparse
from pathlib import Path

from regllm.cli import _parser


def test_readme_documents_build_options():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    subcommands = next(
        action for action in _parser()._actions if isinstance(action, argparse._SubParsersAction)
    )
    build_options = {
        option
        for action in subcommands.choices["build"]._actions
        for option in action.option_strings
    }
    expected = {
        "--templates",
        "--closed-book",
        "--eval-fraction",
        "--max-items",
        "--split-by",
        "--split-at",
        "--grounding-threshold",
    }

    assert expected <= build_options
    assert not {option for option in expected if f"`{option}`" not in readme}
