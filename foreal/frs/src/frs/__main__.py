from __future__ import annotations

import json
from typing import Optional

import click


@click.group()
def cli() -> None:
    """FRS CLI."""


@cli.command("echo")
@click.argument("text", required=False)
def echo_cmd(text: Optional[str]) -> None:
    """Echo a short text (demo)."""
    click.echo(text or "frs-cli")


@cli.command("version")
def version_cmd() -> None:
    from importlib.metadata import version, PackageNotFoundError

    try:
        v = version("frs")
    except PackageNotFoundError:
        v = "0.0.0-dev"
    click.echo(v)


def main() -> None:
    cli()


if __name__ == "__main__":
    main()

