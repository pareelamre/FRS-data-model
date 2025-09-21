from __future__ import annotations

import os

import click


@click.group()
def cli() -> None:
    """frs_dataset CLI."""


@cli.command("echo")
@click.argument("text", required=False)
def echo_cmd(text: str | None) -> None:
    click.echo(text or "frs-dataset")


@cli.command("env")
def env_cmd() -> None:
    data_dir = os.environ.get("DATA_DIR", "./data")
    click.echo(f"DATA_DIR={data_dir}")


def main() -> None:
    cli()


if __name__ == "__main__":
    main()

