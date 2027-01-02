"""Command line interface."""

from __future__ import annotations

import io
import json
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
import typer

from claimfreq import data
from claimfreq.compare import compare as run_compare
from claimfreq.compare import deviances, over_splits
from claimfreq.models import (
    MODELS,
    GbmModel,
    GlmModel,
    MeanModel,
    build,
    out_of_range,
    unseen_levels,
)

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

DataPath = Annotated[Path, typer.Option("--data", help="Raw parquet file")]
DEFAULT_DATA = Path("data/freMTPL2freq.parquet")
SplitName = StrEnum("SplitName", {name: name for name in ("group", "random")})
ModelName = StrEnum("ModelName", {name: name for name in MODELS})


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        typer.echo(f"{path} not found. Run `claimfreq download` first.", err=True)
        raise typer.Exit(2)
    try:
        return data.clean(pd.read_parquet(path))
    except (ValueError, OSError) as error:  # DataError, and pyarrow about a file it cannot read
        typer.echo(f"{path}: {error}", err=True)
        raise typer.Exit(1) from error


def _writable(*paths: Path) -> None:
    """Try the files a command will write before the minutes it takes to fill them. Excel, for one,
    locks a file it has open."""
    for path in paths:
        new = not path.exists()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.open("ab").close()
        except OSError as error:
            typer.echo(f"cannot write {path}: {error.strerror}", err=True)
            raise typer.Exit(2) from error
        if new:
            path.unlink()


def _open_model(path: Path) -> MeanModel | GlmModel | GbmModel:
    if not path.exists():
        typer.echo(f"{path} not found. Run `claimfreq train` first.", err=True)
        raise typer.Exit(2)
    try:
        # joblib files run code when loaded. Only open models you trained yourself.
        model = joblib.load(path)
    except Exception as error:  # a file that is cut short or not a model can raise anything
        typer.echo(f"{path} is not a readable model. Run `claimfreq train` again.", err=True)
        raise typer.Exit(2) from error
    if not isinstance(model, MeanModel | GlmModel | GbmModel):
        typer.echo(f"{path} holds something else than a model of claim frequency.", err=True)
        raise typer.Exit(2)
    return model


def _policies(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[float, float]]]:
    """The rating factors, every column as text to print again, and the values above a cap.

    Read as numbers, policy 007 would come back as 7 or even 7.0.
    """
    content = path.read_bytes()
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:  # Excel saves CSV in the Windows code page
        text = content.decode("cp1252", errors="replace")
        typer.echo(f"{path} is not UTF-8, so it was read as Windows-1252", err=True)
    # Where the comma is a decimal sign, as in France, Excel puts semicolons between the columns.
    header = text.partition("\n")[0]
    style = {"sep": ";", "decimal": ","} if header.count(";") > header.count(",") else {}
    raw = pd.read_csv(io.StringIO(text), **style)
    cells = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, **style)
    # Below the last policy Excel often leaves rows of nothing but separators.
    used = (cells != "").any(axis=1)
    raw, cells = raw[used], cells[used]
    if style:
        data.refuse_thousands(cells)
    return data.prepare_features(raw), cells, data.above_caps(raw)


@app.callback()
def _utf8_output() -> None:
    # Windows gives `predict ... > prices.csv` the local code page, which can't hold every
    # policyholder's name. The input is read as UTF-8, so the output is written that way too.
    sys.stdout.reconfigure(encoding="utf-8")


@app.command()
def download(dest: DataPath = DEFAULT_DATA) -> None:
    """Fetch the dataset from OpenML and verify its checksum."""
    try:
        typer.echo(f"saved {data.download(dest)}")
    except (OSError, data.DataError) as error:  # OSError covers a lost or refused connection
        typer.echo(f"download failed: {error}", err=True)
        raise typer.Exit(1) from error


@app.command()
def compare(
    path: DataPath = DEFAULT_DATA,
    split: SplitName = SplitName.group,
    seed: int = 0,
    out: Annotated[Path, typer.Option(help="Folder for the reports")] = Path("reports"),
) -> None:
    """Fit every model on one split and write the scores."""
    scores, bands = out / f"scores_{split}.json", out / f"calibration_{split}.csv"
    _writable(scores, bands)
    result, calibration = run_compare(_load(path), split, seed)
    scores.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    calibration.round(4).to_csv(bands, index=False, lineterminator="\n")
    typer.echo(pd.DataFrame(result["models"]).to_string(index=False))
    for pair, (low, high) in result["deviance_difference_95pct"].items():
        typer.echo(f"deviance, {pair}: 95% interval {low:+.5f} to {high:+.5f}")


@app.command()
def repeat(
    path: DataPath = DEFAULT_DATA,
    split: SplitName = SplitName.group,
    seeds: Annotated[int, typer.Option(min=1, help="Number of splits")] = 3,
    out: Annotated[Path, typer.Option(help="Folder for the reports")] = Path("reports"),
) -> None:
    """Compare on several splits, to see how much of a gap is the luck of one of them.

    Every split takes as long as `compare`. Finished ones are kept in the report,
    so a stopped run goes on. Delete that file after a change to the data or a model.
    """
    file = out / f"repeats_{split}.json"
    runs = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    todo = [seed for seed in range(seeds) if str(seed) not in runs]
    if todo:
        _writable(file)
    portfolio = _load(path) if todo else None
    for seed in todo:
        runs[str(seed)] = deviances(run_compare(portfolio, split, seed)[0])
        file.write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")
        typer.echo(f"split {seed}: done")
    asked = {str(seed): runs[str(seed)] for seed in range(seeds)}
    typer.echo(over_splits(asked).round(5).to_string())


@app.command()
def train(
    path: DataPath = DEFAULT_DATA,
    model: ModelName = ModelName["gbm-monotone"],
    out: Path = Path("models/model.joblib"),
    relativities: Annotated[
        Path | None, typer.Option(help="GLM only: write the rating relativities to this CSV")
    ] = None,
) -> None:
    """Fit one model on the whole portfolio and save it."""
    if relativities and model != "glm":
        raise typer.BadParameter("--relativities needs --model glm")
    _writable(out, *([relativities] if relativities else []))
    fitted = build(model).fit(_load(path))
    # Renamed only once it is complete, so stopping here leaves the model of last time.
    partial = out.with_name(out.name + ".part")
    joblib.dump(fitted, partial)
    partial.replace(out)
    typer.echo(f"saved {out}")
    if relativities:
        fitted.relativities().to_csv(relativities, index=False, lineterminator="\n")
        typer.echo(f"saved {relativities}")


@app.command()
def predict(
    policies: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="CSV with the nine rating factors")
    ],
    model: Annotated[Path, typer.Option(help="Model saved by `train`")] = Path(
        "models/model.joblib"
    ),
) -> None:
    """Print the expected claims per year for each policy in a CSV file."""
    fitted = _open_model(model)
    try:
        features, frame, capped = _policies(policies)
    except ValueError as error:  # also DataError and what pandas raises for an unreadable file
        typer.echo(f"{policies}: {error}", err=True)
        raise typer.Exit(1) from error
    for column, values in unseen_levels(fitted, features).items():
        shown = ", ".join(repr(v) for v in values[:5])
        typer.echo(f"warning: {column} has values the model was not trained on: {shown}", err=True)
    for column, (value, low, high) in out_of_range(fitted, features).items():
        typer.echo(
            f"warning: {column} {value:g} is outside the {low:g} to {high:g} the model was "
            "trained on",
            err=True,
        )
    for column, (value, cap) in capped.items():
        typer.echo(
            f"warning: {column} goes up to {value:g}, and above {cap} it is priced like {cap}",
            err=True,
        )
    frame["claims_per_year"] = fitted.predict(features).round(4)
    typer.echo(frame.to_csv(index=False, lineterminator="\n"), nl=False)


if __name__ == "__main__":
    app()
