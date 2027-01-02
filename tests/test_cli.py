import io
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import joblib
import pandas as pd
import pytest
from typer.testing import CliRunner

from claimfreq import data
from claimfreq.cli import app
from claimfreq.data import FEATURES
from claimfreq.models import GlmModel, MeanModel

runner = CliRunner()


@pytest.fixture(scope="module")
def trained(raw, tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    raw.to_parquet(folder / "raw.parquet")
    raw[FEATURES].to_csv(folder / "raw.csv", index=False)
    args = ["train", "--data", str(folder / "raw.parquet"), "--model", "glm"]
    args += ["--out", str(folder / "m.joblib"), "--relativities", str(folder / "rel.csv")]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    return folder


def test_train_then_predict(trained, raw):
    raw[FEATURES].head(3).to_csv(trained / "new.csv", index=False)
    result = runner.invoke(
        app, ["predict", str(trained / "new.csv"), "--model", str(trained / "m.joblib")]
    )
    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    lines = result.output.strip().splitlines()
    assert lines[0].endswith("claims_per_year")
    assert all(float(line.rsplit(",", 1)[1]) > 0 for line in lines[1:])
    assert (trained / "rel.csv").read_text().startswith("term,relativity")


def test_predict_leaves_the_other_columns_alone(trained, raw):
    frame = raw[FEATURES].head(3).astype(str)
    frame.insert(0, "policy", ["007", "12345678901234567890", "1e3"])
    frame.insert(1, "phone", ["0300 5550100", "", "NA"])
    frame["paid"] = ["1.10", "", "20"]
    frame.to_csv(trained / "ids.csv", index=False)
    result = runner.invoke(
        app, ["predict", str(trained / "ids.csv"), "--model", str(trained / "m.joblib")]
    )
    assert result.exit_code == 0, result.output
    made = pd.read_csv(io.StringIO(result.stdout), dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(made.drop(columns="claims_per_year"), frame)


@pytest.mark.parametrize("encoding", ["cp1252", "utf-8-sig"])
def test_predict_reads_what_excel_saves_in_france(trained, raw, encoding):
    frame = raw[FEATURES].head(3).copy()
    plain = trained / "plain.csv"
    frame.to_csv(plain, index=False)
    frame["VehAge"] = frame["VehAge"] + 0.5
    frame["holder"] = ["Ren\u00e9e", "Zo\u00eb, et fils", "Andr\u00e9"]
    path = trained / "excel.csv"
    frame.to_csv(path, index=False, sep=";", decimal=",", encoding=encoding, lineterminator="\r\n")
    args = ["--model", str(trained / "m.joblib")]
    result = runner.invoke(app, ["predict", str(path), *args])
    assert result.exit_code == 0, result.output
    assert ("read as Windows-1252" in result.stderr) is (encoding == "cp1252")
    made = pd.read_csv(io.StringIO(result.stdout), dtype=str)
    assert made["holder"].tolist() == frame["holder"].tolist()
    expected = pd.read_csv(io.StringIO(runner.invoke(app, ["predict", str(plain), *args]).stdout))
    # Half a year stays inside the age band here, so the prices are the same.
    assert made["claims_per_year"].astype(float).tolist() == expected["claims_per_year"].tolist()


def test_a_point_for_thousands_is_not_read_as_a_decimal(trained, raw):
    frame = raw[FEATURES].head(3).astype(str)
    frame["Density"] = ["750", "12.500", "1000"]
    path = trained / "thousands.csv"
    args = ["predict", str(path), "--model", str(trained / "m.joblib")]
    frame.to_csv(path, index=False, sep=";")
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "Density has '12.500' (row 2)" in result.stderr
    # With a point, and no comma to compare it to, both of these can only be decimals.
    frame["Density"] = ["750.5", "12.25", "1000"]
    frame.to_csv(path, index=False, sep=";")
    assert runner.invoke(app, args).exit_code == 0


def test_predict_warns_about_a_level_it_never_saw(trained, raw):
    odd = raw[FEATURES].head(2).copy()
    odd["VehGas"] = ["Diesel", "diesel"]
    odd.to_csv(trained / "odd.csv", index=False)
    result = runner.invoke(
        app, ["predict", str(trained / "odd.csv"), "--model", str(trained / "m.joblib")]
    )
    assert result.exit_code == 0
    assert result.stderr == ("warning: VehGas has values the model was not trained on: 'diesel'\n")
    assert len(result.stdout.splitlines()) == 3


def test_predict_warns_about_a_number_outside_the_training_data(trained, raw):
    path = trained / "boosted.joblib"
    args = ["train", "--data", str(trained / "raw.parquet"), "--out", str(path)]
    assert runner.invoke(app, args).exit_code == 0
    odd = raw[FEATURES].head(3).copy()
    odd["VehPower"] = [11, 90, 4]  # 90 horsepower, where the file has French tax classes
    odd.to_csv(trained / "power.csv", index=False)
    result = runner.invoke(app, ["predict", str(trained / "power.csv"), "--model", str(path)])
    assert result.exit_code == 0
    assert result.stderr == (
        "warning: VehPower 90 is outside the 4 to 11 the model was trained on\n"
    )


def test_predict_warns_about_a_number_it_brings_down(trained, raw):
    odd = raw[FEATURES].head(3).copy()
    odd["BonusMalus"] = [350, 150, 200]
    odd["DrivAge"] = 90
    odd["VehAge"] = 3
    odd.to_csv(trained / "high.csv", index=False)
    args = ["predict", str(trained / "high.csv"), "--model", str(trained / "m.joblib")]
    result = runner.invoke(app, args)
    assert result.exit_code == 0
    assert result.stderr == (
        "warning: BonusMalus goes up to 350, and above 150 it is priced like 150\n"
    )


def test_predict_names_the_row_to_mend_and_skips_empty_ones(trained, raw):
    path = trained / "rows.csv"
    args = ["predict", str(path), "--model", str(trained / "m.joblib")]
    lines = raw[FEATURES].head(12).to_csv(index=False).splitlines()
    nothing = "," * (len(FEATURES) - 1)
    path.write_text("\n".join([*lines, nothing, nothing]), encoding="utf-8")
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert len(result.stdout.splitlines()) == 13

    lines[9] = lines[9].replace(",", ",x", 1)
    path.write_text("\n".join(lines), encoding="utf-8")
    assert "VehAge is not a number: " in (message := runner.invoke(app, args).stderr)
    assert message.endswith("(row 9)\n")
    cells = [line.split(",") for line in lines[1:]]
    half = [",".join(["", *row[1:]]) for row in cells]
    path.write_text("\n".join([lines[0], *half]), encoding="utf-8")
    message = runner.invoke(app, args).stderr
    assert message.endswith(f"empty values in: {FEATURES[0]} (rows 1, 2, 3, 4, 5 and 7 more)\n")


def test_predict_names_the_missing_factor(trained, raw):
    raw[FEATURES].head(2).drop(columns="Region").to_csv(trained / "bad.csv", index=False)
    result = runner.invoke(
        app, ["predict", str(trained / "bad.csv"), "--model", str(trained / "m.joblib")]
    )
    assert result.exit_code == 1
    assert "Region" in result.output


def test_predict_keeps_names_when_redirected(trained, raw):
    frame = raw[FEATURES].head(1).copy()
    frame.insert(0, "Holder", "\u0639\u0627\u0626\u0634\u06c1")  # not in a Western code page
    frame.to_csv(trained / "names.csv", index=False, encoding="utf-8")
    command = [sys.executable, "-m", "claimfreq.cli", "predict", str(trained / "names.csv")]
    done = subprocess.run(
        [*command, "--model", str(trained / "m.joblib")],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"},
    )
    assert done.returncode == 0, done.stderr.decode()
    assert frame["Holder"].iloc[0] in done.stdout.decode("utf-8")


def test_predict_without_a_trained_model_says_what_to_run(trained, tmp_path):
    result = runner.invoke(
        app, ["predict", str(trained / "raw.csv"), "--model", str(tmp_path / "none.joblib")]
    )
    assert result.exit_code == 2
    assert "claimfreq train" in result.output


@pytest.mark.parametrize("content", ["cut short", b"", b"not a model", "something else"])
def test_a_model_file_that_cannot_be_used_is_named(trained, tmp_path, content):
    path = tmp_path / "model.joblib"
    if content == "cut short":
        path.write_bytes((trained / "m.joblib").read_bytes()[:3000])
    elif content == "something else":
        joblib.dump({"VehPower": 5}, path)
    else:
        path.write_bytes(content)
    result = runner.invoke(app, ["predict", str(trained / "raw.csv"), "--model", str(path)])
    assert result.exit_code == 2
    assert result.stderr.startswith(f"{path} ")


def test_training_that_is_stopped_keeps_the_old_model(trained, tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"the old model")

    def stopped(model, target):
        Path(target).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr("claimfreq.cli.joblib.dump", stopped)
    data_file = str(trained / "raw.parquet")
    runner.invoke(app, ["train", "--data", data_file, "--model", "mean", "--out", str(path)])
    assert path.read_bytes() == b"the old model"


@pytest.mark.parametrize(
    ("args", "taken"),
    [
        (["compare"], "scores_group.json"),
        (["compare"], "calibration_group.csv"),
        (["repeat"], None),
        (["train"], None),
        (["train", "--model", "glm", "--relativities", "rel.csv"], "rel.csv"),
    ],
)
def test_a_result_that_cannot_be_written_is_noticed_first(tmp_path, monkeypatch, args, taken):
    def too_late(path):
        raise AssertionError("minutes of fitting would be lost")

    monkeypatch.setattr("claimfreq.cli._load", too_late)
    monkeypatch.chdir(tmp_path)
    out = "out/model.joblib" if args[0] == "train" else "out"
    if taken is None:
        Path("out").write_text("a file, not a folder")
    else:  # a folder is refused like a file that another program has open, and on any system
        Path(taken if taken == "rel.csv" else f"out/{taken}").mkdir(parents=True)
    result = runner.invoke(app, [*args, "--out", out])
    assert result.exit_code == 2, result.output
    assert result.stderr.startswith("cannot write ")


@pytest.mark.parametrize("command", ["compare", "train"])
def test_a_dataset_that_cannot_be_read_is_named(trained, tmp_path, command):
    for name, content in (("raw.csv", None), ("empty.parquet", b"")):
        path = trained / name
        if content is not None:
            path.write_bytes(content)
        result = runner.invoke(app, [command, "--data", str(path), "--out", str(tmp_path / "x")])
        assert result.exit_code == 1
        assert result.stderr.startswith(f"{path}: ")


@pytest.mark.parametrize("content", [b"", "VehBrand\nCitro\u00ebn\n".encode("cp1252")])
def test_predict_reports_a_file_it_cannot_read(trained, content):
    (trained / "broken.csv").write_bytes(content)
    result = runner.invoke(
        app, ["predict", str(trained / "broken.csv"), "--model", str(trained / "m.joblib")]
    )
    assert result.exit_code == 1
    assert "broken.csv: " in result.output


def test_predict_says_when_the_file_has_no_policies(trained):
    (trained / "header.csv").write_text(",".join(FEATURES) + "\n")
    result = runner.invoke(
        app, ["predict", str(trained / "header.csv"), "--model", str(trained / "m.joblib")]
    )
    assert result.exit_code == 1
    assert "header.csv: no policies in the file" in result.output


def test_predict_names_a_missing_file(trained):
    result = runner.invoke(
        app, ["predict", str(trained / "none.csv"), "--model", str(trained / "m.joblib")]
    )
    assert result.exit_code == 2
    assert "does not exist" in result.output


@pytest.mark.parametrize("source", ["missing.pq", "changed.pq"])
def test_a_failed_download_is_reported_and_leaves_no_file(source, tmp_path, monkeypatch):
    (tmp_path / "changed.pq").write_bytes(b"not the published file")
    url = (tmp_path / source).as_uri()
    monkeypatch.setattr(data, "download", partial(data.download, url=url))
    result = runner.invoke(app, ["download", "--data", str(tmp_path / "out" / "raw.parquet")])
    assert result.exit_code == 1
    assert "download failed: " in result.stderr
    assert not list((tmp_path / "out").iterdir())


def test_repeat_goes_on_with_the_splits_that_are_missing(trained, tmp_path, monkeypatch):
    fast = {"glm": GlmModel, "gbm": MeanModel, "gbm-monotone": MeanModel}
    monkeypatch.setattr("claimfreq.compare.MODELS", fast)
    monkeypatch.setattr("claimfreq.compare.build", lambda name: fast[name]())
    args = ["repeat", "--data", str(trained / "raw.parquet"), "--out", str(tmp_path)]
    first = runner.invoke(app, [*args, "--seeds", "1"])
    assert first.exit_code == 0, first.output
    second = runner.invoke(app, [*args, "--seeds", "3"])
    assert "split 0" in first.output
    assert "split 0" not in second.output
    assert "split 2: done" in second.output

    runs = json.loads((tmp_path / "repeats_group.json").read_text())
    assert list(runs) == ["0", "1", "2"]
    assert len({run["glm"] for run in runs.values()}) == 3
    gaps = [run["glm"] - run["gbm"] for run in runs.values()]
    assert [run["glm minus gbm"] for run in runs.values()] == pytest.approx(gaps)
    line = next(li for li in second.output.splitlines() if li.startswith("glm minus gbm"))
    shown = [float(cell) for cell in line.split()[-3:]]
    assert shown == pytest.approx([sum(gaps) / 3, min(gaps), max(gaps)], abs=1e-5)
    # Asked for one split, the two others that are there stay out of the table.
    assert runner.invoke(app, [*args, "--seeds", "1"]).output in first.output


def test_missing_dataset_says_what_to_run(tmp_path):
    result = runner.invoke(app, ["compare", "--data", str(tmp_path / "none.parquet")])
    assert result.exit_code == 2
    assert "claimfreq download" in result.output


@pytest.mark.parametrize(
    ("args", "choices"),
    [
        (["compare", "--split", "grop"], ["group", "random"]),
        (["train", "--model", "gmb"], ["mean", "glm", "gbm", "gbm-monotone"]),
    ],
)
def test_a_mistyped_choice_lists_the_real_ones(args, choices, trained, tmp_path):
    out = tmp_path / "out"
    result = runner.invoke(app, [*args, "--data", str(trained / "raw.parquet"), "--out", str(out)])
    assert result.exit_code == 2
    assert all(f"'{choice}'" in result.output for choice in choices)
    assert not out.exists()


def test_relativities_need_the_glm(tmp_path):
    result = runner.invoke(app, ["train", "--model", "gbm", "--relativities", "x.csv"])
    assert result.exit_code == 2
