import io
import os
import subprocess
import sys
from functools import partial

import pandas as pd
import pytest
from typer.testing import CliRunner

from claimfreq import data
from claimfreq.cli import app
from claimfreq.data import FEATURES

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
