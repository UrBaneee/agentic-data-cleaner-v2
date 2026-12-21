"""C2 / W2: values a tool does not target keep their original text."""
import pandas as pd
import pytest

from mcp_server.tools import (clean_strings, coerce_types, deduplicate, handle_missing,
                              handle_outliers, normalize_dates, normalize_schema, profiling)
from mcp_server.tools._utils import read_csv, read_raw

CSV = (
    "Zip Code,region,discount,price,share\n"
    "00123,NA,NA,1.50,45%\n"
    "02134,EU,10,2.00,0.45\n"
    "10001,N/A,20,,50%\n"
    "00501,NA,30,2.00,\n"
)


@pytest.fixture
def data(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text(CSV)
    return str(path), str(tmp_path / "run")


def _out(result):
    return read_raw(result["output_dataset_path"])


def test_typed_view_separates_codes_and_ambiguous_tokens(data):
    view = read_csv(data[0])
    assert view["Zip Code"].tolist() == ["00123", "02134", "10001", "00501"]
    assert view["region"].isna().tolist() == [False, False, True, False]
    assert view["discount"].isna().tolist() == [True, False, False, False]
    assert view["price"].dtype == float


def test_profile_counts_na_as_a_value_in_text_columns(data):
    cols = {c["name"]: c for c in
            profiling.run(data[0], {}, data[1])["profile"]["columns"]}
    assert cols["region"]["null_ratio"] == 0.25
    assert cols["Zip Code"]["is_identifier"]


@pytest.mark.parametrize("call", [
    lambda d, r: normalize_schema.run(d, {}, r),
    lambda d, r: coerce_types.run(d, {"numeric_columns": ["price", "share", "Zip Code"]}, r),
    lambda d, r: deduplicate.run(d, {}, r),
    lambda d, r: normalize_dates.run(d, {}, r),
])
def test_steps_with_nothing_to_change_keep_every_cell(data, call):
    result = call(*data)
    assert _out(result).values.tolist() == read_raw(data[0]).values.tolist()


def test_coerce_keeps_failed_values_and_records_why(data):
    res = coerce_types.run(data[0], {"numeric_columns": ["share"]}, data[1])
    stats = res["change_summary"]["columns_coerced"][0]
    assert stats["failed_count"] == 2
    assert stats["failed_examples"] == ["45%", "50%"]
    assert stats["failed_reason"] == "not a plain number"
    assert _out(res)["share"].tolist() == ["45%", "0.45", "50%", ""]


def test_fill_changes_only_missing_cells(data):
    res = handle_missing.run(data[0], {}, data[1])
    before, after = read_raw(data[0]), _out(res)
    assert after["Zip Code"].tolist() == before["Zip Code"].tolist()
    assert after["price"].tolist() == ["1.50", "2.00", "2.0", "2.00"]
    assert after["region"].tolist() == ["NA", "EU", "NA", "NA"]
    assert after["discount"].tolist() == ["20", "10", "20", "30"]


def test_clean_strings_keeps_na_in_text_columns(data):
    after = _out(clean_strings.run(data[0], {}, data[1]))
    assert after["region"].tolist() == ["NA", "EU", "", "NA"]
    assert after["discount"].tolist() == ["", "10", "20", "30"]
    assert after["Zip Code"].tolist() == read_raw(data[0])["Zip Code"].tolist()


def test_outlier_clip_rewrites_only_clipped_cells(tmp_path):
    path = tmp_path / "in.csv"
    pd.DataFrame({"code": ["007"] * 7 + ["900"],
                  "v": ["10", "11", "12", "13", "14", "15", "16", "999"]}).to_csv(path, index=False)
    after = _out(handle_outliers.run(str(path), str(tmp_path / "run"), {}))
    assert after["code"].tolist() == ["007"] * 7 + ["900"]
    assert after["v"].tolist()[:7] == ["10", "11", "12", "13", "14", "15", "16"]
    assert float(after["v"].iloc[7]) < 999


def test_dates_keep_unparsed_text_and_report_ambiguity(tmp_path):
    path = tmp_path / "in.csv"
    pd.DataFrame({"d": ["01/02/2024", "TBD", "13/02/2024"]}).to_csv(path, index=False)
    res = normalize_dates.run(str(path), {"date_columns": ["d"], "dayfirst_columns": ["d"]},
                              str(tmp_path / "run"))
    stats = res["change_summary"]["columns_normalized"][0]
    assert _out(res)["d"].tolist() == ["2024-02-01", "TBD", "2024-02-13"]
    assert stats["values_failed"] == 1 and stats["failed_examples"] == ["TBD"]
    assert stats["ambiguous_day_month"] == 1


def test_tsv_ingest_keeps_text(tmp_path):
    from mcp_server.tools._utils import ingest_dataset
    path = tmp_path / "in.tsv"
    path.write_text("code\tregion\n00123\tNA\n")
    out = ingest_dataset(str(path), str(tmp_path / "out"))
    assert read_raw(out).values.tolist() == [["00123", "NA"]]


def test_year_first_dates_are_not_swapped_in_a_dayfirst_column(tmp_path):
    path = tmp_path / "in.csv"
    pd.DataFrame({"d": ["2022-06-01", "2024/03/04", "13/02/2024"]}).to_csv(path, index=False)
    res = normalize_dates.run(str(path), {"date_columns": ["d"], "dayfirst_columns": ["d"]},
                              str(tmp_path / "run"))
    assert _out(res)["d"].tolist() == ["2022-06-01", "2024-03-04", "2024-02-13"]
