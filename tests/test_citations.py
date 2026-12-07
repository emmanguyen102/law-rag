import pytest

from euregrag.ui.citations import extract_citations, source_passage

ANSWER = ("A [Ulkomaalaislaki 17 c §, in force 2022-12-20 to 2023-02-16, amendment 1088/2022] repeated "
          "[Ulkomaalaislaki 17 c §, in force 2022-12-20 to 2023-02-16, amendment 1088/2022], then "
          "[Ulkomaalaislaki 149 §, in force 2015-02-06 to present, amendment 90/2015]. Not a cite [see 5 §].")


def test_extract_dedupes_and_ignores_other_brackets():
    assert extract_citations(ANSWER) == [{"section": "17 c §", "since": "2022-12-20"},
                                         {"section": "149 §", "since": "2015-02-06"}]


def test_extract_empty():
    assert extract_citations("No citations here.") == []


@pytest.mark.needs_data
def test_source_passage_resolves_the_version_in_force():
    p = source_passage("17 c §", "2022-12-20")
    assert p and p["amendment"] == "20221088" and p["until"] == "2023-02-16" and "viisumi" in p["body"].lower()


@pytest.mark.needs_data
def test_unknown_section_returns_none():
    assert source_passage("999 §", "2020-01-01") is None


def test_finnish_wording_and_multiple_sections():
    ans = ("[Ulkomaalaislaki 121 § ja 122 §, voimassa 2026-06-09 alkaen] ja "
           "[Ulkomaalaislaki 168 ja 168 a §, in force 2020-01-01 to present, amendment 147/2025]")
    assert extract_citations(ans) == [
        {"section": "121 §", "since": "2026-06-09"}, {"section": "122 §", "since": "2026-06-09"},
        {"section": "168 §", "since": "2020-01-01"}, {"section": "168 a §", "since": "2020-01-01"}]


def test_section_first_format_and_undated_citation():
    assert extract_citations("[149 § 1 mom. 1) Ulkomaalaislaki, in force 2024-12-05 onward]") == [
        {"section": "149 §", "since": "2024-12-05"}]
    assert extract_citations("[Ulkomaalaislaki 40 §]") == [{"section": "40 §", "since": None}]


def test_amendment_numbers_are_not_sections():
    assert extract_citations("[Ulkomaalaislaki 17 c §, in force 2023-02-16, amendment 216/2023]") == [
        {"section": "17 c §", "since": "2023-02-16"}]
