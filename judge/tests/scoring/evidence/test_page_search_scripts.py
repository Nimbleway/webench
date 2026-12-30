"""``find_in_page`` and how a page writes its letters: an accent in one character or two, and scripts that put no
spaces between words."""

from __future__ import annotations

import unicodedata

import pytest

from fakes import search_in


def _is_found(page: str, text: str) -> bool:
    return search_in(page, text).startswith("Found in 1 passage(s)")


@pytest.mark.parametrize("word", ["Zürich", "café", "Việt", "ガス", "서울"])
@pytest.mark.parametrize("page_form", ["NFC", "NFD"])
@pytest.mark.parametrize("asked_form", ["NFC", "NFD"])
def test_a_word_is_found_whichever_way_its_accents_are_written(word: str, page_form: str, asked_form: str) -> None:
    page = unicodedata.normalize(page_form, f"In {word}, 2024")
    assert _is_found(page, unicodedata.normalize(asked_form, word))


@pytest.mark.parametrize("form", ["NFC", "NFD"])
@pytest.mark.parametrize(("page", "asked"), [("in Zürich", "rich"), ("the résumé", "resume"), ("क्या", "कया")])
def test_an_accent_is_part_of_its_word(form: str, page: str, asked: str) -> None:
    assert not _is_found(unicodedata.normalize(form, page), asked)


@pytest.mark.parametrize(
    ("page", "asked"),
    [
        ("公司总部位于北京市海淀区。", "北京"),
        ("本社は東京都にあります。", "東京都"),
        ("サーバーを停止する", "サーバー"),
        ("บริษัทตั้งอยู่ที่กรุงเทพมหานคร", "กรุงเทพ"),
        ("ບໍລິສັດຢູ່ວຽງຈັນ", "ວຽງຈັນ"),
        ("ក្រុមហ៊ុននៅភ្នំពេញ", "ភ្នំពេញ"),
        ("ကုမ္ပဏီသည်ရန်ကုန်မြို့တွင်ရှိသည်", "ရန်ကုန်"),
        ("他在IBM公司工作", "IBM"),
    ],
    ids=["chinese", "japanese", "katakana", "thai", "lao", "khmer", "burmese", "latin-in-chinese"],
)
def test_a_word_is_found_in_a_script_without_spaces(page: str, asked: str) -> None:
    assert _is_found(page, asked)


@pytest.mark.parametrize(
    ("page", "asked"), [("公司总部位于北京市", "京北"), ("ราคาข้าวขาว", "ข่าว")], ids=["other-order", "other-tone-mark"]
)
def test_other_text_in_a_script_without_spaces_is_not_found(page: str, asked: str) -> None:
    assert not _is_found(page, asked)
