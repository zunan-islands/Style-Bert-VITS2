"""
日本語 g2p 処理の回帰テスト。
"""

import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pyopenjtalk
import pytest
from num2words import num2words
from pyopenjtalk import NJDFeature

from preprocess_text import process_line
from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp import (
    InvalidPhoneError,
    bert_models,
    clean_text_with_given_phone_tone,
)
from style_bert_vits2.nlp.japanese.g2p import adjust_word2ph, g2p, text_to_sep_kata
from style_bert_vits2.nlp.japanese.g2p_utils import (
    kata_tone2phone_tone,
    phone_tone2kata_tone,
)
from style_bert_vits2.nlp.nanairo_emoji import normalize_nanairo_emoji_text


NANAIRO_LAUGH_TEXT = "そう?🤭こうしてると,なんだか淳之介くんとデートしてるみたいだね?"
NANAIRO_PAUSE_TEXT = (
    "加藤の件はそこまでにしましょう.⏸小波さん,無理を承知でお願いしたいのですが."
)
NANAIRO_ANGER_TEXT = (
    "センパイってば,寧々先輩となんか2人だけのヒミツの話があったっぽいし😠"
)


@pytest.mark.parametrize(
    ("text", "expected_surface", "expected_reading"),
    [
        ("[速報]地震です。", "'速報'地震です.", "'ソクホー'ジシンデス."),
        ("備考［案内］を読む。", "備考'案内'を読む.", "ビコー'アンナイ'ヲヨム."),
        ("楽しい(*ﾉωﾉ)", "楽しい", "タノシイ"),
        ("楽しい(^o^)", "楽しい", "タノシイ"),
        ("東京衣裳（株）", "東京衣裳'株'", "トーキョーイショーカブシキガイシャ"),
    ],
)
def test_g2p_keeps_brackets_and_silent_faces_aligned(
    text: str, expected_surface: str, expected_reading: str
) -> None:
    """顔文字を音素と表層から除き、括弧を含む本文と BERT のトークンを揃える。"""

    _, phones, tones, word2ph, sep_text, sep_kata, _ = clean_text_with_given_phone_tone(
        text=text,
        language=Languages.JP,
        raise_yomi_error=True,
    )
    assert sep_text is not None and sep_kata is not None
    bert_text = "".join(sep_text)
    assert bert_text == expected_surface
    assert "".join(sep_kata) == expected_reading
    tokenizer = bert_models.load_tokenizer(Languages.JP)
    assert len(word2ph) == len(tokenizer(bert_text)["input_ids"])
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_g2p_discards_a_face_silenced_by_openjtalk() -> None:
    """解析用テキストの顔文字を OpenJTalk が無音にした場合、BERT へも送らない。"""

    phones, tones, word2ph, sep_text, sep_kata, _ = g2p(
        "楽しい'ノωノ'", analysis_text="楽しい（ノωノ）", raise_yomi_error=True
    )
    assert sep_text == ["楽しい"]
    assert sep_kata == ["タノシイ"]
    assert len(word2ph) == len(
        bert_models.load_tokenizer(Languages.JP)("楽しい")["input_ids"]
    )
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def _assert_phone_tone_word2ph_consistency(
    phones: list[str],
    tones: list[int],
    word2ph: list[int],
) -> None:
    """
    g2p 結果の基本整合性を検証する。

    Args:
        phones (list[str]): 音素列
        tones (list[int]): アクセント列
        word2ph (list[int]): 文字ごとの音素数
    """

    assert len(phones) == len(tones) == sum(word2ph)
    assert phones[0] == "_"
    assert phones[-1] == "_"


def _extract_joined_sep_kata(text: str) -> tuple[str, str]:
    """
    入力テキストの正規化結果と、g2p が返したカタカナ読みを連結した文字列を取得する。

    Args:
        text (str): 読みを検証する入力テキスト

    Returns:
        tuple[str, str]: 正規化後テキストと、連結済みのカタカナ読み
    """

    norm_text, _, _, _, _, sep_kata, _ = clean_text_with_given_phone_tone(
        text=text,
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=False,
    )
    assert sep_kata is not None
    return norm_text, "".join(sep_kata)


def _extract_sep_text_and_kata(text: str) -> tuple[str, list[str], list[str]]:
    """
    入力テキストの正規化結果と、g2p が返した単語表層・カタカナ読みを取得する。

    Args:
        text (str): 分かち書きと読みを検証する入力テキスト

    Returns:
        tuple[str, list[str], list[str]]: 正規化後テキスト、単語表層、カタカナ読み
    """

    norm_text, _, _, _, sep_text, sep_kata, _ = clean_text_with_given_phone_tone(
        text=text,
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=False,
    )
    assert sep_text is not None
    assert sep_kata is not None
    return norm_text, sep_text, sep_kata


def _expected_minute_kata(minute: int) -> str:
    """
    分の助数詞表現における期待読みを返す。

    Args:
        minute (int): 分

    Returns:
        str: カタカナの期待読み
    """

    if minute == 0:
        return ""

    if minute in {10, 20, 30, 40, 50, 60, 70, 80, 90}:
        tens_only_map = {
            10: "ジュップン",
            20: "ニジュップン",
            30: "サンジュップン",
            40: "ヨンジュップン",
            50: "ゴジュップン",
            60: "ロクジュップン",
            70: "ナナジュップン",
            80: "ハチジュップン",
            90: "キュージュップン",
        }
        return tens_only_map[minute]

    ones_map = {
        1: "イップン",
        2: "ニフン",
        3: "サンプン",
        4: "ヨンプン",
        5: "ゴフン",
        6: "ロップン",
        7: "ナナフン",
        # 8 の後で促音にも読める助数詞は、pyopenjtalk-plus が促音にしない「ハチ」を既定にしている
        8: "ハチフン",
        9: "キューフン",
    }
    tens_prefix_map = {
        0: "",
        1: "ジュー",
        2: "ニジュー",
        3: "サンジュー",
        4: "ヨンジュー",
        5: "ゴジュー",
        6: "ロクジュー",
        7: "ナナジュー",
        8: "ハチジュー",
        9: "キュージュー",
    }
    tens, ones = divmod(minute, 10)
    return f"{tens_prefix_map[tens]}{ones_map[ones]}"


def _expected_second_kata(second: int) -> str:
    """
    秒の助数詞表現における期待読みを返す。

    Args:
        second (int): 秒

    Returns:
        str: カタカナの期待読み
    """

    if second in {10, 20, 30, 40, 50, 60, 70, 80, 90}:
        tens_only_map = {
            10: "ジュービョー",
            20: "ニジュービョー",
            30: "サンジュービョー",
            40: "ヨンジュービョー",
            50: "ゴジュービョー",
            60: "ロクジュービョー",
            70: "ナナジュービョー",
            80: "ハチジュービョー",
            90: "キュージュービョー",
        }
        return tens_only_map[second]

    ones_map = {
        1: "イチビョー",
        2: "ニビョー",
        3: "サンビョー",
        4: "ヨンビョー",
        5: "ゴビョー",
        6: "ロクビョー",
        7: "ナナビョー",
        8: "ハチビョー",
        9: "キュービョー",
    }
    tens_prefix_map = {
        0: "",
        1: "ジュー",
        2: "ニジュー",
        3: "サンジュー",
        4: "ヨンジュー",
        5: "ゴジュー",
        6: "ロクジュー",
        7: "ナナジュー",
        8: "ハチジュー",
        9: "キュージュー",
    }
    tens, ones = divmod(second, 10)
    return f"{tens_prefix_map[tens]}{ones_map[ones]}"


def test_g2p_basic_sentence() -> None:
    """基本的な文でも phones / tones / word2ph の整合性が保たれる。"""

    _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text="今日はいい天気ですね.",
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=False,
    )

    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_g2p_time_minutes_use_expected_counter_readings() -> None:
    """時刻の分が文末でも助数詞読みになり、慣用句読みに吸われない。"""

    # 0〜59 分の全パターンで、時刻の分が期待通りの読みになることを確認する
    for minute in range(60):
        norm_text, joined_sep_kata = _extract_joined_sep_kata(f"9時{minute}分")
        expected_norm_text = "九時" if minute == 0 else f"九時{minute}分"
        expected_joined_sep_kata = f"クジ{_expected_minute_kata(minute)}"
        assert norm_text == expected_norm_text, (
            f"Unexpected normalized text. minute: {minute}, "
            f"actual: {norm_text}, expected: {expected_norm_text}"
        )
        assert joined_sep_kata == expected_joined_sep_kata, (
            f"Unexpected minute reading. minute: {minute}, "
            f"norm_text: {norm_text}, actual: {joined_sep_kata}, "
            f"expected: {expected_joined_sep_kata}"
        )


def test_g2p_minute_counter_readings_match_up_to_99() -> None:
    """数字 + 分の助数詞読みを 1〜99 まで回帰検証する。"""

    # 助数詞そのものの読みは 99 まで全探索し、各十の位でも崩れないことを確認する
    for minute in range(1, 100):
        norm_text, joined_sep_kata = _extract_joined_sep_kata(f"{minute}分")
        expected_norm_text = f"{minute}分"
        expected_joined_sep_kata = _expected_minute_kata(minute)
        assert norm_text == expected_norm_text, (
            f"Unexpected normalized text. minute: {minute}, "
            f"actual: {norm_text}, expected: {expected_norm_text}"
        )
        assert joined_sep_kata == expected_joined_sep_kata, (
            f"Unexpected minute counter reading. minute: {minute}, "
            f"norm_text: {norm_text}, actual: {joined_sep_kata}, "
            f"expected: {expected_joined_sep_kata}"
        )


def test_g2p_time_seconds_keep_expected_counter_readings_after_12_fun() -> None:
    """問題が出やすい 12 分の後ろに秒が続いても、時刻として正しく読める。"""

    # 秒を全探索し、「十二分」が慣用句読みへ戻らないことと秒の助数詞読みを同時に確認する
    for second in range(1, 60):
        norm_text, joined_sep_kata = _extract_joined_sep_kata(f"9時12分{second}秒")
        expected_norm_text = f"九時12分{num2words(second, lang='ja')}秒"
        expected_joined_sep_kata = f"クジジューニフン{_expected_second_kata(second)}"
        assert norm_text == expected_norm_text, (
            f"Unexpected normalized text. second: {second}, "
            f"actual: {norm_text}, expected: {expected_norm_text}"
        )
        assert joined_sep_kata == expected_joined_sep_kata, (
            f"Unexpected second reading. second: {second}, "
            f"norm_text: {norm_text}, actual: {joined_sep_kata}, "
            f"expected: {expected_joined_sep_kata}"
        )


def test_g2p_second_counter_readings_match_up_to_99() -> None:
    """数字 + 秒の助数詞読みを 1〜99 まで回帰検証する。"""

    # 秒の助数詞読みも 99 まで全探索し、期待どおりの読みを維持することを確認する
    for second in range(1, 100):
        norm_text, joined_sep_kata = _extract_joined_sep_kata(f"{second}秒")
        expected_norm_text = f"{second}秒"
        expected_joined_sep_kata = _expected_second_kata(second)
        assert norm_text == expected_norm_text, (
            f"Unexpected normalized text. second: {second}, "
            f"actual: {norm_text}, expected: {expected_norm_text}"
        )
        assert joined_sep_kata == expected_joined_sep_kata, (
            f"Unexpected second counter reading. second: {second}, "
            f"norm_text: {norm_text}, actual: {joined_sep_kata}, "
            f"expected: {expected_joined_sep_kata}"
        )


@pytest.mark.parametrize(
    ("text", "expected_norm_text", "expected_joined_sep_kata"),
    [
        (
            "2025年9月1日",
            "2025年9月1日",
            "ニセンニジューゴネンクガツツイタチ",
        ),
        (
            "2025年9月10日9時30分",
            "2025年9月10日九時30分",
            "ニセンニジューゴネンクガツトーカクジサンジュップン",
        ),
        (
            "2025年9月12日9時12分",
            "2025年9月12日九時12分",
            "ニセンニジューゴネンクガツジューニニチクジジューニフン",
        ),
        (
            "2025年9月20日9時45分",
            "2025年9月20日九時45分",
            "ニセンニジューゴネンクガツハツカクジヨンジューゴフン",
        ),
        (
            "2025年9月24日",
            "2025年9月24日",
            "ニセンニジューゴネンクガツニジューヨッカ",
        ),
    ],
)
def test_g2p_date_and_datetime_keep_expected_readings(
    text: str,
    expected_norm_text: str,
    expected_joined_sep_kata: str,
) -> None:
    """年月日と年月日 + 時刻の代表ケースが期待どおりに読まれる。"""

    norm_text, joined_sep_kata = _extract_joined_sep_kata(text)
    assert norm_text == expected_norm_text
    assert joined_sep_kata == expected_joined_sep_kata


@pytest.mark.parametrize(
    ("text", "expected_norm_text", "expected_sep_text", "expected_sep_kata"),
    [
        (
            "@",
            "@",
            ["＠"],
            ["アット"],
        ),
        (
            "&",
            "&",
            ["＆"],
            ["アンド"],
        ),
        (
            "A@B",
            "A@B",
            ["Ａ", "＠", "Ｂ"],
            ["エイ", "アット", "ビー"],
        ),
        (
            "A&B",
            "A&B",
            ["Ａ", "＆", "Ｂ"],
            ["エイ", "アンド", "ビー"],
        ),
        (
            "1@2",
            "1@2",
            ["一", "＠", "二"],
            ["イチ", "アット", "ニ"],
        ),
        (
            "1&2",
            "1&2",
            ["一", "＆", "二"],
            ["イチ", "アンド", "ニ"],
        ),
        (
            "ABC&ABC",
            "エービーシー&エービーシー",
            ["エービーシー", "＆", "エービーシー"],
            ["エービーシー", "アンド", "エービーシー"],
        ),
        # pyopenjtalk-plus は辞書にない連続したカタカナ語を1語にまとめるので、記号の前後のカタカナ語は1語ずつになる
        (
            "OpenAI&ChatGPT",
            "オープンエーアイ&チャットジーピーティー",
            ["オープンエーアイ", "＆", "チャットジーピーティー"],
            ["オープンエーアイ", "アンド", "チャットジーピーティー"],
        ),
        (
            "OpenAI & ChatGPT",
            "オープンエーアイ&チャットジーピーティー",
            ["オープンエーアイ", "＆", "チャットジーピーティー"],
            ["オープンエーアイ", "アンド", "チャットジーピーティー"],
        ),
        (
            "test@example.com",
            "テスト,アットマーク,イグザンプルドットコム",
            ["テスト", ",", "アットマーク", ",", "イグザンプルドットコム"],
            ["テスト", ",", "アットマーク", ",", "イグザンプルドットコム"],
        ),
    ],
)
def test_g2p_keeps_openjtalk_readable_symbols_as_symbol_tokens(
    text: str,
    expected_norm_text: str,
    expected_sep_text: list[str],
    expected_sep_kata: list[str],
) -> None:
    """OpenJTalk が読める記号をカタカナへ潰さず、記号ノードとして読ませる。"""

    norm_text, sep_text, sep_kata = _extract_sep_text_and_kata(text)
    assert norm_text == expected_norm_text
    assert sep_text == expected_sep_text
    assert sep_kata == expected_sep_kata


def test_g2p_dates_keep_same_prefix_reading_with_sentence_suffix() -> None:
    """2025 年の全日付で、年月日の読みが文末でも崩れないことを確認する。"""

    current_date = date(2025, 1, 1)
    end_date = date(2025, 12, 31)
    one_day = timedelta(days=1)
    while current_date <= end_date:
        base_text = f"{current_date.year}年{current_date.month}月{current_date.day}日"
        compare_text = f"{base_text}です"
        _, base_joined_sep_kata = _extract_joined_sep_kata(base_text)
        _, compare_joined_sep_kata = _extract_joined_sep_kata(compare_text)
        assert compare_joined_sep_kata.startswith(base_joined_sep_kata), (
            f"Unexpected date reading prefix. text: {base_text}, "
            f"base: {base_joined_sep_kata}, compare: {compare_joined_sep_kata}"
        )
        current_date += one_day


def test_g2p_datetimes_keep_same_prefix_reading_with_sentence_suffix() -> None:
    """2025 年の全日付で、年月日 + 9時12分 の読みが文末でも崩れないことを確認する。"""

    current_date = date(2025, 1, 1)
    end_date = date(2025, 12, 31)
    one_day = timedelta(days=1)
    while current_date <= end_date:
        base_text = (
            f"{current_date.year}年{current_date.month}月{current_date.day}日9時12分"
        )
        compare_text = f"{base_text}です"
        _, base_joined_sep_kata = _extract_joined_sep_kata(base_text)
        _, compare_joined_sep_kata = _extract_joined_sep_kata(compare_text)
        assert compare_joined_sep_kata.startswith(base_joined_sep_kata), (
            f"Unexpected datetime reading prefix. text: {base_text}, "
            f"base: {base_joined_sep_kata}, compare: {compare_joined_sep_kata}"
        )
        current_date += one_day


def test_g2p_idiomatic_juunibun_keeps_lexical_reading() -> None:
    """時刻以外の「十二分」は慣用表現としてジュウニブンを維持する。"""

    norm_text, joined_sep_kata = _extract_joined_sep_kata("もう十二分に満足した")
    expected_joined_sep_kata = "モージューニブンニマンゾクシタ"
    assert norm_text == "もう十二分に満足した"
    assert joined_sep_kata == expected_joined_sep_kata


@pytest.mark.parametrize(
    ("text", "given_text"),
    [
        # AivisSpeech Engine のように、同じ文の読みから作った音素列を渡す (音素数が生成結果と一致する)
        ("こんにちは", "こんにちは"),
        ("みんなで散歩", "みんなで散歩"),
        # SSML の sub タグのように、別の読みから作った音素列を渡して、音素数が一致する場合
        ("漢字", "かんじ"),
        # 別の読みから作った音素列を渡して、音素数が一致しない場合
        ("今日", "こんにち"),
    ],
)
def test_clean_text_with_given_phone_tone_converts_moraic_nasal_for_non_jp_extra(
    text: str, given_text: str
) -> None:
    """
    JP-Extra 式の「N」で「ん」を書いた given_phone を JP-Extra でないモデル向けに渡すと、
    音素数が生成結果と一致するかどうかにかかわらず、「ん」が学習時と同じ「n」に変換される。
    """

    # JP-Extra 式の音素列 (「ん」は「N」) を作る
    _, given_phone, given_tone, _, _, _, _ = clean_text_with_given_phone_tone(
        text=given_text,
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=False,
    )
    assert "N" in given_phone

    _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text=text,
        language=Languages.JP,
        given_phone=given_phone,
        given_tone=given_tone,
        use_jp_extra=False,
        raise_yomi_error=False,
    )

    assert "N" not in phones
    assert phones == ["n" if phone == "N" else phone for phone in given_phone]
    assert tones == given_tone
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_clean_text_with_given_phone_tone_keeps_moraic_nasal_for_jp_extra() -> None:
    """JP-Extra モデル向けには、given_phone の「ん」を「N」のまま渡す。"""

    _, given_phone, given_tone, _, _, _, _ = clean_text_with_given_phone_tone(
        text="かんじ",
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=False,
    )

    _, phones, _, _, _, _, _ = clean_text_with_given_phone_tone(
        text="漢字",
        language=Languages.JP,
        given_phone=given_phone,
        given_tone=given_tone,
        use_jp_extra=True,
        raise_yomi_error=False,
    )

    assert phones == given_phone
    assert "N" in phones


def test_clean_text_with_given_phone_tone_nanairo_keeps_emoji_mora() -> None:
    """Nanairo モードでは絵文字モーラを 1 記号として保持する。"""

    norm_text, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text=NANAIRO_LAUGH_TEXT,
        language=Languages.JP,
        use_jp_extra=True,
        use_nanairo=True,
        raise_yomi_error=False,
    )

    assert "🤭" in norm_text
    assert "🤭" in phones
    assert tones[phones.index("🤭")] == 0
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)
    assert len(word2ph) == len(norm_text) + 2


def test_clean_text_with_given_phone_tone_standard_strips_emoji_mora() -> None:
    """従来モデルでは絵文字モーラを text / phone / tone から除去する。"""

    norm_text, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text=NANAIRO_LAUGH_TEXT,
        language=Languages.JP,
        use_jp_extra=True,
        use_nanairo=False,
        raise_yomi_error=False,
    )

    assert "🤭" not in norm_text
    assert "🤭" not in phones
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)
    assert len(word2ph) == len(norm_text) + 2


def test_clean_text_with_given_phone_tone_given_phone_round_trip() -> None:
    """6 列入力相当の given_phone / given_tone でも絵文字モーラを保持できる。"""

    norm_text, phones, tones, _, _, _, _ = clean_text_with_given_phone_tone(
        text=NANAIRO_PAUSE_TEXT,
        language=Languages.JP,
        use_jp_extra=True,
        use_nanairo=True,
        raise_yomi_error=False,
    )

    round_tripped = clean_text_with_given_phone_tone(
        text=norm_text,
        language=Languages.JP,
        given_phone=phones,
        given_tone=tones,
        use_jp_extra=True,
        use_nanairo=True,
        raise_yomi_error=False,
    )
    standard_result = clean_text_with_given_phone_tone(
        text=norm_text,
        language=Languages.JP,
        given_phone=phones,
        given_tone=tones,
        use_jp_extra=True,
        use_nanairo=False,
        raise_yomi_error=False,
    )

    assert round_tripped[1] == phones
    assert round_tripped[2] == tones
    assert "⏸" in round_tripped[0]
    assert "⏸" in round_tripped[1]
    assert round_tripped[2][round_tripped[1].index("⏸")] == 0
    assert "⏸" not in standard_result[0]
    assert "⏸" not in standard_result[1]
    _assert_phone_tone_word2ph_consistency(
        round_tripped[1],
        round_tripped[2],
        round_tripped[3],
    )
    _assert_phone_tone_word2ph_consistency(
        standard_result[1],
        standard_result[2],
        standard_result[3],
    )


def test_clean_text_with_given_phone_tone_non_nanairo_validates_given_phone_tone_length() -> (
    None
):
    """Nanairo 以外でも given_phone と given_tone の長さ不整合は InvalidPhoneError とする。"""

    with pytest.raises(InvalidPhoneError):
        clean_text_with_given_phone_tone(
            text="あ💨",
            language=Languages.JP,
            given_phone=["_", "a", "💨", "_"],
            given_tone=[0, 0, 0, 0, 0],
            use_jp_extra=True,
            use_nanairo=False,
            raise_yomi_error=False,
        )


def test_clean_text_with_given_phone_tone_non_nanairo_reconciles_emoji_only_given_phone() -> (
    None
):
    """
    Nanairo 以外で given_phone が Nanairo 絵文字のみの場合でも、g2p 結果との整合のために
    word2ph を調整し、最終的な実音素列は生成側に合わせる。
    """

    norm_text, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text="あ",
        language=Languages.JP,
        given_phone=["💨"],
        given_tone=[0],
        use_jp_extra=True,
        use_nanairo=False,
        raise_yomi_error=False,
    )

    assert norm_text == "あ"
    assert phones == ["_", "a", "_"]
    assert tones == [0, 0, 0]
    assert len(phones) == len(tones) == sum(word2ph)


def test_process_line_nanairo_preserves_emoji_and_standard_ignores_it(
    tmp_path: Path,
) -> None:
    """preprocess_text.process_line() でも use_nanairo=True であれば絵文字モーラを保持する。"""

    norm_text, phones, tones, _, _, _, _ = clean_text_with_given_phone_tone(
        text=NANAIRO_ANGER_TEXT,
        language=Languages.JP,
        use_jp_extra=True,
        use_nanairo=True,
        raise_yomi_error=False,
    )
    # wavs_dir は process_line のパス正規化に使われるだけなので、任意のディレクトリでよい
    wavs_dir = tmp_path / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    line = (
        f"{wavs_dir / 'sample.ogg'}|spk_0000|JP|"
        f"{norm_text}|{' '.join(phones)}|{' '.join(str(tone) for tone in tones)}"
    )

    nanairo_processed = process_line(
        line=line,
        wavs_dir=wavs_dir,
        use_jp_extra=True,
        use_nanairo=True,
        yomi_error="raise",
    ).strip()
    standard_processed = process_line(
        line=line,
        wavs_dir=wavs_dir,
        use_jp_extra=True,
        use_nanairo=False,
        yomi_error="raise",
    ).strip()

    nanairo_fields = nanairo_processed.split("|")
    standard_fields = standard_processed.split("|")

    assert len(nanairo_fields) == 7
    assert len(standard_fields) == 7
    assert "😠" in nanairo_fields[3]
    assert "😠" in nanairo_fields[4].split()
    assert "😠" not in standard_fields[3]
    assert "😠" not in standard_fields[4].split()

    nanairo_phones = nanairo_fields[4].split()
    nanairo_tones = [int(tone) for tone in nanairo_fields[5].split()]
    nanairo_word2ph = [int(phone_count) for phone_count in nanairo_fields[6].split()]
    emoji_index = nanairo_phones.index("😠")

    assert nanairo_tones[emoji_index] == 0
    _assert_phone_tone_word2ph_consistency(
        nanairo_phones,
        nanairo_tones,
        nanairo_word2ph,
    )

    standard_phones = standard_fields[4].split()
    standard_tones = [int(tone) for tone in standard_fields[5].split()]
    standard_word2ph = [int(phone_count) for phone_count in standard_fields[6].split()]

    _assert_phone_tone_word2ph_consistency(
        standard_phones,
        standard_tones,
        standard_word2ph,
    )


def test_g2p_punctuation_marks() -> None:
    """句読点を含む文でも punctuation が保持される。"""

    _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text="マジすか...本当にダメなんですか?そんなに...?",
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=False,
    )

    assert "." in phones
    assert "?" in phones
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_g2p_exclamation_and_question() -> None:
    """感嘆符と疑問符が混在しても整合性が保たれる。"""

    _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text="何やってるんですか!?早く来てよ!",
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=False,
    )

    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_g2p_passes_japanese_punctuation_to_pyopenjtalk() -> None:
    """
    正規化済みテキストの句点は音素用の「.」になるが、pyopenjtalk には「。」のまま渡すことを確認する。
    「番号は309.次は」のように半角の「.」で渡すと、pyopenjtalk は「309.」を小数点の付いた数として「サンビャクキュー」と読み、
    続く「次」を接頭辞の「ジ」と読む。「。」で渡せば文の切れ目として扱われ、「次」は「ツギ」と読まれる。
    BERT の入力と word2ph に使う正規化済みテキストは、従来どおり「.」のまま返す。
    """

    norm_text, phones, tones, word2ph, _, sep_kata, _ = (
        clean_text_with_given_phone_tone(
            text="番号は309。次は405。",
            language=Languages.JP,
            use_jp_extra=True,
            raise_yomi_error=False,
        )
    )

    assert norm_text == "番号は309.次は405."
    assert sep_kata is not None
    assert "ツギ" in sep_kata
    assert len(word2ph) == len(norm_text) + 2
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


@pytest.mark.parametrize(
    "text",
    [
        # 一般カテゴリ Cn (未割り当て) のコードポイントは、Unicode 16.0 まで未割り当てのものを使う
        "\u0382Ｂ",  # ギリシャ文字のブロック内の未割り当て
        "\u0382",
        "今日は\u0378いい天気",
        "あ\u0382\u0382い",  # 読めない文字が続くと、pyopenjtalk は1語にまとめる
        "ひらがな\u3097です",  # ひらがなのブロック内の未割り当て
        "かな\U0001b123です",  # かな補助のブロック内の未割り当て
        "互換漢字\ufa6eです",  # CJK 互換漢字のブロック内の未割り当て
        "拡張\U0002a6e0漢字",  # CJK 拡張 B と C の間の未割り当て
        "番号は1\u03782です",
    ],
)
def test_clean_text_word2ph_matches_bert_tokens_with_unassigned_code_points(
    text: str,
) -> None:
    """
    正規化で残す文字種のブロックにある未割り当てのコードポイントを含むテキストで、word2ph の要素数が BERT の入力のトークン数と一致することを確認する。
    BERT のトークナイザーは一般カテゴリが C の文字を捨てる一方、pyopenjtalk は読めない文字に「'」の音素を割り当てるため、
    正規化で残すと word2ph の要素数がトークン数より多くなり、extract_bert_feature_onnx() が BERT の特徴量を展開するところで IndexError になる。
    """

    _, phones, tones, word2ph, sep_text, _, _ = clean_text_with_given_phone_tone(
        text=text,
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=False,
    )

    # extract_bert_feature() と同じく、単語単位の単語のリストを連結したテキストをトークナイズする
    assert sep_text is not None
    input_ids = bert_models.load_tokenizer(Languages.JP)("".join(sep_text))["input_ids"]
    assert len(input_ids) == len(word2ph)
    assert len(word2ph) == len("".join(sep_text)) + 2
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


@pytest.mark.parametrize(
    "text",
    [
        "番号は1234。次は5678。",
        "番号は309。次は405。",
        "番号は309、一二三。",
        "1・2年生です。",
    ],
)
def test_process_line_saves_text_that_reproduces_word2ph_for_bert(
    text: str, tmp_path: Path
) -> None:
    """
    preprocess_text.process_line() が train.list に保存するテキストを、BERT の特徴量の生成と同じく text_to_sep_kata() で解析し直したとき、
    前処理の g2p と同じ単語に分かれ、保存した word2ph の長さと一致することを確認する。
    前処理の g2p は句読点を「、」「。」のまま残した解析用テキストを形態素解析するので、「.」に置き換えた正規化済みテキストを保存すると、
    bert_gen.py が「1234.」を「千二百三十四」と解析し直し、前処理の「一二三四」と文字数が食い違って止まる。
    """

    wavs_dir = tmp_path / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    fields = (
        process_line(
            line=f"{wavs_dir / 'sample.ogg'}|spk_0000|JP|{text}",
            wavs_dir=wavs_dir,
            use_jp_extra=True,
            use_nanairo=False,
            yomi_error="raise",
        )
        .strip()
        .split("|")
    )
    word2ph = [int(phone_count) for phone_count in fields[6].split()]
    _, _, _, _, sep_text, _, _ = clean_text_with_given_phone_tone(
        text=text,
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=True,
    )

    # bert_gen.py の extract_bert_feature() は、保存したテキストを text_to_sep_kata() で解析し直して BERT の入力を作る
    reanalyzed_sep_text = text_to_sep_kata(fields[3], raise_yomi_error=False)[0]
    assert reanalyzed_sep_text == sep_text
    assert len(word2ph) == len("".join(reanalyzed_sep_text)) + 2


def test_g2p_number_list_middle_dot_has_no_pause_phone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    コアが「1・2年生」の数を並べる中黒に付ける「数の区切り」の印があれば、g2p がその中黒を休止の音素「,」にしないことを確認する。
    コアは数を並べる中黒を休止なしに読むので、音素列にも休止を入れず、正規化済みテキストの「,」1文字には音素を割り当てない。
    固定している版のコアはこの印を付けず、数の間の中黒を小数点として読むので、
    数以外の語の間の中黒 (解析用テキストでは「、」) の語に印を付けて、g2p の扱いだけを確かめる。
    """

    original_run_frontend = pyopenjtalk.run_frontend

    def run_frontend_with_number_list_mark(
        text: str, **kwargs: Any
    ) -> list[NJDFeature]:
        njd_features = original_run_frontend(text, **kwargs)
        for njd_feature in njd_features:
            if njd_feature["string"] == "、":
                njd_feature["pos_group3"] = "数の区切り"
        return njd_features

    monkeypatch.setattr(pyopenjtalk, "run_frontend", run_frontend_with_number_list_mark)

    norm_text, phones, tones, word2ph, sep_text, sep_kata, _ = (
        clean_text_with_given_phone_tone(
            text="東京・大阪",
            language=Languages.JP,
            use_jp_extra=True,
            raise_yomi_error=False,
        )
    )

    assert norm_text == "東京,大阪"
    assert sep_text is not None
    assert sep_kata is not None
    assert sep_text[sep_kata.index("")] == ","
    assert "," not in phones
    assert len(word2ph) == len(norm_text) + 2
    assert word2ph[norm_text.index(",") + 1] == 0
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_g2p_long_text() -> None:
    """長文でも phones / tones / word2ph の整合性が崩れない。"""

    _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text=(
            "いい機会じゃないか.天のもたらすみそぎの聖水だと思えよ."
            "澱と積もった不浄な我欲を残さず洗いながすがいい."
        ),
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=False,
    )

    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_g2p_katakana_text() -> None:
    """カタカナ混じりの台詞でも整合性が保たれる。"""

    _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text="センパイってば,ヒミツの話があったっぽいし.",
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=False,
    )

    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_g2p_english_mixed() -> None:
    """英語混じりの短文でも InvalidPhoneError なく処理できる。"""

    _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text="OKです,ありがとう.",
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=False,
    )

    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_g2p_empty_and_minimal() -> None:
    """最小級の短文でも整合性が保たれる。"""

    for text in ("あ.", "うん."):
        _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
            text=text,
            language=Languages.JP,
            use_jp_extra=True,
            raise_yomi_error=False,
        )

        _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_g2p_ellipsis_and_dash() -> None:
    """三点リーダー相当や間を置く文でも整合性が保たれる。"""

    for text in (
        "私みたいに...全力で幸せな人生を歩んでね.",
        "まったくもって.大したものです.",
    ):
        _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
            text=text,
            language=Languages.JP,
            use_jp_extra=True,
            raise_yomi_error=False,
        )

        _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


# ============================================================
# phone_tone2kata_tone / kata_tone2phone_tone の Nanairo 絵文字パススルーテスト
# ============================================================


def test_phone_tone2kata_tone_passes_through_nanairo_emoji() -> None:
    """phone_tone2kata_tone が Nanairo 絵文字モーラを句読点と同様にそのままパススルーする。"""

    # 実運用相当: 「そう?🤭こうしてると」の g2p 出力を模擬
    _, phones, tones, _, _, _, _ = clean_text_with_given_phone_tone(
        text="そう?🤭こうしてると.",
        language=Languages.JP,
        use_jp_extra=True,
        use_nanairo=True,
        raise_yomi_error=False,
    )
    phone_tone = list(zip(phones, tones))
    kata_tone = phone_tone2kata_tone(phone_tone)

    # 🤭 がカタカナ列の中にそのまま残っている
    kata_symbols = [k for k, _ in kata_tone]
    assert "🤭" in kata_symbols, f"Emoji 🤭 was dropped from kata_tone: {kata_tone}"

    # 往復変換で絵文字が保持される
    round_tripped = kata_tone2phone_tone(kata_tone)
    round_tripped_phones = [p for p, _ in round_tripped]
    assert "🤭" in round_tripped_phones, (
        f"Emoji 🤭 was dropped after round-trip: {round_tripped}"
    )


def test_phone_tone2kata_tone_handles_trailing_emoji() -> None:
    """文末の方式B 絵文字モーラも正しくパススルーされる。"""

    # 実運用相当: 「ありがとう😊」の g2p 出力を模擬
    _, phones, tones, _, _, _, _ = clean_text_with_given_phone_tone(
        text="ありがとう.😊",
        language=Languages.JP,
        use_jp_extra=True,
        use_nanairo=True,
        raise_yomi_error=False,
    )
    phone_tone = list(zip(phones, tones))
    kata_tone = phone_tone2kata_tone(phone_tone)

    kata_symbols = [k for k, _ in kata_tone]
    assert "😊" in kata_symbols, f"Trailing emoji 😊 was dropped: {kata_tone}"

    round_tripped = kata_tone2phone_tone(kata_tone)
    round_tripped_phones = [p for p, _ in round_tripped]
    assert "😊" in round_tripped_phones


def test_kata_tone2phone_tone_preserves_emoji_position() -> None:
    """kata_tone2phone_tone が絵文字の位置と tone を正しく保持する。"""

    # 手動で構築: カタカナ「ア」+ 絵文字 😠 + カタカナ「イ」
    kata_tone: list[tuple[str, int]] = [("ア", 1), ("😠", 0), ("イ", 0)]
    result = kata_tone2phone_tone(kata_tone)

    phones = [p for p, _ in result]
    tones = [t for _, t in result]

    # 先頭 _ + a + 😠 + i + _ の 5 トークン
    assert phones == ["_", "a", "😠", "i", "_"]
    assert tones[phones.index("😠")] == 0


# ============================================================
# normalize_nanairo_emoji_text のテスト
# ============================================================


def test_normalize_nanairo_emoji_text_removes_vs16_only_for_nanairo_emojis() -> None:
    """Nanairo 定義済み絵文字に付く VS16 のみ除去し、それ以外の記号の VS16 は保持する。"""

    # Nanairo 定義済み: ⏸️ (U+23F8 + U+FE0F) → ⏸ (U+23F8)
    assert normalize_nanairo_emoji_text("テスト⏸\ufe0fです") == "テスト⏸です"
    # Nanairo 定義済み: 🌬️ (U+1F32C + U+FE0F) → 🌬 (U+1F32C)
    assert normalize_nanairo_emoji_text("🌬\ufe0f") == "🌬"
    # Nanairo 非定義: ♾️ (U+267E + U+FE0F) → VS16 は保持される（normalize_text が ♾️ を認識するのを壊さない）
    assert normalize_nanairo_emoji_text("♾\ufe0f") == "♾\ufe0f"
    # Nanairo 非定義: 👍 + 肌色修飾子 → 保持される
    assert normalize_nanairo_emoji_text("👍\U0001f3fd") == "👍\U0001f3fd"


def test_normalize_nanairo_emoji_text_removes_skin_tone_modifiers() -> None:
    """肌色修飾子 (U+1F3FB-U+1F3FF) を除去する。"""

    # 🙏🏽 (U+1F64F + U+1F3FD) → 🙏 (U+1F64F)
    assert normalize_nanairo_emoji_text("🙏\U0001f3fd") == "🙏"
    # 👌🏻 (U+1F44C + U+1F3FB) → 👌 (U+1F44C)
    assert normalize_nanairo_emoji_text("テスト👌\U0001f3fbです") == "テスト👌です"


def test_normalize_nanairo_emoji_text_resolves_zwj_sequence() -> None:
    """ZWJ sequence を定義済み絵文字に分解する。"""

    # 😮‍💨 (U+1F62E + U+200D + U+1F4A8) → 💨 (U+1F4A8)
    assert normalize_nanairo_emoji_text("テスト😮\u200d💨です") == "テスト💨です"


def test_normalize_nanairo_emoji_text_applies_semantic_mapping() -> None:
    """意味的に近い絵文字を定義済み絵文字にマッピングする。"""

    # 😡 → 😠 (怒り系)
    assert normalize_nanairo_emoji_text("なんで😡") == "なんで😠"
    # 😂 → 😆 (笑い系)
    assert normalize_nanairo_emoji_text("ウケる😂") == "ウケる😆"
    # 😢 → 😭 (泣き系)
    assert normalize_nanairo_emoji_text("悲しい😢") == "悲しい😭"


def test_normalize_nanairo_emoji_text_preserves_defined_emojis() -> None:
    """Nanairo 定義済み絵文字はそのまま保持する。"""

    assert normalize_nanairo_emoji_text("テスト🤭です😠よ") == "テスト🤭です😠よ"


def test_normalize_nanairo_emoji_text_combined() -> None:
    """VS16 + 意味的マッピングが同時に適用される。"""

    # ❤️ (U+2764 + U+FE0F) → VS16除去 → ❤ → 意味的マッピング → 🫶
    assert normalize_nanairo_emoji_text("大好き❤\ufe0f") == "大好き🫶"


# ============================================================
# adjust_word2ph の回帰テスト
# ============================================================


def test_adjust_word2ph_assigns_zero_to_removed_punctuation() -> None:
    """前後の記号音素が削除されて音素数が本文文字数を下回っても、削除された記号へ 0 を割り当てて整合することを確認する。"""

    given_phone = ["_", "k", "i", "m", "o", "ch", "i", "i", "i", "_"]
    given_tone = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0]

    norm_text, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text="…きもちいい…",
        language=Languages.JP,
        given_phone=given_phone,
        given_tone=given_tone,
        use_jp_extra=True,
        raise_yomi_error=False,
    )

    assert norm_text == "...きもちいい..."
    assert phones == given_phone
    assert tones == given_tone
    assert word2ph == [1, 0, 0, 0, 2, 2, 2, 1, 1, 0, 0, 0, 1]
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_adjust_word2ph_preserves_kanji_alignment_when_surrounding_punctuation_removed() -> (
    None
):
    """漢字を含む文から前後の記号音素だけを削除した際、本文側の word2ph が 1 音素もずれずに保たれることを確認する。"""

    _, base_phones, base_tones, base_word2ph, _, _, _ = (
        clean_text_with_given_phone_tone(
            text="…今日はいい天気ですね…",
            language=Languages.JP,
            use_jp_extra=True,
            raise_yomi_error=False,
        )
    )
    # 先頭と末尾の '.' 音素だけを取り除く
    filtered_pairs = [
        (phone, tone) for phone, tone in zip(base_phones, base_tones) if phone != "."
    ]
    given_phone = [phone for phone, _ in filtered_pairs]
    given_tone = [tone for _, tone in filtered_pairs]

    _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text="…今日はいい天気ですね…",
        language=Languages.JP,
        given_phone=given_phone,
        given_tone=given_tone,
        use_jp_extra=True,
        raise_yomi_error=False,
    )

    assert word2ph[:4] == [1, 0, 0, 0]
    assert word2ph[-4:] == [0, 0, 0, 1]
    assert word2ph[4:-4] == base_word2ph[4:-4]
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_adjust_word2ph_redistributes_word_phonemes_evenly() -> None:
    """語単位で読みを差し替えた際、学習時の g2p() と同じく語内の文字へ均等配分されることを確認する。"""

    # 「今日」2 文字を「コンニチ」(7 音素) へ読み替えた場合は [4, 3] に配分される
    given_phone_konnichi = ["_", "k", "o", "N", "n", "i", "ch", "i", "_"]
    given_tone_konnichi = [0] * len(given_phone_konnichi)
    _, phones_konnichi, tones_konnichi, word2ph_konnichi, _, _, _ = (
        clean_text_with_given_phone_tone(
            text="今日",
            language=Languages.JP,
            given_phone=given_phone_konnichi,
            given_tone=given_tone_konnichi,
            use_jp_extra=True,
            raise_yomi_error=False,
        )
    )
    assert word2ph_konnichi == [1, 4, 3, 1]
    _assert_phone_tone_word2ph_consistency(
        phones_konnichi, tones_konnichi, word2ph_konnichi
    )

    # 「明日」2 文字を「アス」(3 音素) へ読み替えた場合は [2, 1] に配分される
    given_phone_asu = ["_", "a", "s", "u", "_"]
    given_tone_asu = [0] * len(given_phone_asu)
    _, phones_asu, tones_asu, word2ph_asu, _, _, _ = clean_text_with_given_phone_tone(
        text="明日",
        language=Languages.JP,
        given_phone=given_phone_asu,
        given_tone=given_tone_asu,
        use_jp_extra=True,
        raise_yomi_error=False,
    )
    assert word2ph_asu == [1, 2, 1, 1]
    _assert_phone_tone_word2ph_consistency(phones_asu, tones_asu, word2ph_asu)


def test_adjust_word2ph_handles_tail_change_and_pure_tail_insertion() -> None:
    """既存の 3 引数呼び出し互換を保ったまま、末尾の変更と純粋な末尾挿入を正しく反映できることを確認する。"""

    # 純粋な末尾挿入
    assert adjust_word2ph(
        [1, 2, 2, 1],
        ["_", "t", "e", "s", "u", "_"],
        ["_", "t", "e", "s", "u", "q", "_"],
    ) == [1, 2, 3, 1]

    # 末尾の変更を伴う伸長
    assert adjust_word2ph(
        [1, 2, 2, 1],
        ["_", "t", "e", "s", "u", "_"],
        ["_", "t", "e", "k", "i", "m", "a", "_"],
    ) == [1, 2, 4, 1]

    # 記号と音素の異種置換を避け、削除された記号を 0 にして音素を通常文字へ寄せる
    assert adjust_word2ph(
        [1, 1, 1, 1, 1, 1],
        ["_", ".", ".", ".", "a", "_"],
        ["_", "i", "u", "e", "_"],
    ) == [1, 0, 0, 0, 3, 1]

    # 先頭・末尾の記号が削除されつつ近傍へ通常音素が挿入された場合、削除済み記号は 0 のまま通常文字へ帰属させる
    assert adjust_word2ph(
        [1, 1, 1, 1, 1, 1],
        ["_", ".", ".", ".", "i", "_"],
        ["_", "k", "i", "_"],
    ) == [1, 0, 0, 0, 2, 1]
    assert adjust_word2ph(
        [1, 1, 1, 1, 1, 1],
        ["_", "a", ".", ".", ".", "_"],
        ["_", "a", "i", "_"],
    ) == [1, 2, 0, 0, 0, 1]

    # 読点直後に通常音素が挿入された場合は、同種の残存語である右側の文字へ帰属させる
    assert adjust_word2ph(
        [1, 1, 1, 1, 1],
        ["_", "a", ",", "i", "_"],
        ["_", "a", ",", "k", "i", "_"],
    ) == [1, 1, 1, 2, 1]


def test_adjust_word2ph_handles_equal_length_shifted_edits() -> None:
    """音素数が同じでも別位置で削除と挿入が起きた場合、word2ph が再対応付けされることを確認する。"""

    # 先頭の三点リーダーが削除され、後続の「あ」が 4 音素へ伸長した等長ケース
    given_phone = ["_", "a", "k", "a", "a", "_"]
    given_tone = [0, 0, 0, 0, 0, 0]

    _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text="…あ",
        language=Languages.JP,
        given_phone=given_phone,
        given_tone=given_tone,
        use_jp_extra=True,
        raise_yomi_error=False,
    )

    assert word2ph == [1, 0, 0, 0, 4, 1]
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_adjust_word2ph_handles_nanairo_emoji_and_non_jp_extra() -> None:
    """Nanairo 絵文字の削除と非 JP-Extra の N→n 変換でも word2ph の整合が保たれることを確認する。"""

    _, base_phones, base_tones, base_word2ph, _, _, _ = (
        clean_text_with_given_phone_tone(
            text="テスト🤭です",
            language=Languages.JP,
            use_jp_extra=True,
            use_nanairo=True,
            raise_yomi_error=False,
        )
    )
    filtered_pairs = [
        (phone, tone) for phone, tone in zip(base_phones, base_tones) if phone != "🤭"
    ]
    given_phone = [phone for phone, _ in filtered_pairs]
    given_tone = [tone for _, tone in filtered_pairs]

    _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text="テスト🤭です",
        language=Languages.JP,
        given_phone=given_phone,
        given_tone=given_tone,
        use_jp_extra=True,
        use_nanairo=True,
        raise_yomi_error=False,
    )
    assert word2ph == [
        *base_word2ph[:4],
        0,
        *base_word2ph[5:],
    ]
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)

    # 非 JP-Extra モデルでは N を n へ変換した上で整合する
    given_phone_non_jp_extra = ["_", "k", "o", "n", "_"]
    given_tone_non_jp_extra = [0, 0, 0, 0, 0]
    _, phones_non_jp, tones_non_jp, word2ph_non_jp, _, _, _ = (
        clean_text_with_given_phone_tone(
            text="今日",
            language=Languages.JP,
            given_phone=["_", "k", "o", "N", "_"],
            given_tone=given_tone_non_jp_extra,
            use_jp_extra=False,
            raise_yomi_error=False,
        )
    )
    assert phones_non_jp == given_phone_non_jp_extra
    assert word2ph_non_jp == [1, 2, 1, 1]
    _assert_phone_tone_word2ph_consistency(phones_non_jp, tones_non_jp, word2ph_non_jp)


def test_adjust_word2ph_deterministic_random_edits_never_fail() -> None:
    """多様なランダム編集 (極端な短縮・伸長・記号削除を含む) でも常に長さ・総和・非負条件を満たすことを確認する。"""

    rng = random.Random(20261201)
    sample_texts = [
        "…きもちいい…",
        "今日はいい天気ですね。",
        "WebSocket通信のテストです！",
        "明日、東京・大阪へ行く？",
    ]
    candidate_phones = ["a", "i", "u", "e", "o", "k", "s", "t", "N", ".", ","]

    for text in sample_texts:
        norm_text, base_phones, _, _, _, _, _ = clean_text_with_given_phone_tone(
            text=text,
            language=Languages.JP,
            use_jp_extra=True,
            raise_yomi_error=False,
        )
        inner_base = base_phones[1:-1]
        for _ in range(50):
            edited = list(inner_base)
            op_count = rng.randint(1, max(1, len(inner_base)))
            for _ in range(op_count):
                op = rng.choice(["delete", "insert", "replace"])
                if op == "delete" and len(edited) > 1:
                    edited.pop(rng.randrange(len(edited)))
                elif op == "insert":
                    edited.insert(
                        rng.randrange(len(edited) + 1),
                        rng.choice(candidate_phones),
                    )
                elif op == "replace" and len(edited) > 0:
                    edited[rng.randrange(len(edited))] = rng.choice(candidate_phones)

            given_phone = ["_", *edited, "_"]
            given_tone = [0] * len(given_phone)
            _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
                text=text,
                language=Languages.JP,
                given_phone=given_phone,
                given_tone=given_tone,
                use_jp_extra=True,
                raise_yomi_error=False,
            )
            assert phones == given_phone
            assert tones == given_tone
            assert len(word2ph) == len(norm_text) + 2
            assert all(count >= 0 for count in word2ph)
            _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)


def test_adjust_word2ph_preserves_monotonic_order_in_mixed_insertion_run() -> None:
    """記号と通常音素が混在する連続挿入でも、語の並び順と挿入順が単調に保たれることを確認する。"""

    # 読点と「い」の間に [k, a, ,] が連続挿入された場合、先頭が通常音素のため区間全体を右の「い」へ寄せる
    given_phone_right = ["_", "a", ",", "k", "a", ",", "i", "_"]
    _, phones_right, tones_right, word2ph_right, _, _, _ = (
        clean_text_with_given_phone_tone(
            text="あ、い",
            language=Languages.JP,
            given_phone=given_phone_right,
            given_tone=[0] * len(given_phone_right),
            use_jp_extra=True,
            raise_yomi_error=False,
        )
    )
    assert word2ph_right == [1, 1, 1, 4, 1]
    _assert_phone_tone_word2ph_consistency(phones_right, tones_right, word2ph_right)

    # 先頭が記号で後続が通常音素の [., k, a] は、先頭の記号だけ左の読点へ、残りを右の「い」へ単調分割する
    given_phone_split = ["_", "a", ",", ".", "k", "a", "i", "_"]
    _, phones_split, tones_split, word2ph_split, _, _, _ = (
        clean_text_with_given_phone_tone(
            text="あ、い",
            language=Languages.JP,
            given_phone=given_phone_split,
            given_tone=[0] * len(given_phone_split),
            use_jp_extra=True,
            raise_yomi_error=False,
        )
    )
    assert word2ph_split == [1, 1, 2, 3, 1]
    _assert_phone_tone_word2ph_consistency(phones_split, tones_split, word2ph_split)


def test_adjust_word2ph_handles_long_text_boundary_edits_fast() -> None:
    """長文の両端だけを編集した場合でも、帯域付き DP により高速かつ正確に再配分できることを確認する。"""

    base_word2ph = [1] + [1] * 4800 + [1]
    base_phones = ["_"] + ["a", "i", "u", "e", "o", ","] * 800 + ["_"]
    given_phones = list(base_phones)
    given_phones[1] = "i"
    given_phones[-2] = "."

    adjusted = adjust_word2ph(base_word2ph, base_phones, given_phones)
    assert adjusted == base_word2ph
    assert sum(adjusted) == len(given_phones)

    # DP 上限を超える巨大な完全不一致ブロックでも帯域付き DP で破綻せずに整合を保つ
    huge_gen = ["_"] + ["a"] * 700 + ["_"]
    huge_giv = ["_"] + ["i"] * 750 + ["_"]
    huge_word2ph = [1] + [1] * 700 + [1]
    adjusted_huge = adjust_word2ph(huge_word2ph, huge_gen, huge_giv)
    assert len(adjusted_huge) == len(huge_word2ph)
    assert sum(adjusted_huge) == len(huge_giv)
    assert all(count >= 0 for count in adjusted_huge)

    # 長文で先頭・末尾を同時編集しても、重み付き編集距離で元の語割当を保つことを確認する
    long_text = "あいう、" + "今日はいい天気ですね、" * 14 + "あ"
    _, long_base_phones, _, long_base_word2ph, _, _, _ = (
        clean_text_with_given_phone_tone(
            text=long_text,
            language=Languages.JP,
            use_jp_extra=True,
            raise_yomi_error=False,
        )
    )
    long_given_phones = list(long_base_phones)
    long_given_phones[1:4] = ["u", "e", "o"]
    long_given_phones[-2] = "u"
    _, long_phones, long_tones, long_word2ph, _, _, _ = (
        clean_text_with_given_phone_tone(
            text=long_text,
            language=Languages.JP,
            given_phone=long_given_phones,
            given_tone=[0] * len(long_given_phones),
            use_jp_extra=True,
            raise_yomi_error=False,
        )
    )
    assert long_word2ph == long_base_word2ph
    _assert_phone_tone_word2ph_consistency(long_phones, long_tones, long_word2ph)

    # 長文の完全不一致でも、位置が 1 ずれた句読点が元の記号トークンへ割り当てられることを確認する
    shifted_punct_text = "あ" * 127 + "、" + "い" * 129
    shifted_punct_phones = ["_"] + ["u"] * 128 + ["."] + ["e"] * 128 + ["_"]
    _, sp_phones, sp_tones, sp_word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text=shifted_punct_text,
        language=Languages.JP,
        given_phone=shifted_punct_phones,
        given_tone=[0] * len(shifted_punct_phones),
        use_jp_extra=True,
        raise_yomi_error=False,
    )
    # 読点トークン (先頭ダミー 1 + 「あ」127 = index 128) に「.」の 1 音素が割り当てられる
    assert sp_word2ph[128] == 1
    assert sum(sp_word2ph[1:128]) == 128
    assert sum(sp_word2ph[129:-1]) == 128
    _assert_phone_tone_word2ph_consistency(sp_phones, sp_tones, sp_word2ph)

    # 長文内で似た句が入れ替わっても、別の句へ音素が偏らず元の語割当を保つことを確認する
    clause_a = "山田さんに電話したよ"
    clause_b = "浜田さんに電話したね"
    middle_text = (
        "本日の会議では新しい商品の発売時期について話し合います、"
        "前回の資料を参考にして各部署からの意見を聞き、必要な作業と担当者を確認します、"
        "来週までに報告をまとめて、次の会議で全員に共有する予定です、"
        "追加で確認したいことがあれば担当者に連絡してください、準備ができ次第こちらから案内します、"
    )
    swapped_base_text = f"{clause_a}、{clause_b}、{middle_text}あ"
    swapped_edited_text = f"{clause_b}、{clause_a}、{middle_text}お"
    _, _, _, swapped_base_word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text=swapped_base_text,
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=False,
    )
    _, swapped_given_phones, swapped_given_tones, _, _, _, _ = (
        clean_text_with_given_phone_tone(
            text=swapped_edited_text,
            language=Languages.JP,
            use_jp_extra=True,
            raise_yomi_error=False,
        )
    )
    _, sw_phones, sw_tones, sw_word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text=swapped_base_text,
        language=Languages.JP,
        given_phone=swapped_given_phones,
        given_tone=swapped_given_tones,
        use_jp_extra=True,
        raise_yomi_error=False,
    )
    assert sw_word2ph == swapped_base_word2ph
    _assert_phone_tone_word2ph_consistency(sw_phones, sw_tones, sw_word2ph)

    # 近傍に読点が 2 つある長文でも、位置が一致する 1 つ目の読点へ「.」が割り当てられることを確認する
    two_punct_text = "あ" * 127 + "、" + "い" * 15 + "、" + "い" * 113
    two_punct_phones = ["_"] + ["u"] * 127 + ["."] + ["e"] * 129 + ["_"]
    _, tp_phones, tp_tones, tp_word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text=two_punct_text,
        language=Languages.JP,
        given_phone=two_punct_phones,
        given_tone=[0] * len(two_punct_phones),
        use_jp_extra=True,
        raise_yomi_error=False,
    )
    assert tp_word2ph[128] == 1
    assert tp_word2ph[144] == 0
    assert all(count > 0 for count in tp_word2ph[129:144])
    _assert_phone_tone_word2ph_consistency(tp_phones, tp_tones, tp_word2ph)


@pytest.mark.parametrize(
    ("text", "expected_q_count"),
    [
        ("あっ――って、待って！", 3),
        ("うっ――って思った", 3),
        ("うっ――っ、苦しい", 2),
        ("あっ――、って思った", 3),
        ("あっ――。って思った", 3),
        ("あっ――！って思った", 3),
        ("あっーーって思った", 3),
        ("あっー―って思った", 3),
        ("あっ―ーって思った", 3),
        ("あっ――っ――って思った", 4),
        ("あっーーっ――って思った", 4),
        ("あっ――っーーって思った", 4),
        ("あっ――", 1),
        ("あっーー", 1),
    ],
)
def test_g2p_aligns_sokuon_followed_by_dash_or_long_vowel(
    text: str, expected_q_count: int
) -> None:
    """促音の直後にダッシュ「―」や長音記号「ー」が続き、さらに後続の促音が来る文でも __align_tones() が破綻しないことを確認する。"""

    _, phones, tones, word2ph, _, _, _ = clean_text_with_given_phone_tone(
        text=text,
        language=Languages.JP,
        use_jp_extra=True,
        raise_yomi_error=False,
    )
    assert phones.count("q") == expected_q_count
    assert "-" in phones
    _assert_phone_tone_word2ph_consistency(phones, tones, word2ph)
