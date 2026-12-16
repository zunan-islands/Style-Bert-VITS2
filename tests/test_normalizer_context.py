"""数や英数字の表記を、前後の文脈と境界に沿って読むための回帰テスト。"""

from unittest.mock import patch

import pyopenjtalk
import pytest

from style_bert_vits2.nlp.japanese.normalizer import normalize_text


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("text", "expected_pronunciation"),
    [
        ("負債総額は約二十六．一兆円", "ニジューロクテンイッチョーエン"),
        ("事業費は二．五億円です。", "テンゴオクエン"),
        ("売上は三．二万円です。", "テンニマンエン"),
        ("０．０１０１１０…", "テンゼロイチゼロイチイチゼロ"),
        ("円周率は3.14159…", "サンテンイチヨンイチゴーキュー"),
        ("円周率は3.14159...", "サンテンイチヨンイチゴーキュー"),
        ("0120・8960・81", "ゼロイチニーゼロハチキューロクゼロハチイチ"),
        ("☎0070・800・874040", "ゼロゼロナナゼロハチゼロゼロハチナナヨンゼロヨンゼロ"),
        ("１．５日稼動", "イッテンゴニチカドー"),
        ("平均３．５日から", "サンテンゴニチカラ"),
        ("納期は1.5日です", "イッテンゴニチ"),
        ("REITを買う", "リート"),
        ("ＶＩＳＡとマスターカード", "ビザトマスターカード"),
        ("VISAカード", "ビザカード"),
        ("SAに寄る", "エスエイ"),
        ("LAに着く", "エルエー"),
        ("海・空港", "カイクーコー"),
        ("小豆・水", "アズキミズ"),
        ("開催日時・場所", "カイサイニチジバショ"),
        ("日当たり・水はけ", "ヒアタリミズハケ"),
        ("なな・はち・なな", "ナナハチナナ"),
        ("上・下流コスト", "ジョーカリューコスト"),
        ("上・下水道", "ジョーゲスイドー"),
        ("遺伝・加齢", "イデンカレー"),
        ("伊豆大島・三原山", "イズオーシマミハラヤマ"),
        ("○一方", "イッポー"),
        ("○一般のお客様", "イッパン"),
        ("一勝〇敗", "イッショーゼロハイ"),
        ("一対〇", "イチタイゼロ"),
        ("＝１面参照", "イチメンサンショー"),
        ("ＮＨＫ＝深夜…", "シンヤ"),
        ("ＡＰ＝共同", "キョードー"),
        ("2+3=5", "ニプラスサンイコールゴ"),
        ("いつもの場所へ〜", "バショエ"),
        ("あなたへ〜", "アナタエ"),
        ("へ〜、そうなんだ", "ヘー"),
        ("ABZORB SBS", "アブゾーブエスビーエス"),
        ("図Ⅱ‐四十三　米の販売状況", "サンコメノハンバイジョーキョー"),
        ("ユーカㇻ", "ユーカラ"),
        ("『君に任せる』", "キミニマカセル"),
        ("東京衣裳（株）", "カブシキガイシャ"),
        ("涼一『君のセンス…』", "キミノセンス"),
        ("『寒い朝』", "サムイアサ"),
        ("葉ネギの「九条ネギ」", "クジョーネギ"),
        ("九十九（同十一）年", "キュージューキュードージューイチネン"),
        ("使用可否\n○ 鉛筆\n× ボールペン", "マルエンピツバツボールペン"),
        (
            "使用可否\n○一般のお客様\n× ボールペン",
            "マルイッパンノオキャクサマバツボールペン",
        ),
        ("M1年次に履修する", "エムイチネンジニリシュー"),
        ("M2年次", "エムニネンジ"),
        ("IgG抗体", "アイジージーコータイ"),
        ("SpO2を測る", "エスピーオーニ"),
        ("真〈本当の〉", "シンホントーノ"),
        ("宗廣真澄ピアノリサイタル", "ムネヒロマスミ"),
        ("石伏叡齋師", "エーサイシ"),
        ("三Ｂ体操の教室に参加した。", "サンビータイソー"),
        ("3Bの鉛筆で描いた。", "サンビーノエンピツ"),
        ("データは3Bです。", "サンバイト"),
    ],
)
def test_normalizer_preserves_audited_pronunciation(
    text: str, expected_pronunciation: str, for_irodori: bool
) -> None:
    """辞書解析に必要な境界を保持し、数値や固有名詞の読みを保つ。"""

    result = normalize_text(text, for_irodori=for_irodori, return_details=True)
    # Irodori-TTS の読み補助は正規化済みテキスト、SBV2 の G2P は解析用テキストを使う
    analysis_text = result.text if for_irodori else result.analysis_text
    pronunciation = "".join(
        mapping["pron"].replace("’", "")
        for mapping in pyopenjtalk.g2p_mapping(analysis_text, use_tsqyomi=False)
        if mapping["pos"] != "記号"
    )
    assert expected_pronunciation in pronunciation
    if text.startswith("○"):
        assert "ゼロ" not in pronunciation
    if "＝" in text:
        assert "イコール" not in pronunciation
    if "体操" in text or "鉛筆" in text:
        assert "バイト" not in pronunciation

    # 置換区間は元の入力と正規化済みテキストそれぞれの部分文字列を指す
    for detail in result.details:
        assert text[detail.original_start : detail.original_end] == detail.original_text
        assert (
            result.text[detail.normalized_start : detail.normalized_end]
            == detail.normalized_text
        )


@pytest.mark.parametrize(
    ("text", "for_irodori", "original", "normalized"),
    [
        ("約二十六．一兆円です。", False, "二十六．一", "二十六点一"),
        (
            "連絡先は☎0070・800・874040です。",
            False,
            "☎0070・800・874040",
            "0070-800-874040",
        ),
        ("連絡先は0120・8960・81です。", True, "0120・8960・81", "0120-8960-81"),
        ("平均３．５日からです。", True, "３．５日", "三点五ニチ"),
        ("円周率は3.14159…", True, "3.14159", "三点一四一五九"),
        ("図Ⅱ‐四十三　米の販売状況", False, "Ⅱ‐四十三", "二の四十三"),
    ],
)
def test_normalizer_tracks_contextual_number_spans(
    text: str, for_irodori: bool, original: str, normalized: str
) -> None:
    """原文に戻せるよう、文脈に依存する数量の置換区間を記録する。"""

    result = normalize_text(text, for_irodori=for_irodori, return_details=True)
    assert any(
        detail.original_text == original and detail.normalized_text == normalized
        for detail in result.details
    )


@pytest.mark.parametrize(
    ("text", "speech_text", "analysis_text"),
    [
        ("海・空港", "海,空港", "海・空港"),
        ("小豆・水", "小豆,水", "小豆・水"),
        ("小豆・水と遺伝・加齢", "小豆,水と遺伝,加齢", "小豆・水と遺伝、加齢"),
        ("涼一「君に任せる」", "涼一'君に任せる'", "涼一「君に任せる」"),
        ("東京衣裳（株）", "東京衣裳'株'", "東京衣裳（株）"),
        ("涼一『君のセンス…』", "涼一'君のセンス...'", "涼一『君のセンス...』"),
        ("真〈本当の〉", "真'本当の'", "真〈本当の〉"),
        ("ABZORB SBS", "ABZORB SBS", "ABZORB SBS"),
    ],
)
def test_normalizer_keeps_dictionary_boundaries_for_analysis(
    text: str, speech_text: str, analysis_text: str
) -> None:
    """SBV2 の発声記号の対応を保ち、解析では辞書が読む区切りを使う。"""

    result = normalize_text(text, return_analysis_text=True)
    assert result.text == speech_text
    assert result.analysis_text == analysis_text


def test_irodori_keeps_only_dictionary_middle_dots() -> None:
    """辞書の読みを保つ中黒だけを、Irodori-TTS へ渡す本文に残す。"""

    text = "小豆・水と遺伝・加齢。犬・猫！"
    result = normalize_text(text, for_irodori=True, return_analysis_text=True)
    assert result.text == result.analysis_text == "小豆・水と遺伝、加齢。犬、猫！"


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize("blank_line", ["\n\n", "\n \n"])
def test_acceptance_list_preserves_circles_only_in_its_block(
    blank_line: str, for_irodori: bool
) -> None:
    """空行をまたいで可否の見出しが通常の箇条書きに掛かるのを防ぐ。"""

    source = f"予定\n○一日の流れを確認{blank_line}申込可否\n○一般のお客様\n× ボールペン"
    result = normalize_text(source, for_irodori=for_irodori, return_details=True)
    assert (
        result.analysis_text
        == "予定。一日の流れを確認。。申込可否。マル一般のお客様。バツボールペン"
    )
    assert [
        detail.normalized_text
        for detail in result.details
        if detail.original_text == "○"
    ] == ["", "マル"]


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize("heading", ["申込可否", "凡例 ○：使用可"])
@pytest.mark.parametrize("circle", ["○\ufe0f", "◯\ufe0e"])
def test_acceptance_heading_applies_to_the_next_block_only(
    heading: str, circle: str, for_irodori: bool
) -> None:
    """見出しだけのブロックに続く一覧を読み、その次の箇条書きでは白丸を除く。"""

    source = f"{heading}\n\n{circle}一般のお客様\n{circle} 学生\n\n{circle} 通常項目"
    result = normalize_text(source, for_irodori=for_irodori, return_details=True)
    assert result.analysis_text.endswith("。。マル一般のお客様。マル学生。。通常項目")
    assert [
        detail.normalized_text
        for detail in result.details
        if detail.original_text == circle
    ] == ["マル", "マル", ""]


@pytest.mark.parametrize("for_irodori", [False, True])
def test_acceptance_markers_and_plain_bullets_are_distinct_across_a_blank_line(
    for_irodori: bool,
) -> None:
    """判定のあるブロックの後では、通常の白丸箇条書きに戻る。"""

    result = normalize_text(
        "○ 一般\n× 不可\n\n○️一般のお客様\n◯︎ 通常項目",
        for_irodori=for_irodori,
        return_analysis_text=True,
    )
    assert result.analysis_text == "マル一般。バツ不可。。一般のお客様。通常項目"


@pytest.mark.parametrize("for_irodori", [False, True])
def test_particle_wave_dash_only_sends_the_current_sentence_to_mecab(
    for_irodori: bool,
) -> None:
    """助詞の直前だけを解析し、文頭の「へ〜」は感動詞として読む。"""

    repetitions = 32
    with patch.object(
        pyopenjtalk, "run_mecab", wraps=pyopenjtalk.run_mecab
    ) as run_mecab:
        result = normalize_text(
            "あなたへ〜。へ〜。" * repetitions,
            for_irodori=for_irodori,
            return_analysis_text=True,
        )
    assert [call.args[0] for call in run_mecab.call_args_list] == [
        "あなた"
    ] * repetitions
    assert (
        result.analysis_text
        == ("あなたへ…。へー。" if for_irodori else "あなたへ...。へー。") * repetitions
    )
    pronunciation = pyopenjtalk.g2p(result.analysis_text, kana=True)
    assert pronunciation.count("アナタエ") == pronunciation.count("ヘー") == repetitions


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize("depth", [3, 8])
def test_generic_type_brackets_are_balanced_at_each_depth(
    depth: int, for_irodori: bool
) -> None:
    """入れ子になったすべての型引数を括弧として解析に渡し、各山括弧を復元できる。"""

    generic = "Map<String," + "List<" * (depth - 1) + "Integer" + ">" * depth
    text = f"{generic}型と1<2<3を確認"
    result = normalize_text(text, for_irodori=for_irodori, return_details=True)
    separator = "、" if for_irodori else ","
    reading = (
        "マップ〈ストリング"
        + separator
        + "リスト〈" * (depth - 1)
        + "インテジャー"
        + "〉" * depth
    )
    assert result.analysis_text == f"{reading}型と1小なり2小なり3を確認"
    assert result.text == (
        result.analysis_text
        if for_irodori
        else result.analysis_text.replace("〈", "'").replace("〉", "'")
    )
    assert [detail.original_text for detail in result.details] == [
        *(["<"] * depth),
        *([">"] * depth),
        "1<2<3",
    ]
    restored = result.text
    for detail in reversed(result.details):
        assert text[detail.original_start : detail.original_end] == detail.original_text
        assert (
            restored[detail.normalized_start : detail.normalized_end]
            == detail.normalized_text
        )
        restored = (
            restored[: detail.normalized_start]
            + detail.original_text
            + restored[detail.normalized_end :]
        )
    assert (
        restored
        == f"マップ<ストリング{separator}"
        + "リスト<" * (depth - 1)
        + "インテジャー"
        + ">" * depth
        + "型と1<2<3を確認"
    )


def test_middle_dot_enumeration_compares_sentence_once_and_preserves_context() -> None:
    """長い中黒の列挙でも文単位の再解析は1回に抑え、文脈依存の語分割 (日当たり等) も保つ。"""

    items = ["青森", "岩手", "宮城", "秋田", "山形", "福島", "茨城", "栃木"] * 4
    text = "対象は" + "・".join(items) + "の各県です。"
    with patch.object(
        pyopenjtalk, "run_mecab_detailed", wraps=pyopenjtalk.run_mecab_detailed
    ) as run_mecab_detailed:
        normalized = normalize_text(text, for_irodori=True)

    assert normalized == "対象は" + "、".join(items) + "の各県です。"
    assert len(run_mecab_detailed.call_args_list) == 2

    # 全文文脈で読点にすると「日当たり」が分割される文では中黒を保持する
    hiatari = normalize_text(
        "庭の広さと日当たり・水はけを確認します。", for_irodori=True
    )
    assert "日当たり・水はけ" in hiatari


@pytest.mark.parametrize("sentence_end", ["。", ". "])
def test_middle_dot_comparison_passes_one_sentence_to_mecab(sentence_end: str) -> None:
    """文が増えても、中黒1個の比較で MeCab に渡すテキストは一文分に収まる。"""

    sentence = "犬・猫" + sentence_end
    sentence_count = 48
    with patch.object(
        pyopenjtalk, "run_mecab_detailed", wraps=pyopenjtalk.run_mecab_detailed
    ) as run_mecab_detailed:
        normalized = normalize_text(sentence * sentence_count, for_irodori=True)

    assert normalized == "犬、猫。" * sentence_count
    analyzed_texts = [call.args[0] for call in run_mecab_detailed.call_args_list]
    assert any(
        text.strip() == f"犬、猫{sentence_end.strip()}" for text in analyzed_texts
    )
    assert max(map(len, analyzed_texts)) <= len(sentence)
    assert sum(map(len, analyzed_texts)) <= 2 * len(sentence) * sentence_count


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("図書カードの有効期限は05/28（木）です。", "5月28日木曜日"),
        ("図書カードの有効期限は05/28(木)です。", "5月28日木曜日"),
        ("図書カードの有効期限は05/28 木曜です。", "5月28日木曜"),
        ("カードの有効期限（MM/YY）は05／28です。", "2028年5月"),
        ("クレジットカードの有効期限は05/28です。", "2028年5月"),
    ],
)
def test_weekday_distinguishes_calendar_date_from_card_expiry(
    text: str, expected: str, for_irodori: bool
) -> None:
    """曜日を手掛かりに、同じ月日表記を暦日とカードの月年に読み分ける。"""

    assert expected in normalize_text(text, for_irodori=for_irodori)


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("unit", "pronunciation"),
    [
        ("V", "ボルト"),
        ("mV", "ミリボルト"),
        ("kV", "キロボルト"),
        ("A", "アンペア"),
        ("mA", "ミリアンペア"),
        ("W", "ワット"),
        ("kW", "キロワット"),
        ("Hz", "ヘルツ"),
        ("kHz", "キロヘルツ"),
        ("MHz", "メガヘルツ"),
        ("GHz", "ギガヘルツ"),
        ("Ω", "オーム"),
        ("℃", "ド"),
        ("°C", "ド"),
        ("%", "パーセント"),
        ("dB", "デシベル"),
        ("g", "グラム"),
        ("kg", "キログラム"),
        ("mg", "ミリグラム"),
        ("mL", "ミリリットル"),
        ("L", "リットル"),
        ("cm", "センチメートル"),
        ("m", "メートル"),
        ("mm", "ミリメートル"),
        ("km", "キロメートル"),
        ("h", "ジカン"),
        ("min", "フン"),
        ("s", "ビョー"),
    ],
)
def test_hyphen_before_quantity_with_unit_is_spoken_as_range(
    unit: str, pronunciation: str, for_irodori: bool
) -> None:
    """計測値の範囲を、両方の数字と単位を発音して読む。"""

    result = normalize_text(
        f"5-12{unit}", for_irodori=for_irodori, return_analysis_text=True
    )
    assert (
        pyopenjtalk.g2p(result.analysis_text, kana=True)
        == f"ゴカラジューニ{pronunciation}"
    )


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("気温は-5-3℃", "気温はマイナス5から3度"),
        ("設定温度は-10--5℃", "設定温度はマイナス10からマイナス5度"),
        ("端子は5V-12V", "端子は5Vから12V"),
        ("動作電圧は5-12V", "動作電圧は5から12V"),
        ("24-105mm", "24から105ミリメートル"),
        ("2-3km", "2から3キロメートル"),
        ("通信量は3-5b", "通信量は3から5ビット"),
        ("5℃–3℃", "5度から3度"),
        ("電話は03-1234-5678", "電話は03-1234-5678"),
        ("東京都千代田区1-2-3", "東京都千代田区1の2の3"),
        ("型番はRX-78-2", "型番はRX782"),
        ("ISO 8601-1:2019", "アイエスオー8601ハイフン1コロン二千十九"),
    ],
)
def test_hyphen_distinguishes_unit_ranges_from_other_number_notations(
    text: str, expected: str, for_irodori: bool
) -> None:
    """範囲では符号を保持し、電話・住所・型番・規格番号はそれぞれの読みで渡す。"""

    assert normalize_text(text, for_irodori=for_irodori) == expected


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("text", "original_range", "normalized_range"),
    [
        ("荷重は3-5kg/個です。", "3-5kg", "3から5キログラム"),
        ("長さは3-5cm.", "3-5cm", "3から5センチメートル"),
        ("速さは3-5m/s.", "3-5m/s", "3から5メートル毎秒"),
    ],
)
def test_unit_range_before_slash_or_period(
    text: str, original_range: str, normalized_range: str, for_irodori: bool
) -> None:
    """範囲の両端を発音し、単位直後の区切りを原文の数値区間から外す。"""

    result = normalize_text(
        text, for_irodori=for_irodori, return_details=True, return_analysis_text=True
    )
    assert normalized_range in result.analysis_text
    (detail,) = result.details
    assert text[detail.original_start : detail.original_end] == original_range
    assert (
        result.text[detail.normalized_start : detail.normalized_end] == normalized_range
    )
    # 単位当たりの表記と文末の句点は、範囲の直後に残る
    suffix = text[detail.original_end :]
    expected_suffix = (
        suffix.replace(".", "。") if for_irodori else suffix.replace("。", ".")
    )
    assert result.text[detail.normalized_end :] == expected_suffix


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("text", "normalized_text", "pronunciation"),
    [
        (
            "5℃ - 3℃ = 2℃",
            "5度マイナス3度イコール2度",
            "ゴドマイナスサンドイコールニド",
        ),
        (
            "5℃-3℃=2℃",
            "5度マイナス3度イコール2度",
            "ゴドマイナスサンドイコールニド",
        ),
        ("5℃ - 3℃", "5度マイナス3度", "ゴドマイナスサンド"),
        (
            "3a^2b - 2b^2",
            "3エーの2乗ビーマイナス2ビーの2乗",
            "サンエーノニジョービーマイナスニビーノニジョー",
        ),
        (
            "３ａ＾２ｂ‐２ｂ＾２",
            "3エーの2乗ビーマイナス2ビーの2乗",
            "サンエーノニジョービーマイナスニビーノニジョー",
        ),
        # 単位と同じ字の変数 (b・m・s) は、英字の冪乗を含む式では係数付きでも変数として読む
        (
            "3a^2+2b",
            "3エーの2乗プラス2ビー",
            "サンエーノニジョープラスニビー",
        ),
        (
            "2b - 3a^2",
            "2ビーマイナス3エーの2乗",
            "ニビーマイナスサンエーノニジョー",
        ),
        (
            "3a² - 2m",
            "3エーの2乗マイナス2エム",
            "サンエーノニジョーマイナスニエム",
        ),
        (
            "b^2 - 4ac",
            "ビーの2乗マイナス4エーシー",
            "ビーノニジョーマイナスヨンエーシー",
        ),
        (
            "x^2 - 2x - 1",
            "エックスの2乗マイナス2エックスマイナス1",
            "エックスノニジョーマイナスニエックスマイナスイチ",
        ),
        (
            "ｙ＝−２ｂ＾２＋３",
            "yイコールマイナス2ビーの2乗プラス3",
            "ｙイコールマイナスニビーノニジョープラスサン",
        ),
        # 面積・体積の数量どうしの減算と、指数のない単位の減算は単位として読む
        (
            "3m^2 - 2m^2",
            "3平方メートルマイナス2平方メートル",
            "サンヘーホーメートルマイナスニヘーホーメートル",
        ),
        (
            "2cm³ - 1cm³",
            "2立方センチメートルマイナス1立方センチメートル",
            "ニリッポーセンチメートルマイナスイチリッポーセンチメートル",
        ),
        (
            "5 m² - 2 m²",
            "5平方メートルマイナス2平方メートル",
            "ゴヘーホーメートルマイナスニヘーホーメートル",
        ),
        (
            "3m/s² - 2m/s²",
            "3メートル毎秒毎秒マイナス2メートル毎秒毎秒",
            "サンメートルマイビョーマイビョーマイナスニメートルマイビョーマイビョー",
        ),
        ("5b - 3b", "5ビットマイナス3ビット", "ゴビットマイナスサンビット"),
    ],
)
def test_subtraction_with_units_or_polynomial_variables(
    text: str, normalized_text: str, pronunciation: str, for_irodori: bool
) -> None:
    """単位付きの減算と、英字の冪乗を含む多項式の変数を、数量の範囲と区別して読む。"""

    result = normalize_text(text, for_irodori=for_irodori, return_analysis_text=True)
    assert result.text == normalized_text
    assert pyopenjtalk.g2p(result.analysis_text, kana=True) == pronunciation


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x^2+2e-3", "エックスの2乗プラス零点零零二"),
        ("x^2+2e+3", "エックスの2乗プラス二千"),
        ("x² + x⁻¹", "エックスの2乗プラスエックスのマイナス1乗"),
        ("x² + x⁺¹", "エックスの2乗プラスエックスのプラス1乗"),
        ("x² + log(x)", "エックスの2乗プラスログ（x）"),
        ("x² + log（x）", "エックスの2乗プラスログ（x）"),
        ("x² + 2log(x)", "エックスの2乗プラス2ログ（x）"),
        ("x² + 2x(x+1)", "エックスの2乗プラス2エックス（xプラス1）"),
        ("x² - 2x(x+1)", "エックスの2乗マイナス2エックス（xプラス1）"),
        ("x² - x(x+1)", "エックスの2乗マイナスエックス（xプラス1）"),
        ("x² - x²(x+1)", "エックスの2乗マイナスエックスの2乗（xプラス1）"),
        ("x² - x_i", "エックスの2乗-xアンダーバーi"),
    ],
)
def test_polynomial_respects_exponent_and_identifier_boundaries(
    text: str, expected: str, for_irodori: bool
) -> None:
    """上付き指数は符号も読み、科学表記や識別子は対応する変換へ渡す。"""

    result = normalize_text(text, for_irodori=for_irodori, return_analysis_text=True)
    assert result.analysis_text == expected
    assert result.text == (
        expected
        if for_irodori is True
        else expected.replace("（", "'").replace("）", "'")
    )


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    "counter",
    [
        "カップ",
        "錠",
        "包",
        "袋",
        "本",
        "枚",
        "個",
        "粒",
        "滴",
        "杯",
        "合",
        "さじ",
        "大さじ",
        "小さじ",
        "ml",
        "g",
        "kg",
        "cc",
        "時間",
    ],
)
def test_fraction_range_before_measure_is_not_read_as_date(
    counter: str, for_irodori: bool
) -> None:
    """両端を分量として読み、後続する助数詞で暦日との区別を付ける。"""

    assert "二ぶんの一から1" in normalize_text(
        f"1回1/2〜1{counter}を使う", for_irodori=for_irodori
    )


def test_normalizer_distinguishes_ellipsis_from_version_separator() -> None:
    """省略を表す点に続く小数と、点で区切る版番号を区別する。"""

    assert (
        normalize_text("円周率は3.14159…", for_irodori=True)
        == "円周率は三点一四一五九…"
    )
    assert normalize_text("版番号は3.14.1です。") == "版番号は3点14点1です."
    assert (
        normalize_text("版番号は3.14.1です。", for_irodori=True)
        == "版番号は三点十四点一です。"
    )


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10mg〜20mg", "10ミリグラムから20ミリグラム"),
        ("1m〜2mm", "1メートルから2ミリメートル"),
        ("31hPa〜40Mbps", "31ヘクトパスカルから40メガビーピーエス"),
        ("10Mbps〜20Gbit", "10メガビーピーエスから20ギガビット"),
        ("10mm²/s〜20m³/h", "10平方ミリメートル毎秒から20立方メートル毎時"),
        ("2㎧〜3㎧", "2メートル毎秒から3メートル毎秒"),
        ("3mHzと3MHz", "3ミリヘルツと3メガヘルツ"),
        ("三mHzと三MHz", "三ミリヘルツと三メガヘルツ"),
        ("三Mbと三MB", "三メガビットと三メガバイト"),
        ("何mと何Pa", "何メートルと何パスカル"),
        ("9mPaと9MPa", "9ミリパスカルと9メガパスカル"),
        ("5mm²/sと5mm²/kg", "5平方ミリメートル毎秒と5平方ミリメートル毎キログラム"),
        ("2m³/hと2m³", "2立方メートル毎時と2立方メートル"),
        ("5mm^2/sと10^2", "5平方ミリメートル毎秒と10の2乗"),
        ("5㎧と5㎨", "5メートル毎秒と5メートル毎秒毎秒"),
        ("100g/㎥", "100g/m3"),
        ("-1e-4", "マイナス零点零零零一"),
        ("−1E−4", "マイナス零点零零零一"),
        ("-$100と¥-100", "マイナス100ドルとマイナス100円"),
        ("-$100〜¥-200", "マイナス100ドルからマイナス200円"),
        ("-￥1e-4", "マイナス零点零零零一円"),
        ("-3〜-1度", "マイナス3からマイナス1度"),
        ("-10℃と68℉", "マイナス10度と68度"),
        ("電気容量は5F", "電気容量は5ファラド"),
        ("受付は5F", "受付は5階"),
        ("映像は1080p60で出力", "映像は1080ピー60で出力"),
        ("資料は40pをご覧ください", "資料は40ページをご覧ください"),
        ("荷物は100tです", "荷物は100トンです"),
        ("売上は20260401円", "売上は20260401円"),
        ("¥20260401", "20260401円"),
        ("20260401", "2026年4月1日"),
        ("成功率は2/3", "成功率は三ぶんの二"),
        ("1/2kg", "二ぶんの一キログラム"),
        ("1/2", "1月2日"),
        ("2/3", "2月3日"),
        ("公開日は2/3", "公開日は2月3日"),
        ("公開日は2/29", "公開日は2月29日"),
        ("12/24-25", "12月24日から25日"),
        ("4/28-5/3", "4月28日から5月3日"),
        ("2024/2/28-29", "2024年2月28日から29日"),
        ("99/2/30", "二ぶんの九十九/30"),
        ("R8.4.123", "アール8点4点123"),
        ("R8.4.12", "令和8年4月12日"),
        ("画面の比率は16:10", "画面の比率は十六タイ十"),
        ("比率は16:10-16:12", "比率は十六タイ十から十六タイ十二"),
        ("配合比10:90", "配合比十タイ九十"),
        ("スコアは12:11", "スコアは十二タイ十一"),
        ("試合結果3-1", "試合結果三タイ一"),
        ("所要時間は12:11", "所要時間は12分十一秒"),
        ("所要時間は12:11-12:15", "所要時間は12分十一秒から12分十五秒"),
        ("ラップは12:11-12:15", "ラップは12分十一秒から12分十五秒"),
        ("自己記録は12:11", "自己記録は12分十一秒"),
        ("入退室記録は12:11", "入退室記録は十二時11分"),
        ("12:11-12:15", "十二時11分から十二時15分"),
        ("16:9", "十六タイ九"),
        ("12:11", "十二時11分"),
        ("東京都千代田区1-2-3", "東京都千代田区1の2の3"),
        ("A>BとA<B", "エー大なりビーとエー小なりビー"),
        ("1<=2", "1小なりイコール2"),
        ("A!=B", "エーノットイコールビー"),
        ("1<2<3", "1小なり2小なり3"),
        ("10⁶", "10の6乗"),
        ("x⁻²", "エックスのマイナス2乗"),
        ("10⁶<10⁷", "10の6乗小なり10の7乗"),
        ("<a>タグ", "aタグ"),
        ("選択肢①②③", "選択肢1,2,3"),
        ("100、200、300ページを読む", "100,200,300ページを読む"),
        ("1,234,567本", "1234567本"),
        ("参加者は1、000名", "参加者は1000名"),
        ("PS5-Pro", "ピーエスファイブプロ"),
        ("iPhone7-Plus", "アイフォンセブンプラス"),
        ("USB3-C", "ユーエスビースリーシー"),
        ("OneDriveとDropbox", "ワンドライブとドロップボックス"),
        ("Dr. Brown", "ドクターブラウン"),
        ("20260401@example.jp", "20260401,アットマーク,イグザンプルドットジェイピー"),
        (
            "https://example.jp/a%20b",
            "エイチティーティーピーエス,イグザンプルドットジェイピー,スラッシュ,エーパーセント20ビー",
        ),
        (r"C:\2026\04", "シーコロンバックスラッシュ2026バックスラッシュ04"),
        (
            "www.example.com",
            "ダブリューダブリューダブリュードット,イグザンプルドットコム",
        ),
        (r"\500", "500円"),
        ("笑ったwww", "笑ったワラワラ"),
        ("GPU2台とGPU 2 台", "ジーピーユー2台とジーピーユー2台"),
        ("USB 3本とAPI 3件", "ユーエスビー3本とエーピーアイ3件"),
        ("3個所と3箇所", "3箇所と3箇所"),
        ("一勝〇敗", "一勝ゼロ敗"),
        ("十回中〇回", "十回中ゼロ回"),
        ("試合は一対〇", "試合は一タイゼロ"),
        ("試合は〇対一", "試合はゼロタイ一"),
        ("〇〇電鉄", "マルマル電鉄"),
        ("getURLValue", "ゲットユーアールエルバリュー"),
        (
            "XMLHttpRequestHandler",
            "エックスエムエルエイチティーティーピーリクエストハンドラー",
        ),
        ("cameracameracameracameracamera", "カメラカメラカメラカメラカメラ"),
        ("ＰＳＯ２の世界観", "プソツーの世界観"),
        ("Ｂ＇Ｔ雷童", "B'T雷童"),
        ("ＴＯＧ２重戦車", "トグツー重戦車"),
        (
            "NaOHとKOHとNaHCO3",
            "エヌエーオーエイチとケーオーエイチとエヌエーエイチシーオースリー",
        ),
        ("CaCO3", "シーエーシーオースリー"),
        ("化学式はFeO", "化学式はエフイーオー"),
        ("CO2とH₂O", "シーオーツーとエイチツーオー"),
        ("TōkyōとŌsaka", "トーキョーとオーサカ"),
        ("To\u0304kyo\u0304とは\u3099とﾊﾟ", "トーキョーとばとパ"),
        ("A-BとA.B", "エーハイフンビーとエードットビー"),
        (
            "read_jsonとread.json",
            "リードアンダーバージェイソンとリードドットジェイソン",
        ),
        ("#123456", "シャープイチニーサンヨンゴーロク"),
        ("色コードは#09a2BB", "色コードはシャープゼロキューエーニービービー"),
        ("色コードは#7119AB", "色コードはシャープナナイチイチキューエービー"),
        ("#7119", "シャープ,七一一九"),
        ("#ハッシュタグと#03", "ハッシュタグとナンバー03"),
        ("今日は☀️で明日は☔️です", "今日は晴れで明日は雨です"),
        ("コーヒー123円とチケット123枚", "コーヒー123円とチケット123枚"),
        ("ホテル303号室", "ホテル'303号室"),
        ("いいね(≧▽≦)ノ", "いいね"),
    ],
)
def test_normalizer_distinguishes_context(
    text: str, expected: str, for_irodori: bool
) -> None:
    """数量・日時・識別子を読み分け、類似表記にも元の意味に合う読みを残す。"""

    assert normalize_text(text, for_irodori=for_irodori) == (
        expected.replace(",", "、") if for_irodori is True else expected
    )


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("label", "source", "reading"),
    [
        ("勤務記録は", "09:00-17:00", "九時から十七時"),
        ("会議記録は", "09:00-17:00", "九時から十七時"),
        ("入退室記録は", "09:00-17:00", "九時から十七時"),
        ("受付は", "9:00〜17:00", "九時から十七時"),
        ("自己ベストの記録は", "1:02-1:05", "1分二秒から1分五秒"),
        ("所要時間は", "45:00-50:00", "45分零秒から50分零秒"),
        ("所要時間は", "1:20〜2:30", "1分二十秒から2分三十秒"),
        ("所要時間は", "1:20～2:30", "1分二十秒から2分三十秒"),
        ("所要時間は", "1:20から2:30", "1分二十秒から2分三十秒"),
        ("所要時間は", "１：２０〜２：３０", "1分二十秒から2分三十秒"),
        ("ラップは", "12:11〜12:15", "12分十一秒から12分十五秒"),
        ("比率は", "16:10〜16:12", "十六タイ十から十六タイ十二"),
    ],
)
def test_time_ranges_follow_the_label(
    label: str, source: str, reading: str, for_irodori: bool
) -> None:
    """見出しで時刻と経過時間を読み分け、どちらも元の範囲を1区間にする。"""

    text = f"{label}{source}です。"
    result = normalize_text(text, for_irodori=for_irodori, return_details=True)
    assert result.analysis_text == f"{label}{reading}です。"
    assert result.text == f"{label}{reading}です" + ("。" if for_irodori else ".")
    (detail,) = result.details
    assert (
        text[detail.original_start : detail.original_end]
        == detail.original_text
        == source
    )
    assert (
        result.text[detail.normalized_start : detail.normalized_end]
        == detail.normalized_text
        == reading
    )


@pytest.mark.parametrize("for_irodori", [False, True])
def test_unlabeled_time_range_still_uses_the_clock_hour_limit(
    for_irodori: bool,
) -> None:
    """時刻の上限を超えた2項は、経過時間の見出しがなければ比の読みを保つ。"""

    result = normalize_text(
        "受付は45:00-50:00", for_irodori=for_irodori, return_details=True
    )
    assert result.text == result.analysis_text == "受付は四十五タイ零-五十タイ零"
    assert [detail.original_text for detail in result.details] == ["45:00", "50:00"]


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("label", "source", "reading"),
    [
        ("専有面積は", "20-30㎡", "20から30平方メートル"),
        ("専有面積は", "20〜30㎡", "20から30平方メートル"),
        ("専有面積は", "２０－３０㎡", "20から30平方メートル"),
        ("容積は", "1-2㎥", "1から2立方メートル"),
        ("重量は", "1/2〜3/4kg", "二ぶんの一から四ぶんの三キログラム"),
        ("重量は", "1/2-3/4kg", "二ぶんの一から四ぶんの三キログラム"),
        ("重量は", "1〜3/4kg", "1から四ぶんの三キログラム"),
        ("電圧は", "5V〜12V", "5Vから12V"),
        ("電圧は", "５Ｖ〜１２Ｖ", "5Vから12V"),
        ("出力は", "5kW〜10kW", "5kWから10kW"),
        ("抵抗は", "1kΩ～10kΩ", "1kΩから10kΩ"),
        ("音量は", "60dB〜80dB", "60dBから80dB"),
        ("静電容量は", "1F〜2 F", "1ファラドから2ファラド"),
        ("静電容量は", "1 F〜2 F", "1ファラドから2ファラド"),
        ("静電容量は", "1〜2 F", "1ファラドから2ファラド"),
        ("静電容量は", "1 F-2F", "1ファラドから2ファラド"),
        ("静電容量は", "１Ｆ〜２ Ｆ", "1ファラドから2ファラド"),
        ("受付期間は", "7/10（金）〜7/12（日）", "7月10日金曜日から7月12日日曜日"),
        ("受付期間は", "7/10(金)-7/12(日)", "7月10日金曜日から7月12日日曜日"),
        (
            "受付期間は",
            "７／１０（金）〜７／１２（日）",
            "7月10日金曜日から7月12日日曜日",
        ),
        ("受付期間は", "7/10（金）〜7/12", "7月10日金曜日から7月12日"),
        ("受付期間は", "7/10〜7/12（日）", "7月10日から7月12日日曜日"),
        ("受付期間は", "7/10（金）〜12日（日）", "7月10日金曜日から12日日曜日"),
    ],
)
def test_unit_and_date_ranges_are_one_restorable_detail(
    label: str, source: str, reading: str, for_irodori: bool
) -> None:
    """単位や曜日を伴う範囲を本文と同じ読みにし、範囲全体を原文へ戻せる1区間にする。"""

    text = f"{label}{source}です。"
    result = normalize_text(text, for_irodori=for_irodori, return_details=True)
    assert result.analysis_text == f"{label}{reading}です。"
    (detail,) = result.details
    assert (
        text[detail.original_start : detail.original_end]
        == detail.original_text
        == source
    )
    assert (
        result.text[detail.normalized_start : detail.normalized_end]
        == detail.normalized_text
        == reading
    )


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("label", "label_reading"),
    [
        ("バージョンは", "バージョンは"),
        ("バージョンが", "バージョンが"),
        ("バージョン：", "バージョン,"),
        ("バージョン", "バージョン"),
    ],
)
def test_labeled_version_is_not_read_as_ipv4_address(
    label: str, label_reading: str, for_irodori: bool
) -> None:
    """明示された版の見出しに続く4項の番号は、IPv4 アドレスの桁読みにせず版番号として読む。"""

    reading = "一点三点四十二点四" if for_irodori else "1点3点42点4"
    if for_irodori is True:
        label_reading = label_reading.replace(",", "、")
    assert (
        normalize_text(f"{label}1.3.42.4", for_irodori=for_irodori)
        == f"{label_reading}{reading}"
    )


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize("cross_mark", ["×", "✕", "✖", "✕\ufe0f"])
def test_cross_mark_variants_share_acceptance_list_and_reading(
    cross_mark: str, for_irodori: bool
) -> None:
    """バツの字形の違いにかかわらず、可否一覧の判定と「バツ」「かける」の読み分けを同じにする。"""

    result = normalize_text(
        f"説明会の出欠\n○ 田中\n{cross_mark} 山田",
        for_irodori=for_irodori,
        return_details=True,
    )
    assert result.analysis_text == "説明会の出欠。マル田中。バツ山田"
    assert [
        (detail.original_text, detail.normalized_text) for detail in result.details
    ] == [
        ("○", "マル"),
        (cross_mark, "バツ"),
    ]
    assert (
        normalize_text(f"きのこの山{cross_mark}タケノコの里", for_irodori=for_irodori)
        == "きのこの山かけるタケノコの里"
    )
    assert normalize_text(f"3{cross_mark}4=12", for_irodori=for_irodori) == (
        "3かける4イコール12"
    )


@pytest.mark.parametrize("for_irodori", [False, True])
def test_record_labels_distinguish_clock_time_from_elapsed_time(
    for_irodori: bool,
) -> None:
    """時刻を指す複合語と経過時間を指す「記録」を、単独のコロン表記でも読み分ける。"""

    assert (
        normalize_text("勤務記録は09:00", for_irodori=for_irodori) == "勤務記録は九時"
    )
    assert (
        normalize_text("自己ベストの記録は1:02", for_irodori=for_irodori)
        == "自己ベストの記録は1分二秒"
    )


@pytest.mark.parametrize(
    ("text", "expected", "expected_irodori"),
    [
        ("Python 3.14t", "パイソン3.14ティー", "パイソン三点一四ティー"),
        ("+3.5%", "プラス3.5パーセント", "プラス三点五パーセント"),
        ("静電容量は0.5F", "静電容量は0.5ファラド", "静電容量は零点五ファラド"),
        ("受付は0.5F", "受付は0.5F", "受付は零点五F"),
        ("受付は0.5 F", "受付は0.5F", "受付は零点五F"),
        ("受付は5 F", "受付は5F", "受付は5F"),
        ("受付は5F", "受付は5階", "受付は5階"),
    ],
)
def test_normalizer_preserves_decimal_value(
    text: str, expected: str, expected_irodori: str
) -> None:
    """符号や版の接尾辞を読みながら、元の小数部の桁を維持する。"""

    assert normalize_text(text) == expected
    assert normalize_text(text, for_irodori=True) == expected_irodori


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("label", "unit", "reading", "irodori_reading"),
    [
        ("静電容量：", "0.5 F", "0.5ファラド", "零点五ファラド"),
        ("静電容量は", "5 F", "5ファラド", "5ファラド"),
    ],
)
def test_capacitance_unit_includes_the_space_before_f(
    label: str, unit: str, reading: str, irodori_reading: str, for_irodori: bool
) -> None:
    """数値と F の間の空白を含む区間を戻せるようにする。"""

    text = label + unit
    result = normalize_text(text, for_irodori=for_irodori, return_details=True)
    expected_reading = irodori_reading if for_irodori else reading
    expected_label = label.replace("：", "、" if for_irodori else ",")
    assert result.text == expected_label + expected_reading
    assert result.analysis_text == label.replace("：", "、") + expected_reading
    (detail,) = result.details
    assert detail.category == "unit"
    assert (
        text[detail.original_start : detail.original_end]
        == detail.original_text
        == unit
    )
    assert (
        result.text[detail.normalized_start : detail.normalized_end]
        == detail.normalized_text
        == expected_reading
    )
    pronunciation = pyopenjtalk.g2p(result.analysis_text, kana=True)
    assert isinstance(pronunciation, str)
    assert pronunciation.endswith("ゴファラド")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10mg〜20mg", "ジューミリグラムカラニジューミリグラム"),
        ("3mHzと3MHz", "サンミリヘルツトサンメガヘルツ"),
        ("三Mb", "サンメガビット"),
        ("5mm²/s", "ゴヘーホーミリメートルマイビョー"),
        ("5kV·mΩ⁻¹", "ゴキロボルトマイミリオーム"),
        ("-$100", "マイナスヒャクドル"),
        ("電気容量は5F", "デンキヨーリョーワゴファラド"),
        ("1/2kg", "ニブンノイチキログラム"),
        ("公開日は2/3", "コーカイビワニガツミッカ"),
        ("4/28-5/3", "シガツニジューハチニチカラゴガツミッカ"),
        ("試合結果3-1", "シアイケッカサンタイイチ"),
        ("1<=2", "イチショーナリイコールニ"),
        ("選択肢①②③", "センタクシイチ、ニ、サン"),
        ("USB3-C", "ユーエスビースリーシー"),
        ("GPU2台", "ジーピーユーニダイ"),
        ("USB 3本", "ユーエスビーサンボン"),
        ("3個所", "サンカショ"),
        ("一勝〇敗", "イッショーゼロハイ"),
        ("NaOH", "エヌエーオーエイチ"),
        ("コーヒー123円", "コーヒーヒャクニジューサンエン"),
        ("いいね(≧▽≦)ノ", "イイネ"),
    ],
)
def test_normalizer_context_reaches_default_dictionary_pronunciation(
    text: str, expected: str
) -> None:
    """正規化で決定した境界や単位が pyopenjtalk-plus の発音に届くことを確認する。"""

    normalized = normalize_text(text, return_analysis_text=True)
    assert pyopenjtalk.g2p(normalized.analysis_text, kana=True) == expected


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("text", "expected", "source_fragment"),
    [
        (
            "クランベリージュース1/3～1/2カップ",
            "クランベリージュース三ぶんの一から二ぶんの一カップ",
            "1/3～1/2",
        ),
        ("勝率は1/2〜2/3", "勝率は二ぶんの一から三ぶんの二", "1/2〜2/3"),
        ("小さじ1/2-2/3", "小さじ二ぶんの一から三ぶんの二", "1/2-2/3"),
        ("開催日は4/1〜4/3", "開催日は4月1日から4月3日", "4/1〜4/3"),
        ("裸の1/2", "裸の1月2日", "1/2"),
        ("損益は△500万円", "損益はマイナス500万円", "△500万円"),
        ("図は△3と▲の印", "図は3との印", None),
        ("売上は$2.5B", "売上は二十五億ドル", "$2.5B"),
        ("予算は$1.2M", "予算は百二十万ドル", "$1.2M"),
        ("手数料は-€1.5K", "手数料はマイナス千五百ユーロ", "-€1.5K"),
        ("手数料は1.5K€", "手数料は千五百ユーロ", "1.5K€"),
        ("$1,200と3B", "1200ドルと3バイト", None),
        ("条件はcount>=10", "条件はカウント大なりイコール10", "count>=10"),
        ("条件はcount<=10", "条件はカウント小なりイコール10", "count<=10"),
        ("x²>=y²", "エックスの2乗大なりイコールワイの2乗", "x²>=y²"),
        ("x²", "エックスの2乗", "x²"),
        ("Ubuntu 22.04.1を使用", "ウブンツ二十二点ゼロ四点一を使用", "22.04.1"),
        ("Node.js 20.11.1", "ノードジェイエス二十点十一点一", "20.11.1"),
        ("Next.js 20.11.1", "ネクストジェイエス二十点十一点一", "20.11.1"),
        ("Vue.js 3.05.0", "ビュージェイエス三点ゼロ五点ゼロ", "3.05.0"),
        (
            "受付番号は20261207",
            "受付番号はニーゼロニーロクイチニーゼロナナ",
            "受付番号は20261207",
        ),
        (
            "注文番号は20261207",
            "注文番号はニーゼロニーロクイチニーゼロナナ",
            "注文番号は20261207",
        ),
        ("発行日は20261207", "発行日は2026年12月7日", "20261207"),
        (
            "ISO 8601-1:2019を参照",
            "アイエスオー8601ハイフン1コロン二千十九を参照",
            "ISO 8601-1:2019",
        ),
        ("ISO 9001:2015", "アイエスオー9001コロン二千十五", "ISO 9001:2015"),
        ("16:9", "十六タイ九", "16:9"),
        ("静電容量は5F〜10Fです", "静電容量は5ファラドから10ファラドです", "5F〜10F"),
        ("静電容量は5〜10F", "静電容量は5ファラドから10ファラド", "5〜10F"),
        ("受付は4F〜8F", "受付は4階から8階", "4F〜8F"),
        ("抵抗は10mΩ", "抵抗は10ミリオーム", "10mΩ"),
        ("配合比は1:1.5", "配合比は一タイ一点五", "1:1.5"),
        (
            r"C:\ログ\20260401.txt",
            "シーコロンバックスラッシュログバックスラッシュ20260401ドットティーエックスティー",
            r"C:\ログ\20260401.txt",
        ),
        (
            r"C:\ログ",
            "シーコロンバックスラッシュログ",
            r"C:\ログ",
        ),
        (
            "/var/log/2026/04/01",
            "スラッシュバースラッシュログスラッシュ2026スラッシュ04スラッシュ01",
            "/var/log/2026/04/01",
        ),
        (r"\500", "500円", None),
        ("ポンプの流量は5m³/min", "ポンプの流量は5立方メートル毎分", "5m³/min"),
        ("密度は1g/cm³", "密度は1グラムマイ立方センチメートル", "1g/cm³"),
        ("5m³/h", "5立方メートル毎時", "5m³/h"),
        ("硫酸H₂SO₄を使う", "硫酸エイチツーエスオーフォーを使う", "H₂SO₄"),
        ("化学式はH₂SO₄", "化学式はエイチツーエスオーフォー", "H₂SO₄"),
        (
            "化学式はCa(OH)₂",
            "化学式はシーエーカッコオーエイチカッコトジツー",
            "Ca(OH)₂",
        ),
        ("R8年度の予算", "令和8年度の予算", "R8年度"),
        ("H31年4月", "平成31年4月", "H31年"),
        ("T元年", "大正元年", "T元年"),
        ("型番R8", "型番アールエイト", None),
        ("R8.4.1", "令和8年4月1日", "R8.4.1"),
        ("北緯35°41′22″", "北緯35度41分22秒", "35°41′22″"),
        ("東経139°41′", "東経139度41分", "139°41′"),
        ("東経139度41′", "東経139度41分", "139度41′"),
        ("f′", "fプライム", "′"),
        ("--versionを指定", "ハイフンハイフンバージョンを指定", "--version"),
        ("-versionを指定", "ハイフンバージョンを指定", "-version"),
        ("versionを指定", "バージョンを指定", None),
        ("文章—後半", "文章-後半", None),
        ("Dr.Pepperを飲む", "ドクターペッパーを飲む", "Dr.Pepper"),
        ("Mr.Childrenを聴く", "ミスターチルドレンを聴く", "Mr.Children"),
        ("OneDriveとDropbox", "ワンドライブとドロップボックス", "OneDrive"),
        ("受付は9:00-17:30", "受付は九時から十七時30分", "9:00-17:30"),
        ("電話は03-1234-5678", "電話は03-1234-5678", None),
        ("東京都千代田区1-2-3", "東京都千代田区1の2の3", None),
    ],
)
def test_normalizer_distinguishes_notation_from_ordinary_text(
    for_irodori: bool, text: str, expected: str, source_fragment: str | None
) -> None:
    """文脈に合った読みと、対応する原文の区間を返す。"""

    result = normalize_text(text, for_irodori=for_irodori, return_details=True)
    assert result.text == expected
    details = sorted(
        result.details + result.transliterations,
        key=lambda detail: detail.original_start,
    )
    if source_fragment is not None:
        assert source_fragment in [detail.original_text for detail in details]

    original_end = normalized_end = 0
    for detail in details:
        assert original_end <= detail.original_start <= detail.original_end
        assert normalized_end <= detail.normalized_start <= detail.normalized_end
        assert text[detail.original_start : detail.original_end] == detail.original_text
        assert (
            expected[detail.normalized_start : detail.normalized_end]
            == detail.normalized_text
        )
        original_end, normalized_end = detail.original_end, detail.normalized_end


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("text", "expected_reading", "source_fragment"),
    [
        ("前年同期比▲3.2％", "マイナスサンテンニパーセント", "▲3.2％"),
        ("損益は△500万円", "マイナスゴヒャクマンエン", "△500万円"),
        (
            "カード番号は4111 1111 1111 1111",
            "ヨンイチイチイチ、イチイチイチイチ、イチイチイチイチ、イチイチイチイチ",
            "カード番号は4111 1111 1111 1111",
        ),
        ("密度は1g/cm³", "グラムマイリッポーセンチメートル", "1g/cm³"),
    ],
)
def test_normalizer_preserves_spoken_signs_groups_and_units(
    for_irodori: bool, text: str, expected_reading: str, source_fragment: str
) -> None:
    """負号、カード番号の4桁区切り、密度の分母を実際の発音まで渡す。"""

    result = normalize_text(text, for_irodori=for_irodori, return_details=True)
    assert expected_reading in pyopenjtalk.g2p(result.analysis_text, kana=True)
    assert source_fragment in [
        detail.original_text for detail in result.details + result.transliterations
    ]


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("prefix", "original", "normalized", "suffix"),
    [
        ("", "x² - 2x - 1", "エックスの2乗マイナス2エックスマイナス1", ""),
        ("答えは", "x² - 2x - 1", "エックスの2乗マイナス2エックスマイナス1", "です"),
        ("", "m² + 2m²", "エムの2乗プラス2エムの2乗", ""),
        ("損益は", "△$500", "マイナス500ドル", ""),
        ("損益は", "▲ €1,500", "マイナス1500ユーロ", ""),
        ("", "¥500〜", "500円から", "で買う"),
        ("", "500円〜", "500円から", "で買う"),
    ],
)
def test_normalizer_restores_complete_polynomial_and_monetary_amount(
    prefix: str, original: str, normalized: str, suffix: str, for_irodori: bool
) -> None:
    """変換した式や符号付きの金額、金額の下限を1区間として記録し、元の表記を復元する。"""

    text = prefix + original + suffix
    result = normalize_text(text, for_irodori=for_irodori, return_details=True)
    assert result.text == prefix + normalized + suffix
    (detail,) = result.details
    assert (
        text[detail.original_start : detail.original_end]
        == detail.original_text
        == original
    )
    assert (
        result.text[detail.normalized_start : detail.normalized_end]
        == detail.normalized_text
        == normalized
    )
    assert (
        result.text[: detail.normalized_start]
        + detail.original_text
        + result.text[detail.normalized_end :]
        == text
    )


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("tail", "tail_reading"),
    [
        ("2e-3", "零点零零二"),
        ("5 m²", "5平方メートル"),
        ("5㎡", "5平方メートル"),
    ],
)
def test_polynomial_details_keep_the_prefix_before_a_separate_quantity(
    tail: str, tail_reading: str, for_irodori: bool
) -> None:
    """多項式の先頭2項と、その後ろの数量の読みと原文区間を保つ。"""

    result = normalize_text(
        f"x² - 2x + {tail}", for_irodori=for_irodori, return_details=True
    )
    polynomial_reading = "エックスの2乗マイナス2エックス"
    assert (
        result.text
        == result.analysis_text
        == polynomial_reading + "プラス" + tail_reading
    )
    first, *_ = result.details
    assert first.original_text == "x² - 2x"
    assert (
        result.text[first.normalized_start : first.normalized_end] == polynomial_reading
    )
    assert tail in [
        detail.original_text for detail in result.details + result.transliterations
    ]


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("formula", "formula_reading", "date", "date_reading"),
    [
        ("x² + ", "エックスの2乗プラス", "1/2", "1月2日"),
        ("x² - 2x + ", "エックスの2乗マイナス2エックスプラス", "11/2", "11月2日"),
    ],
)
def test_polynomial_details_restore_an_unbroken_slash_date(
    formula: str, formula_reading: str, date: str, date_reading: str, for_irodori: bool
) -> None:
    """多項式に続く日付の読みを保ち、スラッシュ以降を含む原表記を復元する。"""

    result = normalize_text(
        formula + date, for_irodori=for_irodori, return_details=True
    )
    assert result.text == result.analysis_text == formula_reading + date_reading
    assert [detail.original_text for detail in result.details] == [formula, date]
    restored = result.text
    for detail in reversed(result.details):
        restored = (
            restored[: detail.normalized_start]
            + detail.original_text
            + restored[detail.normalized_end :]
        )
    assert restored == formula + date


@pytest.mark.parametrize("for_irodori", [False, True])
@pytest.mark.parametrize(
    ("prefix", "reading"),
    [
        ("x² - ", "エックスの2乗マイナス"),
        ("x² - 2x - ", "エックスの2乗マイナス2エックスマイナス"),
        ("x² + ", "エックスの2乗プラス"),
        ("x² - 2x + ", "エックスの2乗マイナス2エックスプラス"),
    ],
)
def test_polynomial_operator_preserves_the_fraction_as_a_separate_span(
    prefix: str, reading: str, for_irodori: bool
) -> None:
    """分数の直前の加減算を読み、式と分数を別々に元の表記へ戻せるようにする。"""

    source = prefix + "1/64"
    result = normalize_text(source, for_irodori=for_irodori, return_details=True)
    assert result.text == result.analysis_text == reading + "六十四ぶんの一"
    polynomial, fraction = result.details
    assert polynomial.original_text == prefix
    assert fraction.original_text == "1/64"
    assert fraction.category == "number"
    assert polynomial.original_end == fraction.original_start
    assert polynomial.normalized_end == fraction.normalized_start
    restored = result.text
    for detail in reversed(result.details):
        assert (
            source[detail.original_start : detail.original_end] == detail.original_text
        )
        assert (
            restored[detail.normalized_start : detail.normalized_end]
            == detail.normalized_text
        )
        restored = (
            restored[: detail.normalized_start]
            + detail.original_text
            + restored[detail.normalized_end :]
        )
    assert restored == source


@pytest.mark.parametrize("for_irodori", [False, True])
def test_normalizer_source_reconstruction_preserves_transliterated_words(
    for_irodori: bool,
) -> None:
    """発話の照合用に数値を戻す利用先へカタカナ読みを渡す。"""

    text = "GitHubとOpenAIとPayPayとMacBook、配合比は1:1.5"
    result = normalize_text(text, for_irodori=for_irodori, return_details=True)
    assert [detail.original_text for detail in result.transliterations] == [
        "GitHub",
        "OpenAI",
        "PayPay",
        "MacBook",
    ]
    separator = "、" if for_irodori is True else ","
    restored = result.text
    for detail in reversed(result.details):
        restored = (
            restored[: detail.normalized_start]
            + detail.original_text
            + restored[detail.normalized_end :]
        )
    assert (
        restored
        == f"ギットハブとオープンエーアイとペイペイとマックブック{separator}配合比は1:1.5"
    )


@pytest.mark.parametrize("for_irodori", [False, True])
def test_normalizer_context_details_restore_source(for_irodori: bool) -> None:
    """複数の置換を含む文章から、元の順序と位置で元の表記を復元する。"""

    source = "10⁶とA>Bと①②とOneDriveと10⁶と1/2kgと色コードは#09a2BB"
    result = normalize_text(source, for_irodori=for_irodori, return_details=True)
    all_details = sorted(
        result.details + result.transliterations,
        key=lambda detail: detail.original_start,
    )
    assert [detail.original_text for detail in all_details] == [
        "10⁶",
        "A>B",
        "①②",
        "OneDrive",
        "10⁶",
        "1/2kg",
        "#09a2BB",
    ]
    restored = result.text
    for detail in reversed(all_details):
        assert (
            source[detail.original_start : detail.original_end] == detail.original_text
        )
        assert (
            restored[detail.normalized_start : detail.normalized_end]
            == detail.normalized_text
        )
        restored = (
            restored[: detail.normalized_start]
            + detail.original_text
            + restored[detail.normalized_end :]
        )
    assert restored == source


@pytest.mark.parametrize(
    ("text", "restored_text", "sources", "transliterations"),
    [
        ("Python 3.12.1", "パイソン3.12.1", ["3.12.1"], ["Python"]),
        ("Ubuntu 22.04.1", "ウブンツ22.04.1", ["22.04.1"], ["Ubuntu"]),
        ("Next.js 20.11.1", "ネクストジェイエス20.11.1", ["20.11.1"], ["Next.js"]),
        ("List<String>型", "リスト<ストリング>型", ["<", ">"], []),
        ("List<int>型", "リスト<イント>型", ["<", ">"], []),
        ("Vec<u8>", "ベック<ユーエイト>", ["<", ">"], []),
        ("Map<string, int>", "マップ<ストリング、イント>", ["<", ">"], []),
        (
            "Map<String,List<Integer>>型",
            "マップ<ストリング、リスト<インテジャー>>型",
            ["<", "<", ">", ">"],
            [],
        ),
        ("$2K〜$3K", "二千ドルから三千ドル", [], ["$2K", "〜", "$3K"]),
        ("年会費は$2K〜$3K", "年会費は二千ドルから三千ドル", [], ["$2K", "〜", "$3K"]),
        (
            "予算は$2K ～ $3Kです。",
            "予算は二千ドルから三千ドルです。",
            [],
            ["$2K", " ～ ", "$3K"],
        ),
        ("九十九（同十一）年", "九十九（同十一）年", [], []),
        ("前年同期比▲$1.2M", "前年同期比▲$1.2M", ["▲$1.2M"], []),
        ("カード有効期限は05/28", "カード有効期限は05/28", ["05/28"], []),
        ("密度は1g/cm³", "密度は1グラムマイ立方センチメートル", [], ["1g/cm³"]),
        ("密度は1g/cm³。", "密度は1グラムマイ立方センチメートル。", [], ["1g/cm³"]),
        ("面積は2cm²", "面積は2平方センチメートル", [], ["2cm²"]),
    ],
)
def test_normalizer_keeps_pronunciation_when_restoring_source(
    text: str, restored_text: str, sources: list[str], transliterations: list[str]
) -> None:
    """数値や記号を原文に戻すとき、発音に必要な転写と位置対応を保つ。"""

    result = normalize_text(text, for_irodori=True, return_details=True)
    assert [detail.original_text for detail in result.details] == sources
    assert [
        detail.original_text for detail in result.transliterations
    ] == transliterations
    for detail in result.details + result.transliterations:
        assert text[detail.original_start : detail.original_end] == detail.original_text
        assert (
            result.text[detail.normalized_start : detail.normalized_end]
            == detail.normalized_text
        )
    restored = result.text
    for detail in reversed(result.details):
        restored = (
            restored[: detail.normalized_start]
            + detail.original_text
            + restored[detail.normalized_end :]
        )
    assert restored == restored_text


@pytest.mark.parametrize(
    ("text", "normal_text"),
    [
        ("徳島県勝浦町　運動会で", "徳島県勝浦町運動会で"),
        ("熊本県氷川町　", "熊本県氷川町"),
    ],
)
def test_normalizer_keeps_municipality_heading_space_for_analysis(
    text: str, normal_text: str
) -> None:
    """見出しの町村名に続く空白を構文解析へ渡し、SBV2 の文字種制約も保つ。"""

    result = normalize_text(text, return_analysis_text=True)
    assert result.text == normal_text
    assert result.analysis_text == text
    assert normalize_text(text, for_irodori=True) == text


def test_acceptance_list_ignores_prose_containing_kahi() -> None:
    """本文中に「可否」が含まれるだけの行は除外しつつ、一覧見出し・CRLF・競技記録・引用URLを正しく扱う。"""

    assert "マル案内" not in normalize_text(
        "○ 案内\n可否は後日連絡します。", for_irodori=True
    )
    assert "マルペット同伴" in normalize_text(
        "利用可否一覧\n○ ペット同伴\n○ 写真撮影", for_irodori=True
    )
    assert "マル鉛筆" in normalize_text("使用可否\r\n○ 鉛筆", for_irodori=True)
    assert (
        normalize_text("世界記録は1:02です。", for_irodori=True)
        == "世界記録は1分二秒です。"
    )
    assert (
        normalize_text("大会記録は1:02でした。", for_irodori=True)
        == "大会記録は1分二秒でした。"
    )
    quoted_url = normalize_text(
        "'See https://example.com' と表示されます。",
        for_irodori=True,
        return_details=True,
    )
    assert [d.original_text for d in quoted_url.details] == ["https://example.com"]


@pytest.mark.parametrize(
    ("text", "expected_fragment"),
    [
        ("E.T.A.ホフマン", "ETA.ホフマン"),
        ("F.T.フレーリヒ", "FT.フレーリヒ"),
        ("A-BとA.B", "エーハイフンビーとエードットビー"),
        ("THE TAP SHOW", "ザタップショー"),
        ("PISA型読解力", "ピサ型読解力"),
        ("VANを着はじめた", "バンを着はじめた"),
        ("キャンプとBBQ", "キャンプとバーベキュー"),
        ("UFOを見た", "ユーフォーを見た"),
        ("REITを買う", "リートを買う"),
        ("VISAカード", "ビザカード"),
    ],
)
def test_normalizer_preserves_initials_and_uppercase_katakana_words(
    text: str, expected_fragment: str
) -> None:
    """3文字以上の人名イニシャルは途中で区切らず、大文字の英単語はカタカナ辞書の読みのまま維持する。"""

    assert expected_fragment in normalize_text(text)
