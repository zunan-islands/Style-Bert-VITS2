import re
import sys
from collections.abc import Sequence

import pyopenjtalk
from pyopenjtalk import NJDFeature, OpenJTalk

from style_bert_vits2.constants import Languages
from style_bert_vits2.logging import logger
from style_bert_vits2.nlp import bert_models
from style_bert_vits2.nlp.japanese.mora_list import MORA_KATA_TO_MORA_PHONEMES, VOWELS
from style_bert_vits2.nlp.japanese.normalizer import replace_punctuation
from style_bert_vits2.nlp.nanairo_emoji import (
    contains_nanairo_emoji_symbols,
    is_nanairo_emoji_symbol,
    split_text_by_nanairo_emoji_symbols,
)
from style_bert_vits2.nlp.symbols import PUNCTUATIONS


def g2p(
    norm_text: str,
    *,
    analysis_text: str | None = None,
    use_jp_extra: bool = True,
    use_nanairo: bool = False,
    use_tsqyomi: bool = False,
    raise_yomi_error: bool = False,
    jtalk: OpenJTalk | None = None,
) -> tuple[list[str], list[int], list[int], list[str], list[str], list[str]]:
    """
    他で使われるメインの関数。`normalize_text()` で正規化された `norm_text` を受け取り、
    - phones: 音素のリスト（ただし `!` や `,` や `.` など punctuation が含まれうる）
    - tones: アクセントのリスト、0（低）と1（高）からなり、phones と同じ長さ
    - word2ph: 正規化済みテキストの各文字に音素が何個割り当てられるかを表すリスト
    - sep_text: 単語単位の単語のリスト
    - sep_kata: 単語単位の単語のカタカナ読みのリスト
    - sep_kata_with_joshi: 単語単位の単語のカタカナ読みのリスト (助詞を直前の単語に連結している)
    のタプルを返す。
    ただし `phones` と `tones` の最初と終わりに `_` が入り、応じて `word2ph` の最初と最後に 1 が追加される。

    Args:
        norm_text (str): 正規化済みテキスト
        analysis_text (str | None, optional): `normalize_text(return_analysis_text=True)` が返す解析用テキスト。
            指定した場合は pyopenjtalk の形態素解析にこちらを渡し、「一〇一,」の「,」が桁区切りと読まれるのを防ぐ。
            sep_text と word2ph は語ごとに replace_punctuation() を通すので、指定しても norm_text の文字に対応する。
            None の場合は norm_text を形態素解析に渡す。Defaults to None.
        use_jp_extra (bool, optional): False の場合、「ん」の音素を「N」ではなく「n」とする。Defaults to True.
        use_nanairo (bool, optional): Nanairo 専用の絵文字モーラを保持するかどうか。Defaults to False.
        use_tsqyomi (bool): True の場合、ロード済みの tsqyomi で文脈に合う読み候補を選ぶ (デフォルト: False)
        raise_yomi_error (bool, optional): False の場合、読めない文字が「'」として発音される。Defaults to False.
        jtalk (OpenJTalk | None, optional): 未指定時は pyopenjtalk モジュール内部で保持されているインスタンスが自動的に利用される。

    Returns:
        tuple[list[str], list[int], list[int], list[str], list[str], list[str]]:
            - phones: 音素のリスト（ただし `!` や `,` や `.` など punctuation が含まれうる）
            - tones: アクセントのリスト、0（低）と1（高）からなり、phones と同じ長さ
            - word2ph: 正規化済みテキストの各文字に音素が何個割り当てられるかを表すリスト
            - sep_text: 単語単位の単語のリスト
            - sep_kata: 単語単位の単語のカタカナ読みのリスト
            - sep_kata_with_joshi: 単語単位の単語のカタカナ読みのリスト (助詞を直前の単語に連結している)
    """

    # Nanairo 用: 絵文字を1モーラ相当として切り出してから g2p する
    ## OpenJTalk は絵文字を扱えないため、絵文字を punctuation 相当の1モーラ記号として切り離し、
    ## 絵文字以外の部分だけ既存の g2p に通してから結合する
    if use_nanairo is True and contains_nanairo_emoji_symbols(norm_text) is True:
        merged_phones: list[str] = []
        merged_tones: list[int] = []
        merged_word2ph: list[int] = []
        merged_sep_text: list[str] = []
        merged_sep_kata: list[str] = []
        merged_sep_kata_with_joshi: list[str] = []
        segments = split_text_by_nanairo_emoji_symbols(norm_text)
        # 解析用テキストは句読点の文字だけが違うので、絵文字で同じ数の区間に分かれる
        analysis_segments = (
            split_text_by_nanairo_emoji_symbols(analysis_text)
            if analysis_text is not None
            else segments
        )
        assert len(analysis_segments) == len(segments), (
            f"{analysis_text} is not split like {norm_text}"
        )
        for segment, analysis_segment in zip(segments, analysis_segments):
            if not segment:
                continue
            if is_nanairo_emoji_symbol(segment) is True:
                merged_phones.append(segment)
                merged_tones.append(0)
                merged_word2ph.append(1)
                merged_sep_text.append(segment)
                merged_sep_kata.append(segment)
                merged_sep_kata_with_joshi.append(segment)
                continue
            (
                segment_phones,
                segment_tones,
                segment_word2ph,
                segment_sep_text,
                segment_sep_kata,
                segment_sep_kata_with_joshi,
            ) = g2p(
                segment,
                analysis_text=analysis_segment,
                use_jp_extra=use_jp_extra,
                use_nanairo=False,
                use_tsqyomi=use_tsqyomi,
                raise_yomi_error=raise_yomi_error,
                jtalk=jtalk,
            )
            merged_phones.extend(segment_phones[1:-1])
            merged_tones.extend(segment_tones[1:-1])
            merged_word2ph.extend(segment_word2ph[1:-1])
            merged_sep_text.extend(segment_sep_text)
            merged_sep_kata.extend(segment_sep_kata)
            merged_sep_kata_with_joshi.extend(segment_sep_kata_with_joshi)

        phones = ["_", *merged_phones, "_"]
        tones = [0, *merged_tones, 0]
        word2ph = [1, *merged_word2ph, 1]
        if not use_jp_extra:
            phones = [phone if phone != "N" else "n" for phone in phones]
        assert len(phones) == sum(word2ph), f"{len(phones)} != {sum(word2ph)}"
        return (
            phones,
            tones,
            word2ph,
            merged_sep_text,
            merged_sep_kata,
            merged_sep_kata_with_joshi,
        )

    # pyopenjtalk のフルコンテキストラベルを使ってアクセントを取り出すと、punctuation の位置が消えてしまい情報が失われてしまう：
    # 「こんにちは、世界。」と「こんにちは！世界。」と「こんにちは！！！？？？世界……。」は全て同じになる。
    # よって、まず punctuation 無しの音素とアクセントのリストを作り、
    # それとは別に pyopenjtalk.run_frontend() で得られる音素リスト（こちらは punctuation が保持される）を使い、
    # アクセント割当をしなおすことによって punctuation を含めた音素とアクセントのリストを作る。

    # OpenJTalk から NJDFeature のリストを取得
    ## 解析用テキストがあれば、句読点を「、」「。」のまま渡し、直前の数字が桁区切りや小数点と読まれないようにする
    njd_features = pyopenjtalk.run_frontend(
        analysis_text if analysis_text is not None else norm_text,
        use_tsqyomi=use_tsqyomi,
        jtalk=jtalk,
    )

    # punctuation がすべて消えた、音素とアクセントのタプルのリスト（「ん」は「N」）
    phone_tone_list_wo_punct = __g2phone_tone_wo_punct(njd_features, jtalk=jtalk)

    # sep_text: 単語単位の単語のリスト
    # sep_kata: 単語単位の単語のカタカナ読みのリスト、読めない文字は raise_yomi_error=True なら例外、False なら読めない文字を「'」として返ってくる
    # sep_kata_with_joshi: sep_kata と同様だが、助詞を直前の単語に連結している
    sep_text, sep_kata, sep_kata_with_joshi = text_to_sep_kata(
        norm_text,
        njd_features=njd_features,
        use_nanairo=use_nanairo,
        raise_yomi_error=raise_yomi_error,
        use_tsqyomi=use_tsqyomi,
        jtalk=jtalk,
    )

    # sep_phonemes: 各単語ごとの音素のリストのリスト
    sep_phonemes = __handle_long([__kata_to_phoneme_list(i) for i in sep_kata])

    # phone_w_punct: sep_phonemes を結合した、punctuation を元のまま保持した音素列
    phone_w_punct: list[str] = []
    for i in sep_phonemes:
        phone_w_punct += i

    # punctuation 無しのアクセント情報を使って、punctuation を含めたアクセント情報を作る
    phone_tone_list = __align_tones(phone_w_punct, phone_tone_list_wo_punct)
    # logger.debug(f"phone_tone_list:\n{phone_tone_list}")

    # word2ph は厳密な解答は不可能なので（「今日」「眼鏡」等の熟字訓が存在）、
    # Bert-VITS2 では、単語単位の分割を使って、単語の文字ごとにだいたい均等に音素を分配する

    # sep_text から各単語の BERT トークン数を算出し、音素を語内の文字へ均等っぽく分配する
    word_token_counts = count_word_tokens(sep_text, use_nanairo=False)
    word2ph = []
    for word_len, phoneme in zip(word_token_counts, sep_phonemes):
        phone_len = len(phoneme)
        word2ph += __distribute_phone(phone_len, word_len)

    # 最初と最後に `_` 記号を追加、アクセントは 0（低）、word2ph もそれに合わせて追加
    phone_tone_list = [("_", 0)] + phone_tone_list + [("_", 0)]
    word2ph = [1] + word2ph + [1]

    phones = [phone for phone, _ in phone_tone_list]
    tones = [tone for _, tone in phone_tone_list]

    assert len(phones) == sum(word2ph), f"{len(phones)} != {sum(word2ph)}"

    # use_jp_extra でない場合は「N」を「n」に変換
    if not use_jp_extra:
        phones = [phone if phone != "N" else "n" for phone in phones]

    return phones, tones, word2ph, sep_text, sep_kata, sep_kata_with_joshi


def text_to_sep_kata(
    norm_text: str,
    *,
    njd_features: list[NJDFeature] | None = None,
    use_nanairo: bool = False,
    raise_yomi_error: bool = False,
    use_tsqyomi: bool = False,
    jtalk: OpenJTalk | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """
    `normalize_text` で正規化済みの `norm_text` を受け取り、それを単語分割し、
    分割された単語リストとその読み（カタカナ or 記号1文字）のリストのタプルを返す。
    単語分割結果は、`g2p()` の `word2ph` で1文字あたりに割り振る音素記号の数を決めるために使う。
    例:
    `私はそう思う!って感じ?` →
    ["私", "は", "そう", "思う", "!", "って", "感じ", "?"], ["ワタシ", "ワ", "ソー", "オモウ", "!", "ッテ", "カンジ", "?"]

    Args:
        norm_text (str): 正規化済みテキスト
        njd_features (list[NJDFeature] | None, optional): pyopenjtalk.run_frontend() の結果。None の場合は内部で実行する。
        use_nanairo (bool, optional): Nanairo 専用の絵文字モーラを保持するかどうか。Defaults to False.
        raise_yomi_error (bool, optional): False の場合、読めない文字が「'」として発音される。Defaults to False.
        use_tsqyomi (bool): True の場合、ロード済みの tsqyomi で文脈に合う読み候補を選ぶ (デフォルト: False)
        jtalk (OpenJTalk | None, optional): 未指定時は pyopenjtalk モジュール内部で保持されているインスタンスが自動的に利用される。

    Returns:
        tuple[list[str], list[str], list[str]]: 分割された単語リストと、その読み（カタカナ or 記号1文字）のリスト、助詞を連結した読みのリスト
    """

    # Nanairo では、絵文字を 1 文字の記号トークンとして単語分割結果にそのまま残す
    # text_to_sep_kata() を単体で呼ぶ場合でも g2p() と同じ分割境界になり、word2ph の対応ずれを防ぐ
    if use_nanairo is True and contains_nanairo_emoji_symbols(norm_text) is True:
        merged_sep_text: list[str] = []
        merged_sep_kata: list[str] = []
        merged_sep_kata_with_joshi: list[str] = []
        for segment in split_text_by_nanairo_emoji_symbols(norm_text):
            if not segment:
                continue
            if is_nanairo_emoji_symbol(segment) is True:
                merged_sep_text.append(segment)
                merged_sep_kata.append(segment)
                merged_sep_kata_with_joshi.append(segment)
                continue
            (
                segment_sep_text,
                segment_sep_kata,
                segment_sep_kata_with_joshi,
            ) = text_to_sep_kata(
                segment,
                njd_features=None,
                use_nanairo=False,
                raise_yomi_error=raise_yomi_error,
                use_tsqyomi=use_tsqyomi,
                jtalk=jtalk,
            )
            merged_sep_text.extend(segment_sep_text)
            merged_sep_kata.extend(segment_sep_kata)
            merged_sep_kata_with_joshi.extend(segment_sep_kata_with_joshi)
        return merged_sep_text, merged_sep_kata, merged_sep_kata_with_joshi

    # njd_features: OpenJTalkの解析結果
    if njd_features is None:
        njd_features = pyopenjtalk.run_frontend(
            norm_text,
            use_tsqyomi=use_tsqyomi,
            jtalk=jtalk,
        )
    sep_text: list[str] = []
    sep_kata: list[str] = []
    sep_kata_with_joshi: list[str] = []  # 助詞を分けずに連結した sep_kata (例: "鉛筆", "を" -> "鉛筆を") # fmt: skip

    for parts in njd_features:
        # word: 実際の単語の文字列
        # yomi: その読み、但し無声化サインの`’`は除去
        word, yomi = (
            replace_punctuation(parts["string"]),
            parts["pron"].replace("’", ""),
        )
        # OpenJTalk が無音と判定した顔文字は、BERT の表層にも音素列にも含めない
        if yomi == "" and parts["pos_group1"] == "顔文字":
            continue
        """
        ここで `yomi` の取りうる値は以下の通りのはず。
        - `word` が通常単語 → 通常の読み（カタカナ）
            （カタカナからなり、長音記号も含みうる、`アー` 等）
        - `word` が `ー` から始まる → `ーラー` や `ーーー` など
        - `word` が句読点や空白等 → `、`
        - `word` が punctuation の繰り返し → 全角にしたもの
        基本的に punctuation は1文字ずつ分かれるが、何故かある程度連続すると1つにまとまる。
        他にも `word` が読めないキリル文字アラビア文字等が来ると `、` になるが、正規化でこの場合は起きないはず。
        また元のコードでは `yomi` が空白の場合の処理があったが、これは起きないはず。
        処理すべきは `yomi` が `、` の場合のみのはず。
        """
        assert yomi != "", f"Empty yomi: {word}"
        # コアは「1・2年生」の数を並べる中黒に「数の区切り」の印を付け、休止を置かずに読む
        ## 音素列にも休止の「,」を入れず、正規化済みテキストの「,」1文字には音素を割り当てない
        if parts["pos_group3"] == "数の区切り":
            yomi = ""
        elif yomi == "、":
            # スラッシュは pyopenjtalk での形態素解析処理で重要なので例外的に正規化後も残しており、
            # ここでスラッシュが返ってきている場合はスラッシュを含めた辞書エントリに引っ掛からなかったということなので、
            # 通常通り "/" を "." 扱いで処理する
            if word == "/":
                yomi = "."
            # pyopenjtalk のバグを避けるために意図的に残した Long EM Dash が残っている場合は "-" (半角ハイフン) に変換
            elif word == "—":
                yomi = "-"
            # word は正規化されているので、`.`, `,`, `!`, `'`, `-`, `--` のいずれか
            elif not set(word).issubset(set(PUNCTUATIONS)):  # 記号繰り返しか判定
                # ここは pyopenjtalk が読めない文字等のときに起こる
                ## 例外を送出する場合
                if raise_yomi_error:
                    raise YomiError(f"Cannot read: {word} in:\n{norm_text}")
                ## 例外を送出しない場合
                ## 読めない文字は「'」として扱う
                logger.warning(
                    f'Cannot read: {word} in:\n{norm_text}, replaced with "\'"'
                )
                # word の文字数分「'」を追加
                yomi = "'" * len(word)
            else:
                # yomi は元の記号のままに変更
                yomi = word
        elif yomi == "！":
            assert word == "!", f"yomi `！` comes from: {word}"
            yomi = "!"
        elif yomi == "？":
            assert word == "?", f"yomi `？` comes from: {word}"
            yomi = "?"
        sep_text.append(word)
        sep_kata.append(yomi)

        # この単語が助詞 or 助動詞のときは前の要素に連結
        if parts["pos"] in ["助詞", "助動詞"] and len(sep_kata_with_joshi) > 0:
            sep_kata_with_joshi[-1] += yomi
        else:
            sep_kata_with_joshi.append(yomi)

    return sep_text, sep_kata, sep_kata_with_joshi


def count_word_tokens(
    sep_text: Sequence[str],
    *,
    use_nanairo: bool = False,
) -> list[int]:
    """
    単語単位の文字列リストについて、各語が BERT トークナイザ上で何トークンに対応するかを集計する。

    Args:
        sep_text (Sequence[str]): 単語単位の文字列リスト
        use_nanairo (bool): True の場合、Nanairo 専用の絵文字記号を 1 トークンとして扱う (デフォルト: False)

    Returns:
        list[int]: 各語に対応するトークン数のリスト
    """

    token_counts: list[int] = []
    tokenizer = None
    for word in sep_text:
        if word in PUNCTUATIONS or (
            use_nanairo is True and is_nanairo_emoji_symbol(word) is True
        ):
            token_counts.append(1)
        else:
            if tokenizer is None:
                tokenizer = bert_models.load_tokenizer(Languages.JP)
            token_counts.append(len(tokenizer.tokenize(word)))
    return token_counts


def is_symbol_phone(phone: str) -> bool:
    """
    音素が句読点記号または Nanairo 専用の絵文字記号であるかを判定する。

    Args:
        phone (str): 判定対象の音素または記号

    Returns:
        bool: 句読点記号または Nanairo 専用の絵文字記号であれば True、通常の音素であれば False
    """

    return phone in PUNCTUATIONS or is_nanairo_emoji_symbol(phone) is True


def adjust_word2ph(
    word2ph: list[int],
    generated_phone: list[str],
    given_phone: list[str],
    *,
    word_token_counts: Sequence[int] | None = None,
) -> list[int]:
    """
    `g2p()` で得られた `word2ph` を、`generated_phone` と `given_phone` の系列アライメント結果に基づいて再配分する。
    各生成音素が属する語を基準に重み付き編集距離で `given_phone` を語単位へ射影し、
    各語に集まった音素数を学習時の `g2p()` と同じ `__distribute_phone()` で語内の文字へ配り直す。
    音素が削除された語には 0 を割り当て、下流の BERT 特徴量展開と音素列長の整合を保つ。

    Args:
        word2ph (list[int]): 正規化済みテキストの各文字に音素が何個割り当てられるかを表すリスト (前後ダミー要素込み)
        generated_phone (list[str]): 生成された音素のリスト (前後ダミー要素込み)
        given_phone (list[str]): 与えられた音素のリスト (前後ダミー要素込み)
        word_token_counts (Sequence[int] | None): `sep_text` の各語に対応するトークン数のリスト (未指定時は 1 文字を 1 語として扱う)

    Returns:
        list[int]: `given_phone` の長さと合計が一致するよう再配分された `word2ph` のリスト
    """

    def align_phone_block_dp(
        gen_block: Sequence[str],
        giv_block: Sequence[str],
        gen_offset: int,
        giv_offset: int,
    ) -> list[tuple[str, int | None, int | None]]:
        """
        重み付き編集距離 DP で差分区間をアライメントし、左から右への操作列を返す。
        記号・絵文字と通常音素の異種置換コストを削除と挿入の合計 (2) より高く設定し、
        記号の削除と通常音素の置換を明確に分離する。
        セル数が上限を超える極端な長文では対角線周囲の帯域付き DP に自動で切り替え、
        バックトラック表を 1 セル 1 バイトで保持することで計算時間とメモリ消費を抑える。

        Args:
            gen_block (Sequence[str]): 差分区間の生成音素列
            giv_block (Sequence[str]): 差分区間の指定音素列
            gen_offset (int): `inner_generated_phone` における `gen_block` の開始位置
            giv_offset (int): `inner_given_phone` における `giv_block` の開始位置

        Returns:
            list[tuple[str, int | None, int | None]]: `(op_kind, gen_idx, giv_idx)` の操作列
        """

        MAX_DP_CELLS = 400_000
        MIN_DP_HALF_BAND = 32
        DP_INF = 10**9
        OP_MATCH = 0
        OP_INS = 1
        OP_DEL = 2
        OP_SUB = 3

        n = len(gen_block)
        m = len(giv_block)
        gen_is_symbol = [is_symbol_phone(phone) for phone in gen_block]
        giv_is_symbol = [is_symbol_phone(phone) for phone in giv_block]

        # セル数が上限以内なら全探索し、上限を超える極端な長文のみ対角線周囲の帯域へ制限する
        if (n + 1) * (m + 1) <= MAX_DP_CELLS:
            row_los = [0] * (n + 1)
            row_his = [m] * (n + 1)
        else:
            min_half_band = max(MIN_DP_HALF_BAND, (m + n - 1) // n + 1)
            half_band = max(min_half_band, MAX_DP_CELLS // (2 * (n + 1)))
            row_los = [0] * (n + 1)
            row_his = [0] * (n + 1)
            for i in range(n + 1):
                center = (i * m) // n
                row_los[i] = max(0, center - half_band)
                row_his[i] = min(m, center + half_band)

        backtrace: list[bytearray] = []

        # i = 0 行 (先頭からの純粋な挿入) を初期化する
        row0_hi = row_his[0]
        prev_lo = 0
        prev_hi = row0_hi
        prev_row = list(range(row0_hi + 1))
        row0_ops = bytearray(row0_hi + 1)
        for j in range(1, row0_hi + 1):
            row0_ops[j] = OP_INS
        backtrace.append(row0_ops)

        # 1 行ずつ前進計算し、1 セル 1 バイトの操作コードだけをバックトラック表へ記録する
        for i in range(1, n + 1):
            gen_phone = gen_block[i - 1]
            gen_symbol = gen_is_symbol[i - 1]
            curr_lo = row_los[i]
            curr_hi = row_his[i]
            width = curr_hi - curr_lo + 1
            curr_row = [DP_INF] * width
            curr_ops = bytearray(width)

            for j in range(curr_lo, curr_hi + 1):
                offset = j - curr_lo
                if j == 0:
                    curr_row[offset] = i
                    curr_ops[offset] = OP_DEL
                    continue

                sub_cost = (
                    0
                    if gen_phone == giv_block[j - 1]
                    else (1 if gen_symbol == giv_is_symbol[j - 1] else 3)
                )
                diag_cost = (
                    prev_row[j - 1 - prev_lo] + sub_cost
                    if prev_lo <= j - 1 <= prev_hi
                    else DP_INF
                )
                del_cost = (
                    prev_row[j - prev_lo] + 1 if prev_lo <= j <= prev_hi else DP_INF
                )
                ins_cost = curr_row[offset - 1] + 1 if offset > 0 else DP_INF

                # 完全一致を最優先し、置換より挿入を先に取ることで伸長分を置換語の直後へ寄せる
                min_cost = diag_cost
                if ins_cost < min_cost:
                    min_cost = ins_cost
                if del_cost < min_cost:
                    min_cost = del_cost

                curr_row[offset] = min_cost
                if sub_cost == 0 and diag_cost == min_cost:
                    curr_ops[offset] = OP_MATCH
                elif ins_cost == min_cost:
                    curr_ops[offset] = OP_INS
                elif del_cost == min_cost:
                    curr_ops[offset] = OP_DEL
                else:
                    curr_ops[offset] = OP_SUB

            backtrace.append(curr_ops)
            prev_row = curr_row
            prev_lo = curr_lo
            prev_hi = curr_hi

        ops_rev: list[tuple[str, int | None, int | None]] = []
        i = n
        j = m
        while i > 0 or j > 0:
            op = backtrace[i][j - row_los[i]]
            if op == OP_MATCH:
                ops_rev.append(("match", gen_offset + i - 1, giv_offset + j - 1))
                i -= 1
                j -= 1
            elif op == OP_INS:
                ops_rev.append(("ins", None, giv_offset + j - 1))
                j -= 1
            elif op == OP_DEL:
                ops_rev.append(("del", gen_offset + i - 1, None))
                i -= 1
            else:
                ops_rev.append(("sub", gen_offset + i - 1, giv_offset + j - 1))
                i -= 1
                j -= 1

        ops_rev.reverse()
        return ops_rev

    # word2ph・generated_phone・given_phone の先頭と末尾にはダミー要素 (1 / "_") が入っているため、内部要素だけを取り出す
    inner_word2ph = word2ph[1:-1]
    inner_generated_phone = generated_phone[1:-1]
    inner_given_phone = given_phone[1:-1]

    # 本文トークンが存在しない場合はダミー要素のみを返す
    if len(inner_word2ph) == 0:
        return [1, 1]

    # 語ごとの文字スロット数を確定する (未指定時は 1 文字を 1 語として扱い、既存の 3 引数呼び出しと互換を保つ)
    if word_token_counts is None:
        resolved_word_slots = [1] * len(inner_word2ph)
    else:
        # __distribute_phone() は n_word == 0 のときに長さ 1 のリストを返すため、0 トークンの語も 1 スロットとして数える
        resolved_word_slots = [
            token_count if token_count > 0 else 1 for token_count in word_token_counts
        ]
        if sum(resolved_word_slots) != len(inner_word2ph):
            raise ValueError(
                f"Sum of word_token_counts ({sum(resolved_word_slots)}) != len(inner_word2ph) ({len(inner_word2ph)})"
            )

    # 生成音素の各インデックスがどの語に属するかを展開する
    phone_to_word: list[int] = []
    char_offset = 0
    for word_idx, slot_count in enumerate(resolved_word_slots):
        word_phone_total = sum(inner_word2ph[char_offset : char_offset + slot_count])
        phone_to_word.extend([word_idx] * word_phone_total)
        char_offset += slot_count

    if len(phone_to_word) != len(inner_generated_phone):
        raise ValueError(
            f"Sum of inner word2ph ({len(phone_to_word)}) != len(inner_generated_phone) ({len(inner_generated_phone)})"
        )

    gen_len = len(inner_generated_phone)
    giv_len = len(inner_given_phone)

    # 先頭から一致する共通接頭辞の長さを求める
    prefix_len = 0
    max_prefix = min(gen_len, giv_len)
    while (
        prefix_len < max_prefix
        and inner_generated_phone[prefix_len] == inner_given_phone[prefix_len]
    ):
        prefix_len += 1

    # 末尾から一致する共通接尾辞の長さを求める
    suffix_len = 0
    max_suffix = min(gen_len - prefix_len, giv_len - prefix_len)
    while (
        suffix_len < max_suffix
        and inner_generated_phone[gen_len - 1 - suffix_len]
        == inner_given_phone[giv_len - 1 - suffix_len]
    ):
        suffix_len += 1

    # 共通の前後を除いた差分区間をアライメントし、操作列を左から右へ並べる
    gen_mid = inner_generated_phone[prefix_len : gen_len - suffix_len]
    giv_mid = inner_given_phone[prefix_len : giv_len - suffix_len]
    mid_gen_len = len(gen_mid)
    mid_giv_len = len(giv_mid)

    # 操作列の各要素は (op_kind, gen_idx_or_none, giv_idx_or_none) とする
    ops: list[tuple[str, int | None, int | None]] = [
        ("match", idx, idx) for idx in range(prefix_len)
    ]

    if mid_gen_len == 0 and mid_giv_len > 0:
        for j in range(mid_giv_len):
            ops.append(("ins", None, prefix_len + j))
    elif mid_gen_len > 0 and mid_giv_len == 0:
        for i in range(mid_gen_len):
            ops.append(("del", prefix_len + i, None))
    elif mid_gen_len > 0 and mid_giv_len > 0:
        ops.extend(align_phone_block_dp(gen_mid, giv_mid, prefix_len, prefix_len))

    for offset in range(suffix_len):
        gen_idx = gen_len - suffix_len + offset
        giv_idx = giv_len - suffix_len + offset
        ops.append(("match", gen_idx, giv_idx))

    # まず一致と置換を対応する語へ集計し、各操作位置から見た直左・直右の残存音素 (word_idx, is_symbol) を記録する
    word_phone_counts = [0] * len(resolved_word_slots)
    op_count = len(ops)
    left_kept: list[tuple[int, bool] | None] = [None] * op_count
    right_kept: list[tuple[int, bool] | None] = [None] * op_count

    last_kept: tuple[int, bool] | None = None
    for idx, (op_kind, gen_idx, _) in enumerate(ops):
        if op_kind in ("match", "sub") and gen_idx is not None:
            word_idx = phone_to_word[gen_idx]
            word_phone_counts[word_idx] += 1
            last_kept = (word_idx, is_symbol_phone(inner_generated_phone[gen_idx]))
        left_kept[idx] = last_kept

    next_kept: tuple[int, bool] | None = None
    for idx in range(op_count - 1, -1, -1):
        op_kind, gen_idx, _ = ops[idx]
        if op_kind in ("match", "sub") and gen_idx is not None:
            next_kept = (
                phone_to_word[gen_idx],
                is_symbol_phone(inner_generated_phone[gen_idx]),
            )
        right_kept[idx] = next_kept

    # 連続する挿入区間は直左・直右の残存語の間で単調に分割して帰属させ、挿入順と語の並びを一致させる
    fallback_word = phone_to_word[0] if len(phone_to_word) > 0 else 0
    idx = 0
    while idx < op_count:
        if ops[idx][0] != "ins":
            idx += 1
            continue

        # 同じ残存語ペアの間に並ぶ挿入 (間に del を挟む場合を含む) を 1 つの区間として集める
        run_giv_indices: list[int] = []
        left_candidate = left_kept[idx]
        right_candidate = right_kept[idx]
        while idx < op_count and ops[idx][0] in ("ins", "del"):
            op_kind, _, giv_idx = ops[idx]
            if op_kind == "ins" and giv_idx is not None:
                run_giv_indices.append(giv_idx)
            idx += 1

        run_len = len(run_giv_indices)
        if left_candidate is not None and right_candidate is not None:
            if left_candidate[1] != right_candidate[1]:
                # 記号と通常音素の境界では、先頭から左語と同種が続く範囲だけを左語へ、残りを右語へ割り当てる
                left_prefix_len = 0
                while (
                    left_prefix_len < run_len
                    and is_symbol_phone(
                        inner_given_phone[run_giv_indices[left_prefix_len]]
                    )
                    == left_candidate[1]
                ):
                    left_prefix_len += 1
                word_phone_counts[left_candidate[0]] += left_prefix_len
                word_phone_counts[right_candidate[0]] += run_len - left_prefix_len
            else:
                word_phone_counts[left_candidate[0]] += run_len
        elif left_candidate is not None:
            word_phone_counts[left_candidate[0]] += run_len
        elif right_candidate is not None:
            word_phone_counts[right_candidate[0]] += run_len
        else:
            word_phone_counts[fallback_word] += run_len

    # 各語に集まった音素数を、学習時の g2p() と同じ __distribute_phone() で語内の文字へ再配分する
    adjusted_word2ph: list[int] = []
    for word_idx, slot_count in enumerate(resolved_word_slots):
        adjusted_word2ph.extend(
            __distribute_phone(word_phone_counts[word_idx], slot_count)
        )

    # 先頭と末尾のダミー要素を復元して返す
    return [1] + adjusted_word2ph + [1]


def __g2phone_tone_wo_punct(
    njd_features: list[NJDFeature],
    jtalk: OpenJTalk | None = None,
) -> list[tuple[str, int]]:
    """
    テキストに対して、音素とアクセント（0か1）のペアのリストを返す。
    ただし「!」「.」「?」等の非音素記号 (punctuation) は全て消える（ポーズ記号も残さない）。
    非音素記号を含める処理は `align_tones()` で行われる。
    また「っ」は「q」に、「ん」は「N」に変換される。
    例: "こんにちは、世界ー。。元気？！" →
    [('k', 0), ('o', 0), ('N', 1), ('n', 1), ('i', 1), ('ch', 1), ('i', 1), ('w', 1), ('a', 1), ('s', 1), ('e', 1), ('k', 0), ('a', 0), ('i', 0), ('i', 0), ('g', 1), ('e', 1), ('N', 0), ('k', 0), ('i', 0)]

    Args:
        njd_features (list[NJDFeature]): pyopenjtalk.run_frontend() の結果
        jtalk (OpenJTalk | None, optional): 未指定時は pyopenjtalk モジュール内部で保持されているインスタンスが自動的に利用される。

    Returns:
        list[tuple[str, int]]: 音素とアクセントのペアのリスト
    """

    prosodies = __pyopenjtalk_g2p_prosody(
        njd_features, drop_unvoiced_vowels=True, jtalk=jtalk
    )
    # logger.debug(f"prosodies: {prosodies}")
    result: list[tuple[str, int]] = []
    current_phrase: list[tuple[str, int]] = []
    current_tone = 0

    for i, letter in enumerate(prosodies):
        # 特殊記号の処理

        # 文頭記号、無視する
        if letter == "^":
            assert i == 0, "Unexpected ^"
        # アクセント句の終わりに来る記号
        elif letter in ("$", "?", "_", "#"):
            # 保持しているフレーズを、アクセント数値を 0-1 に修正し結果に追加
            result.extend(__fix_phone_tone(current_phrase))
            # 末尾に来る終了記号、無視（文中の疑問文は `_` になる）
            if letter in ("$", "?"):
                assert i == len(prosodies) - 1, f"Unexpected {letter}"
            # あとは "_"（ポーズ）と "#"（アクセント句の境界）のみ
            # これらは残さず、次のアクセント句に備える。
            current_phrase = []
            # 0 を基準点にしてそこから上昇・下降する（負の場合は上の `fix_phone_tone` で直る）
            current_tone = 0
        # アクセント上昇記号
        elif letter == "[":
            current_tone = current_tone + 1
        # アクセント下降記号
        elif letter == "]":
            current_tone = current_tone - 1
        # それ以外は通常の音素
        else:
            if letter == "cl":  # 「っ」の処理
                letter = "q"
            # elif letter == "N":  # 「ん」の処理
            #     letter = "n"
            current_phrase.append((letter, current_tone))

    return result


__PYOPENJTALK_G2P_PROSODY_A1_PATTERN = re.compile(r"/A:([0-9\-]+)\+")
__PYOPENJTALK_G2P_PROSODY_A2_PATTERN = re.compile(r"\+(\d+)\+")
__PYOPENJTALK_G2P_PROSODY_A3_PATTERN = re.compile(r"\+(\d+)/")
__PYOPENJTALK_G2P_PROSODY_E3_PATTERN = re.compile(r"!(\d+)_")
__PYOPENJTALK_G2P_PROSODY_F1_PATTERN = re.compile(r"/F:(\d+)_")
__PYOPENJTALK_G2P_PROSODY_P3_PATTERN = re.compile(r"\-(.*?)\+")


def __pyopenjtalk_g2p_prosody(
    njd_features: list[NJDFeature],
    drop_unvoiced_vowels: bool = True,
    jtalk: OpenJTalk | None = None,
) -> list[str]:
    """
    ESPnet の実装から引用。直接 NJDFeature のリストを受け取る形に変更した。「ん」は「N」なことに注意。
    ref: https://github.com/espnet/espnet/blob/master/espnet2/text/phoneme_tokenizer.py
    ------------------------------------------------------------------------------------------

    Extract phoneme + prosody symbol sequence from input full-context labels.

    The algorithm is based on `Prosodic features control by symbols as input of
    sequence-to-sequence acoustic modeling for neural TTS`_ with some r9y9's tweaks.

    Args:
        njd_features (list[NJDFeature]): result of pyopenjtalk.run_frontend().
        drop_unvoiced_vowels (bool): whether to drop unvoiced vowels.
        jtalk (OpenJTalk | None, optional): OpenJTalk instance.

    Returns:
        List[str]: List of phoneme + prosody symbols.

    Examples:
        >>> from espnet2.text.phoneme_tokenizer import pyopenjtalk_g2p_prosody
        >>> pyopenjtalk_g2p_prosody("こんにちは。")
        ['^', 'k', 'o', '[', 'N', 'n', 'i', 'ch', 'i', 'w', 'a', '$']

    .. _`Prosodic features control by symbols as input of sequence-to-sequence acoustic
        modeling for neural TTS`: https://doi.org/10.1587/transinf.2020EDP7104
    """

    def _numeric_feature_by_regex(pattern: re.Pattern[str], s: str) -> int:
        match = pattern.search(s)
        if match is None:
            return -50
        return int(match.group(1))

    labels = pyopenjtalk.make_label(njd_features, jtalk=jtalk)
    N = len(labels)

    phones = []
    for n in range(N):
        lab_curr = labels[n]

        # current phoneme
        p3 = __PYOPENJTALK_G2P_PROSODY_P3_PATTERN.search(lab_curr).group(1)  # type: ignore
        # deal unvoiced vowels as normal vowels
        if drop_unvoiced_vowels and p3 in "AEIOU":
            p3 = p3.lower()

        # deal with sil at the beginning and the end of text
        if p3 == "sil":
            assert n == 0 or n == N - 1
            if n == 0:
                phones.append("^")
            elif n == N - 1:
                # check question form or not
                e3 = _numeric_feature_by_regex(
                    __PYOPENJTALK_G2P_PROSODY_E3_PATTERN, lab_curr
                )
                if e3 == 0:
                    phones.append("$")
                elif e3 == 1:
                    phones.append("?")
            continue
        elif p3 == "pau":
            phones.append("_")
            continue
        else:
            phones.append(p3)

        # accent type and position info (forward or backward)
        a1 = _numeric_feature_by_regex(__PYOPENJTALK_G2P_PROSODY_A1_PATTERN, lab_curr)
        a2 = _numeric_feature_by_regex(__PYOPENJTALK_G2P_PROSODY_A2_PATTERN, lab_curr)
        a3 = _numeric_feature_by_regex(__PYOPENJTALK_G2P_PROSODY_A3_PATTERN, lab_curr)

        # number of mora in accent phrase
        f1 = _numeric_feature_by_regex(__PYOPENJTALK_G2P_PROSODY_F1_PATTERN, lab_curr)

        a2_next = _numeric_feature_by_regex(
            __PYOPENJTALK_G2P_PROSODY_A2_PATTERN, labels[n + 1]
        )
        # accent phrase border
        if a3 == 1 and a2_next == 1 and p3 in "aeiouAEIOUNcl":
            phones.append("#")
        # pitch falling
        elif a1 == 0 and a2_next == a2 + 1 and a2 != f1:
            phones.append("]")
        # pitch rising
        elif a2 == 1 and a2_next == 2:
            phones.append("[")

    return phones


def __fix_phone_tone(phone_tone_list: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """
    `phone_tone_list` の tone（アクセントの値）を 0 か 1 の範囲に修正する。
    例: [(a, 0), (i, -1), (u, -1)] → [(a, 1), (i, 0), (u, 0)]

    Args:
        phone_tone_list (list[tuple[str, int]]): 音素とアクセントのペアのリスト

    Returns:
        list[tuple[str, int]]: 修正された音素とアクセントのペアのリスト
    """

    tone_values = set(tone for _, tone in phone_tone_list)
    if len(tone_values) == 1:
        assert tone_values == {0}, tone_values
        return phone_tone_list
    elif len(tone_values) == 2:
        if tone_values == {0, 1}:
            return phone_tone_list
        elif tone_values == {-1, 0}:
            return [
                (letter, 0 if tone == -1 else 1) for letter, tone in phone_tone_list
            ]
        else:
            raise ValueError(f"Unexpected tone values: {tone_values}")
    else:
        raise ValueError(f"Unexpected tone values: {tone_values}")


def __handle_long(sep_phonemes: list[list[str]]) -> list[list[str]]:
    """
    フレーズごとに分かれた音素（長音記号がそのまま）のリストのリスト `sep_phonemes` を受け取り、
    その長音記号を処理して、音素のリストのリストを返す。
    基本的には直前の音素を伸ばすが、直前の音素が母音でない場合もしくは冒頭の場合は、
    おそらく長音記号とダッシュを勘違いしていると思われるので、ダッシュに対応する音素 `-` に変換する。

    Args:
        sep_phonemes (list[list[str]]): フレーズごとに分かれた音素のリストのリスト

    Returns:
        list[list[str]]: 長音記号を処理した音素のリストのリスト
    """

    for i in range(len(sep_phonemes)):
        if len(sep_phonemes[i]) == 0:
            # 空白文字等でリストが空の場合
            continue
        if sep_phonemes[i][0] == "ー":
            if i != 0:
                prev_phoneme = sep_phonemes[i - 1][-1]
                if prev_phoneme in VOWELS:
                    # 母音と「ん」のあとの伸ばし棒なので、その母音に変換
                    sep_phonemes[i][0] = sep_phonemes[i - 1][-1]
                else:
                    # 「。ーー」等おそらく予期しない長音記号
                    # ダッシュの勘違いだと思われる
                    sep_phonemes[i][0] = "-"
            else:
                # 冒頭に長音記号が来ていおり、これはダッシュの勘違いと思われる
                sep_phonemes[i][0] = "-"
        if "ー" in sep_phonemes[i]:
            for j in range(len(sep_phonemes[i])):
                if sep_phonemes[i][j] == "ー":
                    sep_phonemes[i][j] = sep_phonemes[i][j - 1][-1]

    return sep_phonemes


__KATAKANA_PATTERN = re.compile(r"[\u30A0-\u30FF]+")
__MORA_PATTERN = re.compile(
    "|".join(
        map(re.escape, sorted(MORA_KATA_TO_MORA_PHONEMES.keys(), key=len, reverse=True))
    )
)
__LONG_PATTERN = re.compile(r"(\w)(ー*)")


def __kata_to_phoneme_list(text: str) -> list[str]:
    """
    原則カタカナの `text` を受け取り、それをそのままいじらずに音素記号のリストに変換。
    注意点：
    - punctuation かその繰り返しが来た場合、punctuation たちをそのままリストにして返す。
    - 冒頭に続く「ー」はそのまま「ー」のままにする（`handle_long()` で処理される）
    - 文中の「ー」は前の音素記号の最後の音素記号に変換される。
    例：
    `ーーソーナノカーー` → ["ー", "ー", "s", "o", "o", "n", "a", "n", "o", "k", "a", "a", "a"]
    `?` → ["?"]
    `!?!?!?!?!` → ["!", "?", "!", "?", "!", "?", "!", "?", "!"]

    Args:
        text (str): カタカナのテキスト

    Returns:
        list[str]: 音素記号のリスト
    """

    if set(text).issubset(set(PUNCTUATIONS)):
        return list(text)
    # `text` がカタカナ（`ー`含む）のみからなるかどうかをチェック
    if __KATAKANA_PATTERN.fullmatch(text) is None:
        raise ValueError(f"Input must be katakana only: {text}")

    def mora2phonemes(mora: str) -> str:
        consonant, vowel = MORA_KATA_TO_MORA_PHONEMES[mora]
        if consonant is None:
            return f" {vowel}"
        return f" {consonant} {vowel}"

    spaced_phonemes = __MORA_PATTERN.sub(lambda m: mora2phonemes(m.group()), text)

    # 長音記号「ー」の処理
    long_replacement = lambda m: m.group(1) + (" " + m.group(1)) * len(m.group(2))  # type: ignore
    spaced_phonemes = __LONG_PATTERN.sub(long_replacement, spaced_phonemes)

    return spaced_phonemes.strip().split(" ")


def __align_tones(
    phones_with_punct: list[str], phone_tone_list: list[tuple[str, int]]
) -> list[tuple[str, int]]:
    """
    例: …私は、、そう思う。
    phones_with_punct:
        [".", ".", ".", "w", "a", "t", "a", "sh", "i", "w", "a", ",", ",", "s", "o", "o", "o", "m", "o", "u", "."]
    phone_tone_list:
        [("w", 0), ("a", 0), ("t", 1), ("a", 1), ("sh", 1), ("i", 1), ("w", 1), ("a", 1), ("_", 0), ("s", 0), ("o", 0), ("o", 1), ("o", 1), ("m", 1), ("o", 1), ("u", 0))]
    Return:
        [(".", 0), (".", 0), (".", 0), ("w", 0), ("a", 0), ("t", 1), ("a", 1), ("sh", 1), ("i", 1), ("w", 1), ("a", 1), (",", 0), (",", 0), ("s", 0), ("o", 0), ("o", 1), ("o", 1), ("m", 1), ("o", 1), ("u", 0), (".", 0)]

    Args:
        phones_with_punct (list[str]): punctuation を含む音素のリスト
        phone_tone_list (list[tuple[str, int]]): punctuation を含まない音素とアクセントのペアのリスト

    Returns:
        list[tuple[str, int]]: punctuation を含む音素とアクセントのペアのリスト
    """

    result: list[tuple[str, int]] = []
    tone_index = 0
    for i, phone in enumerate(phones_with_punct):
        if tone_index >= len(phone_tone_list):
            # 余った punctuation がある場合 → (punctuation, 0) を追加
            result.append((phone, 0))
        elif phone == phone_tone_list[tone_index][0]:
            # phone_tone_list の現在の音素と一致する場合 → tone をそこから取得、(phone, tone) を追加
            result.append((phone, phone_tone_list[tone_index][1]))
            # 探す index を1つ進める
            tone_index += 1
            # 促音の後に長音記号「ー」が来る場合は phone_tone_list 側に余分な促音が追加されるが、
            # ダッシュ「―」も同じ "-" に正規化されるため、後続の本物の促音を飛ばさないよう余剰分だけをスキップする
            if phone == "q":
                # 現在位置の直後に連続する "-" の数を数える
                long_count = 0
                pos = i + 1
                while pos < len(phones_with_punct) and phones_with_punct[pos] == "-":
                    long_count += 1
                    pos += 1
                if long_count > 0:
                    # 促音と句読点 ("-" を含む) だけが続く区間に含まれる、後続の本物の促音の数を数える
                    future_q_count = 0
                    scan_pos = i + 1
                    while scan_pos < len(phones_with_punct) and (
                        phones_with_punct[scan_pos] == "q"
                        or phones_with_punct[scan_pos] in PUNCTUATIONS
                    ):
                        if phones_with_punct[scan_pos] == "q":
                            future_q_count += 1
                        scan_pos += 1
                    # phone_tone_list 側で現在位置から連続する促音の総数を数える
                    remaining_q_count = 0
                    q_index = tone_index
                    while (
                        q_index < len(phone_tone_list)
                        and phone_tone_list[q_index][0] == "q"
                    ):
                        remaining_q_count += 1
                        q_index += 1
                    # 長音記号由来の余剰な促音の数だけを上限にして index を進める
                    skip_count = min(
                        long_count, max(0, remaining_q_count - future_q_count)
                    )
                    tone_index += skip_count
        elif phone in PUNCTUATIONS:
            # phone が punctuation の場合 → (phone, 0) を追加
            result.append((phone, 0))
        elif phone == "-" and i > 0 and phones_with_punct[i - 1] == "q":
            # 促音「っ」の後の長音記号「ー」の場合は、そのまま tone 0 で追加
            result.append((phone, 0))
        else:
            logger.debug(f"phones: {phones_with_punct}")
            logger.debug(f"phone_tone_list: {phone_tone_list}")
            logger.debug(f"result: {result}")
            logger.debug(f"tone_index: {tone_index}")
            logger.debug(f"phone: {phone}")
            raise ValueError(f"Unexpected phone: {phone}")

    return result


def __distribute_phone(n_phone: int, n_word: int) -> list[int]:
    """
    左から右に 1 ずつ振り分け、次にまた左から右に1ずつ増やし、というふうに、
    音素の数 `n_phone` を単語の数 `n_word` に分配する。

    Args:
        n_phone (int): 音素の数
        n_word (int): 単語の数

    Returns:
        list[int]: 単語ごとの音素の数のリスト
    """

    if n_word == 0:
        logger.warning(
            "Empty token detected in __distribute_phone. Falling back to distribute entire phoneme count as a single token."
        )
        return [n_phone]
    phones_per_word = [0] * n_word
    for _ in range(n_phone):
        min_tasks = min(phones_per_word)
        min_index = phones_per_word.index(min_tasks)
        phones_per_word[min_index] += 1

    return phones_per_word


class YomiError(Exception):
    """
    OpenJTalk で、読みが正しく取得できない箇所があるときに発生する例外。
    基本的に「学習の前処理のテキスト処理時」には発生させ、そうでない場合は、
    raise_yomi_error=False にしておいて、この例外を発生させないようにする。
    """


if __name__ == "__main__":
    import time

    from style_bert_vits2.nlp.japanese.g2p_utils import phone_tone2kata_tone
    from style_bert_vits2.nlp.japanese.normalizer import normalize_text

    if len(sys.argv) != 2:
        print("Usage: python -m style_bert_vits2.nlp.japanese.g2p <text>")
        sys.exit(1)
    bert_models.load_tokenizer(Languages.JP)
    start = time.time()
    normalization_result = normalize_text(sys.argv[1], return_analysis_text=True)
    phones, tones, word2ph, sep_text, sep_kata, sep_kata_with_joshi = g2p(
        normalization_result.text,
        analysis_text=normalization_result.analysis_text,
    )
    end = time.time()
    print(f"time: {end - start:.4f}s")
    phone_tones = phone_tone2kata_tone(list(zip(phones, tones)))
    print(f"phone_tones: {phone_tones}")
    print(f"word2ph: {word2ph}")
    print(f"sep_text: {sep_text}")
    print(f"sep_kata: {sep_kata}")
    print(f"sep_kata_with_joshi: {sep_kata_with_joshi}")
    assert len(phones) == len(tones) == sum(word2ph), (
        "phone, tones の長さと word2ph の和は一致するはず"
    )
