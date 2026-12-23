from __future__ import annotations

import gc
import time
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import aivmlib
import numpy as np
import onnxruntime
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from style_bert_vits2.constants import (
    DEFAULT_ASSIST_TEXT_WEIGHT,
    DEFAULT_LENGTH,
    DEFAULT_LINE_SPLIT,
    DEFAULT_NOISE,
    DEFAULT_NOISEW,
    DEFAULT_SDP_RATIO,
    DEFAULT_SPLIT_INTERVAL,
    DEFAULT_STYLE,
    DEFAULT_STYLE_WEIGHT,
    Languages,
)
from style_bert_vits2.logging import logger
from style_bert_vits2.models.hyper_parameters import HyperParameters
from style_bert_vits2.models.infer_onnx import TokenDurationsResult
from style_bert_vits2.utils import (
    ONNXProvider,
    torch_device_to_onnx_providers,
    verify_onnx_session_provider,
)
from style_bert_vits2.voice import adjust_voice


if TYPE_CHECKING:
    from style_bert_vits2.models.models import SynthesizerTrn
    from style_bert_vits2.models.models_jp_extra import (
        SynthesizerTrn as SynthesizerTrnJPExtra,
    )
    from style_bert_vits2.models.models_nanairo import (
        SynthesizerTrn as SynthesizerTrnNanairo,
    )


class NullModelParam(BaseModel):
    """
    ヌルモデルのパラメータを表す Pydantic モデル。
    各パラメータは 0.0 から 1.0 の範囲で指定する。
    """

    name: str  # モデル名
    path: Path  # モデルファイルのパス
    weight: float = Field(ge=0.0, le=1.0)  # 声質の重み
    pitch: float = Field(ge=0.0, le=1.0)  # 声の高さの重み
    style: float = Field(ge=0.0, le=1.0)  # 話し方の重み
    tempo: float = Field(ge=0.0, le=1.0)  # テンポの重み


class TTSModel:
    """
    Style-Bert-VITS2 の音声合成モデルを操作するクラス。
    モデル/ハイパーパラメータ/スタイルベクトルのパスとデバイスを指定して初期化し、model.infer() メソッドを呼び出すと音声合成を行える。
    """

    def __init__(
        self,
        model_path: Path,
        config_path: Path | HyperParameters,
        style_vec_path: Path | NDArray[Any],
        *,
        device: str = "cpu",
        onnx_providers: Sequence[ONNXProvider] | None = None,
        allow_provider_fallback: bool = True,
        cpu_num_threads: int | None = None,
        enable_cpu_mem_arena: bool | None = None,
        onnx_session_options: Any | None = None,
        use_fp16: bool = False,
    ) -> None:
        """
        Style-Bert-VITS2 の音声合成モデルを初期化する。
        この時点ではモデルはロードされていない (明示的にロードしたい場合は model.load() を呼び出す)。

        ONNX 推論の設定は、このインスタンスの音声合成モデルだけに適用される。
        BERT モデルは複数の音声合成モデルで共有されるため、スレッド数などを指定したい場合は、
        音声合成の前に onnx_bert_models.load_model() にも同じ設定を渡してロードしておく必要がある (自動でロードされる場合は onnx_providers だけが引き継がれる)。

        Args:
            model_path (Path): モデル (.safetensors / .onnx) のパス
            config_path (Path | HyperParameters): ハイパーパラメータ (config.json) のパス (直接 HyperParameters を指定することも可能)
            style_vec_path (Path | NDArray[Any]): スタイルベクトル (style_vectors.npy) のパス (直接 NDArray を指定することも可能)
            device (str): PyTorch 推論での音声合成時に利用するデバイス (cpu, cuda, mps など)
            onnx_providers (Sequence[ONNXProvider] | None): ONNX Runtime の Execution Provider 名、または `(名前, 設定辞書)` のタプルを優先順に並べたシーケンス。
                省略した場合は `CPUExecutionProvider` を利用する
            allow_provider_fallback (bool): 最優先の Execution Provider で初期化や推論に失敗した際、後続プロバイダへのフォールバックを許可するか (デフォルト: True) 。
                `CUDAExecutionProvider` に厳密に固定したい場合は False を指定する
            cpu_num_threads (int | None): CPU 推論時に使うスレッド数 (`intra_op_num_threads`) 。
                1台のマシンで複数のプロセスを動かすときなどに CPU 使用量を抑えたい場合に1以上の整数を指定する。
                省略時は ONNX Runtime の既定に従う (`onnx_session_options` を渡した場合はその設定を維持する)
            enable_cpu_mem_arena (bool | None): CPU 推論時にメモリアリーナを使うか。
                多数の入力を処理したときのメモリ使用量の漸増を抑えたい場合は False を指定する。
                省略時は ONNX Runtime の既定に従う (`onnx_session_options` を渡した場合はその設定を維持する)
            onnx_session_options (Any | None): セッションの作成に使う `onnxruntime.SessionOptions` オブジェクト。
                省略時は Style-Bert-VITS2 向けに調整した `SessionOptions` を利用する。
                `cpu_num_threads` や `enable_cpu_mem_arena` を併用した場合は、渡したオブジェクトの対応する属性が指定値で上書きされる
            use_fp16 (bool): FP16 で推論を行うかどうか (ONNX 推論時は無視される)
        """

        self.model_path: Path = model_path
        self.device: str = device
        self.onnx_providers: Sequence[ONNXProvider] = (
            onnx_providers
            if onnx_providers is not None
            else torch_device_to_onnx_providers("cpu")
        )
        self.allow_provider_fallback: bool = allow_provider_fallback
        self.cpu_num_threads: int | None = cpu_num_threads
        self.enable_cpu_mem_arena: bool | None = enable_cpu_mem_arena
        self.onnx_session_options: Any | None = onnx_session_options
        self.use_fp16: bool = use_fp16

        # ONNX 形式のモデルかどうか
        if self.model_path.suffix in [".onnx", ".aivmx"]:
            self.is_onnx_model = True
        else:
            self.is_onnx_model = False

        # ハイパーパラメータの Pydantic モデルが直接指定された
        if isinstance(config_path, HyperParameters):
            self.config_path: Path = Path("")  # 互換性のため空の Path を設定
            self.hyper_parameters: HyperParameters = config_path
        # ハイパーパラメータのパスが指定された
        else:
            self.config_path: Path = config_path
            self.hyper_parameters: HyperParameters = HyperParameters.load_from_json(
                self.config_path
            )

        # スタイルベクトルの NDArray が直接指定された
        if isinstance(style_vec_path, np.ndarray):
            self.style_vec_path: Path = Path("")  # 互換性のため空の Path を設定
            self.style_vectors: NDArray[Any] = style_vec_path
        # スタイルベクトルのパスが指定された
        else:
            self.style_vec_path: Path = style_vec_path
            self.style_vectors: NDArray[Any] = np.load(self.style_vec_path)

        self.spk2id: dict[str, int] = self.hyper_parameters.data.spk2id
        self.id2spk: dict[int, str] = {v: k for k, v in self.spk2id.items()}

        num_styles: int = self.hyper_parameters.data.num_styles
        if hasattr(self.hyper_parameters.data, "style2id"):
            self.style2id: dict[str, int] = self.hyper_parameters.data.style2id
        else:
            self.style2id: dict[str, int] = {str(i): i for i in range(num_styles)}
        if len(self.style2id) != num_styles:
            raise ValueError(
                f"Number of styles ({num_styles}) does not match the number of style2id ({len(self.style2id)})"
            )

        # スタイルベクトルの形状チェック
        # 欠番スタイルがある場合を考慮して、style2id の最大 ID + 1 と比較する
        max_style_id = max(self.style2id.values()) if self.style2id else 0
        expected_vector_count = max_style_id + 1
        if self.style_vectors.shape[0] != expected_vector_count:
            raise ValueError(
                f"The number of style vectors ({self.style_vectors.shape[0]}) does not match the expected count based on style IDs (max ID: {max_style_id}, expected: {expected_vector_count})"
            )
        self.style_vector_inference: Any | None = None

        # net_g / null_model_params は PyTorch 推論時のみ遅延初期化される
        self.net_g: (
            SynthesizerTrn | SynthesizerTrnJPExtra | SynthesizerTrnNanairo | None
        ) = None
        self.null_model_params: dict[int, NullModelParam] | None = None

        # onnx_session は ONNX 推論時のみ遅延初期化される
        self.onnx_session: onnxruntime.InferenceSession | None = None

    def load(self) -> None:
        """
        音声合成モデルをデバイスにロードする。
        """

        start_time = time.time()

        # PyTorch 推論時
        if not self.is_onnx_model:
            from style_bert_vits2.models.infer import get_net_g

            # PyTorch モデルをロード
            self.net_g = get_net_g(
                model_path=str(self.model_path),
                version=self.hyper_parameters.version,
                device=self.device,
                hps=self.hyper_parameters,
                use_fp16=self.use_fp16,
            )
            logger.info(
                f'Model loaded successfully from {self.model_path} to "{self.device}" device ({time.time() - start_time:.2f}s)'
            )

            # ここからはヌルモデルのロード用パラメータが指定されている場合のみ
            if self.null_model_params is None:
                return

            # 推論対象のモデルの重みとヌルモデルの重みをマージ
            for null_model_info in self.null_model_params.values():
                logger.info(f"Adding null model: {null_model_info.path}...")
                null_model_add = get_net_g(
                    model_path=str(null_model_info.path),
                    version=self.hyper_parameters.version,
                    device=self.device,
                    hps=self.hyper_parameters,
                )
                # 愚直。もっと上手い方法ありそう
                params = zip(
                    self.net_g.dec.parameters(), null_model_add.dec.parameters()
                )
                for v in params:
                    v[0].data.add_(v[1].data, alpha=float(null_model_info.weight))
                params = zip(
                    self.net_g.flow.parameters(), null_model_add.flow.parameters()
                )
                for v in params:
                    v[0].data.add_(v[1].data, alpha=float(null_model_info.pitch))

                params = zip(
                    self.net_g.enc_p.parameters(), null_model_add.enc_p.parameters()
                )
                for v in params:
                    v[0].data.add_(v[1].data, alpha=float(null_model_info.style))
                # テンポは sdp と dp 二つあるからとりあえずどっちも足す
                params = zip(
                    self.net_g.sdp.parameters(), null_model_add.sdp.parameters()
                )
                for v in params:
                    v[0].data.add_(v[1].data, alpha=float(null_model_info.tempo))
                params = zip(self.net_g.dp.parameters(), null_model_add.dp.parameters())
                for v in params:
                    v[0].data.add_(v[1].data, alpha=float(null_model_info.tempo))

            logger.info(
                f"Null models merged successfully ({time.time() - start_time:.2f}s)"
            )

        # ONNX 推論時
        else:
            if len(self.onnx_providers) == 0:
                raise ValueError("onnx_providers must not be empty.")

            # 推論時に一番優先される ExecutionProvider の名前を取得
            first_provider_name = (
                self.onnx_providers[0]
                if type(self.onnx_providers[0]) is str
                else self.onnx_providers[0][0]
            )

            # 推論セッションの設定
            ## SessionOptions が渡された場合は、明示された設定項目だけを上書きする
            if self.onnx_session_options is not None:
                sess_options = self.onnx_session_options
            else:
                sess_options = onnxruntime.SessionOptions()
                ## ONNX モデルの作成時にすでに onnxsim により最適化されていることから、ロード高速化のため最適化を無効にする
                ## DmlExecutionProvider が先頭に指定されているときのみ、DirectML 推論の高速化のためすべての最適化を有効にする
                if first_provider_name == "DmlExecutionProvider":
                    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL  # fmt: skip
                else:
                    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL  # fmt: skip
                ## エラー以外のログを出力しない
                ## 本来は log_severity_level = 3 だけで効くはずだが、なぜか CUDA 系のログが抑制できないので set_default_logger_severity() も呼び出している
                sess_options.log_severity_level = 3
                onnxruntime.set_default_logger_severity(3)
            ## 1 台のマシンで複数のプロセスを動かす場合などに備え、指定された場合のみ CPU スレッド数を制限する
            if self.cpu_num_threads is not None:
                sess_options.intra_op_num_threads = self.cpu_num_threads
            ## 指定された場合のみメモリアリーナの使用有無を切り替える
            if self.enable_cpu_mem_arena is not None:
                sess_options.enable_cpu_mem_arena = self.enable_cpu_mem_arena

            # ONNX モデルをロードし、推論セッションを初期化
            onnx_session = onnxruntime.InferenceSession(
                str(self.model_path),
                sess_options=sess_options,
                providers=self.onnx_providers,
            )
            if self.allow_provider_fallback is False:
                verify_onnx_session_provider(onnx_session, first_provider_name)
            self.onnx_session = onnx_session
            logger.info(
                f"Model loaded successfully from {self.model_path} to {self.onnx_session.get_providers()[0]} ({time.time() - start_time:.2f}s)"
            )

    def unload(self) -> None:
        """
        音声合成モデルをデバイスからアンロードする。
        PyTorch モデルの場合は CUDA メモリも解放される。
        """

        start_time = time.time()

        # PyTorch 推論時
        if self.net_g is not None:
            import torch

            del self.net_g
            self.net_g = None

            # CUDA キャッシュをクリア
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ONNX 推論時
        if self.onnx_session is not None:
            del self.onnx_session
            self.onnx_session = None

        gc.collect()
        logger.info(f"Model unloaded successfully ({time.time() - start_time:.2f}s)")

    def get_style_vector(self, style_id: int, weight: float = 1.0) -> NDArray[Any]:
        """
        スタイルベクトルを取得する。

        Args:
            style_id (int): スタイル ID (0 から始まるインデックス)
            weight (float, optional): スタイルベクトルの重み. Defaults to 1.0.

        Returns:
            NDArray[Any]: スタイルベクトル
        """
        mean = self.style_vectors[0]
        style_vec = self.style_vectors[style_id]
        style_vec = mean + (style_vec - mean) * weight
        return style_vec

    def get_style_vector_from_audio(
        self, audio_path: str, weight: float = 1.0
    ) -> NDArray[Any]:
        """
        音声からスタイルベクトルを推論する。

        Args:
            audio_path (str): 音声ファイルのパス
            weight (float, optional): スタイルベクトルの重み. Defaults to 1.0.
        Returns:
            NDArray[Any]: スタイルベクトル
        """

        if self.style_vector_inference is None:
            # pyannote.audio は scikit-learn などの大量の重量級ライブラリに依存しているため、
            # TTSModel.infer() に reference_audio_path を指定し音声からスタイルベクトルを推論する場合のみ遅延 import する
            try:
                import pyannote.audio
            except ImportError:
                raise ImportError(
                    "pyannote.audio is required to infer style vector from audio"
                )

            # スタイルベクトルを取得するための推論モデルを初期化
            import torch

            model = pyannote.audio.Model.from_pretrained(
                "pyannote/wespeaker-voxceleb-resnet34-LM"
            )
            assert model is not None
            self.style_vector_inference = pyannote.audio.Inference(
                model=model,
                window="whole",
            )
            self.style_vector_inference.to(torch.device(self.device))

        # 音声からスタイルベクトルを推論
        xvec = self.style_vector_inference(audio_path)
        mean = self.style_vectors[0]
        xvec = mean + (xvec - mean) * weight
        return xvec

    @staticmethod
    def convert_to_16_bit_wav(data: NDArray[Any]) -> NDArray[Any]:
        """
        音声データを 16-bit int 形式に変換する。
        gradio.processing_utils.convert_to_16_bit_wav() を移植したもの。

        Args:
            data (NDArray[Any]): 音声データ

        Returns:
            NDArray[Any]: 16-bit int 形式の音声データ
        """

        # Based on: https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.wavfile.write.html
        if data.dtype in [np.float64, np.float32, np.float16]:  # type: ignore
            data = data / np.abs(data).max()
            data = data * 32767
            data = data.astype(np.int16)
        elif data.dtype == np.int32:
            data = data / 65536
            data = data.astype(np.int16)
        elif data.dtype == np.int16:
            pass
        elif data.dtype == np.uint16:
            data = data - 32768
            data = data.astype(np.int16)
        elif data.dtype == np.uint8:
            data = data * 257 - 32768
            data = data.astype(np.int16)
        elif data.dtype == np.int8:
            data = data * 256
            data = data.astype(np.int16)
        else:
            raise ValueError(
                "Audio data cannot be converted automatically from "
                f"{data.dtype} to 16-bit int format."
            )

        return data

    def predict_token_durations(
        self,
        text: str,
        language: Languages = Languages.JP,
        speaker_id: int = 0,
        reference_audio_path: str | None = None,
        sdp_ratio: float = DEFAULT_SDP_RATIO,
        noise_w: float = DEFAULT_NOISEW,
        assist_text: str | None = None,
        assist_text_weight: float = DEFAULT_ASSIST_TEXT_WEIGHT,
        use_assist_text: bool = False,
        style: str = DEFAULT_STYLE,
        style_weight: float = DEFAULT_STYLE_WEIGHT,
        given_phone: list[str] | None = None,
        given_tone: list[int] | None = None,
        force_reload_model: bool = False,
    ) -> TokenDurationsResult:
        """
        テキストから内部トークン列の duration（メルフレーム数）を推定する。ONNX 版は今のところ非対応。
        返り値の duration は常に話速スケール未適用（`length_scale=1.0` 基準）である。

        Args:
            text (str): 読み上げるテキスト
            language (Languages, optional): 言語. Defaults to Languages.JP.
            speaker_id (int, optional): 話者 ID. Defaults to 0.
            reference_audio_path (str | None, optional): 音声スタイルの参照元の音声ファイルのパス. Defaults to None.
            sdp_ratio (float, optional): DP と SDP の混合比。0 で DP のみ、1で SDP のみを使用 (値を大きくするとテンポに緩急がつく). Defaults to DEFAULT_SDP_RATIO.
            noise_w (float, optional): SDP に与えられるノイズ. Defaults to DEFAULT_NOISEW.
            assist_text (str | None, optional): 感情表現の参照元の補助テキスト. Defaults to None.
            assist_text_weight (float, optional): 感情表現の補助テキストを適用する強さ. Defaults to DEFAULT_ASSIST_TEXT_WEIGHT.
            use_assist_text (bool, optional): 音声合成時に感情表現の補助テキストを使用するかどうか. Defaults to False.
            style (str, optional): 音声スタイル (Neutral, Happy など). Defaults to DEFAULT_STYLE.
            style_weight (float, optional): 音声スタイルを適用する強さ. Defaults to DEFAULT_STYLE_WEIGHT.
            given_phone (list[str] | None, optional): 読み上げテキストの読みを表す音素列。指定する場合は given_tone も別途指定が必要. Defaults to None.
            given_tone (list[int] | None, optional): アクセントのトーンのリスト. Defaults to None.
            force_reload_model (bool, optional): モデルを強制的に再ロードするかどうか. Defaults to False.

        Returns:
            TokenDurationsResult: 予測されたトークンの長さ（メルフレーム数）を返す（`length_scale=1.0` 基準）
        """

        logger.info(f"Start predicting token durations from text:\n{text}")
        if language != "JP" and self.hyper_parameters.is_jp_extra_like_model():
            raise ValueError(
                "The model is trained with JP-Extra or Nanairo, but the language is not JP"
            )
        if reference_audio_path == "":
            reference_audio_path = None
        if assist_text == "" or not use_assist_text:
            assist_text = None

        # スタイルベクトルを取得
        if reference_audio_path is None:
            style_id = self.style2id[style]
            style_vector = self.get_style_vector(style_id, style_weight)
        else:
            style_vector = self.get_style_vector_from_audio(
                reference_audio_path, style_weight
            )

        if not self.is_onnx_model:
            import torch

            from style_bert_vits2.models.infer import predict_token_durations

            # force_reload_model が True のとき、メモリ上に保持されているモデルを破棄する
            if force_reload_model is True:
                self.net_g = None

            # モデルがロードされていない場合はロードする
            if self.net_g is None:
                self.load()
            assert self.net_g is not None

            with torch.inference_mode():
                return predict_token_durations(
                    text=text,
                    style_vec=style_vector,
                    sdp_ratio=sdp_ratio,
                    noise_scale_w=noise_w,
                    sid=speaker_id,
                    language=language,
                    hps=self.hyper_parameters,
                    net_g=self.net_g,
                    device=self.device,
                    assist_text=assist_text,
                    assist_text_weight=assist_text_weight,
                    given_phone=given_phone,
                    given_tone=given_tone,
                    use_fp16=self.use_fp16,
                )
        else:
            raise NotImplementedError(
                "predict_token_durations is not supported for ONNX inference"
            )

    def infer(
        self,
        text: str,
        *,
        language: Languages = Languages.JP,
        speaker_id: int = 0,
        reference_audio_path: str | None = None,
        sdp_ratio: float = DEFAULT_SDP_RATIO,
        noise: float = DEFAULT_NOISE,
        noise_w: float = DEFAULT_NOISEW,
        length: float = DEFAULT_LENGTH,
        line_split: bool = DEFAULT_LINE_SPLIT,
        split_interval: float = DEFAULT_SPLIT_INTERVAL,
        assist_text: str | None = None,
        assist_text_weight: float = DEFAULT_ASSIST_TEXT_WEIGHT,
        use_assist_text: bool = False,
        style: str = DEFAULT_STYLE,
        style_weight: float = DEFAULT_STYLE_WEIGHT,
        given_phone: list[str] | None = None,
        given_phone_length: list[float | None] | None = None,
        given_tone: list[int] | None = None,
        pitch_scale: float = 1.0,
        intonation_scale: float = 1.0,
        speaker_embedding: NDArray[Any] | None = None,
        g_adjust: NDArray[Any] | None = None,
        null_model_params: dict[int, NullModelParam] | None = None,
        force_reload_model: bool = False,
    ) -> tuple[int, NDArray[Any]]:
        """
        テキストから音声を合成する。

        Args:
            text (str): 読み上げるテキスト
            language (Languages, optional): 言語. Defaults to Languages.JP.
            speaker_id (int, optional): 話者 ID. Defaults to 0.
            reference_audio_path (str | None, optional): 音声スタイルの参照元の音声ファイルのパス. Defaults to None.
            sdp_ratio (float, optional): DP と SDP の混合比. 0 で DP のみ、1で SDP のみを使用 (値を大きくするとテンポに緩急がつく). Defaults to DEFAULT_SDP_RATIO.
            noise (float, optional): DP に与えられるノイズ. Defaults to DEFAULT_NOISE.
            noise_w (float, optional): SDP に与えられるノイズ. Defaults to DEFAULT_NOISEW.
            length (float, optional): 生成音声の長さ（話速）のパラメータ. 大きいほど生成音声が長くゆっくり、小さいほど短く早くなる. Defaults to DEFAULT_LENGTH.
            line_split (bool, optional): テキストを改行ごとに分割して生成するかどうか (True の場合 given_phone/given_tone は無視される). Defaults to DEFAULT_LINE_SPLIT.
            split_interval (float, optional): 改行ごとに分割する場合の無音 (秒). Defaults to DEFAULT_SPLIT_INTERVAL.
            assist_text (str | None, optional): 感情表現の参照元の補助テキスト. Defaults to None.
            assist_text_weight (float, optional): 感情表現の補助テキストを適用する強さ. Defaults to DEFAULT_ASSIST_TEXT_WEIGHT.
            use_assist_text (bool, optional): 音声合成時に感情表現の補助テキストを使用するかどうか. Defaults to False.
            style (str, optional): 音声スタイル (Neutral, Happy など). Defaults to DEFAULT_STYLE.
            style_weight (float, optional): 音声スタイルを適用する強さ. Defaults to DEFAULT_STYLE_WEIGHT.
            given_phone (list[str] | None, optional): 読み上げテキストの読みを表す音素列. 指定する場合は given_tone も別途指定が必要. Defaults to None.
            given_phone_length (list[float | None] | None, optional): 音素長（秒）のリスト. None または 0.0 以下は未指定として扱われる. given_phone と同じ長さである必要がある. Defaults to None.
            given_tone (list[int] | None, optional): アクセントのトーンのリスト. Defaults to None.
            pitch_scale (float, optional): ピッチの高さ (1.0 から変更すると若干音質が低下する). Defaults to 1.0.
            intonation_scale (float, optional): 抑揚の平均からの変化幅 (1.0 から変更すると若干音質が低下する). Defaults to 1.0.
            speaker_embedding (NDArray[Any] | None, optional): anime-speaker-embedding 等から得た話者ベクトル (.spk.npy). Defaults to None.
            g_adjust (NDArray[Any] | None, optional): g 空間の加算ベクトル. Defaults to None.
            null_model_params (dict[int, NullModelParam] | None, optional): 推論時に使用するヌルモデルの情報. ONNX 推論では無視される.
            force_reload_model (bool, optional): モデルを強制的に再ロードするかどうか. Defaults to False.
        Returns:
            tuple[int, NDArray[Any]]: サンプリングレートと音声データ (16bit PCM)
        """

        logger.info(f"Start generating audio data from text:\n{text}")
        if language != "JP" and self.hyper_parameters.is_jp_extra_like_model():
            raise ValueError(
                "The model is trained with JP-Extra or Nanairo, but the language is not JP"
            )
        if reference_audio_path == "":
            reference_audio_path = None
        if assist_text == "" or not use_assist_text:
            assist_text = None

        # スタイルベクトルを取得
        if reference_audio_path is None:
            style_id = self.style2id[style]
            style_vector = self.get_style_vector(style_id, style_weight)
        else:
            style_vector = self.get_style_vector_from_audio(
                reference_audio_path, style_weight
            )
        if self.is_onnx_model and (
            speaker_embedding is not None or g_adjust is not None
        ):
            raise NotImplementedError(
                "speaker_embedding and g_adjust are not supported for ONNX inference."
            )

        # PyTorch 推論時
        start_time = time.time()
        if not self.is_onnx_model:
            import torch

            from style_bert_vits2.models.infer import infer

            if null_model_params is not None:
                self.null_model_params = null_model_params
            else:
                self.null_model_params = None

            # force_reload_model が True のとき、メモリ上に保持されているモデルを破棄する
            if force_reload_model is True:
                self.net_g = None

            # モデルがロードされていない場合はロードする
            if self.net_g is None:
                self.load()
            assert self.net_g is not None

            # 通常のテキストから音声を生成
            if not line_split:
                with torch.inference_mode():
                    audio = infer(
                        text=text,
                        sdp_ratio=sdp_ratio,
                        noise_scale=noise,
                        noise_scale_w=noise_w,
                        length_scale=length,
                        sid=speaker_id,
                        language=language,
                        hps=self.hyper_parameters,
                        net_g=self.net_g,
                        device=self.device,
                        assist_text=assist_text,
                        assist_text_weight=assist_text_weight,
                        style_vec=style_vector,
                        given_phone=given_phone,
                        given_phone_length=given_phone_length,
                        given_tone=given_tone,
                        use_fp16=self.use_fp16,
                        speaker_embedding=speaker_embedding,
                        g_adjust=g_adjust,
                    )

            # 改行ごとに分割して音声を生成
            else:
                texts = [t for t in text.split("\n") if t != ""]
                audios = []
                with torch.inference_mode():
                    for i, t in enumerate(texts):
                        audios.append(
                            # given_phone/given_phone_length/given_tone は改行ごとに分割する際は渡さない
                            infer(
                                text=t,
                                sdp_ratio=sdp_ratio,
                                noise_scale=noise,
                                noise_scale_w=noise_w,
                                length_scale=length,
                                sid=speaker_id,
                                language=language,
                                hps=self.hyper_parameters,
                                net_g=self.net_g,
                                device=self.device,
                                assist_text=assist_text,
                                assist_text_weight=assist_text_weight,
                                style_vec=style_vector,
                                use_fp16=self.use_fp16,
                                speaker_embedding=speaker_embedding,
                                g_adjust=g_adjust,
                            )
                        )
                        if i != len(texts) - 1:
                            audios.append(
                                np.zeros(
                                    int(
                                        self.hyper_parameters.data.sampling_rate
                                        * split_interval
                                    )
                                )
                            )
                    audio = np.concatenate(audios)

        # ONNX 推論時
        else:
            from style_bert_vits2.models.infer_onnx import infer_onnx

            if given_phone_length is not None:
                logger.warning(
                    "given_phone_length is not supported for ONNX inference and will be ignored."
                )

            # force_reload_model が True のとき、メモリ上に保持されているモデルを破棄する
            if force_reload_model is True:
                self.onnx_session = None

            # モデルがロードされていない場合はロードする
            if self.onnx_session is None:
                self.load()
            assert self.onnx_session is not None

            # 通常のテキストから音声を生成
            if not line_split:
                audio = infer_onnx(
                    text=text,
                    sdp_ratio=sdp_ratio,
                    noise_scale=noise,
                    noise_scale_w=noise_w,
                    length_scale=length,
                    sid=speaker_id,
                    language=language,
                    hps=self.hyper_parameters,
                    onnx_session=self.onnx_session,
                    onnx_providers=self.onnx_providers,
                    assist_text=assist_text,
                    assist_text_weight=assist_text_weight,
                    style_vec=style_vector,
                    given_phone=given_phone,
                    given_tone=given_tone,
                )

            # 改行ごとに分割して音声を生成
            else:
                texts = [t for t in text.split("\n") if t != ""]
                audios = []
                for i, t in enumerate(texts):
                    audios.append(
                        # given_phone/given_phone_length/given_tone は改行ごとに分割する際は渡さない
                        infer_onnx(
                            text=t,
                            sdp_ratio=sdp_ratio,
                            noise_scale=noise,
                            noise_scale_w=noise_w,
                            length_scale=length,
                            sid=speaker_id,
                            language=language,
                            hps=self.hyper_parameters,
                            onnx_session=self.onnx_session,
                            onnx_providers=self.onnx_providers,
                            assist_text=assist_text,
                            assist_text_weight=assist_text_weight,
                            style_vec=style_vector,
                        )
                    )
                    if i != len(texts) - 1:
                        audios.append(
                            np.zeros(
                                int(
                                    self.hyper_parameters.data.sampling_rate
                                    * split_interval
                                )
                            )
                        )
                audio = np.concatenate(audios)

        logger.info(
            f"Audio data generated successfully ({time.time() - start_time:.2f}s)"
        )

        if not (pitch_scale == 1.0 and intonation_scale == 1.0):
            _, audio = adjust_voice(
                fs=self.hyper_parameters.data.sampling_rate,
                wave=audio,
                pitch_scale=pitch_scale,
                intonation_scale=intonation_scale,
            )
        audio = self.convert_to_16_bit_wav(audio)
        return (self.hyper_parameters.data.sampling_rate, audio)


class TTSModelInfo(BaseModel):
    name: str
    files: list[str]
    styles: list[str]
    speakers: list[str]


class TTSModelHolder:
    """
    Style-Bert-VITS2 の音声合成モデルを管理するクラス。
    model_holder.models_info から指定されたディレクトリ内にある音声合成モデルの一覧を取得できる。
    """

    def __init__(
        self,
        model_root_dir: Path,
        *,
        device: str,
        onnx_providers: Sequence[ONNXProvider],
        ignore_onnx: bool = False,
        use_fp16: bool = False,
    ) -> None:
        """
        Style-Bert-VITS2 の音声合成モデルを管理するクラスを初期化する。
        音声合成モデルは下記のように配置されていることを前提とする (.safetensors / .onnx のファイル名は自由) 。
        ```
        model_root_dir
        ├── model-name-1
        │   ├── config.json
        │   ├── model-name-1_e160_s14000.safetensors
        │   └── style_vectors.npy
        ├── model-name-2
        │   ├── config.json
        │   ├── model-name-2_e160_s14000.safetensors
        │   └── style_vectors.npy
        └── ...
        ```

        Args:
            model_root_dir (Path): 音声合成モデルが配置されているディレクトリのパス
            device (str): PyTorch 推論での音声合成時に利用するデバイス (cpu, cuda, mps など)
            onnx_providers (Sequence[ONNXProvider]): ONNX Runtime の Execution Provider 名、または `(名前, 設定辞書)` のタプルを優先順に並べたシーケンス
            ignore_onnx (bool, optional): ONNX モデルを除外するかどうか. Defaults to False.
            use_fp16 (bool, optional): FP16 で推論を行うかどうか (ONNX 推論時は無視される). Defaults to False.
        """

        self.root_dir: Path = model_root_dir
        self.device: str = device
        self.onnx_providers: Sequence[ONNXProvider] = onnx_providers
        self.ignore_onnx: bool = ignore_onnx
        self.use_fp16: bool = use_fp16
        self.model_files_dict: dict[str, list[Path]] = {}
        self.current_model: TTSModel | None = None
        self.model_names: list[str] = []
        self.models_info: list[TTSModelInfo] = []
        self.refresh()

    def refresh(self) -> None:
        """
        音声合成モデルの一覧を更新する。
        """

        self.model_files_dict = {}
        self.model_names = []
        self.current_model = None
        self.models_info = []

        model_dirs = sorted([d for d in self.root_dir.iterdir() if d.is_dir()])
        for model_dir in model_dirs:
            if model_dir.name.startswith("."):
                continue
            suffixes = [".pth", ".pt", ".safetensors", ".aivm"]
            if self.ignore_onnx is False:
                suffixes.append(".onnx")
                suffixes.append(".aivmx")
            model_files = sorted(
                [
                    f
                    for f in model_dir.iterdir()
                    # 上記 suffixes にマッチするファイルのみを取得し、. から始まるファイルは除外
                    if f.suffix in suffixes and not f.name.startswith(".")
                ],
                # 更新日時が新しい順にソート
                key=lambda f: f.stat().st_mtime,
                reverse=True,
            )
            if len(model_files) == 0:
                logger.warning(f"No model files found in {model_dir}, so skip it")
                continue

            # aivm / aivmx ファイルが存在するかチェック
            aivm_files = [f for f in model_files if f.suffix in [".aivm", ".aivmx"]]
            config_path = model_dir / "config.json"

            # ハイパーパラメータを読み込む
            # aivm / aivmx ファイルが存在する場合はそこから読み込み、
            # 存在しない場合は config.json から読み込む
            if len(aivm_files) > 0:
                # aivm / aivmx ファイルが存在する場合は、最初のファイルから読み込む
                try:
                    hyper_parameters, _ = self._load_config_and_style_vectors_from_aivm(
                        aivm_files[0]
                    )
                except Exception as ex:
                    logger.warning(
                        f"Failed to load hyper parameters from {aivm_files[0]}, so skip {model_dir}",
                        exc_info=ex,
                    )
                    continue
            elif config_path.exists():
                # config.json が存在する場合は、そこから読み込む
                hyper_parameters = HyperParameters.load_from_json(config_path)
            else:
                # aivm / aivmx ファイルも config.json も存在しない場合はスキップ
                logger.warning(
                    f"Neither AIVM/AIVMX files nor config.json found in {model_dir}, so skip it"
                )
                continue

            self.model_files_dict[model_dir.name] = model_files
            self.model_names.append(model_dir.name)
            style2id: dict[str, int] = hyper_parameters.data.style2id
            styles = list(style2id.keys())
            spk2id: dict[str, int] = hyper_parameters.data.spk2id
            speakers = list(spk2id.keys())
            self.models_info.append(
                TTSModelInfo(
                    name=model_dir.name,
                    files=[str(f) for f in model_files],
                    styles=styles,
                    speakers=speakers,
                )
            )

    def _load_config_and_style_vectors_from_aivm(
        self, model_path: Path
    ) -> tuple[HyperParameters, NDArray[Any]]:
        """
        AIVM/AIVMX ファイルに内蔵されているハイパーパラメータとスタイルベクトルを読み込む。

        Args:
            model_path (Path): AIVM/AIVMX ファイルのパス

        Returns:
            tuple[HyperParameters, NDArray[Any]]: ハイパーパラメータとスタイルベクトル
        """

        # 拡張子が .aivm なら read_aivm_metadata(), 拡張子が .aivmx なら read_aivmx_metadata() を呼び出す
        if model_path.suffix == ".aivm":
            with model_path.open("rb") as f:
                aivm_metadata = aivmlib.read_aivm_metadata(f)
        elif model_path.suffix == ".aivmx":
            with model_path.open("rb") as f:
                aivm_metadata = aivmlib.read_aivmx_metadata(f)
        else:
            raise ValueError(f"Unsupported model file: {model_path}")
        # ハイパーパラメータを読み込む
        hyper_parameters = HyperParameters.model_validate(
            aivm_metadata.hyper_parameters.model_dump()
        )
        # スタイルベクトルを読み込む
        assert aivm_metadata.style_vectors is not None
        style_vectors = np.load(BytesIO(aivm_metadata.style_vectors))
        return hyper_parameters, style_vectors

    def get_model(self, model_name: str, model_path_str: str) -> TTSModel:
        """
        指定された音声合成モデルのインスタンスを取得する。
        この時点ではモデルはロードされていない (明示的にロードしたい場合は model.load() を呼び出す)。

        Args:
            model_name (str): 音声合成モデルの名前
            model_path_str (str): 音声合成モデルのファイルパス (.safetensors)

        Returns:
            TTSModel: 音声合成モデルのインスタンス
        """

        model_path = Path(model_path_str)
        if model_name not in self.model_files_dict:
            raise ValueError(f"Model `{model_name}` is not found")
        if model_path not in self.model_files_dict[model_name]:
            raise ValueError(f"Model file `{model_path}` is not found")
        if self.current_model is None or self.current_model.model_path != model_path:
            if model_path.suffix == ".aivm" or model_path.suffix == ".aivmx":
                result = self._load_config_and_style_vectors_from_aivm(model_path)
                config, style_vec = result
            else:
                config = self.root_dir / model_name / "config.json"
                style_vec = self.root_dir / model_name / "style_vectors.npy"
            self.current_model = TTSModel(
                model_path=model_path,
                config_path=config,
                style_vec_path=style_vec,
                device=self.device,
                onnx_providers=self.onnx_providers,
                use_fp16=self.use_fp16,
            )

        return self.current_model

    def get_model_for_gradio(self, model_name: str, model_path_str: str):
        import gradio as gr

        model_path = Path(model_path_str)
        if model_name not in self.model_files_dict:
            raise ValueError(f"Model `{model_name}` is not found")
        if model_path not in self.model_files_dict[model_name]:
            raise ValueError(f"Model file `{model_path}` is not found")
        if (
            self.current_model is not None
            and self.current_model.model_path == model_path
        ):
            # Already loaded
            speakers = list(self.current_model.spk2id.keys())
            styles = list(self.current_model.style2id.keys())
            return (
                gr.Dropdown(choices=styles, value=styles[0]),
                gr.Button(interactive=True, value="音声合成"),
                gr.Dropdown(choices=speakers, value=speakers[0]),
            )
        if model_path.suffix == ".aivm" or model_path.suffix == ".aivmx":
            result = self._load_config_and_style_vectors_from_aivm(model_path)
            config, style_vec = result
        else:
            config = self.root_dir / model_name / "config.json"
            style_vec = self.root_dir / model_name / "style_vectors.npy"
        self.current_model = TTSModel(
            model_path=model_path,
            config_path=config,
            style_vec_path=style_vec,
            device=self.device,
            onnx_providers=self.onnx_providers,
            use_fp16=self.use_fp16,
        )
        speakers = list(self.current_model.spk2id.keys())
        styles = list(self.current_model.style2id.keys())
        return (
            gr.Dropdown(choices=styles, value=styles[0]),
            gr.Button(interactive=True, value="音声合成"),
            gr.Dropdown(choices=speakers, value=speakers[0]),
        )

    def update_model_files_for_gradio(self, model_name: str):
        import gradio as gr

        model_files = [str(f) for f in self.model_files_dict[model_name]]
        return gr.Dropdown(choices=model_files, value=model_files[0])

    def update_model_names_for_gradio(
        self,
    ):
        import gradio as gr

        self.refresh()
        initial_model_name = self.model_names[0]
        initial_model_files = [
            str(f) for f in self.model_files_dict[initial_model_name]
        ]
        return (
            gr.Dropdown(choices=self.model_names, value=initial_model_name),
            gr.Dropdown(choices=initial_model_files, value=initial_model_files[0]),
            gr.Button(interactive=False),  # For tts_button
        )
