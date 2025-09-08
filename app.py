# app.py ーーー 高速化＋長文対応＋WebSocketストリーミング版（完全置換）
# 1) HTTP: /v1/transcribe（単発 or 連続、ffmpeg最小化、respond_first対応）
# 2) WS  : /v1/stream/ws（PushAudioInputStreamで録音中から並走認識、"end"で即確定）
# 3) 無音タイムアウトは環境変数で可変（INITIAL_SILENCE_MS / SEG_SILENCE_MS）
# 4) Blob保存はHTTP/WSともにバックグラウンド対応（体感待ちを削減）

import os
import uuid
import tempfile
import subprocess
import logging
import wave
from datetime import datetime
from typing import Dict, Optional, Tuple

from fastapi import FastAPI, UploadFile, File, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import json
import asyncio
import re

# ====== ロギング ======
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
log = logging.getLogger("stt-api")

# ====== CORS ======
app = FastAPI(title="Interview STT API (fast+continuous+streaming)", version="0.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 必要に応じて制限
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ====== 環境変数 ======
# Storage
STORAGE_ACCOUNT_URL = os.getenv("STORAGE_ACCOUNT_URL")
STORAGE_ACCOUNT_NAME = os.getenv("STORAGE_ACCOUNT_NAME")
STORAGE_CONTAINER_AUDIO = os.getenv("STORAGE_CONTAINER_AUDIO", "audio")
STORAGE_CONTAINER_TRANSCRIPTS = os.getenv("STORAGE_CONTAINER_TRANSCRIPTS", "transcripts")
STORAGE_CONN_STR = os.getenv("AZURE_STORAGE_CONNECTION_STRING")

if not (STORAGE_ACCOUNT_URL or STORAGE_CONN_STR):
    raise RuntimeError("AZURE_STORAGE_CONNECTION_STRING または STORAGE_ACCOUNT_URL を設定してください。")

# Speech
SPEECH_KEY = os.getenv("SPEECH_KEY")
SPEECH_REGION = os.getenv("SPEECH_REGION")
SPEECH_LOCALE = os.getenv("SPEECH_LOCALE", "ja-JP")
if not SPEECH_KEY or not SPEECH_REGION:
    raise RuntimeError("SPEECH_KEY / SPEECH_REGION を設定してください。")
if not re.fullmatch(r"[a-z0-9-]+", SPEECH_REGION):
    raise RuntimeError(f"SPEECH_REGION='{SPEECH_REGION}' が不正です。例: 'japaneast', 'southeastasia'。")

# ====== Azure Blob 初期化（遅延） ======
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient, ContentSettings

def _build_blob_service() -> BlobServiceClient:
    if STORAGE_CONN_STR:
        return BlobServiceClient.from_connection_string(STORAGE_CONN_STR)
    cred = DefaultAzureCredential(exclude_interactive_browser_credential=True)
    return BlobServiceClient(account_url=STORAGE_ACCOUNT_URL, credential=cred)

_bsc: Optional[BlobServiceClient] = None
def get_bsc() -> BlobServiceClient:
    global _bsc
    if _bsc is None:
        _bsc = _build_blob_service()
    return _bsc

log.info("Blob planned: url=%s, containers(audio=%s, transcripts=%s)",
         STORAGE_ACCOUNT_URL or "(via conn_str)", STORAGE_CONTAINER_AUDIO, STORAGE_CONTAINER_TRANSCRIPTS)

# ====== ffmpeg / フォーマット ======
def _which_ffmpeg() -> Optional[str]:
    from shutil import which as _which
    # 明示指定優先
    env_path = os.getenv("FFMPEG_PATH")
    if env_path and os.path.isfile(env_path) and os.access(env_path, os.X_OK):
        return env_path
    # App Service配置想定
    for p in ("/home/site/wwwroot/bin/ffmpeg", "/usr/bin/ffmpeg"):
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return _which("ffmpeg")

def _is_wav_pcm16k_mono(path: str) -> bool:
    try:
        with wave.open(path, "rb") as wf:
            ch = wf.getnchannels()
            fr = wf.getframerate()
            sw = wf.getsampwidth()
            # mono / 16000Hz / 16bit
            return ch == 1 and fr == 16000 and sw == 2
    except Exception:
        return False

def ensure_wav_16k_mono(src_path: str) -> str:
    """WAV(16k/mono/PCM16)ならffmpeg変換をスキップ。その他は正規化。"""
    if _is_wav_pcm16k_mono(src_path):
        log.info("Fast-path: already WAV 16k mono PCM")
        return src_path  # 変換スキップ

    ffmpeg_bin = _which_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg が見つかりません。FFMPEG_PATH を設定するか、PATH を通してください。")

    fd, dst_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    cmd = [
        ffmpeg_bin, "-nostdin", "-loglevel", "error", "-y",
        "-i", src_path,
        "-vn",
        "-ar", "16000",
        "-ac", "1",
        "-acodec", "pcm_s16le",
        dst_path,
    ]
    log.info("FFMPEG: %s", " ".join(cmd))
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        log.error("FFMPEG failed (code=%s) stderr=%s", proc.returncode, proc.stderr[-4000:])
        raise RuntimeError(f"ffmpeg 変換に失敗（code={proc.returncode}）")
    return dst_path

# ====== Azure Speech ======
import azure.cognitiveservices.speech as speechsdk

# SpeechConfig はプロセス内で再利用
_speech_config: Optional[speechsdk.SpeechConfig] = None
def get_speech_config() -> speechsdk.SpeechConfig:
    global _speech_config
    if _speech_config is None:
        sc = speechsdk.SpeechConfig(subscription=SPEECH_KEY, region=SPEECH_REGION)
        sc.speech_recognition_language = SPEECH_LOCALE

        # ▼無音タイムアウト（ms）を環境変数で可変化
        ini_ms = int(os.getenv("INITIAL_SILENCE_MS", "3000"))  # 開始までの無音
        seg_ms = int(os.getenv("SEG_SILENCE_MS", "1200"))      # 区切り判定の無音（やや長め推奨）
        ini_ms = max(500, min(10000, ini_ms))
        seg_ms = max(300, min(5000, seg_ms))

        sc.set_property(speechsdk.PropertyId.SpeechServiceConnection_InitialSilenceTimeoutMs, str(ini_ms))
        sc.set_property(speechsdk.PropertyId.Speech_SegmentationSilenceTimeoutMs, str(seg_ms))
        _speech_config = sc
    return _speech_config

def _build_speech_recognizer_from_file(wav_path: str, locale: str = "ja-JP"):
    audio_config = speechsdk.audio.AudioConfig(filename=wav_path)
    sc = get_speech_config()
    if locale and sc.speech_recognition_language != locale:
        sc.speech_recognition_language = locale
    return speechsdk.SpeechRecognizer(speech_config=sc, audio_config=audio_config)

def _reason_details_safe(res: "speechsdk.SpeechRecognitionResult") -> Tuple[str, Optional[str]]:
    try:
        if res.reason == speechsdk.ResultReason.Canceled:
            try:
                cd = res.cancellation_details  # type: ignore
                return "Canceled", getattr(cd, "details", None) or getattr(cd, "error_details", None)
            except Exception:
                return "Canceled", None
        if res.reason == speechsdk.ResultReason.NoMatch:
            try:
                nm = res.no_match_details  # type: ignore
                return "NoMatch", getattr(nm, "reason", None)
            except Exception:
                return "NoMatch", None
    except Exception:
        pass
    try:
        jr = res.properties.get_property(speechsdk.PropertyId.SpeechServiceResponse_JsonResult)
    except Exception:
        jr = None
    return "Unknown", (jr[:400] if isinstance(jr, str) else None)

def _clean_text(text: str) -> str:
    for f in ["えっと", "えー", "ええと", "あの", "その"]:
        text = text.replace(f, "")
    return " ".join(text.split())

def _calc_wpm(text: str, start_ms: int, end_ms: int) -> Optional[float]:
    words = len(text.split()) if text else 0
    total_ms = max(0, end_ms - start_ms)
    return round((words / (total_ms / 1000 / 60)), 1) if total_ms > 0 else None

def _count_fillers(text: str) -> Dict[str, int]:
    res = {}
    for f in ["えっと", "えー", "ええと", "あの", "その"]:
        c = text.count(f)
        if c > 0:
            res[f] = c
    return res

# ---- 単発認識（短文向け） ----
def transcribe_once(wav_path: str, locale: str = "ja-JP"):
    rec = _build_speech_recognizer_from_file(wav_path, locale)
    res: speechsdk.SpeechRecognitionResult = rec.recognize_once_async().get()

    try:
        raw = res.properties.get_property(speechsdk.PropertyId.SpeechServiceResponse_JsonResult)
        if raw:
            log.debug("Speech raw(head): %s", raw[:800])
    except Exception:
        pass

    if res.reason == speechsdk.ResultReason.RecognizedSpeech and (res.text or "").strip():
        text_raw = res.text.strip()
        start_ms = int(res.offset / 10_000)
        end_ms = int((res.offset + res.duration) / 10_000)
        segments = [{"start_ms": start_ms, "end_ms": end_ms, "text": text_raw}]
        text_clean = _clean_text(text_raw)
        wpm = _calc_wpm(text_clean, start_ms, end_ms)
        metrics = {"wpm": wpm, "fillers": _count_fillers(text_raw), "confidence_avg": None}
        return text_raw, text_clean, segments, metrics

    reason, more = _reason_details_safe(res)
    raise RuntimeError(f"音声認識に失敗しました（reason={reason} detail={more}）")

# ---- 連続認識（長文向け：ファイルベース）----
def transcribe_continuous_from_file(wav_path: str, locale: str = "ja-JP"):
    import threading
    sc = get_speech_config()
    if locale and sc.speech_recognition_language != locale:
        sc.speech_recognition_language = locale

    audio_config = speechsdk.audio.AudioConfig(filename=wav_path)
    recognizer = speechsdk.SpeechRecognizer(speech_config=sc, audio_config=audio_config)

    results = []
    done = threading.Event()

    def recognized_cb(evt):
        res = evt.result
        if res.reason == speechsdk.ResultReason.RecognizedSpeech and res.text:
            start_ms = int(res.offset / 10_000)
            end_ms   = int((res.offset + res.duration) / 10_000)
            results.append({"start_ms": start_ms, "end_ms": end_ms, "text": res.text.strip()})

    def canceled_cb(evt):
        done.set()

    def session_stopped_cb(evt):
        done.set()

    recognizer.recognized.connect(recognized_cb)
    recognizer.session_stopped.connect(session_stopped_cb)
    recognizer.canceled.connect(canceled_cb)

    recognizer.start_continuous_recognition_async().get()
    done.wait(timeout=600)  # 最大10分
    recognizer.stop_continuous_recognition_async().get()

    full_text = " ".join([r["text"] for r in results]).strip()
    if not full_text:
        raise RuntimeError("連続認識でテキストを取得できませんでした。")

    start_ms = results[0]["start_ms"]
    end_ms   = results[-1]["end_ms"]
    wpm = _calc_wpm(full_text, start_ms, end_ms)

    return full_text, full_text, results, {"wpm": wpm, "fillers": _count_fillers(full_text), "confidence_avg": None}

# ====== ヘルス ======
@app.get("/health")
def health():
    return {"status": "ok"}

# ====== HTTP: /v1/transcribe ======
@app.post("/v1/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    respond_first: bool = Query(False, description="Trueでまず認識結果のみ即時返却し、Blob保存は非同期で継続"),
    use_continuous: bool = Query(False, description="Trueで連続認識モード（長文対応）")
):
    if not (file.content_type or "").startswith("audio/"):
        raise HTTPException(status_code=400, detail="音声ファイルをアップロードしてください（audio/*）")

    tmp_input = None
    tmp_wav = None
    try:
        # 一時ファイルへ保存
        fd, tmp_input = tempfile.mkstemp()
        os.close(fd)
        data = await file.read()
        with open(tmp_input, "wb") as f:
            f.write(data)

        # 変換（WAV 16k/mono/PCMはスキップ）
        tmp_wav = ensure_wav_16k_mono(tmp_input)

        # 認識（to_threadで別スレッド実行）
        if use_continuous:
            text_raw, text_clean, segments, metrics = await asyncio.to_thread(
                transcribe_continuous_from_file, tmp_wav, SPEECH_LOCALE
            )
        else:
            text_raw, text_clean, segments, metrics = await asyncio.to_thread(
                transcribe_once, tmp_wav, SPEECH_LOCALE
            )

        # 応答ペイロード
        resp = {
            "text": text_clean or text_raw,
            "text_raw": text_raw,
            "text_clean": text_clean,
            "segments": segments,
            "metrics": metrics,
        }

        async def save_to_blob():
            try:
                bsc = get_bsc()
                # 1) 音声
                blob_audio_name = f"{datetime.utcnow().strftime('%Y%m%d')}/{uuid.uuid4().hex}.wav"
                with open(tmp_wav, "rb") as rf:
                    bsc.get_blob_client(STORAGE_CONTAINER_AUDIO, blob_audio_name).upload_blob(
                        rf, overwrite=True,
                        content_settings=ContentSettings(content_type="audio/wav")
                    )
                # 2) テキスト（JSON）
                transcript_json_name = f"{datetime.utcnow().strftime('%Y%m%d')}/{uuid.uuid4().hex}.json"
                payload = {
                    "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                    "meta": {"language": SPEECH_LOCALE},
                    "text_raw": text_raw,
                    "text_clean": text_clean,
                    "segments": segments,
                    "metrics": metrics,
                    "pii_redacted": False,
                }
                bsc.get_blob_client(STORAGE_CONTAINER_TRANSCRIPTS, transcript_json_name).upload_blob(
                    json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    overwrite=True,
                    content_settings=ContentSettings(content_type="application/json; charset=utf-8")
                )
                log.info("Blob saved: %s/%s , %s/%s",
                         STORAGE_CONTAINER_AUDIO, blob_audio_name,
                         STORAGE_CONTAINER_TRANSCRIPTS, transcript_json_name)
                resp["audio_blob"] = f"{STORAGE_CONTAINER_AUDIO}/{blob_audio_name}"
                resp["transcript_blob"] = f"{STORAGE_CONTAINER_TRANSCRIPTS}/{transcript_json_name}"
            except Exception as e:
                log.exception("Blob save failed: %s", e)

        if respond_first:
            asyncio.create_task(save_to_blob())
            return JSONResponse(content=resp)
        else:
            await save_to_blob()
            return JSONResponse(content=resp)

    except HTTPException:
        raise
    except RuntimeError as e:
        log.exception("RuntimeError: %s", e)
        raise HTTPException(status_code=500, detail=f"認識エラー: {str(e)}")
    except Exception as e:
        log.exception("Unhandled error: %s", e)
        raise HTTPException(status_code=500, detail=f"認識エラー: {str(e)}")
    finally:
        try:
            if tmp_input and os.path.exists(tmp_input) and tmp_input != tmp_wav:
                os.remove(tmp_input)
        except Exception:
            pass
        if tmp_wav and os.path.exists(tmp_wav) and not respond_first:
            try:
                os.remove(tmp_wav)
            except Exception:
                pass

# ====== WebSocket: /v1/stream/ws ======
# プロトコル：
# 1) 接続→最初に JSON: {"session_id":"...", "lang":"ja-JP"} を send
# 2) 以降は PCM(16k/mono/16bit) を 100〜200ms ごとに send (バイナリ)
# 3) 録音終了時に テキスト "end" を send → サーバは final を返して close
#    final: {"type":"final", "text":"...", "segments":[...], "metrics":{...}}
@app.websocket("/v1/stream/ws")
async def stream_ws(ws: WebSocket):
    await ws.accept()
    tmp_wav_for_blob: Optional[str] = None  # 保存用に最後に書き出すことも可能（必要なら）
    try:
        # 1) メタ情報
        meta = await ws.receive_json()
        locale = meta.get("lang", SPEECH_LOCALE)
        session_id = meta.get("session_id", uuid.uuid4().hex)

        # 2) PushAudioInputStream 準備（フォーマットは PCM 16k/mono/16bit）
        stream_format = speechsdk.audio.AudioStreamFormat(
            samples_per_second=16000, bits_per_sample=16, channels=1
        )
        push_stream = speechsdk.audio.PushAudioInputStream(stream_format=stream_format)
        audio_config = speechsdk.audio.AudioConfig(stream=push_stream)
        sc = get_speech_config()
        if locale and sc.speech_recognition_language != locale:
            sc.speech_recognition_language = locale
        recognizer = speechsdk.SpeechRecognizer(speech_config=sc, audio_config=audio_config)

        # 受信→最終結果だけまとめる
        results = []
        import threading
        done = threading.Event()

        def recognized_cb(evt):
            res = evt.result
            if res.reason == speechsdk.ResultReason.RecognizedSpeech and res.text:
                start_ms = int(res.offset / 10_000)
                end_ms   = int((res.offset + res.duration) / 10_000)
                results.append({"start_ms": start_ms, "end_ms": end_ms, "text": res.text.strip()})

        def canceled_cb(evt):
            done.set()

        def session_stopped_cb(evt):
            done.set()

        recognizer.recognized.connect(recognized_cb)
        recognizer.session_stopped.connect(session_stopped_cb)
        recognizer.canceled.connect(canceled_cb)

        recognizer.start_continuous_recognition_async().get()

        # 3) 音声受信ループ
        while True:
            msg = await ws.receive()
            if "bytes" in msg and msg["bytes"] is not None:
                # バイナリ（PCMチャンク）
                push_stream.write(msg["bytes"])
            elif "text" in msg and msg["text"] is not None:
                if msg["text"] == "end":
                    # 入力終端
                    push_stream.close()
                    break
                # それ以外のテキストは無視（必要に応じて制御コマンドを追加）

        # 4) 最終確定を待つ
        done.wait(timeout=30)  # 十分短いタイムアウト

        recognizer.stop_continuous_recognition_async().get()

        full_text = " ".join([r["text"] for r in results]).strip()
        if not full_text:
            # 失敗時もエラーでなく空結果を返すかは要件次第。ここではエラーに。
            await ws.send_json({"type": "error", "detail": "テキストを取得できませんでした。"})
            await ws.close()
            return

        start_ms = results[0]["start_ms"]
        end_ms   = results[-1]["end_ms"]
        metrics = {"wpm": _calc_wpm(full_text, start_ms, end_ms),
                   "fillers": _count_fillers(full_text),
                   "confidence_avg": None}

        # 5) 最終結果を返して即時クローズ（体感速度優先）
        await ws.send_json({
            "type": "final",
            "session_id": session_id,
            "text": full_text,
            "segments": results,
            "metrics": metrics
        })

        # 6) 保存はバックグラウンド（体感待ちゼロ）
        async def save_to_blob_ws():
            try:
                # 必要に応じて音声を丸ごと保存したい場合、WS受信中にローカルWAVへ追記する設計にする。
                # シンプル優先のためここではテキストのみ保存。
                bsc = get_bsc()
                transcript_json_name = f"{datetime.utcnow().strftime('%Y%m%d')}/{uuid.uuid4().hex}.json"
                payload = {
                    "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                    "meta": {"language": locale, "session_id": session_id},
                    "text_raw": full_text,
                    "text_clean": _clean_text(full_text),
                    "segments": results,
                    "metrics": metrics,
                    "pii_redacted": False,
                }
                bsc.get_blob_client(STORAGE_CONTAINER_TRANSCRIPTS, transcript_json_name).upload_blob(
                    json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    overwrite=True,
                    content_settings=ContentSettings(content_type="application/json; charset=utf-8")
                )
                log.info("WS transcript saved: %s/%s",
                         STORAGE_CONTAINER_TRANSCRIPTS, transcript_json_name)
            except Exception as e:
                log.exception("WS Blob save failed: %s", e)

        asyncio.create_task(save_to_blob_ws())

        await ws.close()

    except WebSocketDisconnect:
        # クライアント切断
        pass
    except Exception as e:
        log.exception("WS error: %s", e)
        try:
            await ws.send_json({"type": "error", "detail": f"{e}"})
        except Exception:
            pass
        try:
            await ws.close()
        except Exception:
            pass

@app.websocket("/ws/echo")
async def ws_echo(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            msg = await ws.receive_text()
            await ws.send_text(f"echo:{msg}")
            if msg == "bye":
                await ws.close()
                break
    except Exception:
        try:
            await ws.close()
        except:
            pass
