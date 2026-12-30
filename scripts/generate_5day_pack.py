import json
import os
import random
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_JSON = ROOT / "data" / "next_5days.json"
HISTORY_JSON = ROOT / "data" / "history_topics.json"
OPTIONAL_PDF = ROOT / "syllabus_ip_ver6_5.pdf"

JST = timezone(timedelta(hours=9))
MAX_HISTORY = 500
REQUEST_TIMEOUT_MS = 150_000  # 150秒（google-genai SDKはミリ秒指定）

# 環境変数 GEMINI_MODEL で上書き可能（カンマ区切りで複数指定も可）
DEFAULT_MODELS = [
    "gemini-helium",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]
env_models = os.environ.get("GEMINI_MODEL", "").strip()
MODEL_CANDIDATES = (
    [m.strip() for m in env_models.split(",") if m.strip()]
    if env_models
    else DEFAULT_MODELS
)

DAY_THEMES = [
    (1, "ストラテジ・法務・標準化（取適法、情報流通プラットフォーム対処法、景品表示法、労働/取引関連、ISO/JIS 7大規格など）"),
    (2, "経営戦略・マネジメント・監査（BPR/BPO、ERP/CRM/SCM、SLA/SLO、システム監査、アジャイル/DevOps、RFI/RFPなど）"),
    (3, "生成AI・AIガバナンス・セキュリティ（XAI、HITL、ハルシネーション、プロンプトインジェクション、EDR/DLP/SIEM、PKI、物理対策など）"),
    (4, "テクノロジ基礎・DB・ネットワーク（正規化、ACID、ロールバック、DNS/DHCP、ゼロトラスト、システム構成・信頼性など）"),
    (5, "全分野ミックス総仕上げ（二択で迷う中級+αの業務シナリオ、複数条件の見極め、計算問題強化）"),
]


class QuestionItem(BaseModel):
    field: Literal["ストラテジ", "マネジメント", "テクノロジ"]
    level: Literal["基礎", "中級+"]
    isCalc: bool
    topicTag: str = Field(description="出題の核となる用語名（重複防止用・短く）")
    question: str = Field(description="CBT本番形式の4択問題文（業務シナリオ中心）")
    options: list[str] = Field(description="4つの選択肢。先頭にア・イ・ウ・エ等の記号は付けない")
    correctIndex: int = Field(description="options内の正解インデックス（0〜3）")
    reason: str = Field(description="正解の根拠を1〜2文で簡潔に")
    optionMeanings: list[str] = Field(
        description="optionsと同じ順序で4要素。各選択肢の本来の意味（先頭記号なし）"
    )
    tip: str = Field(description="3秒で見分けるコツや語呂合わせ（1文）")
    hints: list[str] = Field(
        description="2要素：[注目キーワードのヒント, 消去法と作問意図のヒント]"
    )
    formulaGuide: str = Field(
        description="isCalc=trueなら3行以内の解法の型（改行区切り）。それ以外は空文字"
    )


class DayQuizSet(BaseModel):
    questions: list[QuestionItem]


SYLLABUS_V65_FOCUS = """
【対象シラバス】IPA公式 ITパスポート試験 シラバス Ver.6.5（令和8年1月改訂）
- Ver.6.5（11p）：中小受託取引適正化法（取適法、旧・下請法相当）、景品表示法（ステルスマーケティング規制）、特定デジタルプラットフォーム透明性法、請負・準委任・派遣・雇用契約
- Ver.6.4（12p）：情報流通プラットフォーム対処法（削除迅速化・運用透明化・発信者情報開示請求）、ELSI、エコーチェンバー、フィルターバブル、ファクトチェック
- 標準化7大規格：ISO 9000（品質）、ISO 14000（環境）、ISO 26000（社会的責任）、ISO/IEC 27000（ISMS）、ISO 30414（人的資本報告）、JIS Q 31000（リスクマネジメント）、JIS Q 38500（ITガバナンス）
- 生成AI・AIガバナンス：XAI、HITL、ハルシネーション、ディープフェイク、オプトアウトポリシー、プロンプトインジェクション攻撃、敵対的サンプル、AI学習/生成データの著作権・個人情報留意点
- 最新セキュリティ：BEC、二重脅迫、ファイルレスマルウェア、スミッシング、不正のトライアングル、3-2-1ルール、WORM、イミュータブルバックアップ、EDR/DLP/SIEM、ISMAP、J-CSIP、J-CRAT、SECURITY ACTION、EMV 3-Dセキュア、リスクベース認証、パスワードレス認証、アンチパスバック、インターロック、PKI/CA/CRL
- 頻出・混同しやすい略語・理論：BPR/BPO/BPM、ERP/MRP/CRM/SCM/SFA、SLA/SLO/SLI/SLM、MTBF/MTTR/稼働率、RFI/RFP、DevOps/MLOps/スクラム、正規化/ACID/ロールバック/ロールフォワード、DNS/DHCP/LPWA/VLAN/ゼロトラスト、損益分岐点・利益率・稼働率・工数計算
"""

PREFIX_RE = re.compile(r"^[アイウエア-エA-Da-d1-4][：:．.\s ]+")


def strip_label(text: str) -> str:
    return PREFIX_RE.sub("", text.strip()).strip()


def load_history() -> list[dict]:
    if not HISTORY_JSON.exists():
        return []
    try:
        data = json.loads(HISTORY_JSON.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_history(history: list[dict]) -> None:
    HISTORY_JSON.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_JSON.write_text(
        json.dumps(history[-MAX_HISTORY:], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_next_pack_number() -> int:
    if not OUTPUT_JSON.exists():
        return 2  # 内蔵50問を第1弾として扱う
    try:
        prev = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        return int(prev.get("packNumber", 1)) + 1
    except Exception:
        return 2


def is_auth_error(err: Exception) -> bool:
    msg = str(err).upper()
    return "API_KEY_INVALID" in msg or "401 UNAUTHENTICATED" in msg or "403 PERMISSION_DENIED" in msg


def is_transient_error(err: Exception) -> bool:
    msg = str(err).upper()
    keywords = (
        "503", "UNAVAILABLE",
        "429", "RESOURCE_EXHAUSTED",
        "500", "INTERNAL",
        "504", "DEADLINE_EXCEEDED",
        "TIMEOUT", "TIMED OUT", "CONNECTION",
    )
    return any(k in msg for k in keywords)


def shuffle_question(q: QuestionItem) -> dict:
    paired = list(enumerate(q.options))
    random.shuffle(paired)
    new_options = [strip_label(opt) for _, opt in paired]
    new_meanings = [strip_label(q.optionMeanings[orig_idx]) for orig_idx, _ in paired]
    new_correct_index = next(
        new_i for new_i, (orig_idx, _) in enumerate(paired) if orig_idx == q.correctIndex
    )
    return {
        "field": q.field,
        "level": q.level,
        "isCalc": q.isCalc,
        "topicTag": q.topicTag.strip(),
        "question": q.question.strip(),
        "options": new_options,
        "correctIndex": new_correct_index,
        "reason": q.reason.strip(),
        "optionMeanings": new_meanings,
        "tip": q.tip.strip(),
        "hints": [h.strip() for h in q.hints[:2]],
        "formulaGuide": q.formulaGuide.strip() if q.isCalc else "",
    }


def generate_one_day(
    client: genai.Client,
    pdf_part: types.Part | None,
    day: int,
    theme: str,
    avoid_tags: list[str],
    pack_id: str,
    today_str: str,
) -> tuple[list[dict], str]:
    avoid_block = (
        "\n".join(f"- {t}" for t in avoid_tags[-200:])
        if avoid_tags
        else "（まだ履歴なし）"
    )

    calc_count = 2 if day == 5 else 1
    mid_count = 7 if day == 5 else 8

    prompt = f"""あなたはITパスポート試験の予想問題作成コーチです。
本日は {today_str} です。IPA公式シラバスVer.6.5に厳密に準拠し、**5日分パックの Day {day} 用**として、**新しい予想問題をちょうど10問**作成してください。

【Day {day} の重点テーマ】
{theme}

{SYLLABUS_V65_FOCUS}

【絶対ルール】
1. 次の出題済みトピックと同じテーマ・同じ用語を正解にしない（重複ゼロ）：
{avoid_block}

2. 難易度・構成バランス（計10問）：
   - {mid_count}問：二択で迷う「中級+」（紛らわしい規格・似た略語・業務シナリオ・複数記述の組合せ）
   - {calc_count}問：計算問題（isCalc=true。損益分岐点、稼働率、MTBF/MTTR、利益率、工数・進捗、データ量・2進数など。必ず検算して正解がちょうど1つに一致すること）
   - 1問：確実に取れる鉄板の「基礎」

3. 「1問4論点」ルール：
   - optionsの4つはすべて本番頻出語や紛らわしい類似語にする（明らかなダミー禁止）。
   - optionsとoptionMeaningsの先頭に「ア：」「イ：」「A.」等の記号は絶対に付けない。
   - hintsの1つ目は注目キーワード、2つ目は消去法と作問意図のヒント。
   - formulaGuideは計算問題のみ3行以内の解法の型を入れ、非計算問題は空文字にする。
   - 個人情報や特定の受験者名は一切含めない。
"""

    contents: list | str = [pdf_part, prompt] if pdf_part is not None else prompt
    last_err: Exception | None = None

    for model_id in MODEL_CANDIDATES:
        # 503/429時は1回だけ15秒待って再試行し、それでもダメなら次のモデルへ退避
        max_attempts = 2
        for attempt in range(max_attempts):
            started = time.monotonic()
            try:
                print(f"Day {day}: trying {model_id} (attempt {attempt + 1}/{max_attempts})...")
                response = client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=DayQuizSet,
                        thinking_config=types.ThinkingConfig(thinking_level="MEDIUM"),
                        max_output_tokens=16384,
                    ),
                )
                quiz_set = (
                    response.parsed
                    if isinstance(response.parsed, DayQuizSet)
                    else DayQuizSet.model_validate_json(response.text)
                )

                validated: list[dict] = []
                for idx, q in enumerate(quiz_set.questions, start=1):
                    if (
                        len(q.options) != 4
                        or len(q.optionMeanings) != 4
                        or not (0 <= q.correctIndex <= 3)
                    ):
                        raise ValueError(f"Day{day} Q{idx}: 選択肢形式エラー")
                    if len(q.hints) < 2:
                        q.hints = (q.hints + ["選択肢の定義を1つずつ比べてみましょう"])[:2]
                    item = shuffle_question(q)
                    item["id"] = f"{pack_id}_d{day}_{idx:02d}"
                    item["day"] = day
                    validated.append(item)

                if len(validated) != 10:
                    raise ValueError(f"Day{day}: 生成数が10問ではありません（{len(validated)}問）")

                elapsed = time.monotonic() - started
                print(f"Day {day}: OK with {model_id} ({elapsed:.1f}s)")
                return validated, model_id

            except Exception as err:
                last_err = err
                elapsed = time.monotonic() - started
                print(f"Day {day} [{model_id}] attempt {attempt + 1} failed ({elapsed:.1f}s): {err}")

                if is_auth_error(err):
                    raise

                # 一時エラー(503/429等)なら同じモデルで1回だけ待機リトライ、それ以外はすぐ次のモデルへ
                if attempt + 1 < max_attempts and is_transient_error(err):
                    wait_sec = 15
                    print(f"Waiting {wait_sec}s before retry...")
                    time.sleep(wait_sec)
                else:
                    print(f"Switching to next fallback model for Day {day}...")
                    break

    raise RuntimeError(f"Day {day} generation failed across all models: {MODEL_CANDIDATES}") from last_err


def main() -> None:
    now_jst = datetime.now(JST)
    today_str = now_jst.strftime("%Y-%m-%d")
    pack_id = f"pack_{now_jst.strftime('%Y%m%d_%H%M')}"
    pack_number = get_next_pack_number()

    history = load_history()
    avoid_tags = list(dict.fromkeys(h.get("topicTag", "") for h in history if h.get("topicTag")))

    pdf_part: types.Part | None = None
    if OPTIONAL_PDF.exists() and OPTIONAL_PDF.stat().st_size < 15 * 1024 * 1024:
        pdf_part = types.Part.from_bytes(
            data=OPTIONAL_PDF.read_bytes(),
            mime_type="application/pdf",
        )
        print(f"PDF attached: {OPTIONAL_PDF.name}")

    client = genai.Client(http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
    all_questions: list[dict] = []
    used_models: list[str] = []

    for day, theme in DAY_THEMES:
        print(f"Generating Day {day}/5...")
        day_qs, used_model = generate_one_day(
            client=client,
            pdf_part=pdf_part,
            day=day,
            theme=theme,
            avoid_tags=avoid_tags,
            pack_id=pack_id,
            today_str=today_str,
        )
        all_questions.extend(day_qs)
        if used_model not in used_models:
            used_models.append(used_model)
        for q in day_qs:
            if q["topicTag"] not in avoid_tags:
                avoid_tags.append(q["topicTag"])
            history.append({"date": today_str, "topicTag": q["topicTag"], "packId": pack_id})
        if day < 5:
            time.sleep(5)

    payload = {
        "packId": pack_id,
        "packNumber": pack_number,
        "date": today_str,
        "generatedAt": now_jst.isoformat(timespec="seconds"),
        "model": ", ".join(used_models),
        "syllabusVersion": "6.5",
        "questions": all_questions,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_history(history)
    print(
        f"Saved {len(all_questions)} questions -> {OUTPUT_JSON} "
        f"({pack_id}, #{pack_number}, models={used_models})"
    )


if __name__ == "__main__":
    main()