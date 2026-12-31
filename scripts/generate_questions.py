import json
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_JSON = ROOT / "daily_questions.json"
HISTORY_JSON = ROOT / "data" / "history_topics.json"
OPTIONAL_PDF = ROOT / "syllabus_ip_ver6_5.pdf"

JST = ZoneInfo("Asia/Tokyo")
MODEL_ID = os.environ.get("GEMINI_MODEL", "gemini-helium")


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


class DailyQuizSet(BaseModel):
    questions: list[QuestionItem]


SYLLABUS_V65_FOCUS = """
【対象シラバス】IPA公式 ITパスポート試験 シラバス Ver.6.5（令和8年1月改訂）
【重点・改訂ポイント】
- Ver.6.5（11p）：中小受託取引適正化法（取適法、旧・下請法相当）、景品表示法（ステルスマーケティング規制）、特定デジタルプラットフォーム透明性法、労働関連契約（請負・準委任・派遣・雇用）
- Ver.6.4（12p）：情報流通プラットフォーム対処法（旧・プロバイダ責任制限法改正：削除迅速化・運用透明化・発信者情報開示請求）、ELSI、エコーチェンバー、フィルターバブル、ファクトチェック
- 標準化7大規格：ISO 9000（品質）、ISO 14000（環境）、ISO 26000（社会的責任）、ISO/IEC 27000（ISMS）、ISO 30414（人的資本報告）、JIS Q 31000（リスクマネジメント）、JIS Q 38500（ITガバナンス）
- 生成AI・AIガバナンス：XAI、HITL、ハルシネーション、ディープフェイク、オプトアウトポリシー、プロンプトインジェクション攻撃、敵対的サンプル、AI学習/生成データの著作権・個人情報留意点
- 最新セキュリティ：ビジネスメール詐欺（BEC）、二重脅迫、ファイルレスマルウェア、スミッシング、不正のトライアングル、3-2-1ルール、WORM、イミュータブルバックアップ、EDR、DLP、SIEM、ISMAP、J-CSIP、J-CRAT、SECURITY ACTION、EMV 3-Dセキュア、リスクベース認証、パスワードレス認証、アンチパスバック、インターロック、PKI/CA/CRL
- 頻出・混同しやすい略語・理論：BPR/BPO/BPM、ERP/MRP/CRM/SCM/SFA、SLA/SLO/SLI/SLM、MTBF/MTTR/稼働率、RFI/RFP、DevOps/MLOps/スクラム、正規化/ACID/ロールバック/ロールフォワード、DNS/DHCP/LPWA/VLAN/ゼロトラスト、損益分岐点・売上高利益率・稼働率・工数/プロジェクト計算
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
    # 直近200問分の履歴を保持
    HISTORY_JSON.write_text(
        json.dumps(history[-200:], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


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


def is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "503",
            "429",
            "500",
            "504",
            "UNAVAILABLE",
            "RESOURCE_EXHAUSTED",
            "DEADLINE_EXCEEDED",
            "INTERNAL",
            "HIGH DEMAND",
            "TIMED OUT",
            "CONNECTION",
        )
    )


def generate_with_retry(
    client: genai.Client,
    contents: list | str,
    config: types.GenerateContentConfig,
    max_retries: int = 4,
):
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return client.models.generate_content(
                model=MODEL_ID,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last_err = exc
            if is_retryable_error(exc) and attempt < max_retries:
                wait_sec = 3 * (2 ** (attempt - 1)) + random.uniform(0, 1.0)
                print(
                    f"⚠️ Gemini API 一時エラー（試行 {attempt}/{max_retries}）: "
                    f"{wait_sec:.1f}秒後にリトライします... ({exc})"
                )
                time.sleep(wait_sec)
                continue
            raise
    raise last_err  # pragma: no cover


def main() -> None:
    now_jst = datetime.now(JST)
    today_str = now_jst.strftime("%Y-%m-%d")
    history = load_history()
    avoid_tags = list(dict.fromkeys(h.get("topicTag", "") for h in history if h.get("topicTag")))

    avoid_block = (
        "\n".join(f"- {t}" for t in avoid_tags[-120:])
        if avoid_tags
        else "（まだ履歴なし）"
    )

    prompt = f"""あなたはITパスポート試験の予想問題作成コーチです。
本日は {today_str} です。IPA公式シラバスVer.6.5に厳密に準拠し、**新しい予想問題をちょうど10問**作成してください。

{SYLLABUS_V65_FOCUS}

【絶対ルール】
1. 次の直近出題済みトピックと同じテーマ・同じ用語を正解にしない（重複ゼロ）：
{avoid_block}

2. 難易度バランス（計10問）：
- 6問：紛らわしい規格・似た略語・業務シナリオから選ぶ「中級+」（二択で迷うレベル）
  - 2問：Ver.6.4〜6.5の改訂トピック（法務・情報倫理・生成AI・最新セキュリティ）から「中級+」
  - 1問：計算問題（isCalc=true。損益分岐点、稼働率、MTBF/MTTR、利益率、工数・進捗、2進数・データ量など。数値を必ず検算して正解がちょうど1つに一致すること）
  - 1問：確実に取れる鉄板の「基礎」

3. 「1問4論点」ルール：
- optionsの4つはすべて本番頻出語や紛らわしい類似語にする（明らかなダミーは禁止）。
  - optionsとoptionMeaningsの先頭に「ア：」「イ：」「A.」などの記号は絶対に付けない（アプリ側で自動シャッフルするため）。
  - 正誤の根拠は正確に検証し、誤りのないシラバス定義に基づくこと。
  - hintsの1つ目は問題文の注目キーワード、2つ目は消去法や作問意図のヒントにする。
  - formulaGuideは計算問題のみ3行以内の解法の型を入れ、非計算問題は空文字にする。
  - 個人情報や特定の受験者名は一切含めない。
"""

    contents: list | str = prompt
    if OPTIONAL_PDF.exists() and OPTIONAL_PDF.stat().st_size < 15 * 1024 * 1024:
        pdf_part = types.Part.from_bytes(
            data=OPTIONAL_PDF.read_bytes(),
            mime_type="application/pdf",
        )
        contents = [pdf_part, prompt]
        print(f"PDF attached: {OPTIONAL_PDF.name}")

    client = genai.Client()
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=DailyQuizSet,
        thinking_config=types.ThinkingConfig(thinking_level="MEDIUM"),
        max_output_tokens=16384,
        temperature=0.7,
    )
    response = generate_with_retry(client, contents, config, max_retries=4)

    quiz_set = (
        response.parsed
        if isinstance(response.parsed, DailyQuizSet)
        else DailyQuizSet.model_validate_json(response.text)
    )

    validated: list[dict] = []
    for idx, q in enumerate(quiz_set.questions, start=1):
        if len(q.options) != 4 or len(q.optionMeanings) != 4 or not (0 <= q.correctIndex <= 3):
            raise ValueError(f"Q{idx}: 選択肢または正解インデックスの形式が不正です")
        if len(q.hints) < 2:
            q.hints = (q.hints + ["選択肢の定義を1つずつ比べてみましょう"])[:2]
        item = shuffle_question(q)
        item["id"] = f"ai_{today_str.replace('-', '')}_{idx:02d}"
        validated.append(item)

    if len(validated) != 10:
        raise ValueError(f"生成問題数が10問ではありません（{len(validated)}問）")

    payload = {
        "date": today_str,
        "generatedAt": now_jst.isoformat(timespec="seconds"),
        "model": MODEL_ID,
        "syllabusVersion": "6.5",
        "questions": validated,
    }

    OUTPUT_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for item in validated:
        history.append({"date": today_str, "topicTag": item["topicTag"]})
    save_history(history)
    print(f"Generated {len(validated)} questions for {today_str} using {MODEL_ID}.")


if __name__ == "__main__":
    main()