#!/usr/bin/env python3
"""Refresh NVIDIA questions for accepted pages using their existing printed text."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml
from generate_content import GEN, PRM, Writer, _read_env

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persdocbench.content.blocks import extract_json  # noqa: E402
from persdocbench.content.dispatcher import (  # noqa: E402
    Dispatcher,
    MalformedOutput,
    Request,
    Response,
)
from persdocbench.content.gates import GateReport, text_sha256  # noqa: E402
from persdocbench.content.keys import KeyPool, parse_keys  # noqa: E402
from persdocbench.content.ledger import Ledger  # noqa: E402
from persdocbench.content.nvidia import NvidiaClient  # noqa: E402
from persdocbench.content.questions import (  # noqa: E402
    combine_questions,
    model_questions_for,
    typed_questions,
    validated_model_questions,
    visible_fragments,
)
from persdocbench.content.runs import run_records  # noqa: E402


def visible_blocks(record: dict, layout_ids: set[str] | None) -> list[dict]:
    blocks = []
    for index, source in enumerate(record.get("blocks") or []):
        key = f"b{index}"
        if (layout_ids is None or key in layout_ids) and any(visible_fragments(source)):
            blocks.append({**source, "id": key})
    return blocks


def cited_excerpts(blocks: list[dict]) -> tuple[list[dict], dict[str, tuple[str, str]]]:
    """Show numbered excerpts and keep their exact spelling for evidence validation."""
    visible: list[dict] = []
    citations: dict[str, tuple[str, str]] = {}

    def excerpts(block_id: str, text: str) -> Iterator[dict[str, str]]:
        for part in re.split(r"(?<=[.!؟?])\s+|\n+", text.strip()):
            if not part:
                continue
            evidence_id = f"e{len(citations) + 1}"
            citations[evidence_id] = (block_id, part)
            yield {"id": evidence_id, "text": part}

    for block in blocks:
        if block["type"] in {"title", "heading", "equation"}:
            continue
        block_id = block["id"]
        projection: dict[str, Any] = {
            "type": block["type"],
            "role": block.get("role") or block["type"],
        }
        if block["type"] == "table":
            projection["caption"] = list(
                excerpts(block_id, str(block.get("caption") or ""))
            )
            projection["header"] = block.get("header") or []
            projection["rows"] = [
                [list(excerpts(block_id, str(cell))) for cell in row]
                for row in block.get("rows") or []
            ]
        else:
            projection["printed_text"] = [
                item
                for text in visible_fragments(block)
                for item in excerpts(block_id, text)
            ]
        visible.append(projection)
    return visible, citations


def make_request(uid: str, visible: list[dict], model: str, contract: str) -> Request:
    system = "\n".join(
        (
            "شما برای متن چاپی فارسی پرسش و پاسخ کوتاه می‌نویسید. فقط یک شیء JSON بدهید.",
            "تنها کلید سطح بالا questions است. هر عضو questions یک شیء کامل با سؤال، پاسخ، نوع و شاهد خودش است.",
            'الگوی قالب: {"questions":[{"question":"حجم نمونه چند لیتر بود؟","answer_type":"float","answer":5.8,"evidence_id":"e4"},{"question":"جلسه در کدام شهر برگزار شد؟","answer_type":"string","answer":"یزد","evidence_id":"e9"},{"question":"آیا دروازه باز است؟","answer_type":"boolean","answer":false,"evidence_id":"e6"}]}',
            "evidence_id را از همان قطعه‌ای بردارید که پاسخ یا گزارهٔ کامل در متن آن آمده است. متن شاهد را دوباره ننویسید.",
            "همهٔ کلیدها باید درون هر عضو آرایه باشند. answer_type برای مقدار true یا false فقط boolean است.",
            "اول یک سؤال ساده دربارهٔ عدد یا نام صریح در متن بسازید. از محاسبه، حدس یا اطلاعات بیرون از متن استفاده نکنید.",
            contract,
        )
    )
    prompt = "متن چاپ‌شدهٔ صفحه:\n" + json.dumps(visible, ensure_ascii=False)
    return Request(
        prompt=prompt,
        model=model,
        params={
            "max_tokens": 1800,
            "temperature": 0.20,
            "top_p": 0.9,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        },
        variant=uid,
        meta={"unit_id": uid, "min_words": 1},
    )


def decode_questions(
    raw: str,
    citations: dict[str, tuple[str, str]],
    blocks: list[dict],
    *,
    uid: str,
    model: str,
) -> list[dict]:
    supplied = extract_json(raw).get("questions")
    grounded = []
    if isinstance(supplied, list):
        for item in supplied[:8]:
            if not isinstance(item, dict):
                continue
            if citation := citations.get(str(item.get("evidence_id"))):
                block_id, quote = citation
                grounded.append(
                    {
                        **{
                            key: item.get(key)
                            for key in ("question", "answer_type", "answer", "answer_raw")
                        },
                        "block_id": block_id,
                        "evidence_quote": quote,
                    }
                )
    questions = combine_questions(
        uid, validated_model_questions(grounded, blocks, model=model)
    )
    if not questions:
        raise MalformedOutput("no grounded typed questions")
    return questions


async def refresh(
    args: argparse.Namespace,
    requests_by_model: list[list[Request]],
    documents: dict[str, list[dict]],
    citations: dict[str, dict[str, tuple[str, str]]],
    config: dict,
) -> None:
    _read_env()
    provider = config["provider"]
    keys = parse_keys(os.getenv(provider["key_env"]))
    if not keys:
        raise SystemExit(f"{provider['key_env']} is required")
    pool = KeyPool(
        keys,
        rate_per_minute=float(args.rpm or provider["requests_per_minute_per_key"]),
        burst=int(provider["burst_per_key"]),
    )
    client = NvidiaClient(
        base_url=os.getenv("NVIDIA_BASE_URL") or provider["base_url"],
        timeout=args.timeout,
    )
    work = args.out / "provider"
    writer = Writer(work, shard_size=int(config["dispatch"]["shard_size"]))
    ledger = Ledger(work / "ledger.jsonl")
    writer.recover(ledger)

    def decode(raw: str, request: Request) -> tuple[str, dict]:
        uid = str(request.meta["unit_id"])
        try:
            questions = decode_questions(
                raw, citations[uid], documents[uid], uid=uid, model=request.model
            )
        except MalformedOutput:
            with (work / "invalid-responses.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {"unit_id": uid, "model": request.model, "output": raw},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            raise
        return "\n".join(item["question"] for item in questions), {
            "questions": questions,
            "raw": raw,
        }

    def accept(request: Request, response: Response, _report: GateReport) -> None:
        payload = response.payload or {}
        writer.accept(
            {
                "unit_id": request.meta["unit_id"],
                "request_id": request.id,
                "model": request.model,
                "text_sha256": text_sha256(response.text),
                "questions": payload["questions"],
                "provider_output": payload["raw"],
                "usage": response.usage,
            }
        )

    dispatcher = Dispatcher(
        client,
        ledger,
        pool,
        decode=decode,
        on_ok=accept,
        concurrency=args.concurrency,
        max_attempts=args.max_attempts,
    )
    completed = set(run_records(work))
    for requests in requests_by_model:
        pending = [
            request for request in requests if request.meta["unit_id"] not in completed
        ]
        if pending:
            print(f"Sending {len(pending)} pages to {pending[0].model}", flush=True)
            for request in pending:
                ledger.retry_transient(request.id)
            stats = await dispatcher.run(pending)
            completed.update(run_records(work))
            print(json.dumps(stats.summary(), ensure_ascii=False), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--layout", type=Path, help="draft-labels.jsonl from the existing render"
    )
    parser.add_argument(
        "--model", action="append", help="NVIDIA model, repeat to specify fallback order"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--rpm", type=float)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.out.resolve() == args.run.resolve():
        parser.error("choose a separate results directory")
    if any(
        value is not None and value <= 0
        for value in (
            args.limit,
            args.rpm,
            args.timeout,
            args.concurrency,
            args.max_attempts,
        )
    ):
        parser.error("limits, rates and timeouts must be positive")
    config = yaml.safe_load(GEN.read_text(encoding="utf-8"))
    contract = yaml.safe_load(PRM.read_text(encoding="utf-8"))["vqa_contract"]
    models = args.model or config["provider"]["model_candidates"][:2]
    for model in models:
        if model in (config["provider"].get("never_use") or []):
            parser.error(f"model disabled by configuration: {model}")
    records = dict(list(run_records(args.run).items())[: args.limit])
    layout: dict[str, set[str]] = {}
    if args.layout:
        with args.layout.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                layout[row["unit_id"]] = {block["block_id"] for block in row["blocks"]}
    documents = {
        uid: visible_blocks(record, layout.get(uid, set()) if args.layout else None)
        for uid, record in records.items()
    }
    prepared = {uid: cited_excerpts(blocks) for uid, blocks in documents.items()}
    requests_by_model = [
        [
            make_request(uid, visible, model, contract)
            for uid, (visible, citations) in prepared.items()
            if citations
        ]
        for model in models
    ]
    if not requests_by_model[0]:
        parser.error("no pages with visible text to refresh")
    args.out.mkdir(parents=True, exist_ok=True)
    plan_file = args.out / "request-plan.json"
    plan = {
        "models": models,
        "requests": {
            requests[0].model: {
                str(request.meta["unit_id"]): request.id for request in requests
            }
            for requests in requests_by_model
        },
    }
    if plan_file.exists() and json.loads(plan_file.read_text(encoding="utf-8")) != plan:
        parser.error("the results directory contains a different question plan")
    plan_file.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"NVIDIA VQA plan: {len(requests_by_model[0])} pages via {', '.join(models)}",
        flush=True,
    )
    if args.dry_run:
        return 0
    asyncio.run(
        refresh(
            args,
            requests_by_model,
            documents,
            {uid: citations for uid, (_, citations) in prepared.items()},
            config,
        )
    )
    refreshes = run_records(args.out / "provider")
    failures = []
    counts: Counter[str] = Counter()
    by_model: Counter[str] = Counter()
    target = args.out / "shards" / "shard-0000.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for uid, original in records.items():
            record = dict(original)
            if result := refreshes.get(uid):
                record["llm_questions"] = result["questions"]
                record["vqa_refresh"] = {
                    key: result[key] for key in ("model", "request_id", "provider_output")
                }
                counts["refreshed_pages"] += 1
                counts["refreshed_questions"] += len(result["questions"])
                by_model[result["model"]] += 1
            else:
                failures.append(uid)
                retained = model_questions_for(record, documents[uid])
                record["llm_questions"] = retained
                counts["retained_questions"] += len(retained)
            derived = typed_questions(uid, record.get("facts"), documents[uid])
            record["questions"] = combine_questions(uid, derived, record["llm_questions"])
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(target)
    manifest = {
        "source_run": str(args.run),
        "models": models,
        "planned_pages": len(requests_by_model[0]),
        **counts,
        "refreshed_pages_by_model": by_model,
        "unrefreshed_pages": failures,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
