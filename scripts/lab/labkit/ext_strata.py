"""Strata's frozen benchmark requests against our server (R193, `lab ext strata-prompts`).

`strata bench run` only accepts a server that says it is Strata, so it cannot measure ours. This script takes its fixtures, its HTTP
client and its scoring from the pinned checkout and sends the 22 requests in the protocol's order: 1 warm-up, short / 4K / 16K three
times, 12 checks. The result is not a Strata report: no hardware is read, nothing is called "complete".

One request field differs. Strata sends `reasoning_budget_tokens: 0`, which means "no limit" there; here 0 ends the thinking at once,
so the field is left out. `reasoning_effort` is also given to the template, because our server does not read it from the top level.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

NOT_STRATA = "Strata's requests and scoring, sent by our script to our server; not a Strata result"


def adapt_payload(body: dict, effort: str | None = None) -> dict:
    body = dict(body)
    body.pop("reasoning_budget_tokens", None)
    if effort:
        body["reasoning_effort"] = effort
    body["chat_template_kwargs"] = {**(body.get("chat_template_kwargs") or {}), "reasoning_effort": body.get("reasoning_effort")}
    return body


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="the `terminal` directory of the Strata checkout")
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--effort", help="another reasoning effort, for a model whose template does not know the protocol's xhigh")
    args = p.parse_args()

    sys.path.append(args.source)
    from strata_cli import bench_standard as bs

    original = bs.payload_of
    bs.payload_of = lambda spec, model: adapt_payload(original(spec, model), args.effort)
    corpus = bs.load_corpus()
    target = bs.Target(args.url, None)
    meta = {row["id"]: row for row in corpus.build["requests"]}
    records, evidence, extras = [], [], {}
    for phase in ("warmup", "performance", "sanity"):
        for spec in (s for s in corpus.specs if s["phase"] == phase):
            raw = bs.stream_chat(target, spec, args.model, timeout_s=600.0)
            record, proof, extra = bs.record_of(spec, raw, meta[spec["id"]])
            records.append(record)
            evidence.append(proof)
            extras[spec["id"]] = extra
            m, t = record["metrics"], record["timings"]
            print(f"{spec['id']}: {record['status']}, in {record['tokens']['input_tokens']}, out {record['tokens']['output_tokens']}, "
                  f"prompt {m['prompt_tps']}, decode {m['decode_tps']}, ttft {t['ttft_s']}", flush=True)
            if raw["interrupted"] or (record["status"] == "failed" and phase == "warmup"):
                print(f"stopped: {record['error']}")
                return 1
    summaries = bs.summaries_of(records, extras, "performance", bs.PERFORMANCE_CASES, 1)
    quality = bs.quality_of(records)
    out = Path(args.out)
    (out / "outputs.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in evidence), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(
        {"note": NOT_STRATA, "effort": args.effort or bs.SAMPLING["reasoning_effort"], "corpus_sha256": corpus.sha256, "requests": records, "checks": extras, "summaries": summaries,
         "quality": quality}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n{NOT_STRATA}\n| case | metric | median | min | max | n |\n| --- | --- | ---: | ---: | ---: | ---: |")
    for s in summaries:
        if s["metric"] in ("prompt_tps", "decode_tps", "ttft_s") and s["n"]:
            print(f"| {s['case_id']} | {s['metric']} | {s['median']:.2f} | {s['min']:.2f} | {s['max']:.2f} | {s['n']} |")
    print(f"checks: {quality['passed']} of {quality['total']}")
    for r in records:
        if r["evaluation"] and not r["evaluation"]["passed"]:
            print(f"- {r['case_id']}: {r['evaluation']['reason']}")
    failed = [r["id"] for r in records if r["status"] == "failed"]
    if failed:
        print("failed requests: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
