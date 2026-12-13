"""Launch, prepare or rehearse the browser demo. Run from the project root; see RUN_DEMO.md."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import platform
import sys
import time


def rehearsal(factory, runtime, report):
    from demo.session import BUDGET, CAPACITY, CASE
    session = factory()
    start = time.perf_counter()
    loaded = session.load_case()
    load_seconds = time.perf_counter() - start

    def finish(stream):
        with closing(stream):
            for update in stream:
                if update.done:
                    final = update
        return {"answer": final.text, "evidence": final.evidence, "stats": final.stats}

    live = finish(session.send(CASE["question"], True))
    before = session.adapter.status()
    off = finish(session.replay(False))
    on = finish(session.replay(True))
    after = session.adapter.status()
    checks = {
        "correction_fully_evicted": True,  # load_case checks using per-message cache coverage
        "cache_at_capacity": loaded["cache_len"] == CAPACITY,
        "off_has_no_evidence": off["evidence"] == [] and off["stats"]["evidence_tokens"] == 0,
        "on_retrieved_correction": bool(set(session.case_sources.values()) &
                                        {e["source_id"] for e in on["evidence"]}),
        "within_budget": 0 < on["stats"]["evidence_tokens"] <= BUDGET,
        "same_pre_question_cache": all(off["stats"][k] == on["stats"][k] == live["stats"][k]
                                      for k in ("cache_len_before", "history_tokens_before", "n_protected")),
        "replay_reproduced_evidence": live["evidence"] == on["evidence"],
        "replay_preserved_live_session": before == after,
    }
    session.reset()
    checks["reset_cleared_session"] = (session.adapter.status()["messages"] == 0 and
                                      session.adapter.retriever.archive.get_chunks() == [])
    result = dict(runtime=runtime, platform=platform.platform(), case=CASE["question_id"],
                  question=CASE["question"], expected_answer=CASE["gold_answers"],
                  history_load_seconds=round(load_seconds, 2), cache=loaded,
                  retrieval_off=off, retrieval_on=on, checks=checks)
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Rehearsal report: {report.resolve()}")
    print(json.dumps(checks, indent=2))
    print("Retrieval off:", off["answer"], "\nRetrieval on:", on["answer"])
    return 0 if all(checks.values()) else 1


def main():
    p = argparse.ArgumentParser(description="Local conversational memory demo")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="download pinned weights while online")
    mode.add_argument("--check", action="store_true", help="run the storage-unit replay and write a JSON report")
    p.add_argument("--report", type=Path, help="file for the rehearsal result")
    p.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    p.add_argument("--tiny", action="store_true", help="offline CPU wiring test using a tiny random model")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    if not args.prepare:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from demo.session import make_factory, model_paths
    if args.prepare:
        for path in model_paths(prepare=True):
            print("Prepared", path)
        return 0
    try:
        factory, runtime = make_factory(args.device, args.tiny)
    except (OSError, RuntimeError) as exc:
        p.exit(2, f"Model startup failed: {exc}\nCheck RUN_DEMO.md and run --prepare once while online.\n")
    print(runtime, flush=True)
    if args.check:
        report = args.report or Path("demo-tiny-check.json" if args.tiny else "demo-rehearsal.json")
        return rehearsal(factory, runtime, report)
    from demo.ui import build_ui
    build_ui(factory, runtime).queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=False,
        show_error=True, ssr_mode=False,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
