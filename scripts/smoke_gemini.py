"""One synthetic case through the graph with the real Gemini API, at most --max-calls requests.

Only JSON text is sent, no image: the Writer gets statuses, flag texts, citations and placeholder
names; the Critic gets the rendered draft, which holds the measured values.

  uv run python scripts/smoke_gemini.py
"""

import argparse
import sys

from lungvfm.agents.graph import CaseRunner
from lungvfm.agents.llm import GeminiLLM
from lungvfm.config import load_settings
from lungvfm.safelog import setup_safe_logging
from lungvfm.synthetic import make_synthetic_ct


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--max-calls", type=int, default=5)
    args = parser.parse_args()
    setup_safe_logging()
    settings = load_settings()
    if settings.gemini_api_key is None:
        print("GEMINI_API_KEY is not set.", file=sys.stderr)
        return 2
    llm = GeminiLLM(
        settings.gemini_api_key.get_secret_value(), settings.llm, max_calls=args.max_calls
    )
    runner = CaseRunner(settings, llm)
    case = make_synthetic_ct(settings.storage_dir / "demo", settings.synthetic_seed)
    try:
        state = runner.start(case)
    except Exception as error:  # noqa: BLE001  the message may quote the request or the key
        code = getattr(error, "code", "")
        print(f"Failed after {llm.calls} of {args.max_calls} allowed calls: "
              f"{type(error).__name__} {code}", file=sys.stderr)  # fmt: skip
        return 1
    print(f"calls: {llm.calls}; model: {llm.info.name} {llm.info.version}")
    for trace in llm.traces:
        print(f"  {trace['agent']}: {trace['tokens_in']} in, {trace['tokens_out']} out, "
              f"{trace['seconds']} s")  # fmt: skip
    print(f"revisions: {state['revision_count']}; critic issues left: {state['critic_issues']}")
    print(state["draft_report"]["text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
