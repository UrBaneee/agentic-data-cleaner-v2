"""Compare planner settings on development tables, with real models or a local stub.

Every run is one whole `clean_dataset` call (the only model requests in it are
the planner's) on a table whose clean version is known. Each setting gets its
own process, because the model is chosen by environment variables.

Money: before a request is sent, its worst case (every byte of the prompt as a
token, the whole reply limit, at a ceiling price) is reserved in a locked
ledger; a request that does not fit under --limit-usd is not sent. The
guarantee holds while the ceiling prices below are not under the real ones.

Only tables made here, or the V1 development table named by --eight-year, are
read. See --help; rehearse with --stub, which calls no outside service.
"""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ANTHROPIC = "https://api.anthropic.com"  # no /v1: LiteLLM appends /v1/messages
DMX = "https://www.dmxapi.cn/v1"

# USD per million tokens: (input, cached input, output) as listed, used for the
# report; (input, output) ceiling, used for the limit.
SETTINGS = {
    "haiku": {"model": "anthropic/claude-haiku-5-5", "key": "ANTHROPIC_API_KEY",
              "env": {"CLEANER_LLM_TEMPERATURE": "none"},
              "price": (0.10, 0.01, 0.50), "ceiling": (1.0, 5.0)},
    "glm": {"model": "openai/glm-5.3-flash", "key": "DMX_API_KEY", "env": {},
            "price": (0.0878, 0.0253, 0.3073), "ceiling": (0.25, 1.0)},
    "glm-low": {"model": "openai/glm-5.3-flash", "key": "DMX_API_KEY",
                "env": {"CLEANER_LLM_REASONING_EFFORT": "low"},
                "price": (0.0878, 0.0253, 0.3073), "ceiling": (0.25, 1.0)},
    "rule": {"model": None, "key": None, "env": {}, "price": (0, 0, 0), "ceiling": (0, 0)},
}

COLUMNS = ["date", "region", "product", "channel", "revenue", "units"]
PRICES = {"Desk Lamp": 20.0, "Standing Desk": 150.0, "Office Chair": 45.0, "Shelf": 80.0}
NUMERIC = ("revenue", "units")


# --------------------------------------------------------------------- tables
def _clean(rows: int, rng) -> pd.DataFrame:
    out = []
    for i in range(rows):
        product = list(PRICES)[rng.integers(len(PRICES))]
        units = int(rng.integers(2, 20))
        amount = PRICES[product] * units * rng.uniform(.95, 1.05)
        out.append([(date(2023, 1, 1) + timedelta(days=i * 365 // rows)).isoformat(),
                    ["North", "South", "East", "West"][rng.integers(4)], product,
                    ["Online", "Retail"][rng.integers(2)], f"{amount:.2f}", str(units)])
    return pd.DataFrame(out, columns=COLUMNS)


def _synthetic(kinds, rows=3000, seed=11):
    """(dirty, truth aligned row for row, rows that are injected copies)."""
    rng = np.random.default_rng(seed)
    truth = _clean(rows, rng)
    dirty = truth.copy()
    used: set = set()

    def take(share):
        free = np.array([i for i in range(rows) if i not in used])
        picked = [int(i) for i in rng.choice(free, int(rows * share), replace=False)]
        used.update(picked)
        return picked

    def each(share, column, change):
        for i in take(share):
            dirty.at[i, column] = change(dirty.at[i, column])

    money = lambda t: f"${float(t):,.2f}"
    if "magnitude" in kinds:
        each(.015, "revenue", lambda t: f"{float(t) * 10:.2f}")
        each(.01, "revenue", lambda t: f"{float(t) * 100:.2f}")
        each(.005, "revenue", lambda t: f"{float(t) / 10:.2f}")
    if "blanks" in kinds:
        each(.03, "revenue", lambda t: "")
    if "text_numbers" in kinds:
        each(.04, "revenue", money)
        each(.02, "revenue", lambda t: f"{float(t):.2f} USD")
        each(.02, "revenue", lambda t: ["N/A", "-", "TBD"][len(t) % 3])
        each(.02, "units", lambda t: "unknown")
        each(.02, "units", lambda t: f" {t} ")
    if "labels" in kinds:
        for column in ("region", "product", "channel"):
            each(.03, column, str.upper)
            each(.02, column, lambda t: f"  {t} ")
    if "dates" in kinds:
        each(.04, "date", lambda t: f"{t[5:7]}/{t[8:]}/{t[:4]}")
        each(.03, "date", lambda t: f"{t[:4]}/{t[5:7]}/{t[8:]}")
    copies = []
    if "duplicates" in kinds:
        targets = take(.02)
        for i, source in zip(targets, take(.02)):
            dirty.iloc[i] = dirty.iloc[source]
            truth.iloc[i] = truth.iloc[source]
            copies.append(i)
    return dirty, truth, copies


SYNTHETIC = {
    "clean": (),
    "magnitude": ("magnitude", "blanks", "duplicates"),
    "text_numbers": ("text_numbers", "magnitude"),
    "labels_dates": ("labels", "dates", "duplicates"),
    "all": ("magnitude", "blanks", "text_numbers", "labels", "dates", "duplicates"),
}


def _intent(path: str, columns, tolerance=.5):
    roles = {"revenue": "metric", "units": "metric", "date": "time"}
    return {
        "intent_contract_version": "1", "dataset_path": path, "detected_issues": [],
        "analysis": {"query_type": "diagnostic", "resolution_status": "full",
                     "unresolved_mentions": [],
                     "resolved_columns": [
                         {"name": c, "role": roles.get(c, "dimension"),
                          "matched_from": c, "match": "exact"} for c in columns]},
        "column_scope": {"columns": list(columns), "profiling": "restrict",
                         "mutation": "advisory"},
        "glossary": [], "glossary_coverage": "absent",
        "constraints": {
            "constraint_contract_version": "2",
            "permissions": {"write_columns": [c for c in columns if c in COLUMNS],
                            "row_removal": ["exact_duplicate"], "schema_change": False},
            "unit_price_rules": [{
                "rule_id": "sales_unit_price", "amount_column": "revenue",
                "quantity_column": "units", "group_by": ["product"],
                "reference": "group_median", "relative_tolerance": tolerance,
                "min_group_rows": 30, "min_consistent_share": 0.9}]},
    }


def make_tables(folder: Path, wanted, eight_year):
    tables = {}
    for name, kinds in SYNTHETIC.items():
        if wanted and name not in wanted:
            continue
        dirty, truth, copies = _synthetic(kinds)
        tables[name] = (dirty, truth, copies)
    if eight_year and (not wanted or "eight_year" in wanted):
        base = Path(eight_year)
        dirty = pd.read_csv(base / "sales_data.csv", dtype=str, keep_default_na=False)
        clean = pd.read_csv(base / "sales_data_clean.csv", dtype=str, keep_default_na=False)
        record = json.loads((base / "injection_record.json").read_text())
        source = {e["dirty_row"]: e["source_row"] for e in record["entries"]
                  if e["class"] == "duplicate"}
        truth = clean.iloc[[source.get(i, i) for i in range(len(dirty))]].reset_index(drop=True)
        tables["eight_year"] = (dirty, truth, sorted(source))
    out = {}
    for name, (dirty, truth, copies) in tables.items():
        here = folder / name
        here.mkdir(parents=True)
        dirty.to_csv(here / "dirty.csv", index=False)
        truth.to_csv(here / "truth.csv", index=False)
        (here / "copies.json").write_text(json.dumps([int(i) for i in copies]))
        out[name] = here
    return out


# -------------------------------------------------------------------- scoring
def _same(column, a: str, b: str) -> bool:
    if column in NUMERIC:
        try:
            return abs(float(a) - float(b)) < .0051
        except ValueError:
            return a == b
    return a == b


def score(dirty, truth, copies, out, kept):
    """Cell counts over the rows kept, and the rows removed. A removed row was
    rightly removed when a row that should read the same is still there."""
    counts = Counter(repaired=0, estimated=0, wrongly_changed=0, missed=0)
    errors = []
    for column in dirty.columns:
        before = dirty[column].to_numpy()[kept]
        true = truth[column].to_numpy()[kept]
        after = out[column].to_numpy()
        for i in np.flatnonzero((before != true) | (before != after)):
            b, t, a = before[i], true[i], after[i]
            if _same(column, a, t):
                counts["repaired"] += not _same(column, b, t)
                continue
            if a == b:
                counts["missed"] += 1
                continue
            blank = b.strip().lower() in ("", "n/a", "-", "tbd", "unknown")
            if blank and a == "":
                counts["missed"] += 1
            elif blank and column == "revenue":
                try:
                    errors.append(abs(float(a) / float(t) - 1))
                    counts["estimated"] += 1
                except (ValueError, ZeroDivisionError):
                    counts["wrongly_changed"] += 1
            else:
                counts["wrongly_changed"] += 1
    rows = list(truth.itertuples(index=False, name=None))
    still = {rows[i] for i in kept}
    gone = set(range(len(dirty))) - set(kept)
    right = sum(rows[i] in still for i in gone)
    return {**counts,
            "estimate_median_error": round(float(np.median(errors)), 4) if errors else None,
            "estimates_off_over_10pct": sum(e > .10 for e in errors),
            "copies_injected": len(copies), "copies_removed": right,
            "other_rows_removed": len(gone) - right}


# ---------------------------------------------------------------------- money
class Ledger:
    def __init__(self, path: Path):
        self.path = path

    def _locked(self, change):
        with open(self.path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            state = json.loads(f.read() or '{"spent": 0, "open": {}, "refused": 0}')
            result = change(state)
            f.seek(0)
            f.truncate()
            f.write(json.dumps(state))
            return result

    def reserve(self, job: str, amount: float, limit: float) -> str:
        def change(state):
            if state["spent"] + sum(a for _, a in state["open"].values()) + amount <= limit:
                key = f"{job}#{len(state['open'])}#{time.time_ns()}"
                state["open"][key] = [job, amount]
                return key
            if state["open"]:
                return "wait"
            state["refused"] += 1
            return "no"
        while True:
            key = self._locked(change)
            if key == "no":
                raise RuntimeError("money limit: request not sent")
            if key != "wait":
                return key
            time.sleep(1)

    def settle(self, key: str, amount: float) -> None:
        def change(state):
            state["open"].pop(key, None)
            state["spent"] += amount
        self._locked(change)

    def close(self, job: str) -> None:
        """A run that ended with a reservation open is charged all of it."""
        def change(state):
            for key in [k for k, (j, _) in state["open"].items() if j == job]:
                state["spent"] += state["open"].pop(key)[1]
        self._locked(change)

    def read(self):
        return self._locked(lambda state: dict(state))


# ---------------------------------------------------------------------- child
def child(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    setting = SETTINGS[job["setting"]]
    sys.path.insert(0, str(ROOT))
    requests = []

    if setting["model"]:
        import litellm
        real, ledger = litellm.completion, Ledger(Path(job["ledger"]))
        price_in, price_cached, price_out = setting["price"]
        top_in, top_out = setting["ceiling"]

        def completion(**kwargs):
            size = len(json.dumps(kwargs["messages"], ensure_ascii=False).encode()) + 500
            worst = (size * top_in + kwargs["max_tokens"] * top_out) / 1e6
            key = ledger.reserve(job["id"], worst, job["limit"])
            record = {"seconds": None}
            requests.append(record)
            started = time.time()
            try:
                response = real(**kwargs)
            except Exception as error:
                record.update(seconds=round(time.time() - started, 2),
                              error=f"{type(error).__name__}: {str(error)[:300]}")
                # these are turned away before any work is done
                if type(error).__name__ in ("BadRequestError", "AuthenticationError",
                                            "NotFoundError", "PermissionDeniedError",
                                            "RateLimitError"):
                    ledger.settle(key, 0.0)
                raise
            record["seconds"] = round(time.time() - started, 2)
            usage = response.usage
            prompt, reply = usage.prompt_tokens, usage.completion_tokens
            details = getattr(usage, "prompt_tokens_details", None)
            cached = getattr(details, "cached_tokens", None) or 0
            record.update(
                prompt_tokens=prompt, cached_tokens=cached, completion_tokens=reply,
                finish_reason=response.choices[0].finish_reason, model=response.model,
                text=response.choices[0].message.content,
                usd=((prompt - cached) * price_in + cached * price_cached
                     + reply * price_out) / 1e6)
            ledger.settle(key, (prompt * top_in + reply * top_out) / 1e6)
            return response

        litellm.completion = completion

    from agent.llm_provider import LLMProvider
    from mcp_server.mcp_app import clean_dataset

    table = Path(job["table"])
    path = str(table / "dirty.csv")
    dirty = pd.read_csv(path, dtype=str, keep_default_na=False)
    truth = pd.read_csv(table / "truth.csv", dtype=str, keep_default_na=False)
    copies = json.loads((table / "copies.json").read_text())
    started = time.time()
    response = asyncio.run(clean_dataset(
        path, run_id=job["id"], artifact_root=job["artifacts"],
        planner_mode="llm" if setting["model"] else "rule",
        intent=_intent(path, list(dirty.columns)), planning_budget_s=600))
    result = {"id": job["id"], "setting": job["setting"], "table": table.name,
              "seconds": round(time.time() - started, 2), "requests": requests}
    if setting["model"]:
        result["temperature"] = LLMProvider().temperature
    if response.get("error_type"):
        result.update(valid_plan=False, error=f"{response['error_type']}: "
                                              f"{str(response.get('message'))[:400]}")
    else:
        used = response["execution_plan"].get("planner_mode_used")
        chosen = None
        if requests and requests[-1].get("text"):
            try:
                chosen = LLMProvider._extract_json(requests[-1]["text"]).get("steps")
            except ValueError:
                pass
        steps = response["execution_plan"]["steps"]
        result.update(
            valid_plan=used == ("llm" if setting["model"] else "rule"),
            chosen=chosen,
            executed=[[s["mcp_tool"], s.get("execution_status")] for s in steps
                      if s.get("mutates_dataset")],
            blocked=[[b["mcp_tool"], b["reason"]]
                     for b in response["constraint_enforcement"]["blocked"]],
            rule=response["constraint_enforcement"]["rule_results"][0])
        result["rule"].pop("flags_path", None)
        out = pd.read_csv(response["cleaned_path"], dtype=str, keep_default_na=False)
        kept = json.loads(Path(response["row_map"]["path"]).read_text())["output_to_input"]
        result["cells"] = score(dirty, truth, copies, out, kept)
    Path(job["result"]).write_text(json.dumps(result, ensure_ascii=False))


# ----------------------------------------------------------------------- stub
STUB_PLAN = {"steps": [
    {"tool": "clean_strings", "params": {"columns": COLUMNS[1:], "case_columns": COLUMNS[1:4]}},
    {"tool": "coerce_types", "params": {"numeric_columns": list(NUMERIC)}},
    {"tool": "handle_missing", "params": {"strategy": {"categorical": "mode"}}},
    {"tool": "normalize_dates", "params": {"date_columns": ["date"]}},
    {"tool": "repair_magnitude", "params": {}},
    {"tool": "deduplicate", "params": {}}]}


class _Stub(BaseHTTPRequestHandler):
    """Both routes; like Haiku, it refuses sampling parameters on Claude."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        text, status = json.dumps(STUB_PLAN), 200
        if body["model"].startswith("claude") and {"temperature", "top_p", "top_k"} & set(body):
            status, out = 400, {"type": "error", "error": {
                "type": "invalid_request_error", "message": "sampling parameter refused"}}
        elif self.path == "/v1/messages":
            out = {"id": "m", "type": "message", "role": "assistant", "model": body["model"],
                   "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                   "usage": {"input_tokens": 900, "output_tokens": 300}}
        elif self.path == "/v1/chat/completions":
            out = {"id": "c", "object": "chat.completion", "created": 1, "model": body["model"],
                   "choices": [{"index": 0, "finish_reason": "stop",
                                "message": {"role": "assistant", "content": text}}],
                   "usage": {"prompt_tokens": 900, "completion_tokens": 300,
                             "total_tokens": 1200}}
        else:
            status, out = 404, {"error": {"message": f"no route {self.path}"}}
        data = json.dumps(out).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


# --------------------------------------------------------------------- parent
def _keys(env_file):
    """The three names this script needs, from the environment or one file."""
    wanted = ("ANTHROPIC_API_KEY", "DMX_API_KEY", "DMX_API_BASE_URL")
    found = {k: os.environ[k] for k in wanted if os.environ.get(k)}
    if env_file:
        for line in Path(env_file).read_text().splitlines():
            name, eq, value = line.strip().removeprefix("export ").partition("=")
            if eq and name.strip() in wanted:
                found.setdefault(name.strip(), value.strip().strip("\"'"))
    return found


def _environment(setting, keys, stub_url, max_tokens):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ANTHROPIC_", "OPENAI_", "CLEANER_", "LLM_", "DMX_"))}
    env.update(PYTHONDONTWRITEBYTECODE="1", LITELLM_MODE="PRODUCTION",
               LITELLM_LOCAL_MODEL_COST_MAP="True", CLEANER_NO_RULE_FALLBACK="1",
               CLEANER_LLM_MAX_TOKENS=str(max_tokens), **setting["env"])
    if not setting["model"]:
        return env
    key = "stub" if stub_url else keys[setting["key"]]
    env["LLM_MODEL"] = setting["model"]
    if setting["key"] == "ANTHROPIC_API_KEY":
        env.update(ANTHROPIC_API_KEY=key, ANTHROPIC_API_BASE=stub_url or ANTHROPIC)
    else:
        env.update(OPENAI_API_KEY=key, OPENAI_API_BASE=(
            stub_url + "/v1" if stub_url else keys.get("DMX_API_BASE_URL", DMX)))
    if stub_url:
        env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1"
    return env


def summary(results, ledger) -> str:
    lines = []
    for name in dict.fromkeys(r["setting"] for r in results):
        mine = [r for r in results if r["setting"] == name]
        good = [r for r in mine if r.get("valid_plan")]
        asked = [q for r in mine for q in r["requests"]]
        seconds = sorted(q["seconds"] for q in asked if q.get("seconds") is not None)
        lines.append(f"== {name}: {len(good)}/{len(mine)} valid plans, {len(asked)} requests")
        if seconds:
            lines.append(
                f"   seconds per request: median {statistics.median(seconds):.1f}, "
                f"90th {seconds[int(.9 * (len(seconds) - 1))]:.1f}, max {seconds[-1]:.1f}; "
                f"over 120 s: {sum(s > 120 for s in seconds)}")
            done = [q for q in asked if "usd" in q]
            if done:
                lines.append(
                    f"   mean tokens in {statistics.mean(q['prompt_tokens'] for q in done):.0f}, "
                    f"out {statistics.mean(q['completion_tokens'] for q in done):.0f}; "
                    f"listed cost ${sum(q['usd'] for q in done):.4f} "
                    f"(${sum(q['usd'] for q in done) / len(done):.5f} per request)")
        for table in dict.fromkeys(r["table"] for r in mine):
            runs = [r for r in good if r["table"] == table]
            if not runs:
                lines.append(f"   {table:13s} no valid run")
                continue
            keys = ("repaired", "estimated", "wrongly_changed", "missed",
                    "copies_removed", "other_rows_removed")
            mean = {k: statistics.mean(r["cells"][k] for r in runs) for k in keys}
            lines.append(f"   {table:13s} n={len(runs)} " + " ".join(
                f"{k} {v:.0f}" for k, v in mean.items()))
        tools = Counter(s.get("tool") or s.get("mcp_tool")
                        for r in good for s in (r.get("chosen") or []) if isinstance(s, dict))
        if tools:
            lines.append("   tools chosen: " + ", ".join(f"{k} {v}" for k, v in tools.items()))
        errors = Counter(r.get("error", "")[:160] for r in mine if not r.get("valid_plan"))
        errors += Counter(q["error"][:160] for q in asked if q.get("error"))
        lines += [f"   error x{n}: {text}" for text, n in errors.most_common(4) if text]
    lines.append(f"charged against the limit (ceiling prices): ${ledger['spent']:.4f}; "
                 f"requests not sent for the limit: {ledger['refused']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, help="a new folder for everything written")
    parser.add_argument("--limit-usd", type=float, required=True)
    parser.add_argument("--settings", default="haiku,glm,glm-low,rule")
    parser.add_argument("--tables", default="", help="comma list; all by default")
    parser.add_argument("--eight-year", help="folder with the V1 8-year development table")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--env-file", help="read only the two model keys (and DMX base) from it")
    parser.add_argument("--stub", action="store_true", help="local stand-in; no outside calls")
    args = parser.parse_args(argv)

    names = args.settings.split(",")
    unknown = [n for n in names if n not in SETTINGS]
    if unknown or args.limit_usd <= 0:
        parser.error(f"unknown settings {unknown}" if unknown else "the limit must be positive")
    keys = {} if args.stub else _keys(args.env_file)
    missing = {SETTINGS[n]["key"] for n in names if SETTINGS[n]["key"]} - set(keys)
    if missing and not args.stub:
        parser.error(f"missing {sorted(missing)}")
    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("--out must be new or empty")
    out.mkdir(parents=True, exist_ok=True)

    stub_url = None
    if args.stub:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        stub_url = f"http://127.0.0.1:{server.server_port}"

    wanted = [t for t in args.tables.split(",") if t]
    tables = make_tables(out / "tables", wanted, args.eight_year)
    ledger = Ledger(out / "money.json")
    results = []
    lock = threading.Lock()

    def run(spec):
        repeat, table, name = spec
        job_id = f"{name}-{table}-{repeat}"
        job = {"id": job_id, "setting": name, "table": str(tables[table]),
               "ledger": str(ledger.path), "limit": args.limit_usd,
               "artifacts": str(out / "runs" / job_id),
               "result": str(out / "runs" / job_id / "result.json")}
        Path(job["artifacts"]).mkdir(parents=True)
        spec_path = Path(job["artifacts"]) / "job.json"
        spec_path.write_text(json.dumps(job))
        env = _environment(SETTINGS[name], keys, stub_url, args.max_tokens)
        try:
            done = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--child", str(spec_path)],
                env=env, capture_output=True, text=True, timeout=2000)
            failure = done.stderr[-600:]
        except subprocess.TimeoutExpired:
            failure = "timed out"
        ledger.close(job_id)
        path = Path(job["result"])
        result = (json.loads(path.read_text()) if path.exists() else
                  {"id": job_id, "setting": name, "table": table, "valid_plan": False,
                   "requests": [], "error": failure})
        with lock:
            results.append(result)
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"{len(results):3d} {job_id:32s} valid={result.get('valid_plan')} "
                  f"{result.get('seconds', '-')}s", flush=True)
        return result

    # one run per setting first: a setting that cannot answer is left out
    first = next(iter(tables))
    with ThreadPoolExecutor(args.jobs) as pool:
        probes = list(pool.map(run, [(0, first, n) for n in names]))
    live = [p["setting"] for p in probes if p.get("valid_plan")]
    for name in set(names) - set(live):
        print(f"left out after its first run failed: {name}", flush=True)
    grid = [(r, t, n) for r in range(args.repeats) for t in tables for n in live
            if not (r == 0 and t == first) and not (n == "rule" and r > 0)]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, grid))

    text = summary(results, ledger.read())
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        sys.exit(main())
