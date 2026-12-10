"""Supervisor-style multi-agent summarizer built with LangGraph.

Usage:  python main.py "<paragraph or sentence>"        (live status log on)
        python main.py -q "<paragraph or sentence>"     (quiet: final output only)

Agents (each uses only its own tool):
  Orchestrator  - deterministic router, no tools
  ModelAgentA   - your own ML model          (run_model_a)
  ModelAgentB   - distilbart-cnn summarizer  (run_model_b)
  SearchAgent   - Google search via ddgs     (run_search)
  EditorAgent   - Qwen2.5-0.5B-Instruct, writes the final answer
All models run locally and download automatically on first run.
Colors turn off when output is redirected or NO_COLOR is set (FORCE_COLOR forces them on).
"""
import os
import re
import shutil
import sys
import textwrap
import time
import warnings
from typing import Optional, TypedDict

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore")

import torch
from langgraph.graph import END, StateGraph
from transformers import (AutoModelForCausalLM, AutoModelForSeq2SeqLM,
                          AutoTokenizer)
from transformers.utils import logging as hf_logging

hf_logging.disable_progress_bar()  # hide "Loading weights" bars (downloads still show)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # GPU if available
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
SUMMARIZER_ID = "sshleifer/distilbart-cnn-12-6"
EDITOR_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_STEPS = 8          # orchestrator safety limit
SHORT_INPUT_WORDS = 40  # below this, ModelAgentB passes text through unchanged
SEARCH_ENGINES = ("google",)  # tried in order; add e.g. "bing" as a fallback

_cache = {}  # models are loaded once, on first use


# --------------------------------------------------------------------------
# TERMINAL DISPLAY: colors, status log (stderr) and result block (stdout)
# --------------------------------------------------------------------------

if os.name == "nt":
    os.system("")  # turns on ANSI color support in the Windows console

VERBOSE = True
_T0 = time.time()
WIDTH = min(shutil.get_terminal_size((90, 20)).columns, 90) - 1
STYLES = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33",
          "blue": "34", "magenta": "35", "cyan": "36", "gray": "90"}
AGENT_COLORS = {"Orchestrator": "magenta", "ModelAgentA": "blue", "ModelAgentB": "cyan",
                "SearchAgent": "yellow", "EditorAgent": "green", "END": "red"}
ICONS = {"info": ("▸", "gray"), "ok": ("✓", "green"), "fail": ("✗", "red"),
         "warn": ("!", "yellow"), "detail": (" ", None)}


def _color_on(stream) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return bool(os.environ.get("FORCE_COLOR")) or stream.isatty()


def paint(text, *styles, stream=sys.stderr) -> str:
    """Wrap text in ANSI color codes (only if that stream supports color)."""
    if not styles or not _color_on(stream):
        return str(text)
    return f"\033[{';'.join(STYLES[s] for s in styles if s)}m{text}\033[0m"


def agent(name: str, stream=sys.stderr) -> str:
    """An agent's name in its own color."""
    return paint(name, AGENT_COLORS.get(name, "gray"), "bold", stream=stream)


def rule(label: str = "", color: str = "gray", stream=sys.stderr, plain_len: int = None):
    """A horizontal divider line, optionally with a label."""
    used = (plain_len if plain_len is not None else len(label)) + (4 if label else 0)
    line = (f"{paint('──', color, stream=stream)} {label} " if label else "") + \
        paint("─" * max(0, WIDTH - used), color, stream=stream)
    print(line, file=stream, flush=True)


def log(who: str, msg: str, kind: str = "info", indent: int = 0):
    """One status line: elapsed time, agent name, icon, message.

    indent > 0 marks a sub-item of the line above: time and name are left blank.
    kind="detail" is a dimmed line with no icon (e.g. model outputs, search results).
    """
    if not VERBOSE:
        return
    if not msg:  # blank separator line
        print(file=sys.stderr, flush=True)
        return
    icon, icon_color = ICONS[kind]
    sub = indent > 0
    t = " " * 6 if sub else paint(f"{time.time() - _T0:5.1f}s", "gray")
    name = " " * 12 if sub else paint(f"{who:<12}", AGENT_COLORS.get(who, "gray"), "bold")
    pad = "   " * max(0, indent - 1)
    body = paint(msg, "dim") if kind == "detail" else msg
    print(f"{t}  {name} {pad}{paint(icon, icon_color)} {body}", file=sys.stderr, flush=True)


def step_header(step: int, target: str, why: str):
    """Divider printed every time the Orchestrator routes to the next agent."""
    if not VERBOSE:
        return
    print(file=sys.stderr)
    label = f"Step {step}/{MAX_STEPS}  {agent('Orchestrator')} → {agent(target)}"
    plain = f"Step {step}/{MAX_STEPS}  Orchestrator → {target}"
    rule(label, "magenta", plain_len=len(plain))
    print(f"{' ' * 7}{paint('why: ' + why, 'gray')}", file=sys.stderr, flush=True)


def short(text, n: int = 100) -> str:
    """One-line, truncated version of any value for the log."""
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


def show_header(text: str):
    """Banner at the start of a run."""
    if not VERBOSE:
        return
    gpu = f" · {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""
    print(file=sys.stderr)
    rule(paint("MULTI-AGENT SUMMARIZER", "bold"), "cyan", plain_len=22)
    for key, value in (("Device", f"{DEVICE}{gpu}"),
                       ("Search", ", ".join(SEARCH_ENGINES)),
                       ("Input", f"{len(text.split())} words · \"{short(text, 70)}\"")):
        print(f"  {paint(f'{key:<7}', 'bold')} {value}", file=sys.stderr)
    rule(color="cyan")


def show_result(state: dict):
    """The final answer and orchestrator trace, nicely formatted on stdout."""
    out = sys.stdout
    final = state.get("final_output") or "Summary: (no output produced)"
    summary = next((l.split(":", 1)[1].strip() for l in final.splitlines()
                    if l.startswith("Summary:")), final)
    points = [l[2:] for l in final.splitlines() if l.startswith("- ")]

    print(file=out)
    rule(paint("RESULT", "bold", "green", stream=out), "green", out, plain_len=6)
    print(paint("Summary", "bold", stream=out), file=out)
    print(textwrap.fill(summary, WIDTH, initial_indent="  ", subsequent_indent="  "), file=out)
    if points:
        print(paint("\nKey points", "bold", stream=out), file=out)
        for p in points:
            bullet = paint("•", "green", stream=out)
            print(textwrap.fill(p, WIDTH, initial_indent="  • ",
                                subsequent_indent="    ").replace("•", bullet, 1), file=out)

    print(file=out)
    rule(paint("ORCHESTRATOR TRACE", "bold", stream=out), "magenta", out, plain_len=18)
    for i, entry in enumerate(state.get("trace", []), 1):
        src, _, rest = entry.partition(" -> ")
        target, _, note = rest.partition(" ")
        print(f"  {paint(f'{i}.', 'gray', stream=out)} {agent(src, out)} → "
              f"{agent(target, out)} {paint(note, 'gray', stream=out)}".rstrip(), file=out)
    rule(color="gray", stream=out)
    print(paint('Example: python main.py "The Eiffel Tower, completed in 1889, is a wrought-iron '
                'lattice tower in Paris and one of the most visited monuments in the world."',
                "dim", stream=out), file=out)


def _load(kind, model_id):
    """Load (and cache) a tokenizer + model; downloads on first run."""
    if model_id not in _cache:
        t = time.time()
        log("Loader", f"loading {paint(model_id, 'bold')} on {DEVICE} (downloads on first run)...")
        tok = AutoTokenizer.from_pretrained(model_id)
        model = kind.from_pretrained(model_id, dtype=DTYPE).to(DEVICE).eval()
        _cache[model_id] = (tok, model)
        log("Loader", f"model ready in {time.time() - t:.1f}s", "ok")
    return _cache[model_id]


# --------------------------------------------------------------------------
# TOOLS (one per worker agent)
# --------------------------------------------------------------------------

def run_model_a(text: str) -> dict:
    # ======================================================================
    # >>> PLUG YOUR ML MODEL IN HERE <<<
    # Replace the body of this function with a call to your own model and
    # return its result as a dict, e.g.:
    #     import joblib
    #     model = joblib.load("path/to/model.joblib")
    #     label = model.predict([text])[0]
    #     return {"label": str(label)}
    # The placeholder below only returns simple text statistics.
    # ======================================================================
    words = text.split()
    return {"placeholder": True, "word_count": len(words),
            "sentence_count": max(1, sum(text.count(c) for c in ".!?"))}


def run_model_b(text: str) -> dict:
    """Abstractive summary with distilbart-cnn. Short input is passed through."""
    n_words = len(text.split())
    if n_words < SHORT_INPUT_WORDS:
        log("ModelAgentB", f"input is {n_words} words (< {SHORT_INPUT_WORDS}): passing it through unchanged")
        return {"summary": text.strip()}
    tok, model = _load(AutoModelForSeq2SeqLM, SUMMARIZER_ID)
    log("ModelAgentB", f"summarizing {n_words} words with distilbart...")
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=1024).to(DEVICE)
    with torch.no_grad():
        out = model.generate(**inputs, max_length=80, min_length=15, num_beams=4)
    return {"summary": tok.decode(out[0], skip_special_tokens=True).strip()}


def run_search(query: str) -> list:
    """Top 2 web results via ddgs. [] on any failure (e.g. offline, no results).

    Uses the engines in SEARCH_ENGINES (Google); if one is blocked or empty,
    tries the next.
    """
    try:
        from ddgs import DDGS  # successor of the duckduckgo-search package
    except ImportError:
        log("SearchAgent", "ddgs is not installed (pip install ddgs): skipping search", "fail")
        return []
    for backend in SEARCH_ENGINES:
        t = time.time()
        log("SearchAgent", f"asking {paint(backend, 'bold')}...")
        try:
            hits = DDGS(timeout=10).text(query, max_results=2, backend=backend) or []
        except Exception as e:  # blocked, rate-limited, offline, or no results
            log("SearchAgent", f"{backend} failed after {time.time() - t:.1f}s "
                               f"({type(e).__name__}: {short(e, 60)})", "fail")
            hits = []
        if hits:
            log("SearchAgent", f"{backend} returned {len(hits[:2])} result(s) in {time.time() - t:.1f}s", "ok")
            return [{"title": h.get("title", ""), "url": h.get("href", ""),
                     "snippet": h.get("body", "")} for h in hits[:2]]
    log("SearchAgent", "no results from any engine: continuing without search", "warn")
    return []


# --------------------------------------------------------------------------
# SHARED STATE
# --------------------------------------------------------------------------

class State(TypedDict, total=False):
    text: str
    model_a_output: Optional[dict]
    model_b_output: Optional[dict]
    search_output: Optional[dict]   # {"skipped": bool, "results": [...]}
    final_output: Optional[str]
    trace: list
    steps: int
    next: str


# --------------------------------------------------------------------------
# ORCHESTRATOR (deterministic rules, no tools, no LLM)
# --------------------------------------------------------------------------

def orchestrator(state: State) -> dict:
    trace = list(state.get("trace", []))
    steps = state.get("steps", 0) + 1
    update = {}

    if steps > MAX_STEPS:  # safety stop against loops
        step_header(steps, "END", f"safety limit of {MAX_STEPS} steps reached")
        trace.append(f"Orchestrator -> END (max {MAX_STEPS} steps reached)")
        return {"trace": trace, "steps": steps, "next": END}

    if state.get("model_a_output") is None:
        nxt, why = "ModelAgentA", "model_a_output is missing"
    elif state.get("model_b_output") is None:
        nxt, why = "ModelAgentB", "model_b_output is missing"
    elif state.get("search_output") is None and len(state["text"].split()) > 5:
        nxt, why = "SearchAgent", "search_output is missing and text has more than 5 words"
    elif state.get("final_output") is None:
        why = "final_output is missing"
        if state.get("search_output") is None:  # text too short: skip search
            update["search_output"] = {"skipped": True, "results": []}
            trace.append("Orchestrator -> SearchAgent skipped (5 words or fewer)")
            why = "search skipped (text has 5 words or fewer); final_output is missing"
        nxt = "EditorAgent"
    else:
        nxt, why = END, "final_output is ready"

    label = "END" if nxt == END else nxt
    step_header(steps, label, why)
    trace.append(f"Orchestrator -> {label}")
    return {**update, "trace": trace, "steps": steps, "next": nxt}


# --------------------------------------------------------------------------
# WORKER AGENTS (each calls only its own tool, then returns to Orchestrator)
# --------------------------------------------------------------------------

def model_agent_a(state: State) -> dict:
    t = time.time()
    log("ModelAgentA", "running run_model_a (your model; placeholder for now)...")
    out = run_model_a(state["text"])
    log("ModelAgentA", f"done in {time.time() - t:.2f}s", "ok")
    for key, value in out.items():
        log("ModelAgentA", f"{key}: {value}", "detail", 1)
    return {"model_a_output": out}


def model_agent_b(state: State) -> dict:
    t = time.time()
    out = run_model_b(state["text"])
    log("ModelAgentB", f"done in {time.time() - t:.1f}s", "ok")
    log("ModelAgentB", f"summary: \"{short(out['summary'], 90)}\"", "detail", 1)
    return {"model_b_output": out}


def search_agent(state: State) -> dict:
    # Main topic = the first words of the summary (falls back to the input text).
    topic_src = (state.get("model_b_output") or {}).get("summary") or state["text"]
    query = " ".join(topic_src.split()[:12])
    log("SearchAgent", f"query: \"{query}\"")
    results = run_search(query)
    for i, r in enumerate(results, 1):
        log("SearchAgent", f"#{i} {paint(short(r['title'], 75), 'bold')}", "info", 1)
        log("SearchAgent", r["url"], "detail", 2)
        log("SearchAgent", f"\"{short(r['snippet'], 85)}\"", "detail", 2)
    return {"search_output": {"skipped": False, "query": query, "results": results}}


def editor_agent(state: State) -> dict:
    """Writes the final answer with a small local instruction-tuned LLM."""
    tok, model = _load(AutoModelForCausalLM, EDITOR_ID)
    results = (state.get("search_output") or {}).get("results", [])
    context = "\n".join(f"- {r['title']}: {r['snippet']}" for r in results) or "(none)"

    system = ("You are a careful editor. Use ONLY facts stated in the ORIGINAL TEXT. "
              "Background context is only for understanding; never copy facts from it.")
    user = (f"ORIGINAL TEXT:\n{state['text']}\n\n"
            f"DRAFT SUMMARY (from a summarization model):\n{state['model_b_output']['summary']}\n\n"
            f"CLASSIFIER OUTPUT:\n{state['model_a_output']}\n\n"
            f"BACKGROUND CONTEXT (do not add facts from this):\n{context}\n\n"
            "Write exactly this format:\n"
            "Summary: <one clear sentence summarizing the original text>\n"
            "Key points:\n- <short point>\n- <short point>\n- <short point>\n"
            "Use at most 3 key points, fewer if the text is short.")
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(DEVICE)
    t = time.time()
    log("EditorAgent", f"writing the answer (prompt: {inputs['input_ids'].shape[1]} tokens, "
                       f"{len(results)} search result(s) as context)...")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    raw = tok.decode(new_tokens, skip_special_tokens=True)
    log("EditorAgent", f"generated {len(new_tokens)} tokens in {time.time() - t:.1f}s; raw draft:", "ok")
    for line in raw.strip().splitlines():
        if line.strip():
            log("EditorAgent", f"│ {short(line, 90)}", "detail", 1)
    log("EditorAgent", "fact-checking the draft against the original text...")
    return {"final_output": _clean(raw, state["model_b_output"]["summary"], state["text"])}


def _grounded(sentence: str, source: str, min_overlap: float = 0.7) -> bool:
    """True if most content words of `sentence` appear in the original text."""
    return _overlap(sentence, source) >= min_overlap


def _overlap(sentence: str, source: str) -> float:
    """Share of the sentence's content words (5-letter stems) found in the source."""
    stems = lambda t: {w[:5] for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 3}
    words = stems(sentence)
    return 1.0 if not words else len(words & stems(source)) / len(words)


def _clean(raw: str, fallback_summary: str, source: str) -> str:
    """Normalize the editor's output to: 1 summary sentence + up to 3 grounded bullets."""
    summary, points = "", []
    for line in (l.strip() for l in raw.splitlines()):
        if line.lower().startswith("summary:"):
            summary = line.split(":", 1)[1].strip()
        elif line.startswith(("-", "*", "•")):
            points.append(line.lstrip("-*• ").strip())

    if not summary:
        log("EditorAgent", "no 'Summary:' line found: using ModelAgentB's summary", "warn", 1)
        summary = fallback_summary
    elif not _grounded(summary, source, 0.6):
        log("EditorAgent", f"summary only {_overlap(summary, source):.0%} grounded: "
                           "using ModelAgentB's summary instead", "warn", 1)
        summary = fallback_summary  # fall back to the summarizer if the LLM drifted
    else:
        log("EditorAgent", f"summary kept ({_overlap(summary, source):.0%} grounded)", "ok", 1)

    # The summary must be exactly one sentence: keep only the first one.
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", summary.strip())
    if len(sentences) > 1:
        log("EditorAgent", f"summary had {len(sentences)} sentences: keeping only the first", "warn", 1)
        summary = sentences[0]

    # Keep only new, grounded points (max 3); log why each one is kept or dropped.
    norm = lambda x: x.lower().strip(" .")
    seen, kept = {norm(summary)}, []
    for p in points:
        if not p:
            continue
        if norm(p) in seen:
            log("EditorAgent", f"dropped, repeat: \"{short(p, 70)}\"", "warn", 1)
        elif not _grounded(p, source):
            log("EditorAgent", f"dropped, only {_overlap(p, source):.0%} grounded "
                               f"(may add facts): \"{short(p, 55)}\"", "warn", 1)
        elif len(kept) >= 3:
            log("EditorAgent", f"dropped, already have 3 points: \"{short(p, 60)}\"", "warn", 1)
        else:
            log("EditorAgent", f"point kept ({_overlap(p, source):.0%} grounded): \"{short(p, 60)}\"", "ok", 1)
            kept.append(p)
        seen.add(norm(p))

    lines = [f"Summary: {summary}"]
    if kept:
        lines += ["Key points:"] + [f"- {p}" for p in kept]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# GRAPH: Orchestrator in the middle, every worker returns to it
# --------------------------------------------------------------------------

def build_graph():
    g = StateGraph(State)
    g.add_node("Orchestrator", orchestrator)
    workers = {"ModelAgentA": model_agent_a, "ModelAgentB": model_agent_b,
               "SearchAgent": search_agent, "EditorAgent": editor_agent}
    for name, fn in workers.items():
        g.add_node(name, fn)
        g.add_edge(name, "Orchestrator")
    g.set_entry_point("Orchestrator")
    g.add_conditional_edges("Orchestrator", lambda s: s["next"],
                            {**{n: n for n in workers}, END: END})
    return g.compile()


def main():
    global VERBOSE
    for stream in (sys.stdout, sys.stderr):  # safe on Windows consoles
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = sys.argv[1:]
    if args and args[0] in ("-q", "--quiet"):
        VERBOSE, args = False, args[1:]
    text = " ".join(args).strip()
    if not text:
        print('Usage: python main.py [-q] "<paragraph or sentence>"')
        sys.exit(1)

    show_header(text)
    state = build_graph().invoke({"text": text, "trace": [], "steps": 0},
                                 {"recursion_limit": 4 * MAX_STEPS})
    if VERBOSE:
        print(file=sys.stderr)
        log("Main", f"finished in {time.time() - _T0:.1f}s", "ok")
    show_result(state)


if __name__ == "__main__":
    main()
