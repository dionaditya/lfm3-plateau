"""Dataset registry + schema-tolerant converters for the LFM3 plateau LoRA run.

Each entry mirrors the list the user supplied. Converters return either a chat
message list ([{"role": ..., "content": ...}]) or a raw string.
"""

import itertools
import json
import random

from datasets import load_dataset

DATASETS = [
    dict(key="smartcode_fable", repo="mfielding92/SmartCode-Fable-5-Distill-CoT-Reasoning-1000x", limit=800),
    dict(key="react_code", repo="cfahlgren1/react-code-instructions", limit=800),
    dict(key="html_css_js_cot", repo="AdhyanshVerma/html-css-js-cot", limit=800),
    dict(key="cot_code_instruction", repo="DONG19/CoT_code_instruction_dataset", limit=600),
    dict(key="cot_math", repo="Open-COT-Data/COT-Dataset-Math", limit=400),
    dict(key="cot_physics", repo="0xZee/dataset-CoT-Physics-2254", limit=300),
    dict(key="agentic_trajectories", repo="thoughtworks/agentic-coding-trajectories", limit=1200),
    dict(key="codeforces_cots", repo="open-r1/codeforces-cots", config="solutions_py_decontaminated", limit=500),
    dict(key="qwen35_toolcalling", repo="Mustafaege/qwen3.5-toolcalling-v1", limit=800),
    dict(key="vulcan", repo="xlelords/vulcan", limit=400),
    dict(key="supra_cot", repo="SupraLabs/Supra-Reasoning-CoT-Dataset-v2", limit=400),
    dict(key="3dcodeverse", repo="3dcodeverse/3dcodeverse-2m", config="default", split="text", limit=800, reservoir=True),
    dict(key="angrygiraffe_roleplay", repo="angrygiraffe/", data_files="roleplay_train.jsonl", limit=600),
    dict(key="angrygiraffe_instruct", repo="angrygiraffe/", data_files="instruct_train.jsonl", limit=600),
    dict(key="maple", repo="tudor-iustin22/maple", limit=1000),
    dict(key="webdev", repo="ameeq-ul-haq/WebDev-Dataset", limit=800),
    dict(key="nextjs", repo="Tesslate/Next.js-Dataset", limit=600),
    dict(key="commitpackft", repo="bigcode/commitpackft", limit=300, reservoir=True),
    dict(key="hermes_nocot", repo="LiteMind/hermes-agent-NoCOT", limit=800, reservoir=True),
    # long-context creative / roleplay additions
    dict(key="longwriter", repo="zai-org/LongWriter-6k", limit=800),
    dict(key="writingprompts", repo="euclaise/writingprompts", limit=2000),
    dict(key="combined_roleplay", repo="agentlans/combined-roleplay", config="multiturn_mix_v3_1k", limit=1500),
]


def _first(row, keys):
    for k in keys:
        if k in row:
            v = row[k]
            if v is None:
                continue
            if isinstance(v, str) and not v.strip():
                continue
            if isinstance(v, (list, dict)) and len(v) == 0:
                continue
            return v
    return None


def _norm_messages(msgs):
    out = []
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except Exception:
            return None
    if not isinstance(msgs, list):
        return None
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("from") or "user"
        content = m.get("content")
        if content is None:
            content = m.get("value") or m.get("text") or ""
        if isinstance(content, list):
            parts = []
            for c in content:
                if isinstance(c, dict):
                    parts.append(str(c.get("text") or c.get("content") or ""))
                else:
                    parts.append(str(c))
            content = "".join(parts)
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        role = {"human": "user", "gpt": "assistant", "model": "assistant", "assistant": "assistant",
                "system": "system", "user": "user", "tool": "tool"}.get(role, role)
        if content.strip():
            out.append({"role": role, "content": content})
    return out or None


def _qa(question, answer):
    if question and answer:
        return [
            {"role": "user", "content": str(question)},
            {"role": "assistant", "content": str(answer)},
        ]
    return None


def convert_row(key, row):
    # 1) message-style datasets
    msgs = _first(row, ["messages", "messages_json", "conversations", "conversation", "chat", "trajectory"])
    if msgs is not None:
        nm = _norm_messages(msgs)
        if nm:
            return nm

    # 2) key-specific layouts
    if key == "html_css_js_cot":
        q = _first(row, ["question_text", "question_full_response"])
        a = _first(row, ["solution_full_response", "solution_code", "solution_thinking_trace"])
        return _qa(q, a)
    if key in ("cot_code_instruction", "cot_math"):
        ins = _first(row, ["instruction", "question", "problem"])
        inp = _first(row, ["input", "context"])
        out = _first(row, ["output", "response", "answer", "solution"])
        q = f"{ins}\n\n{inp}" if inp else ins
        return _qa(q, out)
    if key == "cot_physics":
        q = _first(row, ["question", "problem"])
        a = _first(row, ["response", "answer", "solution"])
        cot = _first(row, ["CoT", "cot"])
        if cot and a:
            a = f"{cot}\n\n{a}"
        return _qa(q, a)
    if key == "codeforces_cots":
        q = _first(row, ["problem", "query", "prompt", "question", "title"])
        a = _first(row, ["solution", "response", "answer", "output", "completion"])
        return _qa(q, a)
    if key == "commitpackft":
        msg = _first(row, ["commit_message", "message", "subject"])
        old = _first(row, ["old_contents", "old_file", "patch"])
        new = _first(row, ["new_contents", "new_file"])
        if msg is None:
            return None
        q = "Generate a concise commit message for this change.\n"
        if old:
            q += f"\nOld code:\n{str(old)[:6000]}\n"
        if new:
            q += f"\nNew code:\n{str(new)[:6000]}\n"
        return _qa(q, msg)
    if key == "3dcodeverse":
        txt = _first(row, ["text", "content", "prompt", "code"])
        return str(txt) if txt else None
    if key == "webdev":
        ins = _first(row, ["instruction", "prompt", "question", "task"])
        inp = _first(row, ["input", "context"])
        q = f"{ins}\n\n{inp}" if inp else ins
        return _qa(q, _first(row, ["output", "response", "answer", "completion"]))
    if key == "nextjs":
        q = _first(row, ["question", "instruction", "prompt", "task"])
        a = _first(row, ["response", "output", "answer", "completion"])
        reasoning = _first(row, ["reasoning", "CoT"])
        if reasoning and a:
            a = f"{reasoning}\n\n{a}"
        return _qa(q, a)
    if key == "maple":
        return _qa(_first(row, ["instruction", "question", "prompt", "problem", "input"]),
                   _first(row, ["output", "response", "answer", "solution", "completion"]))
    if key == "supra_cot":
        q = _first(row, ["user", "instruction", "question", "prompt", "problem"])
        cot = _first(row, ["CoT", "cot", "thinking"])
        a = _first(row, ["assistant", "output", "response", "answer", "solution"])
        if cot and a:
            a = f"{cot}\n\n{a}"
        return _qa(q, a)
    if key == "vulcan":
        return _qa(_first(row, ["instruction", "question", "prompt"]),
                   _first(row, ["output", "response", "answer", "completion"]))
    if key == "agentic_trajectories":
        return _qa(_first(row, ["instruction", "question", "prompt", "task"]),
                   _first(row, ["output", "response", "answer", "trajectory"]))
    if key == "writingprompts":
        return _qa(_first(row, ["prompt", "question"]), _first(row, ["story", "response", "output"]))
    if key in ("angrygiraffe_roleplay", "angrygiraffe_instruct"):
        return _qa(_first(row, ["instruction", "question", "prompt"]),
                   _first(row, ["output", "response", "answer", "completion"]))

    # 3) generic fallbacks for any dataset
    q = _first(row, ["instruction", "question", "prompt", "problem", "input", "query", "text"])
    a = _first(row, ["output", "response", "answer", "solution", "completion", "messages"])
    if q is not None and a is not None and isinstance(q, str) and isinstance(a, str):
        return _qa(q, a)
    # single text columns (instruction-only / raw)
    txt = _first(row, ["text", "content", "code"])
    if isinstance(txt, str) and txt.strip():
        return txt
    return None


def entry_dataset(entry, streaming=True):
    kw = {}
    if entry.get("config"):
        kw["name"] = entry["config"]
    if entry.get("data_files"):
        kw["data_files"] = entry["data_files"]
    ds = load_dataset(
        entry["repo"], split=entry.get("split", "train"), streaming=streaming, **kw
    )
    return ds


def iter_examples(entry, limit=None, seed=0, streaming=True):
    """Yield (source_key, converter_output) for one dataset entry."""
    ds = entry_dataset(entry, streaming=streaming)
    if streaming:
        try:
            ds = ds.shuffle(seed=seed, buffer_size=500)
        except Exception:
            pass
    lim = limit if limit is not None else entry.get("limit", 800)
    for i, row in enumerate(ds):
        if i >= lim:
            break
        out = convert_row(entry["key"], row)
        if out is not None:
            yield entry["key"], out


def iter_all(seed=0, limit=None, keys=None, streaming=True):
    entries = [e for e in DATASETS if (not keys or e["key"] in keys)]
    rng = random.Random(seed)
    while True:
        rng.shuffle(entries)
        got_any = False
        for e in entries:
            try:
                for key, out in iter_examples(e, limit=limit, seed=rng.randint(0, 10**6), streaming=streaming):
                    got_any = True
                    yield key, out
            except Exception as ex:
                print(f"[dataset:{e['key']}] skipped: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
        if not got_any:
            return
