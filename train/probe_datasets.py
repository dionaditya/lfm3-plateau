import json
from datasets import load_dataset

DATASETS = [
    dict(key="smartcode_fable", repo="mfielding92/SmartCode-Fable-5-Distill-CoT-Reasoning-1000x"),
    dict(key="react_code", repo="cfahlgren1/react-code-instructions"),
    dict(key="html_css_js_cot", repo="AdhyanshVerma/html-css-js-cot"),
    dict(key="cot_code_instruction", repo="DONG19/CoT_code_instruction_dataset"),
    dict(key="cot_math", repo="Open-COT-Data/COT-Dataset-Math"),
    dict(key="cot_physics", repo="0xZee/dataset-CoT-Physics-2254"),
    dict(key="agentic_trajectories", repo="thoughtworks/agentic-coding-trajectories"),
    dict(key="codeforces_cots", repo="open-r1/codeforces-cots", config="solutions_py_decontaminated"),
    dict(key="qwen35_toolcalling", repo="Mustafaege/qwen3.5-toolcalling-v1"),
    dict(key="vulcan", repo="xlelords/vulcan"),
    dict(key="supra_cot", repo="SupraLabs/Supra-Reasoning-CoT-Dataset-v2"),
    dict(key="3dcodeverse", repo="3dcodeverse/3dcodeverse-2m", config="default", split="text"),
    dict(key="angrygiraffe_roleplay", repo="angrygiraffe/", data_files="roleplay_train.jsonl"),
    dict(key="angrygiraffe_instruct", repo="angrygiraffe/", data_files="instruct_train.jsonl"),
    dict(key="maple", repo="tudor-iustin22/maple"),
    dict(key="webdev", repo="ameeq-ul-haq/WebDev-Dataset"),
    dict(key="nextjs", repo="Tesslate/Next.js-Dataset"),
    dict(key="commitpackft", repo="bigcode/commitpackft"),
    dict(key="hermes_nocot", repo="LiteMind/hermes-agent-NoCOT"),
]

for d in DATASETS:
    key = d["key"]; repo = d["repo"]
    try:
        kw = {}
        if d.get("config"): kw["name"] = d["config"]
        if d.get("data_files"): kw["data_files"] = d["data_files"]
        if d.get("split"): kw["split"] = d["split"]
        ds = load_dataset(repo, split=d.get("split", "train"), streaming=True, **kw)
        it = iter(ds)
        row = next(it)
        print(f"{key}: OK cols={list(row.keys())} sample={ {k: (str(v)[:160]) for k,v in list(row.items())[:4]} }", flush=True)
    except Exception as e:
        print(f"{key}: FAIL {type(e).__name__}: {str(e)[:300]}", flush=True)
