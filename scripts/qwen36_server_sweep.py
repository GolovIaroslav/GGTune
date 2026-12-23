#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


VARIANTS = {
    "none": ["--spec-type", "none"],
    "ngram": ["--spec-type", "ngram-simple"],
    "draft_mtp_n2": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"],
    "draft_mtp_n3": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
    "ngram_mtp_n2": [
        "--spec-type", "ngram-simple,draft-mtp",
        "--spec-draft-n-max", "2",
    ],
}


def post_json(url: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def wait_health(port: int, proc: subprocess.Popen, timeout: int = 180) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2)
    return False


def stop(proc: subprocess.Popen, timeout: int = 180) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass


def parse_log(log_path: Path) -> dict:
    text = log_path.read_text(errors="replace")
    eval_matches = re.findall(
        r"eval time =\s+([0-9.]+) ms /\s+(\d+) tokens .*?([0-9.]+) tokens per second",
        text,
    )
    accept_matches = re.findall(
        r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([0-9.]+)",
        text,
    )
    out = {}
    if eval_matches:
        ms, tokens, tps = eval_matches[-1]
        out.update({"server_eval_ms": float(ms), "server_tokens": int(tokens), "server_tps": float(tps)})
    if accept_matches:
        acc, accepted, generated, mean_len = accept_matches[-1]
        out.update({
            "draft_acceptance": float(acc),
            "draft_accepted": int(accepted),
            "draft_generated": int(generated),
            "draft_mean_len": float(mean_len),
        })
    return out


def run_prompt(port: int, prompt: dict) -> dict:
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt["text"]}],
        "max_tokens": int(prompt["max_tokens"]),
        "temperature": 0.2,
        "stream": False,
    }
    infer_started = time.perf_counter()
    data = post_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload)
    infer_sec = time.perf_counter() - infer_started
    usage = data.get("usage", {})
    completion_tokens = usage.get("completion_tokens", 0) or 0
    return {
        "completion_tokens": completion_tokens,
        "client_elapsed_sec": round(infer_sec, 3),
        "client_tps": round(completion_tokens / infer_sec, 3) if infer_sec else 0.0,
    }


def run_variant(cfg: dict, model: dict, variant: str, run_dir: Path) -> list[dict]:
    port = int(cfg["port"])
    log_path = run_dir / f"{model['name']}__{variant}.log"
    common_args = list(cfg["common_args"])
    if cfg.get("ncmoe_override") is not None:
        for i, arg in enumerate(common_args):
            if arg in ("-ncmoe", "--n-cpu-moe") and i + 1 < len(common_args):
                common_args[i + 1] = str(cfg["ncmoe_override"])
                break
    args = [
        cfg["llama_server"],
        "-m", model["path"],
        *common_args,
        *VARIANTS[variant],
        "--port", str(port),
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{cfg['lib_dir']}:{env.get('LD_LIBRARY_PATH', '')}"

    started = time.perf_counter()
    with log_path.open("w") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            if not wait_health(port, proc):
                return [{
                    "model": model["name"],
                    "variant": variant,
                    "prompt": "",
                    "status": "server_failed",
                    "log": str(log_path),
                }]
            rows = []
            for prompt in cfg["prompts"]:
                result = {
                    "model": model["name"],
                    "variant": variant,
                    "prompt": prompt["name"],
                    "status": "ok",
                    "total_elapsed_sec": round(time.perf_counter() - started, 3),
                    "log": str(log_path),
                }
                try:
                    result.update(run_prompt(port, prompt))
                except Exception as exc:
                    result["status"] = "request_failed"
                    result["error"] = str(exc)
                result.update(parse_log(log_path))
                rows.append(result)
            return rows
        finally:
            stop(proc, int(cfg.get("stop_timeout_seconds", 180)))
            time.sleep(2)
            if log_path.exists():
                pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/qwen36_3060m_server_sweep.json")
    parser.add_argument("--out-dir", default="runs/qwen36_server_sweep")
    parser.add_argument("--model", help="Run one model name from config")
    parser.add_argument("--variant", help="Run one variant name from config")
    parser.add_argument("--ncmoe", type=int, help="Override -ncmoe/--n-cpu-moe value")
    parser.add_argument("--list", action="store_true", help="List planned model/variant pairs")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    if args.ncmoe is not None:
        cfg["ncmoe_override"] = args.ncmoe
    selected_models = [
        model for model in cfg["models"]
        if args.model is None or model["name"] == args.model
    ]
    if args.model and not selected_models:
        raise SystemExit(f"model not found in config: {args.model}")
    for model in selected_models:
        if args.variant:
            if args.variant not in model["variants"]:
                raise SystemExit(f"variant {args.variant} not configured for model {model['name']}")
            model["variants"] = [args.variant]
    if args.list:
        for model in selected_models:
            for variant in model["variants"]:
                print(f"{model['name']} {variant} {model['path']}")
        return

    out_dir = Path(args.out_dir)
    run_dir = out_dir / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    rows_path = run_dir / "results.csv"
    jsonl_path = run_dir / "results.jsonl"
    deadline = time.time() + float(cfg["time_budget_minutes"]) * 60

    fields = [
        "model", "variant", "prompt", "status",
        "completion_tokens", "client_elapsed_sec", "client_tps",
        "server_eval_ms", "server_tokens", "server_tps",
        "draft_acceptance", "draft_accepted", "draft_generated", "draft_mean_len",
        "total_elapsed_sec", "log",
    ]
    with rows_path.open("w", newline="") as csv_file, jsonl_path.open("w") as jsonl:
        writer = csv.DictWriter(csv_file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for model in selected_models:
            path = Path(model["path"])
            if not path.exists():
                row = {"model": model["name"], "status": "missing_model", "log": ""}
                writer.writerow(row)
                jsonl.write(json.dumps(row) + "\n")
                csv_file.flush()
                jsonl.flush()
                continue
            for variant in model["variants"]:
                if time.time() >= deadline:
                    print(f"Time budget reached. Results: {rows_path}")
                    return
                for row in run_variant(cfg, model, variant, run_dir):
                    writer.writerow(row)
                    jsonl.write(json.dumps(row) + "\n")
                    csv_file.flush()
                    jsonl.flush()
                    print(json.dumps(row, ensure_ascii=False))
    print(f"Results: {rows_path}")


if __name__ == "__main__":
    main()
