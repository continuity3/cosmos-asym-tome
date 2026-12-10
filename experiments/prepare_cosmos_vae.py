#!/usr/bin/env python3
"""Authorize and verify the pinned Cosmos VAE; credentials remain in memory."""
import argparse
import getpass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse

REPO = "nvidia/Cosmos-Predict2-2B-Video2World"
REVISION = "f50c09f5d8ab133a90cac3f4886a6471e9ba3f18"
FILENAME = "tokenizer/tokenizer.pth"
SIZE = 507609880
DIGEST = "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981"


class AccessDenied(RuntimeError):
    pass


def official_request(url, token, proxy, head=False):
    if urlparse(url).scheme != "https" or urlparse(url).hostname != "huggingface.co":
        raise ValueError("Credentials may only be sent to official Hugging Face HTTPS")
    config = "url = " + json.dumps(url) + "\nheader = " + json.dumps("Authorization: Bearer " + token) + "\n"
    cmd = ["curl", "--http1.1", "--silent", "--connect-timeout", "20", "--max-time", "60",
           "--proto", "=https", "--proxy", proxy, "--config", "-", "--write-out", "\n%{http_code}"]
    if head:
        cmd.append("--head")
    result = subprocess.run(cmd, input=config, text=True, capture_output=True)
    if result.returncode:
        raise OSError("Official connection failed: curl_%d" % result.returncode)
    body, status = result.stdout.rsplit("\n", 1)
    return int(status), body


def approved_cdn(url):
    parsed = urlparse(url)
    return parsed.scheme == "https" and bool(parsed.hostname) and (
        parsed.hostname.endswith(".hf.co") or parsed.hostname.endswith(".huggingface.co"))


def verify(path):
    path = Path(path)
    if path.stat().st_size != SIZE:
        raise ValueError("VAE size does not match pinned official metadata")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != DIGEST:
        raise ValueError("VAE SHA256 does not match pinned official metadata")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--proxy", default="socks5h://127.0.0.1:18890")
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "monitor"))
    from server import atomic_json, utcnow
    from statectl import mutate
    monitor = root / "monitor"
    path = root / "checkpoints/cosmos-predict2" / FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    artifact = monitor / "artifacts/cosmos-vae-verification.json"
    access_file = monitor / "artifacts/cosmos-access-preflight.json"
    logfile = monitor / "logs/cosmos-vae.log"
    started = utcnow()
    status = {"status": "running", "ready": False, "stage": "检查官方授权访问"}
    stop = threading.Event()

    def publish():
        payload = {"repo": REPO, "revision": REVISION, "filename": FILENAME,
                   "local_path": str(path), "size": SIZE, "algorithm": "sha256", "digest": DIGEST,
                   "checked_at": utcnow(), "credential_persisted": False, **status}
        atomic_json(artifact, payload)
        size = min((path if path.exists() else partial).stat().st_size, SIZE) if path.exists() or partial.exists() else 0
        def apply(state):
            task = next((t for t in state["tasks"] if t["id"] == "cosmos_vae"), None)
            if task is None:
                task = {"id": "cosmos_vae", "phase": 1, "title": "下载并校验已授权 Cosmos 基础 VAE"}
                state["tasks"].append(task)
            task.update(status=status["status"], detail=status["stage"], updated_at=utcnow())
            run = next((r for r in state.get("runs", []) if r["id"] == "cosmos-vae"), None)
            if run is None:
                run = {"id": "cosmos-vae", "name": "Cosmos 已授权基础 VAE 准备", "started_at": started,
                       "log_path": "logs/cosmos-vae.log", "log_url": "/api/log?run=cosmos-vae"}
                state.setdefault("runs", []).append(run)
            run.update(status=status["status"], completed=round(size / 1e6, 3), total=round(SIZE / 1e6, 3),
                       unit="MB VAE文件", stage=status["stage"], runner_pid=os.getpid(), heartbeat_at=utcnow())
            if status["status"] in ("done", "blocked"):
                run.update(ended_at=utcnow(), exit_code=0 if status["ready"] else 2)
            state["artifacts"] = [a for a in state.get("artifacts", []) if a["id"] != "cosmos-vae"]
            state["artifacts"].append({"id": "cosmos-vae", "name": "Cosmos 基础 VAE 官方校验记录",
                                       "path": "artifacts/" + artifact.name, "url": "/artifacts/cosmos-vae",
                                       "size": artifact.stat().st_size})
        mutate(monitor, apply)

    def message(text):
        print(text, flush=True)
        with logfile.open("a") as stream:
            stream.write("[%s] %s\n" % (utcnow(), text))

    def heartbeat():
        while not stop.wait(3):
            publish()

    # getpass disables terminal echo. Nothing containing credentials is printed,
    # saved, put into environment variables, or passed in process arguments.
    token = getpass.getpass("HF token (hidden input): ").strip()
    publish()
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        code, _ = official_request("https://huggingface.co/api/whoami-v2", token, args.proxy)
        status["official_account_http_status"] = code
        if code != 200:
            raise AccessDenied("提供的令牌未通过官方账户验证（HTTP %d）" % code)
        code, body = official_request("https://huggingface.co/api/models/%s/revision/%s?blobs=true" % (REPO, REVISION), token, args.proxy)
        if code != 200:
            raise AccessDenied("官方固定版本元数据访问失败（HTTP %d）" % code)
        metadata = json.loads(body)
        entry = next(item for item in metadata["siblings"] if item["rfilename"] == FILENAME)
        if metadata["sha"] != REVISION or entry["size"] != SIZE or entry.get("lfs", {}).get("sha256") != DIGEST:
            raise ValueError("Pinned official VAE metadata mismatch")
        source = "https://huggingface.co/%s/resolve/%s/%s" % (REPO, REVISION, FILENAME)
        for attempt in range(8):
            try:
                code, headers = official_request(source, token, args.proxy, head=True)
                status["official_file_http_status"] = code
                if code in (401, 403):
                    raise AccessDenied("账户有效，但基础 VAE 尚未获授权（HTTP %d）；需在官方页面完成授权" % code)
                locations = [line.split(":", 1)[1].strip() for line in headers.splitlines() if line.lower().startswith("location:")]
                if code not in (301, 302, 303, 307, 308) or not locations or not approved_cdn(locations[-1]):
                    raise OSError("Official VAE CDN redirect unavailable (HTTP %d)" % code)
                atomic_json(access_file, {"checked_at": utcnow(), "repository": REPO, "revision": REVISION,
                                         "official_account_http_status": 200, "official_file_http_status": code,
                                         "ready": True, "reason": "官方账户和固定版本 VAE 访问权限验证通过。",
                                         "token_values_logged": False, "credential_persisted": False})
                status["stage"] = "官方授权通过，断点下载基础 VAE 并核验 SHA256"
                publish()
                message("官方账户和 VAE 文件授权已通过；开始下载校验，不保存凭证。")
                if not path.exists() and (not partial.exists() or partial.stat().st_size != SIZE):
                    config = "url = " + json.dumps(locations[-1]) + "\n"
                    result = subprocess.run(["curl", "--http1.1", "--fail", "--location", "--proto", "=https", "--proto-redir", "=https",
                        "--noproxy", "*", "--connect-timeout", "20", "--max-time", "3600", "--speed-time", "90", "--speed-limit", "1024",
                        "--silent", "--continue-at", "-", "--output", str(partial), "--config", "-"], input=config, text=True, capture_output=True)
                    if result.returncode:
                        raise OSError("VAE transfer interrupted: curl_%d" % result.returncode)
                verify(path if path.exists() else partial)
                if not path.exists():
                    partial.replace(path)
                break
            except OSError:
                if attempt == 7:
                    raise
                message("连接中断，保留已下载 VAE 分片并重取官方地址（%d/8）。" % (attempt + 1))
                time.sleep(min(2 ** attempt, 30))
        status.update(status="done", ready=True, stage="基础 VAE 已完成固定版本、大小及 SHA256 核验；未加载模型")
        publish()
        def update_environment(state):
            task = next((t for t in state["tasks"] if t["id"] == "cosmos_environment"), None)
            if task:
                task.update(status="pending", detail="基础 VAE 及公开策略权重已核验；继续等待独立依赖和完整模型预检。", updated_at=utcnow())
        mutate(monitor, update_environment)
        message(status["stage"])
        return 0
    except Exception as exc:
        # All exceptions raised above contain only HTTP codes, file integrity,
        # or fixed messages; never dump response bodies or curl configurations.
        status.update(status="blocked", ready=False, stage=str(exc))
        publish()
        message(status["stage"])
        return 2
    finally:
        token = None
        stop.set()
        thread.join(timeout=4)


if __name__ == "__main__":
    sys.exit(main())
