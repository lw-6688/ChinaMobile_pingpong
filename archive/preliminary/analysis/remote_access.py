"""Bounded SSH and verified SFTP access for this task.

Reads connection settings only from CONTEST_SSH_* environment variables.
Credentials are never printed or copied into this project's source files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
import time
from pathlib import Path

import paramiko


def connect():
    import os
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(os.environ["CONTEST_SSH_HOST"], port=int(os.environ["CONTEST_SSH_PORT"]),
                   username=os.environ["CONTEST_SSH_USER"], password=os.environ["CONTEST_SSH_PASSWORD"],
                   timeout=15, banner_timeout=15, auth_timeout=15)
    client.get_transport().set_keepalive(15)
    return client


def execute(client, command, timeout):
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    channel = stdout.channel
    deadline = time.monotonic() + timeout
    while True:
        ready = False
        while channel.recv_ready():
            sys.stdout.write(channel.recv(65536).decode("utf-8", errors="replace"))
            sys.stdout.flush()
            ready = True
        while channel.recv_stderr_ready():
            sys.stderr.write(channel.recv_stderr(65536).decode("utf-8", errors="replace"))
            sys.stderr.flush()
            ready = True
        if channel.exit_status_ready() and not channel.recv_ready() and not channel.recv_stderr_ready():
            code = channel.recv_exit_status()
            print("REMOTE_EXIT", code, flush=True)
            channel.close()
            return code
        if time.monotonic() > deadline:
            channel.close()
            raise TimeoutError("SSH command exceeded its bounded timeout; inspect remote state before retrying.")
        if not ready:
            time.sleep(.05)


def ensure_dir(sftp, path):
    current = ""
    for item in path.strip("/").split("/"):
        current += "/" + item
        try:
            sftp.stat(current)
        except FileNotFoundError:
            sftp.mkdir(current)


def upload(sftp, source, target):
    source = Path(source)
    ensure_dir(sftp, target.rsplit("/", 1)[0])
    temp = target + ".codex-upload"
    sftp.put(str(source), temp, confirm=True)
    with sftp.open(temp, "rb") as stream:
        remote_hash = hashlib.sha256(stream.read()).hexdigest()
    local_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if remote_hash != local_hash:
        raise RuntimeError("Uploaded file hash mismatch: " + target)
    sftp.posix_rename(temp, target)
    print("UPLOAD_VERIFIED", target, local_hash[:16], flush=True)


def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path)
    group.add_argument("--upload", nargs=2, metavar=("LOCAL", "REMOTE"))
    group.add_argument("--pull", nargs=2, metavar=("REMOTE", "LOCAL"))
    ap.add_argument("--timeout", type=int, default=60)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    client = connect()
    try:
        if a.run:
            return execute(client, a.run.read_text(encoding="utf-8"), a.timeout)
        with client.open_sftp() as sftp:
            if a.upload:
                upload(sftp, *a.upload)
            else:
                remote, local = a.pull
                path = Path(local)
                path.parent.mkdir(parents=True, exist_ok=True)
                sftp.get(remote, str(path))
                print("DOWNLOADED", remote, "BYTES", path.stat().st_size)
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
