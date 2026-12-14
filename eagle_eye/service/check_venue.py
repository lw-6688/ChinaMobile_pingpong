"""Exercise a reserved table with real camera sessions. Run from an operator computer."""
import argparse
import getpass
from http.cookiejar import CookieJar
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, HTTPCookieProcessor, ProxyHandler, build_opener


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="e.g. http://192.168.55.1:8080")
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--minutes", type=int, default=1)
    parser.add_argument("--wait-for-expiry", action="store_true")
    args = parser.parse_args()
    if args.cycles < 1 or not 1 <= args.minutes <= 180:
        parser.error("invalid cycles or duration")
    opener = build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()))

    def call(path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        req = Request(args.base.rstrip("/") + path, body, {"Content-Type": "application/json"})
        with opener.open(req, timeout=40) as response:
            return json.load(response)

    def login():
        call("/api/login", {"password": password})

    def status():
        try:
            return call("/api/status")
        except HTTPError as e:
            if e.code != 401:
                raise
            login()
            return call("/api/status")

    password = getpass.getpass("管理员密码 ")
    login()
    try:
        for i in range(args.cycles):
            if status()["state"] != "idle":
                raise RuntimeError("球桌正在使用，测试已取消")
            start = time.monotonic()
            sid = call("/api/session/start", {"minutes": args.minutes})["message"]
            watch = None
            previous = 0
            last_sample = 0
            try:
                while True:
                    data = status()
                    elapsed = time.monotonic() - start
                    if data["session_id"] != sid or data["error"]:
                        raise RuntimeError(data["error"] or "场次已变更")
                    if data["state"] == "idle":
                        if not watch or data["reason"] != "已到时":
                            raise RuntimeError("场次提前结束")
                        break
                    if elapsed > args.minutes * 60 + 120:
                        raise RuntimeError("超时未收场")
                    if data["state"] == "running":
                        health = data["health"]
                        if watch is None:
                            watch = data["watch_path"]
                            call(watch + "status")
                            previous = health["processed"]
                            print(json.dumps(dict(cycle=i+1, sid=sid, boot_s=round(elapsed, 2),
                                                  maxn=data["maxn"])), flush=True)
                        elif not args.wait_for_expiry and health["processed"] > previous and health["media"]:
                            break
                        if time.monotonic() - last_sample >= 30:
                            print(json.dumps(dict(sid=sid, health=health, sensors=data["sensors"],
                                                  remaining=data["remaining_s"])), flush=True)
                            last_sample = time.monotonic()
                    time.sleep(0.5 if not watch or not args.wait_for_expiry else 3)
            finally:
                data = status()
                if data["session_id"] == sid and data["state"] in ("starting", "running"):
                    call("/api/session/stop", {"session_id": sid})
            if status()["state"] != "idle":
                raise RuntimeError("收场异常")
            try:
                call(watch + "status")
            except HTTPError as e:
                if e.code != 410:
                    raise
            else:
                raise RuntimeError("旧链接仍然有效")
            print(json.dumps(dict(cycle=i+1, passed=True)), flush=True)
    finally:
        call("/api/logout", {})


if __name__ == "__main__":
    main()
