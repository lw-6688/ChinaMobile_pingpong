set -euo pipefail
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
import urllib.request,time,socket
for host in ['github.com','api.github.com']:
    started=time.monotonic()
    try:
        socket.create_connection((host,443),timeout=8).close()
        with urllib.request.urlopen('https://'+host,timeout=10) as response:
            print('REMOTE_GITHUB_ROUTE',host,response.status,round(time.monotonic()-started,2),flush=True)
    except Exception as error:print('REMOTE_GITHUB_ROUTE_FAILED',host,type(error).__name__,flush=True)
PY
