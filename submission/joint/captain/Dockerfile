FROM sport-base:v1
WORKDIR /participant
COPY participant/ /participant/
ENV PYTHONDONTWRITEBYTECODE=1
RUN chmod 755 run_all.sh pingpang/run.sh basketball/run.sh && \
    set -e && PY=/opt/conda/envs/conda_env/bin/python3 && \
    { test -x "$PY" || PY=python3; } && \
    "$PY" pingpang/integrity.py --verify && \
    "$PY" basketball/integrity.py --verify
ENTRYPOINT ["/participant/run_all.sh"]
CMD []
