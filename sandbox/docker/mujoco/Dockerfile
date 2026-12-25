FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libegl1 libxrender1 libxi6 libxkbcommon0 libsm6 libxext6 libgomp1 libxxf86vm1 libxfixes3 libxrandr2 \
    && rm -rf /var/lib/apt/lists/*
COPY docker/mujoco/requirements.txt /tmp/mujoco-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/mujoco-requirements.txt \
    && python -c 'import mujoco; assert mujoco.mj_versionString()=="4.2.0"' \
    && python -c 'import bpy; assert bpy.app.build_options.cycles'

COPY --chown=1234:1234 m2a_server/ /opt/m2a/m2a_server/
COPY --chown=1234:1234 docker/sim/run.sh docker/sim/finalize.sh /opt/m2a/bin/
RUN mkdir -p /runs /var/log/m2a /home/simulator \
    && chown 1234:1234 /runs /var/log/m2a /home/simulator \
    && chmod +x /opt/m2a/bin/run.sh /opt/m2a/bin/finalize.sh

ENV PYTHONPATH=/data/code:/opt/m2a \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/simulator \
    M2A_BACKEND=mujoco \
    M2A_PYTHON=/usr/local/bin/python \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
USER 1234:1234
EXPOSE 8765
CMD ["/opt/m2a/bin/run.sh"]
