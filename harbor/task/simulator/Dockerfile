ARG BASE_IMAGE=m2a-base:latest
FROM ${BASE_IMAGE}

COPY --chown=1234:1234 m2a_server/ /opt/m2a/m2a_server/
COPY --chown=1234:1234 m2a_client /opt/m2a/bin/m2a
COPY --chown=1234:1234 task/simulator/run.sh task/simulator/finalize.sh /opt/m2a/bin/

ENV PYTHONPATH=/data/code:/opt/m2a \
    CUDA_VISIBLE_DEVICES=0 \
    OMNI_KIT_ACCEPT_EULA=YES \
    OMNI_KIT_ALLOW_ROOT=1 \
    MIND2ACT_KIT_START_INTERVAL_S=0
USER root
RUN mkdir -p /runs /var/log/m2a \
    && chown 1234:1234 /runs /var/log/m2a \
    && chmod +x /opt/m2a/bin/m2a /opt/m2a/bin/run.sh /opt/m2a/bin/finalize.sh
USER 1234
