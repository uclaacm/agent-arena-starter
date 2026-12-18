# Optional CPU image for the same two-mount pilot protocol as timed.Dockerfile.
FROM python:3.12-slim
RUN python -m pip install --no-cache-dir --only-binary=:all: \
    --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
ENV OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /agent
USER 10001:10001
ENTRYPOINT ["python", "-I", "-B", "-u", "/sdk/agent_sdk.py"]
