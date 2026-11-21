# Creole behind Brill's Seat Robot API, CPU only.
#   scripts/get_weights.sh                         # weights/ from Hugging Face
#   docker build -t ghcr.io/hsperr/creole .
#   docker run --rm -p 8080:8080 ghcr.io/hsperr/creole
#   curl 'localhost:8080/apis/brill/bid?seat=N&dealer=N&vul=None&hand=AKQ2.KJ4.T98.762&ctx=&ourSystem=2/1&theirSystem=2/1'
FROM python:3.12-slim
LABEL org.opencontainers.image.source="https://github.com/hsperr/creole" \
      org.opencontainers.image.version="1.0.1" \
      org.opencontainers.image.licenses="Apache-2.0" \
      creole.bid_checkpoint="creole_bid_rl2_s4500" \
      creole.belief_checkpoint="creole_belief_m2_s61962"

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 \
    CREOLE_WEIGHTS=/app/weights PIMC_BUDGET_S=inf
WORKDIR /app

# torch from the CPU-only index: the default wheel drags in ~2 GB of CUDA.
# endplay without its plotting dependencies (matplotlib, ~150 MB): only its solver is used.
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --no-deps endplay==0.5.12 \
 && pip install --no-cache-dir numpy more-itertools pyparsing tqdm "flask>=3.0" "gunicorn>=21.0"
COPY pyproject.toml README.md LICENSE ./
COPY creole creole
RUN pip install --no-cache-dir --no-deps . && rm -rf build *.egg-info \
 && useradd --system --no-create-home creole
COPY weights/creole_bid_rl2_s4500.pt weights/creole_belief_m2_s61962.pt weights/
USER creole

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')"
# One worker: both nets load once (~0.7 GB); requests share them, DDS solves one at a time.
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "300", "--bind", "0.0.0.0:8080", \
     "--access-logfile", "-", "creole.server:create_app()"]
