# Studio app `lego-play`: the page on which a person tries out the trained robot (so101.play).
# Physics runs in here on the CPU; the model runs elsewhere and fetches its work, see so101/play/server.py.
# Ubuntu, because the engine's wheel needs glibc 2.39. Build context: scripts/build_play_app.py (README "Play page").
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip libgl1 libegl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --gid 502 mgweb && useradd --uid 401 --gid 502 --create-home app \
 && install -d -o app -g mgweb /data
RUN pip install --no-cache-dir --break-system-packages numpy==2.2.6 scipy==1.18.1 mujoco==3.17.0 pillow==13.0.0
WORKDIR /app
COPY *.whl ./
RUN pip install --no-cache-dir --break-system-packages --no-deps ./*.whl
COPY data ./data
COPY src ./src
COPY serve.py worker-token ./
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
USER app
CMD ["python3", "serve.py"]
