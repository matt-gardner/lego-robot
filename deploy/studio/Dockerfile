# Studio app `lego-robot`: the dashboard (so101.rl_dashboard) built from repo source.
# Only the dashboard's runtime needs: numpy/opencv for frames, mujoco/scipy for
# simulation playback, ffmpeg for encoding. Pins match uv.lock.
# Build context is a staged directory (see README "Studio deployment").
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg procps libgl1 libegl1 libosmesa6 \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --gid 502 mgweb && useradd --uid 401 --gid 502 --create-home app
RUN pip install --no-cache-dir numpy==2.2.6 opencv-python-headless==4.13.0.92 mujoco==3.17.0 scipy==1.18.1
WORKDIR /app
COPY src ./src
COPY serve.py ./
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=osmesa \
    OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
USER app
CMD ["python", "serve.py"]
