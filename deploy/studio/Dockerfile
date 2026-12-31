# Studio app `lego-robot`: the dashboard (so101.rl_dashboard) built from repo source, and the page for
# trying out the robot (so101.play) beside it. Only what they need at runtime: numpy/opencv for frames,
# mujoco/scipy for simulation playback, ffmpeg for encoding. Pins match uv.lock. The physics engine of the
# play page comes from the data folder's `engine`; its wheel needs glibc 2.39, so the base must be Debian 13 or later.
# Build context is a staged directory (see README "Studio deployment").
FROM python:3.12-slim-trixie
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg procps libgl1 libegl1 libosmesa6 \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --gid 502 mgweb && useradd --uid 401 --gid 502 --create-home app \
 && mkdir -p /mnt/dockyard && ln -s /data/workspace /mnt/dockyard/lego-robot-data
# The link: the robot file names its meshes by the path at which sessions see the data folder.
RUN pip install --no-cache-dir numpy==2.2.6 opencv-python-headless==4.13.0.92 mujoco==3.17.0 scipy==1.18.1
WORKDIR /app
COPY src ./src
COPY serve.py ./
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=osmesa \
    OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
USER app
CMD ["python", "serve.py"]
