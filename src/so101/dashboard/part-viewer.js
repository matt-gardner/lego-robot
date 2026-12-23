"use strict";

class PartViewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.yaw = -0.65;
    this.pitch = 0.55;
    this.zoom = 1;
    this.geometry = null;
    let drag = null;
    canvas.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      drag = {x: event.clientX, y: event.clientY, id: event.pointerId};
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", event => {
      if (!drag || drag.id !== event.pointerId) return;
      this.yaw += (event.clientX - drag.x) * 0.012;
      this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + (event.clientY - drag.y) * 0.012));
      drag.x = event.clientX;
      drag.y = event.clientY;
      this.draw();
    });
    for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
      canvas.addEventListener(name, () => { drag = null; });
    }
    canvas.addEventListener("wheel", event => {
      event.preventDefault();
      this.zoom = Math.max(0.5, Math.min(2.5, this.zoom * Math.exp(-event.deltaY * 0.001)));
      this.draw();
    }, {passive: false});
    canvas.addEventListener("keydown", event => {
      const keys = {ArrowLeft: [-0.15, 0], ArrowRight: [0.15, 0],
        ArrowUp: [0, -0.15], ArrowDown: [0, 0.15]};
      if (!keys[event.key]) return;
      event.preventDefault();
      this.yaw += keys[event.key][0];
      this.pitch += keys[event.key][1];
      this.draw();
    });
  }
  setGeometry(geometry) {
    this.geometry = geometry;
    this.yaw = -0.65;
    this.pitch = 0.55;
    this.zoom = 1;
    const vertices = geometry.meshes.flatMap(mesh => mesh.vertices);
    const lower = [Infinity, Infinity, Infinity], upper = [-Infinity, -Infinity, -Infinity];
    for (const vertex of vertices) for (let axis = 0; axis < 3; axis++) {
      lower[axis] = Math.min(lower[axis], vertex[axis]);
      upper[axis] = Math.max(upper[axis], vertex[axis]);
    }
    this.center = lower.map((value, axis) => (value + upper[axis]) / 2);
    this.radius = 0;
    for (const vertex of vertices) {
      this.radius = Math.max(this.radius, Math.hypot(...vertex.map((value, axis) => value - this.center[axis])));
    }
    if (!Number.isFinite(this.radius) || this.radius <= 0) throw new Error("Degenerate part geometry");
    this.draw();
  }
  draw() {
    if (!this.geometry) return;
    const canvas = this.canvas, ctx = canvas.getContext("2d");
    const width = canvas.width, height = canvas.height;
    // Per-pixel depth test: simple shapes have triangles too large to sort by depth.
    const image = ctx.createImageData(width, height), pixels = image.data;
    const nearest = new Float64Array(width * height).fill(-Infinity);
    for (let i = 0; i < pixels.length; i += 4) pixels.set([238, 242, 246, 255], i);
    for (const mesh of this.geometry.meshes) {
      const points = mesh.vertices.map(vertex => {
        const [x, y, z] = vertex.map((value, axis) => (value - this.center[axis]) / this.radius);
        const horizontal = Math.cos(this.yaw) * x - Math.sin(this.yaw) * y;
        const depth = Math.sin(this.yaw) * x + Math.cos(this.yaw) * y;
        const vertical = Math.cos(this.pitch) * z - Math.sin(this.pitch) * depth;
        const rotatedDepth = Math.cos(this.pitch) * depth + Math.sin(this.pitch) * z;
        const scale = Math.min(width, height) * 0.39 * this.zoom;
        return [width / 2 + horizontal * scale, height / 2 - vertical * scale, rotatedDepth];
      });
      for (const face of mesh.faces) {
        const [p, q, r] = face.map(index => points[index]);
        const area = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
        if (Math.abs(area) < 1e-9) continue;
        const [a, b, c] = face.map(index => mesh.vertices[index]);
        const u = b.map((value, axis) => value - a[axis]), v = c.map((value, axis) => value - a[axis]);
        const normal = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        const length = Math.hypot(...normal);
        const shade = length ? 0.4 + 0.6 * Math.abs((normal[0] * 0.35 - normal[1] * 0.5 + normal[2] * 0.79) / length) : 0.4;
        const [red, green, blue] = mesh.color.map(value => value * shade * 255);
        const left = Math.max(0, Math.floor(Math.min(p[0], q[0], r[0])));
        const right = Math.min(width - 1, Math.ceil(Math.max(p[0], q[0], r[0])));
        const top = Math.max(0, Math.floor(Math.min(p[1], q[1], r[1])));
        const bottom = Math.min(height - 1, Math.ceil(Math.max(p[1], q[1], r[1])));
        for (let row = top; row <= bottom; row++) for (let column = left; column <= right; column++) {
          const x = column + 0.5 - p[0], y = row + 0.5 - p[1];
          const s = (x * (r[1] - p[1]) - y * (r[0] - p[0])) / area;
          const t = ((q[0] - p[0]) * y - (q[1] - p[1]) * x) / area;
          if (s < -1e-9 || t < -1e-9 || s + t > 1 + 1e-9) continue;
          const depth = p[2] + s * (q[2] - p[2]) + t * (r[2] - p[2]), index = row * width + column;
          if (depth <= nearest[index]) continue;
          nearest[index] = depth;
          pixels[index * 4] = red;
          pixels[index * 4 + 1] = green;
          pixels[index * 4 + 2] = blue;
        }
      }
    }
    ctx.putImageData(image, 0, 0);
  }
}
