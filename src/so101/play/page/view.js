// The 3D view: the table, the pieces, the robot, and what the mouse does to them. Lengths are metres, z points up.
import * as THREE from "three";
import {OrbitControls} from "./three/OrbitControls.js";
import {TransformControls} from "./three/TransformControls.js";
import {RoomEnvironment} from "./three/RoomEnvironment.js";

const TABLE = -0.003, TOLD = 0xe02aa8, SPOT = 0x0a9a83;

/** The arrays and head of a packed message, see meshes.py. */
export function unpack(buffer) {
  const size = new DataView(buffer).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, size)));
  const kinds = {float32: Float32Array, int16: Int16Array, int8: Int8Array, uint32: Uint32Array};
  for (const [name, {offset, length, kind}] of Object.entries(head.arrays)) head[name] = new kinds[kind](buffer, 4 + size + offset, length);
  return head;
}

const setPose = (object, p) => { object.position.set(p[0], p[1], p[2]); object.quaternion.set(p[4], p[5], p[6], p[3]); };

export class View {
  /** `on` holds what to do at: click({piece, point}), hover(piece), hand(position, done). */
  constructor(canvas, on) {
    this.canvas = canvas; this.on = on; this.pieces = []; this.told = null; this.ghost = null;
    const renderer = this.renderer = new THREE.WebGLRenderer({canvas, antialias: true});
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.NeutralToneMapping;
    const scene = this.scene = new THREE.Scene();
    scene.background = new THREE.Color(0xdfe5ea);
    scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), .04).texture;
    scene.environmentIntensity = .55;
    const camera = this.camera = new THREE.PerspectiveCamera(34, 1, .01, 6);
    camera.up.set(0, 0, 1);
    camera.position.set(.72, -.57, .57);
    const sun = this.sun = new THREE.DirectionalLight(0xfff6ea, 2.1);
    sun.position.set(.25, -.45, .9);
    sun.target.position.set(.16, 0, 0);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, {left: -.42, right: .42, top: .42, bottom: -.42, near: .2, far: 1.8});
    sun.shadow.normalBias = .0006;
    sun.shadow.radius = 4;
    scene.add(sun, sun.target);

    const table = this.table = new THREE.Mesh(new THREE.CircleGeometry(.56, 96), new THREE.MeshStandardMaterial({color: 0xf3f1ec, roughness: .85}));
    table.position.z = TABLE;
    table.receiveShadow = true;
    const edge = new THREE.Mesh(new THREE.CylinderGeometry(.56, .56, .018, 96, 1, true), new THREE.MeshStandardMaterial({color: 0xcfc8bb, roughness: .8}));
    edge.rotation.x = Math.PI / 2;
    edge.position.z = TABLE - .009;
    scene.add(table, edge);

    this.pile = new THREE.Group();
    this.walls = new THREE.Group();
    this.robot = new THREE.Group();
    scene.add(this.pile, this.walls, this.robot);

    this.ring = this.marker(SPOT);
    this.outline = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({color: TOLD, side: THREE.BackSide}));
    this.outline.material.onBeforeCompile = shader => {  // The same shape a little larger, seen from behind: a clear edge around the piece.
      shader.vertexShader = shader.vertexShader.replace("#include <begin_vertex>", "vec3 transformed = position + normal * 0.0009;");
    };
    this.outline.visible = false;
    scene.add(this.outline);
    this.toldPin = this.pin("#e02aa8");
    this.spotPin = this.pin("#0a9a83");

    this.orbit = new OrbitControls(camera, canvas);
    this.orbit.target.set(.15, 0, .04);
    this.orbit.enableDamping = true;
    this.orbit.dampingFactor = .12;
    this.orbit.minDistance = .12;
    this.orbit.maxDistance = 1.6;
    this.orbit.maxPolarAngle = Math.PI * .495;
    this.orbit.update();
    this.orbit.addEventListener("change", () => this.touch());

    this.handle = new THREE.Object3D();
    scene.add(this.handle);
    this.gizmo = new TransformControls(camera, canvas);
    this.gizmo.setSize(.8);
    this.gizmo.addEventListener("dragging-changed", event => {
      this.orbit.enabled = !event.value;
      if (!event.value) this.on.hand(this.handle.position.toArray(), true);
    });
    this.gizmo.addEventListener("objectChange", () => this.on.hand(this.handle.position.toArray(), false));
    this.gizmo.addEventListener("change", () => this.touch());
    scene.add(this.gizmo.getHelper());

    this.ray = new THREE.Raycaster();
    this.point3 = new THREE.Vector3();
    this.listen();
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
    renderer.setAnimationLoop(now => this.draw(now));
  }

  marker(color) {
    const group = new THREE.Group(), material = new THREE.MeshBasicMaterial({color, transparent: true, opacity: .95, depthWrite: false});
    const ring = new THREE.Mesh(new THREE.RingGeometry(.0085, .0105, 48), material);
    const dot = new THREE.Mesh(new THREE.CircleGeometry(.002, 24), material);
    group.add(ring, dot);
    group.position.z = TABLE + .0004;
    group.visible = false;
    this.scene.add(group);
    return group;
  }

  resize() {
    const {clientWidth: width, clientHeight: height} = this.canvas.parentElement;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / Math.max(1, height);
    this.camera.fov = width < height ? 46 : 34;
    // The camera picture covers the upper left, so the scene sits a little to the right and down.
    this.camera.setViewOffset(width, height, -width * .06, -height * .03, width, height);
    this.camera.updateProjectionMatrix();
    this.touch();
  }

  /** Something on show has changed. A still scene is not drawn again: the model may need this very graphics processor. */
  touch() { this.dirty = true; }

  draw(now) {
    this.before?.(now);
    if (!this.orbit.update() && !this.dirty) return;
    this.dirty = false;
    if (this.told !== null) {
      const piece = this.pieces[this.told];
      this.outline.position.copy(piece.position);
      this.outline.quaternion.copy(piece.quaternion);
      const box = this.box ??= new THREE.Box3();
      piece.updateMatrixWorld();
      box.copy(piece.geometry.boundingBox).applyMatrix4(piece.matrixWorld);
      box.getCenter(this.toldPin.position).setZ(box.max.z + .003);
    }
    this.renderer.render(this.scene, this.camera);
  }

  /** A pin of constant size that shows through everything, its tip at its position. */
  pin(color) {
    const canvas = document.createElement("canvas"), draw = canvas.getContext("2d");
    canvas.width = 96; canvas.height = 128;
    draw.translate(48, 0);
    draw.beginPath();
    draw.arc(0, 46, 36, Math.PI * .8, Math.PI * .2);
    draw.lineTo(0, 120);
    draw.closePath();
    draw.fillStyle = color; draw.strokeStyle = "#fff"; draw.lineWidth = 9; draw.lineJoin = "round";
    draw.stroke(); draw.fill();
    draw.beginPath(); draw.arc(0, 46, 13, 0, Math.PI * 2); draw.fillStyle = "#fff"; draw.fill();
    const map = new THREE.CanvasTexture(canvas);
    map.colorSpace = THREE.SRGBColorSpace;
    const pin = new THREE.Sprite(new THREE.SpriteMaterial({map, sizeAttenuation: false, depthTest: false, depthWrite: false, toneMapped: false}));
    pin.center.set(.5, .06);
    pin.scale.set(.0275, .0367, 1);
    pin.renderOrder = 10;
    pin.visible = false;
    this.scene.add(pin);
    return pin;
  }

  listen() {
    let down = null;
    const canvas = this.canvas;
    canvas.addEventListener("pointerdown", event => { down = event.button === 0 && !this.gizmo.axis ? [event.clientX, event.clientY] : null; });
    canvas.addEventListener("pointerup", event => {
      if (down && Math.hypot(event.clientX - down[0], event.clientY - down[1]) < 5) {
        const found = this.under(event);
        if (found) this.on.click(found);
      }
      down = null;
    });
    canvas.addEventListener("pointermove", event => {
      if (event.buttons) return;
      const found = this.gizmo.axis ? null : this.under(event);
      this.on.hover(found);
    });
    canvas.addEventListener("pointerleave", () => this.on.hover(null));
  }

  /** The piece or place on the table under the mouse. The robot hides what is behind it. */
  under(event) {
    const box = this.canvas.getBoundingClientRect();
    this.ray.setFromCamera(new THREE.Vector2((event.clientX - box.left) / box.width * 2 - 1, 1 - (event.clientY - box.top) / box.height * 2), this.camera);
    const hit = this.ray.intersectObjects([...this.pieces, this.table, ...(this.links ?? [])], true)[0];
    if (!hit) return null;
    if (hit.object === this.table) return {piece: null, point: hit.point.toArray()};
    return hit.object.userData.piece === undefined ? null : {piece: hit.object.userData.piece, point: hit.point.toArray()};
  }

  setRobot(message) {
    const positions = new THREE.BufferAttribute(message.points, 3), normals = new THREE.BufferAttribute(message.normals, 3, true);
    const light = new THREE.MeshStandardMaterial({color: 0xe9e7e1, roughness: .5}), dark = new THREE.MeshStandardMaterial({color: 0x23262a, roughness: .42});
    this.robotMaterials = [light, dark];
    this.links = Array.from({length: 7}, () => new THREE.Group());
    this.robot.add(...this.links);
    for (const {link, dark: isDark, first, count} of message.groups) {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", positions);
      geometry.setAttribute("normal", normals);
      geometry.setIndex(new THREE.BufferAttribute(message.corners.subarray(first, first + count), 1));
      const mesh = new THREE.Mesh(geometry, isDark ? dark : light);
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      this.links[link].add(mesh);
    }
  }

  /** `scene` as the server tells it and the unpacked meshes of its parts. */
  setPile(scene, message) {
    for (const mesh of new Set(this.pieces.map(piece => piece.geometry))) mesh.dispose();
    this.pile.clear();
    this.walls.clear();
    this.setTold(null);
    this.setSpot(null);
    const shapes = {};
    for (const [name, {first, count}] of Object.entries(message.parts)) {
      const geometry = shapes[name] = new THREE.BufferGeometry();
      const points = Float32Array.from(message.points.subarray(first * 3, (first + count) * 3), value => value * message.scale);
      geometry.setAttribute("position", new THREE.BufferAttribute(points, 3));
      geometry.setAttribute("normal", new THREE.BufferAttribute(message.normals.slice(first * 3, (first + count) * 3), 3, true));
      geometry.computeBoundingBox();
    }
    this.pieces = scene.parts.map((name, piece) => {
      const mesh = new THREE.Mesh(shapes[name], new THREE.MeshStandardMaterial({roughness: .32}));
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.userData.piece = piece;
      return mesh;
    });
    if (this.pieces.length) this.pile.add(...this.pieces);
    this.setColors(scene.colors);
    for (const [middle, half, turn] of scene.walls) {
      const wall = new THREE.Mesh(new THREE.BoxGeometry(half[0] * 2, half[1] * 2, half[2] * 2), new THREE.MeshStandardMaterial({color: 0xb9c4ce, roughness: .6, transparent: true, opacity: .45}));
      setPose(wall, [...middle, ...turn]);
      this.walls.add(wall);
    }
  }

  /** Look at a new pile from its front, a little from the side so that the arm does not hide it. */
  frame(bodies) {
    const middle = axis => bodies.map(body => body[axis]).sort((a, b) => a - b)[bodies.length >> 1];
    const x = middle(0), y = middle(1), away = Math.hypot(x, y), far = away > .1;
    const from = (far ? Math.max(-1.2, Math.min(1.2, Math.atan2(y, x))) : 0) - .66;
    const target = far ? [x * .75, y * .75, .035] : [.13, 0, .035];
    this.orbit.target.set(...target);
    this.camera.position.set(target[0] + Math.cos(from) * .72, target[1] + Math.sin(from) * .72, .6);
    this.orbit.update();
    this.touch();
  }

  /** Move sideways, without turning, until `position` is well inside the picture and not under the camera picture. */
  include(position) {
    for (let i = 0; i < 12; i++) {
      this.camera.updateMatrixWorld();
      const seen = this.point3.fromArray(position).project(this.camera);
      if (Math.abs(seen.x) < .8 && Math.abs(seen.y) < .75 && !(seen.x < -.2 && seen.y > .2)) break;
      const step = new THREE.Vector3(...position).sub(this.orbit.target).setZ(0).multiplyScalar(.15);
      this.orbit.target.add(step);
      this.camera.position.add(step).addScaledVector(this.camera.position.clone().sub(this.orbit.target).normalize(), .03);
      this.orbit.update();
    }
    this.touch();
  }

  setColors(colors) { this.pieces.forEach((piece, i) => piece.material.color.set(colors[i])); this.touch(); }

  /** Where everything is; `bodies` and `arm` are poses as x, y, z, qw, qx, qy, qz. */
  pose(bodies, arm) {
    for (let i = 0; i < this.pieces.length; i++) if (bodies[i]) setPose(this.pieces[i], bodies[i]);
    if (arm) this.poseArm(arm);
  }

  poseArm(arm) { arm.forEach((link, i) => setPose(this.links[i + 1], link)); this.touch(); }

  /** Between two moments, `u` from 0 to 1. */
  blend(a, b, u) {
    const turn = new THREE.Quaternion();
    const one = (object, p, q) => {
      if (p === q || u <= 0) return setPose(object, p);
      setPose(object, p);
      object.position.set(p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u, p[2] + (q[2] - p[2]) * u);
      object.quaternion.slerp(turn.set(q[4], q[5], q[6], q[3]), u);
    };
    this.pieces.forEach((piece, i) => one(piece, a.bodies[i], b.bodies[i]));
    a.arm.forEach((link, i) => one(this.links[i + 1], link, b.arm[i]));
    this.touch();
  }

  setTold(piece) {
    this.told = piece;
    this.outline.visible = this.toldPin.visible = piece !== null;
    if (piece !== null) this.outline.geometry = this.pieces[piece].geometry;
    this.touch();
  }

  setHover(piece) {
    if (this.hovered === piece) return;
    if (this.pieces[this.hovered]) this.pieces[this.hovered].material.emissive.set(0);
    if (this.pieces[piece]) this.pieces[piece].material.emissive.set(0x3a3a3a);
    this.hovered = piece;
    this.touch();
  }

  setBlocked(pieces) {
    this.robotMaterials?.forEach((material, i) => material.color.set(pieces ? [0xf0a39c, 0x7c2b26][i] : [0xe9e7e1, 0x23262a][i]));
    this.touch();
  }

  /** The target spot, with a see-through copy of the piece as it would lie there. */
  setSpot(spot) {
    this.touch();
    this.ring.visible = this.spotPin.visible = Boolean(spot);
    if (this.ghost) { this.scene.remove(this.ghost); this.ghost.material.dispose(); this.ghost = null; }
    if (!spot) return;
    this.ring.position.set(spot[0], spot[1], TABLE + .0004);
    this.spotPin.position.set(spot[0], spot[1], TABLE);
    if (this.told === null) return;
    const piece = this.pieces[this.told], ghost = this.ghost = new THREE.Mesh(piece.geometry, new THREE.MeshStandardMaterial({color: SPOT, transparent: true, opacity: .38, depthWrite: false, roughness: .5}));
    ghost.quaternion.copy(piece.quaternion);
    const box = new THREE.Box3().setFromObject(ghost, true), middle = box.getCenter(new THREE.Vector3());
    ghost.position.set(spot[0] - middle.x, spot[1] - middle.y, TABLE - box.min.z);
    this.spotPin.position.z = TABLE + box.max.z - box.min.z + .003;
    this.scene.add(ghost);
  }

  /** Arrows at the hand to pull it by, or none. */
  setHandle(position) {
    this.touch();
    if (!position) return this.gizmo.detach();
    if (!this.gizmo.dragging) this.handle.position.fromArray(position);
    this.gizmo.attach(this.handle);
  }
}
