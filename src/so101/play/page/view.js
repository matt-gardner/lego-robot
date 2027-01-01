// The 3D view: the table, the pieces, the robot, and what the mouse does to them. Lengths are metres, z points up.
import * as THREE from "three";
import {OrbitControls} from "./three/OrbitControls.js";
import {RoomEnvironment} from "./three/RoomEnvironment.js";
import {armAt, cross, drag, into, leanAt, limited, minus, out} from "./arm.js";

const TABLE = -0.003, WIDE = 1.1, TOLD = 0xe02aa8, SPOT = 0x0a9a83, GRIP = 0x1264c4;
const HAND = 4, TWIST = 4, GRIPPER = 5;  // Which link is the hand, and the joints that twist it and move its finger.
const LOWEST = .005, HIGHEST = .42, NEAREST = .07, FARTHEST = .46;  // Metres, for the point between the fingers.

/** The arrays and head of a packed message, see meshes.py. */
export function unpack(buffer) {
  const size = new DataView(buffer).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, size)));
  const kinds = {float32: Float32Array, int16: Int16Array, int8: Int8Array, uint32: Uint32Array};
  for (const [name, {offset, length, kind}] of Object.entries(head.arrays)) head[name] = new kinds[kind](buffer, 4 + size + offset, length);
  return head;
}

const setPose = (object, p) => { object.position.set(p[0], p[1], p[2]); object.quaternion.set(p[4], p[5], p[6], p[3]); };
const middleOf = poses => [0, 1].map(axis => poses.map(pose => pose[axis]).sort((a, b) => a - b)[poses.length >> 1]);

export class View {
  /** `on` holds what to do at: click({piece, point}), hover(piece), and for the arm: arm(), {chain, joints} or null while
   * nothing may be moved, overArm(part), moved(joints, done), put(piece, pose) and stand([x, y, angle] from where the robot
   * is now). A part is "hand", "lift", "base", "turn", "piece" or the number of a joint. */
  constructor(canvas, on) {
    this.canvas = canvas; this.on = on; this.pieces = []; this.told = null; this.ghost = null; this.grabbed = null;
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
    sun.shadow.mapSize.set(4096, 4096);
    Object.assign(sun.shadow.camera, {left: -.85, right: .85, top: .85, bottom: -.85, near: .05, far: 2.4});
    sun.shadow.normalBias = .0006;
    sun.shadow.radius = 4;
    scene.add(sun, sun.target);

    const table = this.table = new THREE.Mesh(new THREE.CircleGeometry(WIDE, 128), new THREE.MeshStandardMaterial({color: 0xf3f1ec, roughness: .85}));
    table.position.z = TABLE;
    table.receiveShadow = true;
    const edge = this.edge = new THREE.Mesh(new THREE.CylinderGeometry(WIDE, WIDE, .018, 128, 1, true), new THREE.MeshStandardMaterial({color: 0xcfc8bb, roughness: .8}));
    edge.rotation.x = Math.PI / 2;
    edge.position.z = TABLE - .009;
    scene.add(table, edge);

    this.pile = new THREE.Group();
    this.robot = new THREE.Group();
    scene.add(this.pile, this.robot);

    this.ring = this.marker(SPOT);
    this.area = new THREE.Group();
    const glass = opacity => new THREE.MeshBasicMaterial({color: SPOT, transparent: true, opacity, depthWrite: false, toneMapped: false});
    this.area.add(new THREE.Mesh(new THREE.CircleGeometry(1, 96), glass(.2)), new THREE.Mesh(new THREE.RingGeometry(.975, 1, 96), glass(.95)));
    this.area.visible = false;
    scene.add(this.area);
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
    this.orbit.maxDistance = 2.6;
    this.orbit.maxPolarAngle = Math.PI * .495;
    this.orbit.update();
    this.orbit.addEventListener("change", () => { if (this.lift?.visible) this.setGrips(true); this.touch(); });

    this.makeGrips();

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
    this.lookUnderMouse();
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
    // Before the camera's own listeners: what takes hold of the arm must not turn the view as well.
    canvas.addEventListener("pointerdown", event => {
      if (event.button !== 0 || this.grabbed || !this.grab(event)) return;
      event.stopImmediatePropagation();
      canvas.setPointerCapture(event.pointerId);
    }, {capture: true});
    canvas.addEventListener("pointermove", event => {
      if (!this.grabbed) return;
      event.stopImmediatePropagation();
      this.pull(event);
    }, {capture: true});
    for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, event => {
      if (!this.grabbed) return;
      event.stopImmediatePropagation();
      const {moved, part, piece, step} = this.grabbed;
      this.grabbed = null;
      this.guide.visible = false;
      this.touch();
      if (part === "piece") {
        const {position: p, quaternion: q} = this.pieces[piece];
        this.on.overArm(null);
        if (moved) this.on.put(piece, [p.x, p.y, p.z, q.w, q.x, q.y, q.z]);
        else if (name === "pointerup") { const found = this.under(event); if (found) this.on.click(found); }
      } else if (part === "base" || part === "turn") { if (step) this.on.stand(step); }
      else if (moved) this.on.moved(this.on.arm().joints, true);
    }, {capture: true});
    addEventListener("keydown", event => {
      const held = this.grabbed, key = event.key.toLowerCase();
      if (held?.part !== "piece" || !held.moved || key !== "r" && key !== "f") return;
      const side = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 0);
      this.turnPiece(held, key === "r" ? this.camera.up : Math.abs(side.x) > Math.abs(side.y) ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0), key === "r" ? Math.PI / 4 : Math.PI / 2);
    });
    canvas.addEventListener("pointerdown", event => { down = event.button === 0 ? [event.clientX, event.clientY] : null; });
    canvas.addEventListener("pointerup", event => {
      if (down && Math.hypot(event.clientX - down[0], event.clientY - down[1]) < 5) {
        const found = this.under(event);
        if (found) this.on.click(found);
      }
      down = null;
    });
    canvas.addEventListener("pointermove", event => { this.over = event.buttons ? null : event; });  // Looked at when the next picture is due: a mouse tells more often than that.
    canvas.addEventListener("pointerleave", () => { this.over = null; if (!this.grabbed) { this.setPart(null); this.on.hover(null); } });
  }

  lookUnderMouse() {
    const event = this.over;
    this.over = null;
    if (!event || this.grabbed) return;
    const part = this.armUnder(event)?.part ?? null;
    this.setPart(part);
    this.on.hover(part === null ? this.under(event) : null);
  }

  // --- taking hold of the arm ---

  /** The ring that twists the hand, the arrow that lifts it, and the line that shows where above the table it is. */
  makeGrips() {
    const paint = more => new THREE.MeshBasicMaterial({color: GRIP, transparent: true, opacity: .85, depthTest: false, depthWrite: false, toneMapped: false, ...more});
    const unseen = new THREE.MeshBasicMaterial({visible: false});
    this.twist = new THREE.Group();
    this.twist.add(new THREE.Mesh(new THREE.TorusGeometry(.052, .0016, 12, 72), paint()), new THREE.Mesh(new THREE.TorusGeometry(.052, .007, 8, 36), unseen));
    this.lift = new THREE.Group();
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(.0018, .0018, .036, 12), paint()), up = new THREE.Mesh(new THREE.ConeGeometry(.0065, .014, 20), paint()), low = up.clone();
    up.position.y = .025; low.position.y = -.025; low.rotation.x = Math.PI;
    this.lift.add(shaft, up, low, new THREE.Mesh(new THREE.CylinderGeometry(.011, .011, .07, 8), unseen));
    this.lift.rotation.x = Math.PI / 2;  // Cylinders lie along y.
    this.twist.userData.part = TWIST; this.lift.userData.part = "lift";
    for (const grip of [this.twist, this.lift]) { grip.visible = false; grip.renderOrder = 9; grip.children.forEach(child => { child.renderOrder = 9; }); }
    this.guide = new THREE.Group();
    this.guide.ring = this.marker(GRIP);
    this.guide.ring.visible = true;
    this.guide.line = new THREE.Mesh(new THREE.CylinderGeometry(.0006, .0006, 1, 6), paint({opacity: .6, depthTest: true}));
    this.guide.line.rotation.x = Math.PI / 2;
    this.guide.add(this.guide.ring, this.guide.line);
    this.guide.visible = false;
    this.scene.add(this.twist, this.lift, this.guide);

    const flat = this.turnPaint = paint({opacity: .55, depthTest: true}), tip = new THREE.Shape([[.185, 0], [.158, .017], [.158, -.017]].map(([x, y]) => new THREE.Vector2(x, y)));
    this.turner = new THREE.Group();
    this.turner.add(new THREE.Mesh(new THREE.RingGeometry(.143, .149, 96), flat), new THREE.Mesh(new THREE.ShapeGeometry(tip), flat), new THREE.Mesh(new THREE.RingGeometry(.132, .16, 48), unseen), new THREE.Mesh(new THREE.CircleGeometry(.024, 16).translate(.17, 0, 0), unseen));
    this.turner.position.z = TABLE + .0006;
    this.turner.visible = false;
    this.robot.add(this.turner);
  }

  /** Put ring, arrow and line where the hand is now. `shown`: whether the ring and the arrow are wanted. */
  setGrips(shown) {
    const told = shown || this.guide.visible ? this.on.arm() : null;
    this.twist.visible = this.lift.visible = Boolean(shown && told);
    if (told) {
      const {pivots, axes, hand} = armAt(told.chain, told.joints);
      this.twist.position.fromArray(pivots[TWIST]);
      this.twist.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(...axes[TWIST]));
      const side = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 0).setZ(0).normalize();
      this.lift.position.fromArray(hand).addScaledVector(side, .07);
      if (this.point3.copy(this.lift.position).project(this.camera).x > .85) this.lift.position.addScaledVector(side, -.14);  // Beside the hand, but inside the picture.
      this.guide.ring.position.set(hand[0], hand[1], TABLE + .0004);
      this.guide.line.position.set(hand[0], hand[1], (hand[2] + TABLE) / 2);
      this.guide.line.scale.y = Math.max(.001, hand[2] - TABLE);
    }
    this.touch();
  }

  aimRay(event) {
    const box = this.canvas.getBoundingClientRect();
    this.ray.setFromCamera(new THREE.Vector2((event.clientX - box.left) / box.width * 2 - 1, 1 - (event.clientY - box.top) / box.height * 2), this.camera);
    return this.ray;
  }

  /** What of the arm the mouse is on, as {part, link, point}; null as well where the arm may not be moved. */
  armUnder(event) {
    if (!this.links || !this.on.arm()) return null;
    const ray = this.aimRay(event), grips = [this.twist, this.lift].filter(grip => grip.visible);
    const grip = ray.intersectObjects(grips, true)[0];
    if (grip) return {part: grip.object.parent.userData.part, link: HAND, point: grip.point.toArray()};
    const hit = ray.intersectObjects([...this.links, ...this.pieces, this.table, ...(this.turner.visible ? [this.turner] : [])], true)[0], link = this.links.indexOf(hit?.object.parent) - 1;
    if (hit?.object.parent === this.turner) return {part: "turn", link: 0, point: hit.point.toArray()};
    if (link < -1 || !hit || hit.object.parent === null || !this.links.includes(hit.object.parent)) return null;
    return {part: link === HAND ? "hand" : link < 0 ? "base" : link, link: Math.max(0, link), point: hit.point.toArray()};
  }

  setPart(part) {
    if (this.part === part) return;
    this.part = part;
    const link = part === null || part === "lift" || part === "turn" ? null : part === "base" ? 0 : part === "hand" || part === TWIST ? HAND + 1 : part + 1;
    this.robotMaterials?.forEach(({material, of}) => material.emissive.set(of === link ? 0x16324f : 0));
    this.turnPaint.opacity = part === "turn" ? 1 : .55;
    this.on.overArm(part);
    this.touch();
  }

  grab(event) {
    if (!this.on.arm()) return false;
    const hit = this.armUnder(event), at = [event.clientX, event.clientY];
    if (!hit) {
      const found = this.under(event);
      if (!found || found.piece === null) return false;
      const {position, quaternion} = this.pieces[found.piece];
      this.grabbed = {part: "piece", ...found, at, moved: false, from: position.clone(), turn: quaternion.clone()};
      return true;
    }
    const {chain, joints} = this.on.arm(), arm = armAt(chain, joints);
    this.setPart(hit.part);
    this.on.hover(null);
    this.grabbed = {...hit, held: into(arm.poses[hit.link], hit.point), at: [event.clientX, event.clientY], moved: false,
      lean: leanAt(chain, joints), before: arm.hand[2], height: arm.hand[2]};
    return true;
  }

  pull(event) {
    const held = this.grabbed, told = this.on.arm();
    if (!told || !held.moved && Math.hypot(event.clientX - held.at[0], event.clientY - held.at[1]) < 3) return;
    if (held.part === "piece") return this.pullPiece(event, held);
    held.moved = true;
    if (held.part === "base" || held.part === "turn") return this.pullBase(event, held);
    const joints = held.part === "hand" || held.part === "lift" ? this.pullHand(event, told, held) : this.pullJoint(event, told, held);
    this.guide.visible = held.part === "hand" || held.part === "lift";
    if (joints) this.on.moved(joints, false);
  }

  /** The piece follows the mouse sideways, always a little above whatever it would fall on. */
  pullPiece(event, held) {
    const met = this.onPlane(event, this.camera.up, held.point);
    if (!met) return;
    if (!held.moved) {
      held.moved = true;
      held.tops = this.pieces.filter((_, i) => i !== held.piece).map(mesh => new THREE.Box3().setFromObject(mesh, true));
      held.box = this.reachOf(held);
      this.setHover(null);
      this.on.overArm("piece");
    }
    held.step = minus(met, held.point);
    this.floatPiece(held);
  }

  turnPiece(held, axis, angle) {
    held.turn.premultiply(new THREE.Quaternion().setFromAxisAngle(axis, angle));
    const middle = held.box.getCenter(new THREE.Vector3());
    held.box = this.reachOf(held);
    held.from.add(middle.sub(held.box.getCenter(new THREE.Vector3())));  // About its middle.
    held.box = this.reachOf(held);
    this.floatPiece(held);
  }

  /** The box round a piece that is held, where it was taken. */
  reachOf({piece, from, turn}) {
    const mesh = this.pieces[piece];
    mesh.position.copy(from);
    mesh.quaternion.copy(turn);
    return new THREE.Box3().setFromObject(mesh, true);
  }

  floatPiece({piece, from, step, box, tops}) {
    const low = [box.min.x + step[0], box.min.y + step[1]], high = [box.max.x + step[0], box.max.y + step[1]];
    let top = TABLE;
    for (const {min, max} of tops) if (min.x < high[0] && max.x > low[0] && min.y < high[1] && max.y > low[1]) top = Math.max(top, max.z);
    this.pieces[piece].position.set(from.x + step[0], from.y + step[1], from.z + top + .01 - box.min.z);
    this.touch();
  }

  /** The robot slides over the table, or turns about its foot; either way the pointer keeps the place it took hold of. */
  pullBase(event, held) {
    const met = this.onPlane(event, this.camera.up, held.point);
    if (!met) return;
    const [dx, dy] = held.part === "base" ? minus(met, held.point) : [0, 0];
    held.step = [dx, dy, held.part === "turn" ? Math.atan2(met[1], met[0]) - Math.atan2(held.point[1], held.point[0]) : 0];
    this.twist.visible = this.lift.visible = false;
    this.robot.position.set(dx, dy, 0);
    this.robot.rotation.z = held.step[2];
    held.tops ??= this.pieces.map(mesh => new THREE.Box3().setFromObject(mesh, true));
    const away = (low, high, at) => Math.max(low - at, at - high, 0);
    this.setBlocked(held.tops.some(({min, max}) => Math.hypot(away(min.x, max.x, dx), away(min.y, max.y, dy)) < .085));  // Red where it cannot stand; the server has the last word.
    this.touch();
  }

  /** The ring round the foot that turns the robot, with an arrow where its front is. */
  setTurner(shown) { this.turner.visible = shown; this.touch(); }

  /** Where the mouse's ray meets the plane through `point`, or null. */
  onPlane(event, normal, point) {
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, new THREE.Vector3(...point));
    return this.aimRay(event).ray.intersectPlane(plane, new THREE.Vector3())?.toArray() ?? null;
  }

  /** The hand stays under the mouse: over the table at its height, or straight up and down with Shift or the arrow. Seen from low down, where the table is a thin line, sideways and up at once. */
  pullHand(event, {chain, joints}, held) {
    const arm = armAt(chain, joints), here = held.part === "lift" ? this.lift.position.toArray() : out(arm.poses[HAND], held.held);
    const facing = this.camera.getWorldDirection(new THREE.Vector3()), upright = facing.clone().setZ(0).normalize();
    if (held.part === "lift") held.off ??= held.point[2] - here[2];
    const lift = held.part === "lift" || event.shiftKey, flat = !lift && Math.abs(facing.z) > .2;
    const met = this.onPlane(event, flat ? new THREE.Vector3(0, 0, 1) : upright, here);
    if (!met) return null;
    const step = minus(met, here);
    if (!flat) held.height = Math.min(HIGHEST, Math.max(LOWEST, arm.hand[2] + step[2] - (held.off ?? 0)));
    let x = arm.hand[0] + (lift ? 0 : step[0]), y = arm.hand[1] + (lift ? 0 : step[1]);
    if (lift) [x, y] = held.over ??= [arm.hand[0], arm.hand[1]];  // Straight up, however the arm bends.
    else held.over = null;
    const far = Math.hypot(x, y), share = Math.min(FARTHEST, Math.max(NEAREST, far)) / Math.max(far, 1e-6);
    return drag(chain, joints, [x * share, y * share, held.height], held.lean, held.before);
  }

  /** Turn one joint until the point that was taken hold of is as near to the mouse as that joint can bring it. */
  pullJoint(event, {chain, joints}, held) {
    const box = this.canvas.getBoundingClientRect(), next = [...joints], i = held.part;
    const seen = point => { const p = this.point3.fromArray(point).project(this.camera); return [(p.x + 1) / 2 * box.width + box.left, (1 - p.y) / 2 * box.height + box.top]; };
    for (let round = 0; round < 8; round++) {
      const arm = armAt(chain, next), point = out(arm.poses[held.link], held.held), way = cross(arm.axes[i], minus(point, arm.pivots[i]));
      const now = seen(point), then = seen(point.map((value, k) => value + way[k] * .001));
      const speed = [(then[0] - now[0]) * 1000, (then[1] - now[1]) * 1000], left = [event.clientX - now[0], event.clientY - now[1]];  // Pixels a radian, and pixels to go.
      const turn = (left[0] * speed[0] + left[1] * speed[1]) / (speed[0] ** 2 + speed[1] ** 2 + 300);
      next[i] += Math.max(-.15, Math.min(.15, turn));
      next[i] = limited(chain, next)[i];
      if (Math.abs(turn) < .001) break;
    }
    return next;
  }

  /** The piece or place on the table under the mouse. The robot hides what is behind it. */
  under(event) {
    const hit = this.aimRay(event).intersectObjects([...this.pieces, this.table, ...(this.links ?? [])], true)[0];
    if (!hit) return null;
    if (hit.object === this.table) return {piece: null, point: hit.point.toArray()};
    return hit.object.userData.piece === undefined ? null : {piece: hit.object.userData.piece, point: hit.point.toArray()};
  }

  setRobot(message) {
    const positions = new THREE.BufferAttribute(message.points, 3), normals = new THREE.BufferAttribute(message.normals, 3, true);
    const paints = [[0xe9e7e1, 0xf0a39c, .5], [0x23262a, 0x7c2b26, .42]];  // Light and dark parts: as they are, and where the arm cannot stand.
    this.links = Array.from({length: 7}, () => new THREE.Group());
    this.robotMaterials = this.links.flatMap((_, of) => paints.map(([color, blocked, roughness]) => ({of, color, blocked, material: new THREE.MeshStandardMaterial({color, roughness})})));
    this.robot.add(...this.links);
    for (const {link, dark: isDark, first, count} of message.groups) {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", positions);
      geometry.setAttribute("normal", normals);
      geometry.setIndex(new THREE.BufferAttribute(message.corners.subarray(first, first + count), 1));
      const mesh = new THREE.Mesh(geometry, this.robotMaterials[2 * link + (isDark ? 1 : 0)].material);
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      this.links[link].add(mesh);
    }
  }

  /** `scene` as the server tells it and the unpacked meshes of its parts. */
  setPile(scene, message) {
    for (const mesh of new Set(this.pieces.map(piece => piece.geometry))) mesh.dispose();
    this.pile.clear();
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
  }

  /** The robot stands at `base` (x, y, angle) on the table. Every number here is told from the robot, so table, light and
   * camera get other ones, and on the screen it is the robot that has moved. */
  setBase(base) {
    const before = this.base ?? [0, 0, 0], turnZ = (p, angle) => p.applyAxisAngle(this.camera.up, angle);
    const place = (p, from) => turnZ(turnZ(p, from[2]).add(new THREE.Vector3(from[0] - base[0], from[1] - base[1], 0)), -base[2]);
    this.robot.position.set(0, 0, 0);
    this.robot.rotation.z = 0;
    this.touch();
    if (before.every((value, i) => value === base[i])) return;
    for (const p of [this.camera.position, this.orbit.target, this.sun.position, this.sun.target.position, this.table.position, this.edge.position]) place(p, before);
    this.base = [...base];
    this.orbit.update();
  }

  /** Look at a new pile from its front, a little from the side so that the arm does not hide it. */
  frame(bodies) {
    const [x, y] = middleOf(bodies), away = Math.hypot(x, y), far = away > .1;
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

  setBlocked(is) {
    this.robotMaterials?.forEach(({material, color, blocked}) => material.color.set(is ? blocked : color));
    this.touch();
  }

  /** The target spot, with a see-through copy of the piece as it would lie there. With a third number, its radius, the target is an area. */
  setSpot(spot) {
    this.touch();
    const wide = spot?.length === 3;
    this.area.visible = wide;
    this.ring.visible = Boolean(spot) && !wide;
    this.spotPin.visible = Boolean(spot);
    if (this.ghost) { this.scene.remove(this.ghost); this.ghost.material.dispose(); this.ghost = null; }
    if (!spot) return;
    if (wide) { this.area.position.set(spot[0], spot[1], TABLE + .0004); this.area.children[0].scale.setScalar(spot[2]); this.area.children[1].scale.setScalar(spot[2]); }
    this.ring.position.set(spot[0], spot[1], TABLE + .0004);
    this.spotPin.position.set(spot[0], spot[1], TABLE);
    if (this.told === null || wide) return;
    const piece = this.pieces[this.told], ghost = this.ghost = new THREE.Mesh(piece.geometry, new THREE.MeshStandardMaterial({color: SPOT, transparent: true, opacity: .38, depthWrite: false, roughness: .5}));
    ghost.quaternion.copy(piece.quaternion);
    const box = new THREE.Box3().setFromObject(ghost, true), middle = box.getCenter(new THREE.Vector3());
    ghost.position.set(spot[0] - middle.x, spot[1] - middle.y, TABLE - box.min.z);
    this.spotPin.position.z = TABLE + box.max.z - box.min.z + .003;
    this.scene.add(ghost);
  }
}
