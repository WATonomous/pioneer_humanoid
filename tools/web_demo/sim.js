// The demo's simulation, without any page: MuJoCo (WebAssembly), the walking (flat; foothold-conditioned on blocks
// and on stairs) and get-up policies and the switching between them (as tools/demo/multi_policy.py does in Isaac).
// Used by app.js in the browser and test.mjs in Node.

const DT = 0.02; // one policy step
const PERIOD = 1.0, STANCE = 0.55; // the walkers' gait clock
const RETRIEVE_EVERY = 5, RETRIEVE_SWITCH = 0.8;
// the terrain walkers' height scan: a 33 x 21 grid, 5 cm apart, in the base yaw frame; they see a 7 x 7 patch per foothold
export const SCAN = { nx: 33, ny: 21, step: 0.05, patch: 3 };
// forward speed per walker, and for the foothold ones the extra patch rows behind the heel (as tools/demo/walkers.py)
const WALKERS = { walk: { speed: 0.6 }, foothold: { speed: 0.5, rows: 0 }, stairs: { speed: 0.4, rows: 1 } };
/** the knobs of the page's sliders, at the values the demo was tested with */
export const DEFAULTS = {
  friction: 1, payload: 0, strength: 1, delay: 0, noise: 0, scanNoise: 0, scanOffset: 0, ballMass: 5, ballSpeed: 13,
};
// uniform observation noise at noise = 1
const NOISE = { velocity: 0.1, angular: 0.2, gravity: 0.05, q: 0.01, dq: 1.5 };

/** export.py's write_bundle: {meta, arrays: name -> {data, shape}} */
export function readBundle(buffer) {
  const length = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  const types = { float32: Float32Array, uint8: Uint8Array, int32: Int32Array };
  const arrays = {};
  for (const [name, { dtype, shape, offset }] of Object.entries(header.arrays)) {
    const size = shape.reduce((a, b) => a * b, 1);
    arrays[name] = { data: new types[dtype](buffer, 4 + length + offset, size), shape };
  }
  return { meta: header.meta, arrays };
}

/** the model from robot.bin: the MJCF and its meshes, written to MuJoCo's in-memory file system and compiled */
export function loadModel(mujoco, { arrays }) {
  mujoco.FS.mkdirTree("/robot");
  for (const [name, { data }] of Object.entries(arrays)) mujoco.FS.writeFile(`/robot/${name}`, data);
  return mujoco.MjModel.from_xml_path("/robot/robot.xml");
}

/** an ELU MLP, with the observation normaliser where the policy has one */
function actor(arrays, name) {
  const layers = [];
  for (let i = 0; arrays[`${name}.${i}.weight`]; i++) layers.push([arrays[`${name}.${i}.weight`], arrays[`${name}.${i}.bias`].data]);
  const mean = arrays[`${name}.mean`]?.data, scale = arrays[`${name}.scale`]?.data;
  return (observation) => {
    let x = Float32Array.from(observation, mean ? (v, i) => (v - mean[i]) / scale[i] : (v) => v);
    layers.forEach(([{ data, shape: [rows, columns] }, bias], layer) => {
      const y = new Float32Array(rows);
      for (let r = 0; r < rows; r++) {
        let sum = bias[r];
        for (let c = 0; c < columns; c++) sum += data[r * columns + c] * x[c];
        y[r] = layer < layers.length - 1 && sum < 0 ? Math.expm1(sum) : sum;
      }
      x = y;
    });
    return Array.from(x);
  };
}

/** the foot predictor: two (linear, layer norm, leaky ReLU) layers and a linear one -> two footholds (x, y in the base frame) */
export function footPredictor(arrays, name) {
  const linear = (i, x) => {
    const { data, shape: [rows, columns] } = arrays[`foot.${name}.${i}.weight`];
    return Array.from({ length: rows }, (_, r) => x.reduce((sum, v, c) => sum + data[r * columns + c] * v, arrays[`foot.${name}.${i}.bias`].data[r]));
  };
  return (input) => {
    let x = input.map((v, i) => (v - arrays[`foot.${name}.mean`].data[i]) / arrays[`foot.${name}.scale`].data[i]);
    for (const [i, norm] of [[0, 1], [3, 4]]) {
      x = linear(i, x);
      const mean = x.reduce((a, b) => a + b) / x.length;
      const deviation = Math.sqrt(x.reduce((a, b) => a + (b - mean) ** 2, 0) / x.length + 1e-5);
      x = x.map((v, k) => ((v - mean) / deviation) * arrays[`foot.${name}.${norm}.weight`].data[k] + arrays[`foot.${name}.${norm}.bias`].data[k]);
      x = x.map((v) => (v > 0 ? v : 0.1 * v));
    }
    return linear(6, x);
  };
}

const wrap = (angle) => Math.atan2(Math.sin(angle), Math.cos(angle));
const uniform = (amplitude) => (amplitude ? (2 * Math.random() - 1) * amplitude : 0);
const multiply = ([a, b, c, d], [e, f, g, h]) => [
  a * e - b * f - c * g - d * h, a * f + b * e + c * h - d * g, a * g - b * h + c * e + d * f, a * h + b * g - c * f + d * e,
];

/** world vector -> the frame of a row-major rotation matrix */
const toBody = (R, v) => [0, 1, 2].map((i) => R[i] * v[0] + R[3 + i] * v[1] + R[6 + i] * v[2]);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export class Sim {
  constructor(mujoco, model, policies) {
    this.mujoco = mujoco;
    this.model = model;
    this.data = new mujoco.MjData(model);
    const { meta, arrays } = policies;
    this.meta = meta;
    this.walkers = Object.fromEntries(Object.entries(WALKERS).map(([name, walker]) => [name, {
      ...walker, policy: actor(arrays, name), predict: walker.rows === undefined ? null : footPredictor(arrays, name),
    }]));
    this.walkerChoice = "auto"; // or "walk", "foothold", "stairs"
    this.options = { ...DEFAULTS };
    this.getup = actor(arrays, "getup");
    this.table = null;
    const id = (type, name) => mujoco.mj_name2id(model, type.value, name);
    const joints = meta.joints.map((name) => id(mujoco.mjtObj.mjOBJ_JOINT, name));
    this.qadr = joints.map((j) => model.jnt_qposadr[j]);
    this.vadr = joints.map((j) => model.jnt_dofadr[j]);
    this.act = meta.joints.map((name) => id(mujoco.mjtObj.mjOBJ_ACTUATOR, name));
    this.legs = meta.legs.map((name) => meta.joints.indexOf(name));
    const body = (name) => id(mujoco.mjtObj.mjOBJ_BODY, name);
    this.base = body("base");
    // the bodies the walking model merges into its root: its base velocity is that of their common centre of mass
    this.trunk = ["base", "torso", "neck_link", "head"].map(body).filter((b) => b >= 0);
    this.balls = Array.from({ length: meta.balls }, (_, i) => {
      const joint = model.body_jntadr[body(`ball_${i}`)];
      return { q: model.jnt_qposadr[joint], v: model.jnt_dofadr[joint] };
    });
    const geoms = Array.from({ length: model.ngeom }, (_, g) => g);
    const box = mujoco.mjtGeom.mjGEOM_BOX.value;
    this.ice = geoms.filter((g) => model.geom_priority[g] === 2);
    // the terrain's boxes, axis aligned: [x0, x1, y0, y1, top]
    const boxes = geoms.filter((g) => model.geom_group[g] === 2 && model.geom_type[g] === box);
    const extent = (g) => {
      const [x, y, z] = model.geom_pos.subarray(3 * g, 3 * g + 3), [sx, sy, sz] = model.geom_size.subarray(3 * g, 3 * g + 3);
      return [x - sx, x + sx, y - sy, y + sy, z + sz];
    };
    this.terrain = boxes.map(extent);
    // what the foothold walker is for: neither the rink nor the tall stairs
    const [left, right, low, high] = meta.stairs;
    const apart = ([x0, x1, y0, y1]) => x1 < left || x0 > right || y1 < low || y0 > high;
    this.blocks = boxes.filter((g) => !this.ice.includes(g)).map(extent).filter(apart);
    // per contact group of the get-up planner: the collision boxes of its links
    this.groups = Object.entries(meta.contacts).map(([name, links]) => {
      const bodies = links.map(body);
      return { name, boxes: geoms.filter((g) => model.geom_group[g] === 3 && bodies.includes(model.geom_bodyid[g])) };
    });
    this.torso = body("torso");
    this.ballBodies = Array.from({ length: meta.balls }, (_, i) => body(`ball_${i}`));
    this.torsoMass = model.body_mass[this.torso];
    this.scratch = new mujoco.MjData(model);
    this.ghost = new mujoco.MjData(model);
    this.reset();
  }

  /** the base's heading */
  yaw() {
    return Math.atan2(this.data.xmat[9 * this.base + 3], this.data.xmat[9 * this.base]);
  }

  /** height of the ground at a world point */
  ground(x, y) {
    let top = 0;
    for (const [x0, x1, y0, y1, z] of this.terrain) if (z > top && x >= x0 && x <= x1 && y >= y0 && y <= y1) top = z;
    return top;
  }

  /** change some of DEFAULTS */
  setOptions(changes) {
    Object.assign(this.options, changes);
    const { model, options, meta } = this;
    // MuJoCo takes the larger friction of the two geoms: set every one but the balls' (theirs has priority)
    for (let g = 0; g < model.ngeom; g++) {
      if (!this.ballBodies.includes(model.geom_bodyid[g]) && !this.ice.includes(g)) model.geom_friction[3 * g] = options.friction;
    }
    model.body_mass[this.torso] = this.torsoMass + options.payload;
    for (const b of this.ballBodies) {
      model.body_mass[b] = options.ballMass;
      model.body_inertia.fill(0.4 * options.ballMass * meta.ball_radius ** 2, 3 * b, 3 * b + 3);
    }
    this.mujoco.mj_setConst(model, this.scratch);
  }

  /** the get-up table (getup_table.bin); without it the robot cannot get up */
  setTable({ meta, arrays }) {
    if (meta.joints.join() !== this.meta.joints.join()) throw new Error("the table is for another robot");
    this.table = arrays;
  }

  /** standing at one of the places, the balls put away */
  reset(place = "start") {
    const { data, meta } = this;
    const [x, y, yaw] = meta.places[place];
    this.mujoco.mj_resetData(this.model, data);
    data.qpos.set([x, y, 0.86 + this.ground(x, y), Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)]);
    this.qadr.forEach((a, i) => (data.qpos[a] = meta.default[i]));
    this.mujoco.mj_forward(this.model, data);
    this.command = [0, 0, 0];
    this.walking = "walk";
    this.zoneTime = 0;
    this.queue = [];
    this.startWalking(false);
  }

  startWalking(blend) {
    this.state = "walk";
    this.command = [0, 0, 0];
    this.heading = null;
    this.scan = null;
    this.lastAction = new Array(12).fill(0);
    this.steps = 0;
    this.blend = blend ? 0 : 1;
    this.blendFrom = this.target;
  }

  startGetup() {
    this.state = "get-up";
    this.scan = null;
    this.standing = 0;
    this.history = null;
    this.frame = null;
    this.getupSteps = 0;
    this.lastAction = new Array(this.meta.joints.length).fill(0);
    this.origin = [this.data.qpos[0], this.data.qpos[1]];
  }

  /** what the policies sense, with the sliders' noise on it */
  observe() {
    const { data, options: { noise } } = this;
    const R = Array.from(data.xmat.subarray(9 * this.base, 9 * this.base + 9));
    const noisy = (values, kind) => values.map((v) => v + uniform(noise * NOISE[kind]));
    return {
      R,
      yaw: this.yaw(),
      gravity: noisy(toBody(R, [0, 0, -1]), "gravity"),
      angular: noisy([data.qvel[3], data.qvel[4], data.qvel[5]], "angular"), // a free joint's angular velocity is in the body frame
      q: noisy(this.qadr.map((a) => data.qpos[a]), "q"),
      dq: noisy(this.vadr.map((a) => data.qvel[a]), "dq"),
      noisy,
    };
  }

  /** held keys {w, a, d, q, e} -> the ramped velocity command */
  updateCommand(keys, yaw) {
    const goal = [keys.w ? this.walkers[this.walking].speed : 0, 0.3 * (!!keys.a - !!keys.d), 0.8 * (!!keys.q - !!keys.e)];
    // the terrain walkers were trained steering to a heading and drift without: hold the one they set off on
    const hold = this.walking !== "walk" && (keys.w || keys.a || keys.d) && !keys.q && !keys.e;
    this.heading = hold ? (this.heading ?? yaw) : null;
    if (hold) goal[2] = clamp(wrap(this.heading - yaw), -0.8, 0.8);
    this.command = this.command.map((c, i) => c + clamp(goal[i] - c, -2 * DT, 2 * DT));
  }

  walkTargets(o) {
    const { data, model, meta } = this;
    // centre-of-mass velocity of the trunk: cvel is (angular, linear at the kinematic tree's centre of mass)
    const velocity = [0, 0, 0];
    let mass = 0;
    for (const b of this.trunk) {
      const [wx, wy, wz, vx, vy, vz] = data.cvel.subarray(6 * b, 6 * b + 6);
      const [x, y, z] = [0, 1, 2].map((i) => data.xipos[3 * b + i] - data.subtree_com[3 * model.body_rootid[b] + i]);
      const m = model.body_mass[b];
      [vx + wy * z - wz * y, vy + wz * x - wx * z, vz + wx * y - wy * x].forEach((v, i) => (velocity[i] += m * v));
      mass += m;
    }
    const position = this.legs.map((j) => o.q[j] - meta.default[j]);
    const phase = ((this.steps * DT) % PERIOD) / PERIOD;
    const body = [
      ...o.noisy(toBody(o.R, velocity.map((v) => v / mass)), "velocity"), ...o.angular, ...o.gravity, ...this.command, ...position,
      ...this.legs.map((j) => o.dq[j]),
    ];
    const input = [...body, ...this.lastAction, Math.sin(2 * Math.PI * phase), Math.cos(2 * Math.PI * phase)];
    const walker = this.walkers[this.walking];
    if (walker.predict) input.push(...this.footScan(walker, body, o.yaw));
    else this.scan = null;
    const action = walker.policy(input).map((a) => clamp(a, -10, 10));
    this.lastAction = action;
    this.steps++;
    const target = [...meta.default];
    this.legs.forEach((j, i) => (target[j] += 0.25 * action[i]));
    // arms: swung on the gait clock, elbows a little bent
    const swing = 0.35 * Math.min(Math.abs(this.command[0]) / 0.8, 1) * Math.sin(2 * Math.PI * (phase - STANCE / 2 + 0.25));
    const set = (name, value) => (target[meta.joints.indexOf(name)] = value);
    set("l_shoulder_pitch", -swing);
    set("r_shoulder_pitch", swing);
    set("l_elbow", -0.3);
    set("r_elbow", -0.3);
    return target;
  }

  /** the world position of a point of the base yaw frame */
  fromBase(x, y, yaw) {
    const [bx, by] = this.data.qpos;
    return [bx + Math.cos(yaw) * x - Math.sin(yaw) * y, by + Math.sin(yaw) * x + Math.cos(yaw) * y];
  }

  /** per predicted foothold: its x, y and the heights in the patch of scan rays around it; keeps both for drawing */
  footScan(walker, body, yaw) {
    const { options } = this;
    const predicted = walker.predict(body), z = this.data.qpos[2];
    const scan = { yaw, feet: [], rays: [] }, input = [];
    const cell = (v, count) => clamp(Math.round(v / SCAN.step) + (count - 1) / 2, 0, count - 1);
    const metres = (i, count) => (i - (count - 1) / 2) * SCAN.step;
    for (const foot of [predicted.slice(0, 2), predicted.slice(2)]) {
      const [x, y] = this.fromBase(foot[0], foot[1], yaw);
      scan.feet.push([x, y, this.ground(x, y)]);
      input.push(...foot);
      for (let i = -SCAN.patch - walker.rows; i <= SCAN.patch; i++) {
        for (let j = -SCAN.patch; j <= SCAN.patch; j++) {
          const [px, py] = this.fromBase(
            metres(clamp(cell(foot[0], SCAN.nx) + i, 0, SCAN.nx - 1), SCAN.nx),
            metres(clamp(cell(foot[1], SCAN.ny) + j, 0, SCAN.ny - 1), SCAN.ny), yaw);
          const height = this.ground(px, py) + options.scanOffset + uniform(options.scanNoise);
          scan.rays.push([px, py, height]);
          input.push(z - height - 0.5);
        }
      }
    }
    this.scan = scan;
    return input.map((v) => clamp(v, -1, 1));
  }

  /** while getting up: per planned contact, where the planner wants that limb and the limb's nearest point */
  plan() {
    if (this.state !== "get-up" || this.frame === null) return [];
    const { data, model, table: { target, flag } } = this;
    const yaw = this.yaw();
    return this.groups.flatMap(({ name, boxes }, k) => {
      if (!flag.data[this.frame * this.groups.length + k]) return [];
      const [x, y, z] = target.data.subarray(this.frame * target.shape[1] + 3 * k, this.frame * target.shape[1] + 3 * k + 3);
      const point = [...this.fromBase(x, y, yaw), data.qpos[2] + z];
      let nearest = null, distance = Infinity;
      for (const g of boxes) {
        const R = data.geom_xmat.subarray(9 * g, 9 * g + 9), p = data.geom_xpos.subarray(3 * g, 3 * g + 3);
        const local = toBody(R, point.map((v, i) => v - p[i])).map((v, i) => clamp(v, -model.geom_size[3 * g + i], model.geom_size[3 * g + i]));
        const world = [0, 1, 2].map((i) => p[i] + R[3 * i] * local[0] + R[3 * i + 1] * local[1] + R[3 * i + 2] * local[2]);
        const d = Math.hypot(...world.map((v, i) => v - point[i]));
        if (d < distance) [nearest, distance] = [world, d];
      }
      return [{ name, point, nearest, reached: distance < 0.08 }];
    });
  }

  /** while getting up: the clip pose the planner picked, posed on the robot's spot and heading (an MjData to draw) */
  reference() {
    if (this.state !== "get-up" || this.frame === null) return null;
    const { data, ghost, table: { feature } } = this;
    const row = feature.data.subarray(this.frame * feature.shape[1], (this.frame + 1) * feature.shape[1]);
    const n = this.qadr.length;
    const [gx, gy, gz] = [row[n] / 2, row[n + 1] / 2, row[n + 2] / 2];
    // the tilt that turns the clip's gravity (base frame) down, then the robot's heading
    const w = 1 - gz;
    const length = Math.hypot(w, -gy, gx);
    const tilt = length > 1e-6 ? [w / length, -gy / length, gx / length, 0] : [0, 1, 0, 0];
    const [a, b, c, d] = tilt;
    const turn = this.yaw() - Math.atan2(2 * (a * d + b * c), 1 - 2 * (c * c + d * d));
    ghost.qpos.set(data.qpos);
    ghost.qpos[2] = row[n + 3] / 2 + this.ground(data.qpos[0], data.qpos[1]);
    ghost.qpos.set(multiply([Math.cos(turn / 2), 0, 0, Math.sin(turn / 2)], tilt), 3);
    this.qadr.forEach((adr, i) => (ghost.qpos[adr] = row[i]));
    this.mujoco.mj_forward(this.model, ghost);
    return ghost;
  }

  /** the nearest clip frame to the robot's body state; keeps following the current clip unless another is clearly closer */
  retrieve(o) {
    const { feature, end } = this.table;
    const width = feature.shape[1];
    const [x, y, z] = this.data.qpos.subarray(0, 3);
    const now = Float32Array.from([...o.q, ...o.gravity.map((g) => 2 * g), 2 * (z - this.ground(x, y))]);
    const distance = (frame) => {
      let sum = 0;
      for (let i = 0; i < width; i++) sum += (feature.data[frame * width + i] - now[i]) ** 2;
      return Math.sqrt(sum);
    };
    let best = 0, bestDistance = Infinity;
    for (let f = 0; f < feature.shape[0]; f++) {
      const d = distance(f);
      if (d < bestDistance) [best, bestDistance] = [f, d];
    }
    if (this.frame === null) return best;
    const next = Math.min(this.frame + RETRIEVE_EVERY, end.data[this.frame]);
    return bestDistance < RETRIEVE_SWITCH * distance(next) ? best : next;
  }

  getupTargets(o) {
    const { meta, data } = this;
    const now = [o.angular, o.gravity, o.q.map((q, i) => q - meta.default[i]), o.dq, this.lastAction];
    this.history = this.history ? this.history.map((h, i) => [...h.slice(1), now[i]]) : now.map((v) => Array(5).fill(v));
    if (this.getupSteps++ % RETRIEVE_EVERY === 0) this.frame = this.retrieve(o);
    const { target, flag } = this.table;
    const row = ({ data: values, shape: [, width] }) => Array.from(values.subarray(this.frame * width, (this.frame + 1) * width));
    // the goal: back where it fell, in the base yaw frame
    const { yaw } = o;
    const [dx, dy] = [this.origin[0] - data.qpos[0], this.origin[1] - data.qpos[1]];
    const scale = Math.max(Math.hypot(dx, dy), 0.5);
    const goal = [(Math.cos(yaw) * dx + Math.sin(yaw) * dy) / scale, (-Math.sin(yaw) * dx + Math.cos(yaw) * dy) / scale, 0];
    this.lastAction = this.getup([...this.history.flat(2), ...row(target), ...row(flag), ...goal]);
    return meta.default.map((d, i) => d + 0.25 * this.lastAction[i]);
  }

  /** the walker for the ground around the robot, unless one was chosen; ``keys``: the movement keys held */
  chooseWalker(keys) {
    const [x, y] = this.data.qpos;
    const near = ([x0, x1, y0, y1]) => x > x0 - 0.7 && x < x1 + 0.7 && y > y0 - 0.7 && y < y1 + 0.7;
    let wanted = this.walkerChoice;
    if (wanted === "auto") wanted = near(this.meta.stairs) ? "stairs" : this.blocks.some(near) ? "foothold" : "walk";
    // turning or side stepping without walking on: the foothold walker cannot turn in place, and the stairs walker is for
    // going ahead, so the flat walker does it (on the stairs themselves the stairs walker stays)
    const turning = !!(keys.q || keys.e), sideways = !!(keys.a || keys.d);
    const level = this.ground(x, y) < 0.06;
    const manoeuvre = !keys.w && ((wanted === "foothold" && turning) || (wanted === "stairs" && level && (turning || sideways)));
    if (manoeuvre) wanted = "walk";
    this.zoneTime = wanted === this.walking ? 0 : this.zoneTime + DT;
    if (wanted !== this.walking && (manoeuvre || this.zoneTime > 0.4 || this.walkerChoice !== "auto")) {
      this.walking = wanted;
      this.zoneTime = 0;
      this.lastAction = new Array(12).fill(0);
    }
  }

  /** to the get-up policy when down, back to walking once it has stood for 1 s */
  switchPolicies() {
    const height = this.data.qpos[2] - this.ground(this.data.qpos[0], this.data.qpos[1]);
    const upright = this.data.xmat[9 * this.base + 8];
    if (this.state === "get-up") {
      const still = Math.hypot(this.data.qvel[0], this.data.qvel[1], this.data.qvel[2]) < 0.4;
      this.standing = height > 0.74 && upright > 0.93 && still ? this.standing + DT : 0;
      if (this.standing >= 1) this.startWalking(true);
    } else if (upright < 0.6 || height < 0.5) {
      if (this.table) this.startGetup();
      else this.state = "down";
    }
  }

  /** one 20 ms policy step; ``keys``: the movement keys held */
  step(keys = {}) {
    this.switchPolicies();
    if (this.state === "down" && this.table) this.startGetup();
    const o = this.observe();
    if (this.state === "get-up") {
      this.target = this.getupTargets(o);
    } else if (this.state === "walk") {
      this.chooseWalker(keys);
      this.updateCommand(keys, o.yaw);
      let target = this.walkTargets(o);
      if (this.blend < 1) {
        this.blend = Math.min(1, this.blend + DT / 0.5);
        target = target.map((t, i) => this.blendFrom[i] + this.blend * (t - this.blendFrom[i]));
      }
      this.target = target;
    }
    this.physics();
  }

  /** PD under each motor's torque-speed line, every physics step; limp when down with nothing to get up with */
  physics() {
    const { data, meta, mujoco, model } = this;
    const motors = meta.motors[this.state === "walk" ? "walk" : "getup"];
    const { strength, delay } = this.options;
    const late = Math.round(delay / ((1000 * DT) / meta.substeps));
    for (let s = 0; s < meta.substeps; s++) {
      this.queue.push(this.target);
      while (this.queue.length > late + 1) this.queue.shift();
      const target = this.queue[0];
      motors.forEach(([kp, kd, peak, stall, noload], i) => {
        const q = data.qpos[this.qadr[i]], v = data.qvel[this.vadr[i]];
        const torque = this.state === "down" ? -kd * v : kp * (target[i] - q) - kd * v;
        const high = Math.max(Math.min(stall * (1 - v / noload), peak), 0) * strength;
        const low = Math.min(Math.max(stall * (-1 - v / noload), -peak), 0) * strength;
        data.ctrl[this.act[i]] = clamp(torque, low, high);
      });
      mujoco.mj_step(model, data);
    }
  }

  /** the balls onto the robot's chest, on arcs, from one random direction */
  throwBalls(speed = this.options.ballSpeed) {
    const { data } = this;
    const [x, y, z] = data.qpos.subarray(0, 3);
    const heading = Math.random() * 2 * Math.PI;
    this.balls.forEach(({ q, v }, i) => {
      const angle = heading + (Math.random() - 0.5) * 0.7;
      const start = [x + 4 * Math.cos(angle), y + 4 * Math.sin(angle), z + 0.55 + ((0.15 * i) % 0.9)];
      const velocity = [x - start[0], y - start[1], z + 0.25 - start[2]];
      const flight = Math.hypot(velocity[0], velocity[1]) / speed;
      data.qpos.set([...start, 1, 0, 0, 0], q);
      data.qvel.set([velocity[0] / flight, velocity[1] / flight, velocity[2] / flight + 0.5 * 9.81 * flight, 0, 0, 0], v);
    });
  }
}
