// The demo's simulation, without any page: MuJoCo (WebAssembly), the flat walking and get-up policies and the switching
// between them (as tools/demo/multi_policy.py does in Isaac). Used by app.js in the browser and test.mjs in Node.

const DT = 0.02; // one policy step
const WALK_SPEED = 0.6, PERIOD = 1.0, STANCE = 0.55; // forward speed; the walker's gait clock
const RETRIEVE_EVERY = 5, RETRIEVE_SWITCH = 0.8;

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
    this.walker = actor(arrays, "walk");
    this.getup = actor(arrays, "getup");
    this.table = null;
    const id = (type, name) => mujoco.mj_name2id(model, type.value, name);
    const joints = meta.joints.map((name) => id(mujoco.mjtObj.mjOBJ_JOINT, name));
    this.qadr = joints.map((j) => model.jnt_qposadr[j]);
    this.vadr = joints.map((j) => model.jnt_dofadr[j]);
    this.range = joints.map((j) => [model.jnt_range[2 * j], model.jnt_range[2 * j + 1]]);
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
    this.reset();
  }

  /** the private get-up table (export.py --table); without it the robot cannot get up */
  setTable({ meta, arrays }) {
    if (meta.joints.join() !== this.meta.joints.join()) throw new Error("the table is for another robot");
    this.table = arrays;
  }

  /** standing at the origin, the balls put away */
  reset() {
    const { data, meta } = this;
    this.mujoco.mj_resetData(this.model, data);
    data.qpos[2] = 0.86;
    this.qadr.forEach((a, i) => (data.qpos[a] = meta.default[i]));
    this.mujoco.mj_forward(this.model, data);
    this.command = [0, 0, 0];
    this.startWalking(false);
  }

  startWalking(blend) {
    this.state = "walk";
    this.command = [0, 0, 0];
    this.lastAction = new Array(12).fill(0);
    this.steps = 0;
    this.blend = blend ? 0 : 1;
    this.blendFrom = this.target;
  }

  startGetup() {
    this.state = "get-up";
    this.standing = 0;
    this.history = null;
    this.frame = null;
    this.getupSteps = 0;
    this.lastAction = new Array(this.meta.joints.length).fill(0);
    this.origin = [this.data.qpos[0], this.data.qpos[1]];
  }

  observe() {
    const { data } = this;
    const R = Array.from(data.xmat.subarray(9 * this.base, 9 * this.base + 9));
    return {
      R,
      gravity: toBody(R, [0, 0, -1]),
      angular: [data.qvel[3], data.qvel[4], data.qvel[5]], // a free joint's angular velocity is in the body frame
      q: this.qadr.map((a) => data.qpos[a]),
      dq: this.vadr.map((a) => data.qvel[a]),
    };
  }

  /** held keys {w, a, d, q, e} -> the ramped velocity command */
  updateCommand(keys) {
    const goal = [keys.w ? WALK_SPEED : 0, 0.3 * (!!keys.a - !!keys.d), 0.8 * (!!keys.q - !!keys.e)];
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
    const action = this.walker([
      ...toBody(o.R, velocity.map((v) => v / mass)), ...o.angular, ...o.gravity, ...this.command, ...position,
      ...this.legs.map((j) => o.dq[j]), ...this.lastAction, Math.sin(2 * Math.PI * phase), Math.cos(2 * Math.PI * phase),
    ]).map((a) => clamp(a, -10, 10));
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

  /** the nearest clip frame to the robot's body state; keeps following the current clip unless another is clearly closer */
  retrieve(o) {
    const { feature, end } = this.table;
    const width = feature.shape[1];
    const now = Float32Array.from([...o.q, ...o.gravity.map((g) => 2 * g), 2 * this.data.qpos[2]]);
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
    const yaw = Math.atan2(o.R[3], o.R[0]);
    const [dx, dy] = [this.origin[0] - data.qpos[0], this.origin[1] - data.qpos[1]];
    const scale = Math.max(Math.hypot(dx, dy), 0.5);
    const goal = [(Math.cos(yaw) * dx + Math.sin(yaw) * dy) / scale, (-Math.sin(yaw) * dx + Math.cos(yaw) * dy) / scale, 0];
    this.lastAction = this.getup([...this.history.flat(2), ...row(target), ...row(flag), ...goal]);
    return meta.default.map((d, i) => d + 0.25 * this.lastAction[i]);
  }

  /** to the get-up policy when down, back to walking once it has stood for 1 s */
  switchPolicies(o) {
    const height = this.data.qpos[2], upright = -o.gravity[2];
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
    let o = this.observe();
    this.switchPolicies(o);
    if (this.state === "down" && this.table) this.startGetup();
    if (this.state === "get-up") {
      this.target = this.getupTargets(o);
    } else if (this.state === "walk") {
      this.updateCommand(keys);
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
    const m = meta.motors, prefix = this.state === "walk" ? "walk_" : "";
    const [kp, kd, peak, stall, noload] = ["kp", "kd", "peak", "stall", "noload"].map((k) => m[prefix + k]);
    for (let s = 0; s < meta.substeps; s++) {
      for (let i = 0; i < this.act.length; i++) {
        const q = data.qpos[this.qadr[i]], v = data.qvel[this.vadr[i]];
        const torque = this.state === "down" ? -kd[i] * v : kp[i] * (this.target[i] - q) - kd[i] * v;
        const high = Math.max(Math.min(stall[i] * (1 - v / noload[i]), peak[i]), 0);
        const low = Math.min(Math.max(stall[i] * (-1 - v / noload[i]), -peak[i]), 0);
        data.ctrl[this.act[i]] = clamp(torque, low, high);
      }
      mujoco.mj_step(model, data);
    }
  }

  /** the balls onto the robot's chest, on arcs, from one random direction */
  throwBalls(speed = 13) {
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
