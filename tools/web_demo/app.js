// The page: draws the MuJoCo model with three.js, runs sim.js in real time; keys, balls, overlays and sliders.
import loadMujoco from "@mujoco/mujoco";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { DEFAULTS, Sim, loadModel, readBundle } from "./sim.js";
import { LIMB_COLOURS, createOverlays } from "./viz.js";

const element = (id) => document.getElementById(id);
const fetchBundle = async (name) => {
  const response = await fetch(name);
  if (!response.ok) throw new Error(`${name}: ${response.status}`);
  return readBundle(await response.arrayBuffer());
};

/** a checkered floor, 0.5 m squares */
function createFloor(size = 200) {
  const canvas = Object.assign(document.createElement("canvas"), { width: 128, height: 128 });
  const paint = canvas.getContext("2d");
  paint.fillStyle = "#7a7c82";
  paint.fillRect(0, 0, 128, 128);
  paint.fillStyle = "#686b72";
  paint.fillRect(0, 0, 64, 64);
  paint.fillRect(64, 64, 64, 64);
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(size, size);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return new THREE.Mesh(new THREE.PlaneGeometry(size, size), new THREE.MeshStandardMaterial({ map: texture }));
}

function createView() {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  document.body.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xbfc7d1);
  const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 200);
  camera.up.set(0, 0, 1); // MuJoCo's up
  camera.position.set(3, -2.6, 1.9);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0, 0.8);
  controls.enablePan = false;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x555560, 1.8));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(3, -4, 6);
  scene.add(sun);
  scene.add(createFloor());
  const resize = () => {
    renderer.setSize(innerWidth, innerHeight);
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
  };
  addEventListener("resize", resize);
  resize();
  return { renderer, scene, camera, controls };
}

/** a three.js mesh per visible MuJoCo geom (the robot, the balls, the terrain; the floor is the view's own). ``look``
 * replaces their materials and leaves only the robot's meshes. Returns draw(data), hidden when data is null. */
function createGeoms(mujoco, model, scene, look = null) {
  const { mjGEOM_MESH: { value: MESH }, mjGEOM_BOX: { value: BOX }, mjGEOM_PLANE: { value: PLANE } } = mujoco.mjtGeom;
  const meshes = new Map(), objects = [];
  const meshGeometry = (m) => {
    if (!meshes.has(m)) {
      const vertex = model.mesh_vertadr[m], face = model.mesh_faceadr[m], count = model.mesh_facenum[m] * 3;
      const positions = new Float32Array(count * 3);
      for (let i = 0; i < count; i++) {
        const v = vertex + model.mesh_face[face * 3 + i];
        positions.set(model.mesh_vert.subarray(3 * v, 3 * v + 3), 3 * i);
      }
      const geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geometry.computeVertexNormals();
      meshes.set(m, geometry);
    }
    return meshes.get(m);
  };
  for (let g = 0; g < model.ngeom; g++) {
    const type = model.geom_type[g], group = model.geom_group[g];
    const shown = look ? group === 1 && type === MESH : group === 1 || (group === 2 && type !== PLANE);
    if (!shown) continue;
    const size = model.geom_size.subarray(3 * g, 3 * g + 3);
    const geometry = type === MESH ? meshGeometry(model.geom_dataid[g])
      : type === BOX ? new THREE.BoxGeometry(2 * size[0], 2 * size[1], 2 * size[2]) : new THREE.SphereGeometry(size[0], 24, 16);
    const material = model.geom_matid[g];
    const [r, gr, b] = material >= 0 ? model.mat_rgba.subarray(4 * material, 4 * material + 3)
      : model.geom_rgba.subarray(4 * g, 4 * g + 3);
    const mesh = new THREE.Mesh(geometry, look ?? new THREE.MeshStandardMaterial({
      color: new THREE.Color().setRGB(r, gr, b, THREE.SRGBColorSpace), roughness: 0.6, metalness: 0.1, side: THREE.DoubleSide, flatShading: true,
    }));
    mesh.matrixAutoUpdate = false;
    scene.add(mesh);
    objects.push([g, mesh]);
  }
  return (data) => {
    for (const [g, mesh] of objects) {
      mesh.visible = !!data;
      if (!data) continue;
      const p = data.geom_xpos, R = data.geom_xmat, i = 9 * g, j = 3 * g;
      mesh.matrix.set(R[i], R[i + 1], R[i + 2], p[j], R[i + 3], R[i + 4], R[i + 5], p[j + 1],
        R[i + 6], R[i + 7], R[i + 8], p[j + 2], 0, 0, 0, 1);
    }
  };
}

// per slider: [option, label, min, max, step, unit]
const SLIDERS = [
  ["friction", "ground friction", 0.1, 1.5, 0.05, ""],
  ["payload", "extra mass on torso", 0, 15, 0.5, " kg"],
  ["strength", "motor strength", 0.4, 1.2, 0.05, " ×"],
  ["delay", "motor delay", 0, 40, 2.5, " ms"],
  ["noise", "sensor noise", 0, 2, 0.1, " ×"],
  ["scanNoise", "height scan noise", 0, 0.1, 0.005, " m"],
  ["scanOffset", "height scan offset", -0.1, 0.1, 0.005, " m"],
  ["ballMass", "ball mass", 0.5, 10, 0.5, " kg"],
  ["ballSpeed", "ball speed", 5, 18, 0.5, " m/s"],
];
// "randomize" draws from these, narrower than the sliders
const RANDOM = {
  friction: [0.5, 1.25], payload: [0, 5], strength: [0.85, 1.1], delay: [0, 15], noise: [0, 1], scanNoise: [0, 0.03],
  scanOffset: [-0.03, 0.03], ballMass: [2, 7], ballSpeed: [10, 15],
};

function setUpSliders(sim) {
  const inputs = SLIDERS.map(([name, label, min, max, step, unit]) => {
    const row = element("sliders").appendChild(document.createElement("label"));
    row.innerHTML = `<span>${label}</span><output></output><input type="range" min="${min}" max="${max}" step="${step}">`;
    const input = row.querySelector("input");
    const set = (value) => {
      input.value = value;
      row.querySelector("output").textContent = `${+Number(input.value).toFixed(3)}${unit}`;
      sim.setOptions({ [name]: Number(input.value) });
    };
    input.oninput = () => set(input.value);
    input.onchange = () => input.blur();
    set(DEFAULTS[name]);
    return [name, set];
  });
  const button = (id, value) => (element(id).onclick = (event) => {
    inputs.forEach(([name, set]) => set(value(name)));
    event.currentTarget.blur();
  });
  button("randomize", (name) => RANDOM[name][0] + Math.random() * (RANDOM[name][1] - RANDOM[name][0]));
  button("defaults", (name) => DEFAULTS[name]);
}

/** the get-up table that ships with the site; a build without it can be given a file instead */
async function setUpTable(sim) {
  const use = (buffer) => {
    try {
      sim.setTable(readBundle(buffer));
      element("getup").hidden = true;
      return true;
    } catch (error) {
      element("tableState").textContent = `Not a get-up table: ${error.message}`;
      return false;
    }
  };
  element("file").onchange = async ({ target }) => {
    const buffer = await target.files[0]?.arrayBuffer();
    if (buffer) use(buffer);
    target.blur();
  };
  try {
    const response = await fetch("getup_table.bin");
    if (response.ok && use(await response.arrayBuffer())) return;
  } catch {
    // no table with this build: ask for one
  }
  element("getup").hidden = false;
}

async function main() {
  const [mujoco, robot, policies] = await Promise.all([loadMujoco(), fetchBundle("robot.bin"), fetchBundle("policies.bin")]);
  const model = loadModel(mujoco, robot);
  const sim = new Sim(mujoco, model, policies);
  const view = createView();
  const draw = createGeoms(mujoco, model, view.scene);
  const ghost = new THREE.MeshStandardMaterial({ color: 0x2979ff, transparent: true, opacity: 0.25, depthWrite: false });
  const overlay = createOverlays(sim, view.scene, createGeoms(mujoco, model, view.scene, ghost));
  setUpSliders(sim);
  element("walker").onchange = ({ target }) => {
    sim.walkerChoice = target.value;
    target.blur();
  };
  await setUpTable(sim);

  const keys = {};
  const actions = { b: () => sim.throwBalls(), r: () => sim.reset() };
  addEventListener("keydown", (event) => {
    const key = event.code.replace("Key", "").toLowerCase();
    keys[key] = true;
    if (!event.repeat) actions[key]?.();
  });
  addEventListener("keyup", (event) => (keys[event.code.replace("Key", "").toLowerCase()] = false));
  addEventListener("blur", () => Object.keys(keys).forEach((key) => (keys[key] = false)));
  for (const [id, key] of [["balls", "b"], ["reset", "r"]]) {
    element(id).onclick = (event) => (actions[key](), event.currentTarget.blur());
  }

  const names = { walk: "walking", foothold: "walking on predicted footholds", "get-up": "getting up", down: "down: press R" };
  const follow = new THREE.Vector3();
  let last = performance.now(), due = 0;
  view.renderer.setAnimationLoop((now) => {
    due += Math.min(now - last, 100) / 1000;
    last = now;
    for (let steps = 0; due >= 0.02; due -= 0.02) {
      sim.step(keys);
      if (++steps === 4) due = 0.02; // a slow machine runs in slow motion rather than falling ever further behind
    }
    draw(sim.data);
    const plan = overlay(Object.fromEntries(["scan", "plan", "ghost"].map((id) => [id, element(id).checked])));
    element("contacts").innerHTML = plan.map(({ name, reached }) =>
      `<span style="--c: #${LIMB_COLOURS[name].toString(16).padStart(6, "0")}">${name.replace("_", " ")}${reached ? " ✓" : ""}</span>`).join("");
    // the camera moves with the robot, smoothed
    follow.set(sim.data.qpos[0], sim.data.qpos[1], 0.8).sub(view.controls.target).multiplyScalar(0.08);
    view.controls.target.add(follow);
    view.camera.position.add(follow);
    view.controls.update();
    element("status").textContent = names[sim.state === "walk" ? sim.walking : sim.state];
    view.renderer.render(view.scene, view.camera);
  });
}

main().catch((error) => {
  element("status").textContent = `failed to load: ${error.message}`;
  console.error(error);
});
