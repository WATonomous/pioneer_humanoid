// The page: draws the MuJoCo model with three.js, runs sim.js in real time, keys, balls, and the private get-up table.
import loadMujoco from "@mujoco/mujoco";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Sim, loadModel, readBundle } from "./sim.js";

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

/** a three.js mesh per visible MuJoCo geom (meshes and the balls; the floor is the view's own) */
function createGeoms(mujoco, model, scene) {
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
    const type = model.geom_type[g];
    if (model.geom_group[g] !== 1) continue; // collision boxes and the floor
    const geometry = type === mujoco.mjtGeom.mjGEOM_MESH.value ? meshGeometry(model.geom_dataid[g])
      : new THREE.SphereGeometry(model.geom_size[3 * g], 24, 16);
    const material = model.geom_matid[g];
    const [r, gr, b] = material >= 0 ? model.mat_rgba.subarray(4 * material, 4 * material + 3)
      : model.geom_rgba.subarray(4 * g, 4 * g + 3);
    const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
      color: new THREE.Color().setRGB(r, gr, b, THREE.SRGBColorSpace), roughness: 0.6, metalness: 0.1, side: THREE.DoubleSide, flatShading: true,
    }));
    mesh.matrixAutoUpdate = false;
    scene.add(mesh);
    objects.push([g, mesh]);
  }
  return (data) => {
    const p = data.geom_xpos, R = data.geom_xmat;
    for (const [g, mesh] of objects) {
      const i = 9 * g, j = 3 * g;
      mesh.matrix.set(R[i], R[i + 1], R[i + 2], p[j], R[i + 3], R[i + 4], R[i + 5], p[j + 1],
        R[i + 6], R[i + 7], R[i + 8], p[j + 2], 0, 0, 0, 1);
    }
  };
}

/** the get-up table: from a file, kept in this browser's cache storage */
async function setUpTable(sim) {
  const key = "getup-table";
  const store = await globalThis.caches?.open(key);
  const show = (loaded) => {
    element("tableState").textContent = loaded ? "Get-up is on." : "Get-up is off: load the team's getup_table.bin (or drop it on the page).";
    element("file").hidden = loaded;
    element("forget").hidden = !loaded;
  };
  const use = async (buffer, keep) => {
    try {
      sim.setTable(readBundle(buffer));
      if (keep) await store?.put(key, new Response(buffer));
      show(true);
    } catch (error) {
      element("tableState").textContent = `Not a get-up table: ${error.message}`;
    }
  };
  const take = async (file) => file && use(await file.arrayBuffer(), true);
  element("file").onchange = (event) => take(event.target.files[0]);
  element("forget").onclick = async () => {
    await store?.delete(key);
    location.reload();
  };
  addEventListener("dragover", (event) => event.preventDefault());
  addEventListener("drop", (event) => {
    event.preventDefault();
    take(event.dataTransfer.files[0]);
  });
  const saved = await store?.match(key);
  if (saved) await use(await saved.arrayBuffer(), false);
}

async function main() {
  const [mujoco, robot, policies] = await Promise.all([loadMujoco(), fetchBundle("robot.bin"), fetchBundle("policies.bin")]);
  const model = loadModel(mujoco, robot);
  const sim = new Sim(mujoco, model, policies);
  const view = createView();
  const draw = createGeoms(mujoco, model, view.scene);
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

  const names = { walk: "walking", "get-up": "getting up", down: "down: press R, or load the get-up table" };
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
    // the camera moves with the robot, smoothed
    follow.set(sim.data.qpos[0], sim.data.qpos[1], 0.8).sub(view.controls.target).multiplyScalar(0.08);
    view.controls.target.add(follow);
    view.camera.position.add(follow);
    view.controls.update();
    element("status").textContent = names[sim.state];
    view.renderer.render(view.scene, view.camera);
  });
}

main().catch((error) => {
  element("status").textContent = `failed to load: ${error.message}`;
  console.error(error);
});
