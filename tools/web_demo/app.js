// The page: loads the site's files, runs sim.js in real time, and the controls (keys, places, overlays, sliders).
import loadMujoco from "@mujoco/mujoco";
import * as THREE from "three";
import { DEFAULTS, Sim, loadModel, readBundle } from "./sim.js";
import { LABEL_FONT, createGeoms, createLabel, createView } from "./view.js";
import { LIMB_COLOURS, createOverlays } from "./viz.js";

const element = (id) => document.getElementById(id);
const PANEL = 316; // px the controls panel covers on the right, as in index.html

/** download the site's files, showing how far along they are */
async function download(files) {
  const seen = files.map(() => [0, 0]); // bytes received, expected
  const show = () => {
    const [received, expected] = [0, 1].map((k) => seen.reduce((sum, s) => sum + s[k], 0));
    const percent = Math.min(100, (100 * received) / Math.max(expected, 1));
    element("bar").style.width = `${percent}%`;
    element("percent").textContent = Math.floor(percent);
    element("detail").textContent = `${(received / 1e6).toFixed(1)} / ${(Math.max(expected, received) / 1e6).toFixed(1)} MB`;
  };
  return Promise.all(files.map(async (name, i) => {
    const response = await fetch(name);
    if (!response.ok) throw new Error(`${name}: ${response.status}`);
    seen[i][1] = Number(response.headers.get("content-length")) || 0;
    const chunks = [];
    for (const reader = response.body.getReader(); ; ) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      seen[i][0] += value.length;
      show();
    }
    return new Blob(chunks).arrayBuffer();
  }));
}

// per slider: [option, label, min, max, step, unit]
const SLIDERS = [
  ["friction", "Ground friction", 0.1, 1.5, 0.05, ""],
  ["payload", "Torso payload", 0, 15, 0.5, " kg"],
  ["strength", "Motor strength", 0.4, 1.2, 0.05, " ×"],
  ["delay", "Motor delay", 0, 40, 2.5, " ms"],
  ["noise", "Sensor noise", 0, 2, 0.1, " ×"],
  ["scanNoise", "Scan noise", 0, 0.1, 0.005, " m"],
  ["scanOffset", "Scan offset", -0.1, 0.1, 0.005, " m"],
  ["ballMass", "Ball mass", 0.5, 10, 0.5, " kg"],
  ["ballSpeed", "Ball speed", 5, 18, 0.5, " m/s"],
];
// "randomize" draws from these, narrower than the sliders
const RANDOM = {
  friction: [0.5, 1.25], payload: [0, 5], strength: [0.85, 1.1], delay: [0, 15], noise: [0, 1], scanNoise: [0, 0.03],
  scanOffset: [-0.03, 0.03], ballMass: [2, 7], ballSpeed: [10, 15],
};

function setUpSliders(sim) {
  const inputs = SLIDERS.map(([name, label, min, max, step, unit]) => {
    const row = element("sliders").appendChild(document.createElement("label"));
    row.className = "slider";
    row.innerHTML = `<span>${label}</span><output></output><input type="range" min="${min}" max="${max}" step="${step}">`;
    const input = row.querySelector("input");
    const set = (value) => {
      input.value = value;
      row.querySelector("output").textContent = `${+Number(input.value).toFixed(3)}${unit}`;
      input.style.setProperty("--fill", `${(100 * (input.value - min)) / (max - min)}%`);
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

async function main() {
  const [mujoco, [robot, policies, table]] = await Promise.all([
    loadMujoco(), download(["robot.bin", "policies.bin", "getup_table.bin"]),
  ]);
  element("stage").textContent = "Building the simulation";
  await new Promise((done) => setTimeout(done, 30)); // let that be drawn: compiling the model blocks the page
  const model = loadModel(mujoco, readBundle(robot));
  const sim = new Sim(mujoco, model, readBundle(policies));
  const view = createView(element("view"), () => (document.body.classList.contains("clean") ? 0 : PANEL));
  const draw = createGeoms(mujoco, model, view.scene);
  const ghost = new THREE.MeshStandardMaterial({ color: 0x4f9cff, transparent: true, opacity: 0.22, depthWrite: false });
  const overlay = createOverlays(sim, view.scene, createGeoms(mujoco, model, view.scene, ghost));
  setUpSliders(sim);
  sim.setTable(readBundle(table));
  const choices = [...element("walker").children];
  for (const button of choices) {
    button.onclick = () => {
      sim.walkerChoice = button.dataset.walker;
      choices.forEach((other) => other.classList.toggle("on", other === button));
      button.blur();
    };
  }
  await document.fonts.load(LABEL_FONT).catch(() => {}); // the names are drawn once
  const labels = Object.entries(sim.meta.patches).map(([name, [x, y]]) => createLabel(name, x, y));
  view.scene.add(...labels);

  const go = (place) => {
    sim.reset(place);
    const [x, y, yaw] = sim.meta.places[place];
    view.look(place, x, y, yaw);
    [...element("places").children].forEach((button) => button.classList.toggle("on", button.dataset.place === place));
  };
  const keys = {};
  const hide = () => {
    document.body.classList.toggle("clean");
    view.resize();
  };
  const actions = { b: () => sim.throwBalls(), r: () => go("start"), h: hide };
  Object.keys(sim.meta.places).forEach((place, i) => {
    actions[`digit${i + 1}`] = () => go(place);
    const button = element("places").appendChild(document.createElement("button"));
    button.dataset.place = place;
    button.innerHTML = `${place[0].toUpperCase()}${place.slice(1)}<kbd>${i + 1}</kbd>`;
    button.onclick = () => (go(place), button.blur());
  });
  go("start");
  addEventListener("keydown", (event) => {
    const key = event.code.replace("Key", "").toLowerCase();
    keys[key] = true;
    if (!event.repeat) actions[key]?.();
  });
  addEventListener("keyup", (event) => (keys[event.code.replace("Key", "").toLowerCase()] = false));
  addEventListener("blur", () => Object.keys(keys).forEach((key) => (keys[key] = false)));
  for (const [id, key] of [["balls", "b"], ["reset", "r"], ["toggle", "h"]]) {
    element(id).onclick = (event) => (actions[key](), event.currentTarget.blur());
  }

  const names = { walk: "Flat walker", foothold: "Foothold walker", stairs: "Stairs walker", "get-up": "Getting up", down: "Down · R resets" };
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
    element("contacts").innerHTML = plan.map(({ name, reached }) => {
      const colour = LIMB_COLOURS[name].toString(16).padStart(6, "0");
      return `<li class="${reached ? "reached" : ""}" style="--c: #${colour}">${name.replace("_", " ")}</li>`;
    }).join("");
    // the camera moves with the robot, smoothed
    const [x, y] = sim.data.qpos;
    follow.set(x, y, 0.8 + sim.ground(x, y)).sub(view.controls.target).multiplyScalar(0.08);
    view.controls.target.add(follow);
    view.camera.position.add(follow);
    view.controls.update();
    view.light();
    for (const label of labels) label.visible = view.controls.getDistance() > 8; // the names belong to the overview
    element("status").textContent = names[sim.state === "walk" ? sim.walking : sim.state];
    const speed = Math.hypot(sim.data.qvel[0], sim.data.qvel[1]);
    element("speed").textContent = speed.toFixed(2);
    element("height").textContent = (sim.data.qpos[2] - sim.ground(x, y)).toFixed(2);
    element("telemetry").classList.toggle("alert", sim.state !== "walk");
    view.renderer.render(view.scene, view.camera);
  });
  element("loader").classList.add("done");
  setTimeout(() => element("loader").remove(), 700);
}

main().catch((error) => {
  element("stage").textContent = "Failed to load";
  element("detail").textContent = error.message;
  console.error(error);
});
