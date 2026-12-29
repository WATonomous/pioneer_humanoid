// The page's simulation run headless: walks, crosses each terrain patch, turns in place, and gets up after being shoved over.
//   node tools/web_demo/test.mjs <site dir>      (from a directory where @mujoco/mujoco is installed)
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [site] = process.argv.slice(2);
const require = createRequire(join(process.cwd(), "noop.js"));
const { default: loadMujoco } = await import(pathToFileURL(require.resolve("@mujoco/mujoco")));
const { DEFAULTS, Sim, readBundle, loadModel } = await import(pathToFileURL(resolve(site, "sim.js")));

const bundle = (path) => readBundle(new Uint8Array(readFileSync(path)).buffer);
const mujoco = await loadMujoco();
const sim = new Sim(mujoco, loadModel(mujoco, bundle(join(site, "robot.bin"))), bundle(join(site, "policies.bin")));
const run = (seconds, keys = {}) => {
  for (let i = 0; i < seconds * 50; i++) sim.step(keys);
};
const check = (name, ok, detail) => {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${detail}`);
  if (!ok) process.exitCode = 1;
};

run(1);
const x = sim.data.qpos[0];
run(8, { w: true });
const speed = (sim.data.qpos[0] - x) / 8;
check("walks", sim.state === "walk" && speed > 0.35, `${speed.toFixed(2)} m/s on the flat lane`);

// across each patch from its place, until ``done``: the walker that takes over there, and how high the base gets
for (const [place, done, top] of [["blocks", (x) => x > 5.6, 0.85], ["steps", (x) => x > 5.2, 0.97], ["stairs", (x) => x < -6.2, 1.8]]) {
  sim.reset(place);
  let highest = 0, scanned = false;
  for (let i = 0; i < 30 * 50 && !done(sim.data.qpos[0]); i++) {
    sim.step({ w: true });
    highest = Math.max(highest, sim.data.qpos[2]);
    scanned ||= sim.scan?.rays.length >= 98;
  }
  check(`crosses the ${place}`, sim.state === "walk" && scanned && done(sim.data.qpos[0]) && highest > top,
    `to x = ${sim.data.qpos[0].toFixed(1)} m, base up to ${highest.toFixed(2)} m, state ${sim.state}`);
}

// turning in place, on the flat and on the blocks
for (const place of ["start", "blocks"]) {
  sim.reset(place);
  if (place === "blocks") sim.data.qpos.set([2.6, 3.2, 0.9]);
  let turned = 0, before = 0;
  for (let i = 0; i < 6 * 50; i++) {
    sim.step({ q: true });
    const yaw = 2 * Math.atan2(sim.data.qpos[6], sim.data.qpos[3]);
    turned += Math.atan2(Math.sin(yaw - before), Math.cos(yaw - before));
    before = yaw;
  }
  check(`turns in place (${place})`, sim.state === "walk" && turned > 1.5, `${turned.toFixed(1)} rad in 6 s`);
}

// the rink keeps its own friction whatever the slider says
sim.setOptions({ friction: 1.5 });
check("ice", sim.ice.length === 1 && Math.abs(sim.model.geom_friction[3 * sim.ice[0]] - 0.1) < 1e-6, "friction 0.1");

// every slider at an end of its range must still simulate
sim.reset();
sim.setOptions({ friction: 0.5, payload: 5, strength: 0.85, delay: 15, noise: 1, scanNoise: 0.03, scanOffset: 0.03 });
run(8, { w: true });
check("randomized", sim.state === "walk" && sim.data.qpos[0] > 2, `x = ${sim.data.qpos[0].toFixed(1)} m after 8 s, state ${sim.state}`);
sim.setOptions(DEFAULTS);

sim.setTable(bundle(join(site, "getup_table.bin")));
const shoves = 30;
let falls = 0, recovered = 0, planned = 0;
for (let i = 0; i < shoves; i++) {
  sim.reset();
  run(0.5);
  const angle = (i / shoves) * 2 * Math.PI;
  sim.data.qvel.set([3 * Math.cos(angle), 3 * Math.sin(angle), 0, -3 * Math.sin(angle), 3 * Math.cos(angle), 0], 0);
  let fell = false;
  for (let t = 0; t < 750 && !(fell && sim.state === "walk"); t++) {
    sim.step();
    fell ||= sim.state === "get-up";
    if (t % 25 === 0 && sim.plan().length && sim.reference()) planned++;
  }
  falls += fell;
  recovered += fell && sim.state === "walk";
}
check("gets up", falls > 0 && recovered / falls > 0.9, `${recovered} of ${falls} falls`);
check("shows its plan", planned > 0, `${planned} samples with contacts and a reference pose`);
