// The page's simulation run headless: walks and, given the private table, gets up after being shoved over.
//   node tools/web_demo/test.mjs <site dir> [getup_table.bin]      (from a directory where @mujoco/mujoco is installed)
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [site, table] = process.argv.slice(2);
const require = createRequire(join(process.cwd(), "noop.js"));
const { default: loadMujoco } = await import(pathToFileURL(require.resolve("@mujoco/mujoco")));
const { Sim, readBundle, loadModel } = await import(pathToFileURL(resolve(site, "sim.js")));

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
run(10, { w: true });
const speed = (sim.data.qpos[0] - x) / 10;
check("walks", sim.state === "walk" && speed > 0.35, `${speed.toFixed(2)} m/s of 0.6 asked`);

if (table) {
  sim.setTable(bundle(table));
  const shoves = 30;
  let falls = 0, recovered = 0;
  for (let i = 0; i < shoves; i++) {
    sim.reset();
    run(0.5);
    const angle = (i / shoves) * 2 * Math.PI;
    sim.data.qvel.set([3 * Math.cos(angle), 3 * Math.sin(angle), 0, -3 * Math.sin(angle), 3 * Math.cos(angle), 0], 0);
    let fell = false;
    for (let t = 0; t < 750 && !(fell && sim.state === "walk"); t++) {
      sim.step();
      fell ||= sim.state === "get-up";
    }
    falls += fell;
    recovered += fell && sim.state === "walk";
  }
  check("gets up", falls > 0 && recovered / falls > 0.9, `${recovered} of ${falls} falls`);
}
