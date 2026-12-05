// The page's simulation run headless: walks, and with the private table, is knocked over and gets up.
//   node tools/web_demo/test.mjs <site dir> [getup_table.bin] [--falls 30]      (needs @mujoco/mujoco resolvable)
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const flag = args.indexOf("--falls");
const falls = flag >= 0 ? Number(args.splice(flag, 2)[1]) : 30;
const [site, tablePath] = args;
const require = createRequire(join(process.cwd(), "noop.js"));
const { default: loadMujoco } = await import(pathToFileURL(require.resolve("@mujoco/mujoco")));
const { Sim, readBundle, loadModel } = await import(pathToFileURL(resolve(site, "sim.js")));

const bytes = (path) => new Uint8Array(readFileSync(path)).buffer;
const mujoco = await loadMujoco();
const model = loadModel(mujoco, readBundle(bytes(join(site, "robot.bin"))));
const sim = new Sim(mujoco, model, readBundle(bytes(join(site, "policies.bin"))));

const run = (seconds, keys = {}) => {
  for (let i = 0; i < seconds * 50; i++) sim.step(keys);
};
let failed = false;
const check = (name, ok, detail) => {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${detail}`);
  failed ||= !ok;
};

run(1);
const start = sim.data.qpos[0];
const clock = performance.now();
run(10, { w: true });
const speed = (sim.data.qpos[0] - start) / 10;
check("walks forward", sim.state === "walk" && speed > 0.35, `${speed.toFixed(2)} m/s of 0.6 asked, state ${sim.state}`);
console.log(`     walking runs at ${(10000 / (performance.now() - clock)).toFixed(1)}x real time`);
for (const [key, index, name] of [["a", 1, "steps left"], ["q", 5, "turns left"]]) {
  sim.reset();
  const yaw = () => 2 * Math.atan2(sim.data.qpos[6], sim.data.qpos[3]);
  run(6, { [key]: true });
  const moved = index === 1 ? sim.data.qpos[1] : yaw();
  check(name, sim.state === "walk" && moved > 0.5, `${moved.toFixed(2)} ${index === 1 ? "m" : "rad"} in 6 s`);
}

if (tablePath) {
  sim.setTable(readBundle(bytes(tablePath)));
  let down = 0, up = 0, time = 0;
  const wall = performance.now();
  let simulated = 0;
  for (let trial = 0; trial < falls; trial++) {
    sim.reset();
    run(0.5);
    const angle = (trial / falls) * 2 * Math.PI;
    sim.data.qvel.set([3 * Math.cos(angle), 3 * Math.sin(angle), 0, -3 * Math.sin(angle), 3 * Math.cos(angle), 0], 0);
    let fell = null, t = 0;
    for (; t < 15; t += 0.02) {
      sim.step();
      if (sim.state === "get-up") fell ??= t;
      if (fell !== null && sim.state === "walk") break;
    }
    simulated += t;
    if (fell !== null) {
      down++;
      if (sim.state === "walk") (up++, (time += t - fell));
    }
  }
  check("gets up", down > 0 && up / down > 0.9, `${up} of ${down} falls (${falls} shoves), ${(time / up).toFixed(1)} s on average`);
  console.log(`     falling and getting up runs at ${((simulated * 1000) / (performance.now() - wall)).toFixed(1)}x real time`);
  sim.reset();
  run(1);
  sim.throwBalls();
  let hit = false;
  for (let i = 0; i < 750; i++) (sim.step(), (hit ||= sim.state === "get-up"));
  check("balls", sim.state === "walk", `${hit ? "knocked down and back up" : "stayed up"}`);
}
process.exit(failed ? 1 : 0);
