// The overlays: the foothold walker's scan and predicted footholds, the get-up planner's contacts and reference pose.
import * as THREE from "three";
import { SCAN } from "./sim.js";

export const LIMB_COLOURS = {
  l_foot: 0x2979ff, r_foot: 0x00b8d4, l_knee: 0x7c4dff, r_knee: 0xd500f9, l_hand: 0xff6d00, r_hand: 0xffab00,
  l_elbow: 0xff1744, r_elbow: 0xf50057, pelvis: 0x00c853, torso: 0x64dd17,
};

/** a pool of identical small spheres */
function points(scene, count, radius, colour, opacity = 1) {
  const material = new THREE.MeshBasicMaterial({ color: colour, transparent: opacity < 1, opacity });
  const mesh = new THREE.InstancedMesh(new THREE.SphereGeometry(radius, 8, 6), material, count);
  mesh.frustumCulled = false;
  scene.add(mesh);
  const matrix = new THREE.Matrix4();
  return (list) => {
    list.forEach(([x, y, z], i) => mesh.setMatrixAt(i, matrix.makeTranslation(x, y, z + 0.006)));
    mesh.count = list.length;
    mesh.instanceMatrix.needsUpdate = true;
  };
}

/** a pool of line segments [from, to, colour] */
function lines(scene, count) {
  const geometry = new THREE.BufferGeometry();
  for (const name of ["position", "color"]) geometry.setAttribute(name, new THREE.BufferAttribute(new Float32Array(count * 6), 3));
  const mesh = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ vertexColors: true, depthTest: false }));
  mesh.frustumCulled = false;
  mesh.renderOrder = 2;
  scene.add(mesh);
  const colour = new THREE.Color();
  return (list) => {
    list.forEach(([from, to, hex], i) => {
      geometry.attributes.position.array.set([...from, ...to], 6 * i);
      colour.set(hex);
      geometry.attributes.color.array.set([...colour.toArray(), ...colour.toArray()], 6 * i);
    });
    geometry.setDrawRange(0, 2 * list.length);
    geometry.attributes.position.needsUpdate = geometry.attributes.color.needsUpdate = true;
  };
}

export function createOverlays(sim, scene, drawGhost) {
  const grid = points(scene, SCAN.nx * SCAN.ny, 0.007, 0xaeb4bf, 0.45);
  const most = 2 * (2 * SCAN.patch + 2) * (2 * SCAN.patch + 1); // the stairs walker's patches have a row more
  const rays = points(scene, most, 0.012, 0x19d3f3);
  const feet = points(scene, 2, 0.045, 0xff7300);
  const beams = lines(scene, most + 2);
  const targets = Object.fromEntries(Object.entries(LIMB_COLOURS).map(([name, colour]) => [name, points(scene, 1, 0.05, colour, 0.85)]));
  const reaches = lines(scene, Object.keys(LIMB_COLOURS).length);

  /** show: {scan, plan, ghost}; returns the planned contacts */
  return (show) => {
    const scan = show.scan ? sim.scan : null;
    const all = [];
    if (scan) {
      for (let i = 0; i < SCAN.nx; i++) {
        for (let j = 0; j < SCAN.ny; j++) {
          const [x, y] = sim.fromBase((i - (SCAN.nx - 1) / 2) * SCAN.step, (j - (SCAN.ny - 1) / 2) * SCAN.step, scan.yaw);
          all.push([x, y, sim.ground(x, y)]);
        }
      }
    }
    grid(all);
    rays(scan?.rays ?? []);
    feet(scan?.feet ?? []);
    // the scan's rays point straight down (every fourth is drawn, from base height), and a stalk on each predicted foothold
    const top = sim.data.qpos[2];
    beams(scan ? [
      ...scan.rays.filter((_, i) => i % 4 === 0).map(([x, y, z]) => [[x, y, top], [x, y, z], 0x2aa7c4]),
      ...scan.feet.map(([x, y, z]) => [[x, y, z], [x, y, z + 0.3], 0xff7300]),
    ] : []);
    const plan = show.plan ? sim.plan() : [];
    // targets are relative to the base, so one can lie under the ground: drawn on it
    const marks = plan.map(({ name, nearest, point: [x, y, z] }) => ({ name, nearest, point: [x, y, Math.max(z, sim.ground(x, y))] }));
    for (const [name, place] of Object.entries(targets)) place(marks.filter((c) => c.name === name).map((c) => c.point));
    reaches(marks.map((c) => [c.nearest, c.point, LIMB_COLOURS[c.name]]));
    drawGhost(show.ghost ? sim.reference() : null);
    return plan;
  };
}
