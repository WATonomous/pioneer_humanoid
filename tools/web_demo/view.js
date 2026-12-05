// The 3D scene: floor, lights, camera, the patch names, and three.js meshes that follow the MuJoCo model.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

export const LABEL_FONT = "400 46px 'Inter Variable'";

/** a dark floor with a 1 m grid */
function createFloor(size = 200) {
  const canvas = Object.assign(document.createElement("canvas"), { width: 256, height: 256 });
  const paint = canvas.getContext("2d");
  paint.fillStyle = "#17191d";
  paint.fillRect(0, 0, 256, 256);
  paint.strokeStyle = "#2b2f36";
  paint.lineWidth = 3;
  paint.strokeRect(0, 0, 256, 256);
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(size, size);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(size, size), new THREE.MeshStandardMaterial({ map: texture, roughness: 0.9 }));
  floor.receiveShadow = true;
  return floor;
}

/** the name of a patch, floating over it and always facing the camera */
export function createLabel(text, x, y) {
  const canvas = Object.assign(document.createElement("canvas"), { width: 512, height: 96 });
  const paint = canvas.getContext("2d");
  Object.assign(paint, { fillStyle: "#e8ebf0", font: `${LABEL_FONT}, sans-serif`, textAlign: "center", textBaseline: "middle" });
  paint.letterSpacing = "20px";
  Object.assign(paint, { shadowColor: "#000", shadowBlur: 12 }); // legible over the ice too
  paint.fillText(text.toUpperCase(), 256, 48);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const label = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, opacity: 0.85, depthTest: false, fog: false }));
  label.position.set(x, y, 1.9);
  label.scale.set(1.9, 0.356, 1);
  return label;
}

export function createView(container, covered) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true;
  container.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b0c0f);
  scene.fog = new THREE.Fog(0x0b0c0f, 16, 44);
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.35;
  const camera = new THREE.PerspectiveCamera(40, 1, 0.05, 200);
  camera.up.set(0, 0, 1); // MuJoCo's up
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enablePan = false;
  controls.enableDamping = true;
  controls.maxPolarAngle = 0.49 * Math.PI;
  scene.add(new THREE.HemisphereLight(0xdfe6f2, 0x1b1d22, 1.1));
  const sun = new THREE.DirectionalLight(0xfff4e8, 2.6);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 0.5, far: 30 });
  sun.shadow.bias = -0.0004;
  const rim = new THREE.DirectionalLight(0x8fb4ff, 1.2);
  rim.position.set(-4, 5, 3);
  scene.add(sun, sun.target, rim, createFloor());
  const resize = () => {
    const panel = covered();
    renderer.setSize(innerWidth, innerHeight);
    camera.aspect = innerWidth / innerHeight;
    camera.setViewOffset(innerWidth, innerHeight, panel / 2, 0, innerWidth, innerHeight); // centred in what the panel leaves
  };
  addEventListener("resize", resize);
  resize();
  /** from the start: over the whole field; elsewhere: behind and beside the robot, looking the way it faces */
  const look = (place, x, y, yaw) => {
    const overview = place === "start"; // from the side the tall stairs are not on, so that they hide nothing
    controls.target.set(x, overview ? y + 1.1 : y, 0.4);
    const [back, side, up] = overview ? [3.3, 11.8, 11] : [-3.6, -2.3, 1.9];
    const { x: tx, y: ty } = controls.target;
    camera.position.set(tx + back * Math.cos(yaw) - side * Math.sin(yaw), ty + back * Math.sin(yaw) + side * Math.cos(yaw), 0.4 + up);
    controls.update();
  };
  /** keep the light over what is looked at */
  const light = () => {
    sun.target.position.copy(controls.target);
    sun.position.copy(controls.target).add({ x: 3, y: -4, z: 7 });
  };
  return { renderer, scene, camera, controls, resize, look, light };
}

/** a three.js mesh per visible MuJoCo geom (the robot, the balls, the terrain; the floor is the view's own). ``look``
 * replaces their materials and leaves only the robot's meshes. Returns draw(data), hidden when data is null. */
export function createGeoms(mujoco, model, scene, look = null) {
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
    const ice = model.geom_priority[g] === 2 && group === 2;
    const mesh = new THREE.Mesh(geometry, look ?? new THREE.MeshStandardMaterial({
      color: new THREE.Color().setRGB(r, gr, b, THREE.SRGBColorSpace), roughness: ice ? 0.06 : group === 2 ? 0.75 : 0.42,
      metalness: ice ? 0.35 : group === 2 ? 0.05 : 0.4, side: THREE.DoubleSide, flatShading: true,
    }));
    mesh.castShadow = !look && !ice;
    mesh.receiveShadow = !look;
    if (group === 2) {
      const edge = new THREE.LineBasicMaterial({ color: ice ? 0xe8f7ff : 0x8b93a1, transparent: true, opacity: ice ? 0.9 : 0.28 });
      mesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(geometry), edge));
    }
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
