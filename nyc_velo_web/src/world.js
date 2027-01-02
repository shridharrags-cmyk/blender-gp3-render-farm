// NYC Velo RTX V4 — Image-2 Photoreal Open-World NYC Builder
// 1,520 Real OSM Buildings (Micro-Window Normal-Mapped PBR + Setbacks + Podiums + Cranes)
// + Real Poly Haven 1K PBR Asphalt/Concrete/Brick + Real-Time Water.js & Reflector.js Mirrors
// + Giant Ferris Wheel + Airliners + Sky Searchlights + Marina Yachts + Warm Streetlight Carpet
// + ALL 6 Real Blender 5.0.1 Hero Landmarks (.glb)
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { Water } from 'three/addons/objects/Water.js';
import { Reflector } from 'three/addons/objects/Reflector.js';
import {
  createMicroFacadePBR,
  loadRealPBR,
  createStorefrontAtlas,
  createRoadStripeTexture,
  createCrosswalkTexture,
} from './textures.js';

export function mapRealXZ(rx, rz) {
  const cx = Math.abs(rx) <= 220 ? rx : Math.sign(rx) * (220 + (Math.abs(rx) - 220) * 0.25);
  const cz = Math.abs(rz) <= 220 ? rz : Math.sign(rz) * (220 + (Math.abs(rz) - 220) * 0.16);
  return [cx, cz];
}

export const DISTRICTS = [
  { id: 'times_square', name: 'TIMES SQUARE BOWTIE', x: 0, z: 0, r: 170 },
  { id: 'central_park', name: 'CENTRAL PARK SOUTH', x: 40, z: -320, r: 170 },
  { id: 'midtown', name: 'MIDTOWN · EMPIRE STATE', x: 0, z: 320, r: 180 },
  { id: 'chrysler', name: 'EAST MIDTOWN · CHRYSLER', x: 255, z: 270, r: 140 },
  { id: 'fidi', name: 'FINANCIAL DISTRICT · ONE WTC', x: -165, z: 740, r: 210 },
  { id: 'brooklyn_bridge', name: 'BROOKLYN BRIDGE · EAST RIVER', x: 230, z: 775, r: 240 },
  { id: 'dumbo', name: 'DUMBO · BROOKLYN WATERFRONT', x: 500, z: 810, r: 180 },
  { id: 'liberty', name: 'LIBERTY ISLAND · NY HARBOR', x: -510, z: 1055, r: 170 },
];

export const SHOPS = [
  { id: 'velo_lab', name: 'Broadway Velo Lab', kind: 'bike', x: -46, z: -12, radius: 14, color: '#00f0ff', subtitle: 'Paint · Underglow · Lights' },
  { id: 'espresso_kiosk', name: 'Duffy Espresso Kiosk', kind: 'kiosk', x: 34, z: -36, radius: 13, color: '#ff2e97', subtitle: 'Nitro Boost · Brass Bell' },
  { id: 'harbor_pier', name: 'Liberty Harbor Pier', kind: 'warp', x: -436, z: 1038, radius: 16, color: '#ffb703', subtitle: 'Scenic Warp Beacons' },
];

export const WARP_POINTS = [
  { id: 'times_square', label: 'Times Square', x: 0, z: 28, yaw: 0 },
  { id: 'central_park', label: 'Central Park', x: 20, z: -290, yaw: Math.PI },
  { id: 'empire_state', label: 'Empire State', x: 18, z: 295, yaw: 0 },
  { id: 'one_wtc', label: 'One WTC', x: -115, z: 720, yaw: Math.PI * 0.5 },
  { id: 'brooklyn_bridge', label: 'Brooklyn Bridge', x: 175, z: 765, yaw: -Math.PI * 0.45 },
  { id: 'liberty', label: 'Statue of Liberty', x: -452, z: 1042, yaw: 0.9 },
];

function placeGLBGrounded(loader, url, { x, z, y = 0, rotY = 0, scale = 1, emBoost = 1 }, parent) {
  return new Promise((resolve) => {
    loader.load(url, (gltf) => {
      const root = gltf.scene;
      root.scale.setScalar(scale); root.rotation.y = rotY; root.position.set(x, 0, z);
      root.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(root);
      root.position.y += y - box.min.y;
      root.traverse((o) => {
        if (o.isMesh) {
          o.castShadow = false; o.receiveShadow = true;
          if (o.material && o.material.emissiveIntensity > 0) o.material.emissiveIntensity *= emBoost;
        }
      });
      parent.add(root);
      resolve(root);
    }, undefined, () => resolve(null));
  });
}

function buildFerrisWheel(x, z) {
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  const steelMat = new THREE.MeshStandardMaterial({ color: 0x3b4456, metalness: 0.85, roughness: 0.28 });
  const glowMat = new THREE.MeshBasicMaterial({ color: 0xffe4a0 });
  const rimGlowMat = new THREE.MeshBasicMaterial({ color: 0xfff0c4 });
  const R = 36, hubY = 44;

  // A-frame support legs
  [-1, 1].forEach((s) => {
    [-6.5, 6.5].forEach((w) => {
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.65, 1.05, 50, 8), steelMat);
      leg.position.set(s * 11, 22, w); leg.rotation.z = s * 0.24; g.add(leg);
    });
  });
  const wheel = new THREE.Group();
  wheel.position.set(0, hubY, 0);
  g.add(wheel);

  // Twin glowing rims
  [-3.2, 3.2].forEach((rz) => {
    const rim = new THREE.Mesh(new THREE.TorusGeometry(R, 0.55, 8, 48), rimGlowMat);
    rim.position.z = rz; wheel.add(rim);
    const inner = new THREE.Mesh(new THREE.TorusGeometry(R * 0.72, 0.35, 6, 36), steelMat);
    inner.position.z = rz; wheel.add(inner);
  });
  const hub = new THREE.Mesh(new THREE.CylinderGeometry(2.6, 2.6, 9, 14), rimGlowMat);
  hub.rotation.x = Math.PI / 2; wheel.add(hub);

  const count = 20;
  for (let i = 0; i < count; i++) {
    const a = (i / count) * Math.PI * 2;
    const sp = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.18, R * 2, 4), steelMat);
    sp.rotation.z = a; wheel.add(sp);
    const pod = new THREE.Mesh(new THREE.BoxGeometry(3.8, 3.2, 4.4), glowMat);
    pod.position.set(Math.cos(a) * R, Math.sin(a) * R, 0);
    wheel.add(pod);
  }
  return { group: g, wheel };
}

function buildTowerCrane(x, y, z, rotY = 0) {
  const g = new THREE.Group();
  g.position.set(x, y, z); g.rotation.y = rotY;
  const mat = new THREE.MeshStandardMaterial({ color: 0x3b2c24, roughness: 0.5, metalness: 0.7 });
  const mast = new THREE.Mesh(new THREE.BoxGeometry(2.2, 38, 2.2), mat);
  mast.position.y = 19; g.add(mast);
  const jib = new THREE.Mesh(new THREE.BoxGeometry(48, 1.8, 1.8), mat);
  jib.position.set(14, 38, 0); g.add(jib);
  const cab = new THREE.Mesh(new THREE.BoxGeometry(3.4, 3.2, 3.4), new THREE.MeshBasicMaterial({ color: 0xffd288 }));
  cab.position.set(0, 36.5, 0); g.add(cab);
  const warn = new THREE.Mesh(new THREE.SphereGeometry(0.95, 6, 4), new THREE.MeshBasicMaterial({ color: 0xff2244 }));
  warn.position.set(37, 39.5, 0); g.add(warn);
  return g;
}

function buildAirliner() {
  const g = new THREE.Group();
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 1.3, 18, 8), new THREE.MeshBasicMaterial({ color: 0x161924 }));
  body.rotation.x = Math.PI / 2; g.add(body);
  const wings = new THREE.Mesh(new THREE.BoxGeometry(24, 0.35, 3.2), new THREE.MeshBasicMaterial({ color: 0x121520 }));
  wings.position.set(0, 0, -1); g.add(wings);
  const tail = new THREE.Mesh(new THREE.BoxGeometry(0.4, 4.2, 3.2), new THREE.MeshBasicMaterial({ color: 0x121520 }));
  tail.position.set(0, 2.0, 7.2); g.add(tail);
  const strobe = new THREE.Mesh(new THREE.SphereGeometry(0.75, 6, 4), new THREE.MeshBasicMaterial({ color: 0xffffff }));
  strobe.position.set(0, 4.1, 7.2); g.add(strobe);
  const navL = new THREE.Mesh(new THREE.SphereGeometry(0.65, 6, 4), new THREE.MeshBasicMaterial({ color: 0xff2233 }));
  navL.position.set(-12, 0.1, -1); g.add(navL);
  const navR = new THREE.Mesh(new THREE.SphereGeometry(0.65, 6, 4), new THREE.MeshBasicMaterial({ color: 0x22ff88 }));
  navR.position.set(12, 0.1, -1); g.add(navR);
  return { group: g, strobe };
}

function buildSearchlight(x, z, color, phase = 0) {
  const geo = new THREE.ConeGeometry(28, 560, 18, 1, true);
  geo.translate(0, 280, 0);
  const mat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
    uniforms: { uColor: { value: new THREE.Color(color) }, uOpacity: { value: 0.24 } },
    vertexShader: `varying vec2 vUv; varying vec3 vN; varying vec3 vV; void main(){ vUv=uv; vec4 mv=modelViewMatrix*vec4(position,1.0); vV=-mv.xyz; vN=normalize(normalMatrix*normal); gl_Position=projectionMatrix*mv; }`,
    fragmentShader: `uniform vec3 uColor; uniform float uOpacity; varying vec2 vUv; varying vec3 vN; varying vec3 vV; void main(){ float fade = pow(1.0 - vUv.y, 1.4) * smoothstep(0.0, 0.06, vUv.y); float fres = pow(abs(dot(normalize(vN), normalize(vV))), 1.8); gl_FragColor = vec4(uColor, fade * fres * uOpacity); }`,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.set(x, 2, z); mesh.frustumCulled = false;
  return { mesh, mat, phase };
}

export async function buildNYCWorld(scene, mood, onProgress) {
  onProgress?.('Loading HD OpenStreetMap NYC footprint dataset…');
  let gis = { buildings: [] };
  try {
    const r = await fetch('assets/nyc_gis_hd.json');
    if (r.ok) gis = await r.json();
    else { const r2 = await fetch('assets/nyc_gis_data.json'); if (r2.ok) gis = await r2.json(); }
  } catch {}

  const world = {
    colliders: [], lodGroups: [], stars: [], billboardMats: [], neonMats: [],
    windowEmissiveMats: [], water: null, asphaltMat: null, beaconMat: null,
    ferrisWheel: null, searchlights: [], planes: [],
    heroLoaded: 0,
    gisStats: { realBuildings: gis.buildings?.length || 0, realRoads: 858 },
    shops: SHOPS, warpPoints: WARP_POINTS, districts: DISTRICTS, minimapRoads: [],
  };

  // --- High-Res Micro-Window Normal-Mapped PBR Facade Atlases (Image-2 Realism!) ---
  const fObs = createMicroFacadePBR('obsidian', 101);
  const fStl = createMicroFacadePBR('steel', 202);
  const fChp = createMicroFacadePBR('champagne', 303);
  const fCol = createMicroFacadePBR('cool', 404);
  const fBrk = createMicroFacadePBR('terracotta', 505);
  const storeAtlas = createStorefrontAtlas();
  const realAsphalt = loadRealPBR(36, 36, 'asphalt');
  const realConcrete = loadRealPBR(22, 22, 'concrete');
  const roadAveTex = createRoadStripeTexture('avenue');
  const roadBridgeTex = createRoadStripeTexture('bridge');
  const roadCauseTex = createRoadStripeTexture('causeway');
  const crosswalkTex = createCrosswalkTexture();

  const mkTowerMat = (set, tint, rough, metal, emMult = 1.0) => {
    const m = new THREE.MeshStandardMaterial({
      color: tint, map: set.map, normalMap: set.normalMap, normalScale: new THREE.Vector2(0.85, 0.85),
      roughnessMap: set.roughnessMap, roughness: rough, metalness: metal,
      emissive: new THREE.Color('#ffdfa8'), emissiveMap: set.emissiveMap,
      emissiveIntensity: mood.windowEmissive * emMult,
    });
    world.windowEmissiveMats.push({ mat: m, mult: emMult });
    return m;
  };
  const matObs = mkTowerMat(fObs, '#bccae0', 0.28, 0.72, 1.15);
  const matStl = mkTowerMat(fStl, '#c8d6e8', 0.24, 0.82, 1.05);
  const matChp = mkTowerMat(fChp, '#d9c6b0', 0.42, 0.48, 0.98);
  const matCol = mkTowerMat(fCol, '#a4c4ea', 0.22, 0.78, 1.12);
  const matStore = new THREE.MeshStandardMaterial({
    map: storeAtlas.map, emissive: new THREE.Color('#ffdfaa'), emissiveMap: storeAtlas.emissiveMap,
    emissiveIntensity: 1.45, roughness: 0.28, metalness: 0.35,
  });
  const matBrickWall = mkTowerMat(fBrk, '#c7a498', 0.68, 0.14, 1.05); // Lit warm SoHo cast-iron/brick windows!
  const matConcrete = new THREE.MeshStandardMaterial({
    map: realConcrete.map, normalMap: realConcrete.normalMap, normalScale: new THREE.Vector2(0.7, 0.7),
    roughness: 0.78, metalness: 0.06, color: '#8f929c',
  });

  const addCollider = (cx, cz, hw, hd) => world.colliders.push({ minX: cx - hw, maxX: cx + hw, minZ: cz - hd, maxZ: cz + hd });

  // --- REAL-TIME PLANAR MIRROR HARBOR WATER (Three.js Water.js reflecting sky + skyline!) ---
  const waterNormals = new THREE.TextureLoader().load('assets/pbr/water_nor.jpg', (t) => {
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
  });
  const water = new Water(new THREE.PlaneGeometry(5800, 5800), {
    textureWidth: 512,
    textureHeight: 512,
    waterNormals,
    sunDirection: new THREE.Vector3(...mood.sunPos).normalize(),
    sunColor: new THREE.Color(mood.waterSunTint),
    waterColor: new THREE.Color(mood.waterDeep),
    distortionScale: 2.8,
    fog: true,
  });
  water.rotation.x = -Math.PI / 2;
  water.position.y = -2.2;
  world.water = water;
  scene.add(water);

  // --- Real Poly Haven CC0 Asphalt Manhattan Deck ---
  const asphaltMat = new THREE.MeshStandardMaterial({
    color: 0x3b404d, map: realAsphalt.map, normalMap: realAsphalt.normalMap, normalScale: new THREE.Vector2(0.85, 0.85),
    roughnessMap: realAsphalt.roughnessMap, roughness: mood.asphaltRoughness, metalness: 0.24,
  });
  world.asphaltMat = asphaltMat;

  const manShape = new THREE.Shape();
  manShape.moveTo(-290, -520); manShape.lineTo(350, -520); manShape.lineTo(340, 260);
  manShape.lineTo(240, 620); manShape.lineTo(80, 845); manShape.lineTo(-140, 915);
  manShape.lineTo(-275, 790); manShape.lineTo(-300, 320); manShape.closePath();
  const manGeo = new THREE.ExtrudeGeometry(manShape, { depth: 2.2, bevelEnabled: false });
  manGeo.rotateX(Math.PI / 2);
  const manhattan = new THREE.Mesh(manGeo, asphaltMat);
  manhattan.receiveShadow = true;
  scene.add(manhattan);

  // Brooklyn / DUMBO waterfront landmass
  const brooklynLand = new THREE.Mesh(new THREE.BoxGeometry(620, 2.2, 860), matConcrete);
  brooklynLand.position.set(680, -1.1, 795); brooklynLand.receiveShadow = true;
  scene.add(brooklynLand);

  // Central Park South
  const grassMat = new THREE.MeshStandardMaterial({ color: 0x1b3f2b, roughness: 0.94 });
  const parkGround = new THREE.Mesh(new THREE.BoxGeometry(440, 0.35, 290), grassMat);
  parkGround.position.set(35, 0.06, -370); parkGround.receiveShadow = true; scene.add(parkGround);

  // --- Balanced wet asphalt reflector (shows asphalt grain + stripes + vivid upside-down neon!) ---
  const wetMirror = new Reflector(new THREE.PlaneGeometry(46, 118), {
    clipBias: 0.004,
    textureWidth: 512,
    textureHeight: 512,
    color: 0x3b4458,
  });
  wetMirror.rotation.x = -Math.PI / 2;
  wetMirror.position.set(0, 0.035, -2);
  wetMirror.material.transparent = true;
  wetMirror.material.opacity = 0.22;
  scene.add(wetMirror);

  // --- Rideable Main Boulevards + Raised Granite Sidewalks/Curbs ---
  const addRoad = (x1, z1, x2, z2, width, tex, y = 0.07) => {
    const len = Math.hypot(x2 - x1, z2 - z1);
    const mat = new THREE.MeshStandardMaterial({ map: tex.clone(), transparent: tex === roadAveTex, roughness: 0.38, metalness: 0.18, depthWrite: false });
    mat.map.needsUpdate = true; mat.map.repeat.set(1, Math.max(1, len / 18));
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, len), mat);
    mesh.rotation.x = -Math.PI / 2; mesh.rotation.z = -Math.atan2(x2 - x1, z2 - z1);
    mesh.position.set((x1 + x2) / 2, y, (z1 + z2) / 2); mesh.receiveShadow = true;
    scene.add(mesh);
    world.minimapRoads.push([x1, z1, x2, z2, width]);
  };
  addRoad(0, -490, 0, 340, 26, roadAveTex);
  addRoad(0, 340, -140, 740, 24, roadAveTex);
  addRoad(-140, 740, -160, 880, 24, roadAveTex);
  addRoad(-240, 0, 240, 0, 22, roadAveTex);
  addRoad(-200, 300, 280, 300, 20, roadAveTex);
  addRoad(-210, -230, 250, -230, 20, roadAveTex);
  addRoad(-255, -450, -255, 810, 18, roadAveTex);
  addRoad(250, -460, 250, 320, 18, roadAveTex);
  addRoad(-150, 740, 95, 755, 22, roadAveTex);
  addRoad(-160, 875, -432, 1024, 16, roadCauseTex, 0.32);

  // Raised concrete sidewalks flanking Broadway / Times Square
  [-19, 19].forEach((sx) => {
    const sw = new THREE.Mesh(new THREE.BoxGeometry(10, 0.32, 680), matConcrete);
    sw.position.set(sx, 0.16, -20); sw.receiveShadow = true; scene.add(sw);
  });

  // 42nd St zebra crosswalks
  const cwMat = new THREE.MeshBasicMaterial({ map: crosswalkTex, transparent: true, opacity: 0.88, depthWrite: false });
  [[0, 14, 0], [0, -14, 0], [16, 0, Math.PI / 2], [-16, 0, Math.PI / 2]].forEach(([x, z, rot]) => {
    const cw = new THREE.Mesh(new THREE.PlaneGeometry(24, 4.2), cwMat);
    cw.rotation.x = -Math.PI / 2; cw.rotation.z = rot; cw.position.set(x, 0.085, z); scene.add(cw);
  });

  // Overhead NYC traffic signal gantries
  const darkSteel = new THREE.MeshStandardMaterial({ color: 0x181e28, metalness: 0.82, roughness: 0.34 });
  const redSig = new THREE.MeshBasicMaterial({ color: 0xff2244 });
  const grnSig = new THREE.MeshBasicMaterial({ color: 0x22ff99 });
  [-16, 18, 120, 290].forEach((gz, gi) => {
    const g = new THREE.Group(); g.position.set(0, 0, gz);
    [-14, 14].forEach((px) => { const p = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.28, 7.6, 8), darkSteel); p.position.set(px, 3.8, 0); g.add(p); });
    const bar = new THREE.Mesh(new THREE.BoxGeometry(28.6, 0.45, 0.45), darkSteel); bar.position.set(0, 7.4, 0); g.add(bar);
    [-6, 6].forEach((lx) => {
      const box = new THREE.Mesh(new THREE.BoxGeometry(0.65, 1.8, 0.6), darkSteel); box.position.set(lx, 6.7, 0); g.add(box);
      const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.24, 6, 4), gi % 2 === 0 ? grnSig : redSig); lamp.position.set(lx, 6.4, 0.32); g.add(lamp);
    });
    scene.add(g);
  });

  // Liberty Harbor Causeway + Marina Piers
  const causeLen = Math.hypot(-432 - -160, 1024 - 875) - 18;
  const causeGroup = new THREE.Group();
  causeGroup.position.set((-160 - 432) / 2, 0.08, (875 + 1024) / 2);
  causeGroup.rotation.y = Math.atan2(-432 - -160, 1024 - 875);
  const deckBase = new THREE.Mesh(new THREE.BoxGeometry(17.5, 1.4, causeLen), matConcrete);
  deckBase.position.y = -0.58; causeGroup.add(deckBase);
  const railMat = new THREE.MeshStandardMaterial({ color: 0xffe4a0, emissive: 0xffb347, emissiveIntensity: 1.45, roughness: 0.25 });
  [-8.1, 8.1].forEach((rx) => {
    const rail = new THREE.Mesh(new THREE.BoxGeometry(0.35, 0.28, causeLen), railMat);
    rail.position.set(rx, 0.92, 0); causeGroup.add(rail);
  });
  scene.add(causeGroup);

  // Liberty Island
  const libGroup = new THREE.Group(); libGroup.position.set(-510, 0, 1055);
  const libLand = new THREE.Mesh(new THREE.CylinderGeometry(94, 102, 2.8, 32), grassMat);
  libLand.position.y = -1.2; libGroup.add(libLand);
  const libPlaza = new THREE.Mesh(new THREE.CylinderGeometry(66, 66, 0.42, 32), matConcrete);
  libPlaza.position.y = 0.06; libGroup.add(libPlaza);
  scene.add(libGroup);

  // Marina piers neatly tucked along Hudson waterfront (zero overlap with Liberty Causeway!)
  const boatHull = new THREE.MeshStandardMaterial({ color: 0xdfe6ee, roughness: 0.25, metalness: 0.35 });
  const boatGlow = new THREE.MeshBasicMaterial({ color: 0xffe8b0 });
  for (let p = 0; p < 3; p++) {
    const pz = 685 + p * 62;
    const pier = new THREE.Mesh(new THREE.BoxGeometry(88, 1.2, 7.5), matConcrete);
    pier.position.set(-308, -0.6, pz); scene.add(pier);
    for (let b = 0; b < 4; b++) {
      const boat = new THREE.Mesh(new THREE.BoxGeometry(10.5, 2.4, 4.2), boatHull);
      boat.position.set(-278 - b * 19, -0.5, pz + (b % 2 === 0 ? 7.5 : -7.5)); scene.add(boat);
      const cabin = new THREE.Mesh(new THREE.BoxGeometry(4.2, 1.5, 2.8), boatGlow);
      cabin.position.set(-278 - b * 19, 1.1, pz + (b % 2 === 0 ? 7.5 : -7.5)); scene.add(cabin);
    }
  }

  // =========================================================================
  // ALL 6 REAL BLENDER 5.0.1 HERO LANDMARKS (.glb)
  // =========================================================================
  onProgress?.('Loading 6 real Blender 5.0.1 hero landmarks…');
  const gltfLoader = new GLTFLoader();
  const heroGroup = new THREE.Group(); scene.add(heroGroup);
  const heroJobs = [
    placeGLBGrounded(gltfLoader, 'assets/models/times_square_hero.glb', { x: 0, z: 112, rotY: Math.PI, scale: 1.05, emBoost: 1.1 }, heroGroup),
    placeGLBGrounded(gltfLoader, 'assets/models/statue_of_liberty.glb', { x: -510, z: 1055, rotY: Math.PI * 0.28, scale: 1.5, emBoost: 1.1 }, heroGroup),
    placeGLBGrounded(gltfLoader, 'assets/models/empire_state.glb', { x: -52, z: 342, scale: 2.55, emBoost: 1.15 }, heroGroup),
    placeGLBGrounded(gltfLoader, 'assets/models/one_wtc.glb', { x: -195, z: 725, rotY: Math.PI / 8, scale: 2.65, emBoost: 1.15 }, heroGroup),
    placeGLBGrounded(gltfLoader, 'assets/models/chrysler.glb', { x: 255, z: 270, scale: 2.55, emBoost: 1.15 }, heroGroup),
    placeGLBGrounded(gltfLoader, 'assets/models/brooklyn_bridge.glb', { x: 262, z: 785, y: -2.2, rotY: Math.atan2(430 - 95, 815 - 755) + Math.PI / 2, scale: 2.85 }, heroGroup),
  ];
  addCollider(0, 112, 22, 18); addCollider(-510, 1055, 29, 29);
  addCollider(-52, 342, 32, 22); addCollider(-195, 725, 24, 24); addCollider(255, 270, 22, 22);

  // Torch glow
  const torchGlow = new THREE.PointLight(0xffb740, 110, 220, 1.3);
  torchGlow.position.set(-496, 94, 1044); scene.add(torchGlow);

  // =========================================================================
  // TIMES SQUARE OLED BILLBOARDS, STOREFRONTS & TKTS STEPS
  // =========================================================================
  const tsGroup = new THREE.Group();
  const texLoader = new THREE.TextureLoader();
  const bbFiles = [
    'assets/billboards/ts_billboard_fashion.png',
    'assets/billboards/ts_billboard_ocean.png',
    'assets/billboards/ts_billboard_velo.png',
    'assets/billboards/ts_billboard_sunset.png',
  ];
  const makeBBMat = (idx) => {
    const tex = texLoader.load(bbFiles[idx], (t) => { t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; });
    tex.colorSpace = THREE.SRGBColorSpace;
    const m = new THREE.MeshStandardMaterial({
      map: tex, emissive: new THREE.Color('#ffffff'), emissiveMap: tex,
      emissiveIntensity: mood.billboardBoost, roughness: 0.16, metalness: 0.1,
    });
    world.billboardMats.push({ idx, mat: m, mult: 1.0 });
    return m;
  };

  // TKTS Duffy Square red stepped glass staircase
  const tktsGroup = new THREE.Group(); tktsGroup.position.set(0, 0, -70);
  const tktsRedMat = new THREE.MeshPhysicalMaterial({ color: 0xdd1842, emissive: 0xff0d3c, emissiveIntensity: mood.neonEmissive * 0.9, roughness: 0.12, metalness: 0.18, clearcoat: 1.0 });
  world.neonMats.push({ mat: tktsRedMat, mult: 0.9 });
  for (let i = 0; i < 18; i++) {
    const w = 15 + (i / 18) * 11;
    const s = new THREE.Mesh(new THREE.BoxGeometry(w, 0.38, 1.15), tktsRedMat);
    s.position.set(0, 0.2 + i * 0.38, 11 - i * 1.1); tktsGroup.add(s);
    const r = new THREE.Mesh(new THREE.BoxGeometry(w + 0.12, 0.08, 1.24), darkSteel);
    r.position.set(0, 0.39 + i * 0.38, 11 - i * 1.1); tktsGroup.add(r);
  }
  const tktsCore = new THREE.Mesh(new THREE.BoxGeometry(26, 6.8, 6.5), darkSteel);
  tktsCore.position.set(0, 3.4, -10.5); tktsGroup.add(tktsCore);
  tsGroup.add(tktsGroup); addCollider(0, -74, 14, 14);

  // Flanking Times Square skyscraper walls (micro-window PBR + glowing ground storefronts + OLEDs!)
  const flankSpecs = [
    { x: -46, z: 24, w: 30, h: 142, d: 34, side: 1, bb: 0 },
    { x: -48, z: -26, w: 32, h: 165, d: 36, side: 1, bb: 1 },
    { x: -46, z: -76, w: 30, h: 132, d: 32, side: 1, bb: 2 },
    { x: 46, z: 24, w: 30, h: 152, d: 34, side: -1, bb: 3 },
    { x: 48, z: -26, w: 32, h: 148, d: 36, side: -1, bb: 0 },
    { x: 46, z: -76, w: 30, h: 168, d: 32, side: -1, bb: 1 },
  ];
  flankSpecs.forEach((f, idx) => {
    const tower = new THREE.Mesh(new THREE.BoxGeometry(f.w, f.h, f.d), idx % 2 === 0 ? matObs : matCol);
    tower.position.set(f.x, f.h / 2, f.z); tsGroup.add(tower);
    // Warm retail storefront arcade at street level!
    const shop = new THREE.Mesh(new THREE.BoxGeometry(f.w + 0.5, 7.2, f.d + 0.5), matStore);
    shop.position.set(f.x, 3.6, f.z); tsGroup.add(shop);
    // Setback mechanical crown
    const crown = new THREE.Mesh(new THREE.BoxGeometry(f.w * 0.72, 16, f.d * 0.72), matStl);
    crown.position.set(f.x, f.h + 8, f.z); tsGroup.add(crown);
    // Framed OLED screens
    const bezel = new THREE.Mesh(new THREE.BoxGeometry(0.6, 30, f.d * 0.90), darkSteel);
    bezel.position.set(f.x + f.side * (f.w / 2 + 0.3), 24, f.z); tsGroup.add(bezel);
    const scr = new THREE.Mesh(new THREE.PlaneGeometry(f.d * 0.85, 27.5), makeBBMat(f.bb));
    scr.position.set(f.x + f.side * (f.w / 2 + 0.68), 24, f.z);
    scr.rotation.y = f.side > 0 ? Math.PI / 2 : -Math.PI / 2; tsGroup.add(scr);
    const upr = new THREE.Mesh(new THREE.PlaneGeometry(f.d * 0.74, 21), makeBBMat((f.bb + 2) % 4));
    upr.position.set(f.x + f.side * (f.w / 2 + 0.68), 54, f.z);
    upr.rotation.y = f.side > 0 ? Math.PI / 2 : -Math.PI / 2; tsGroup.add(upr);
    addCollider(f.x, f.z, f.w / 2 + 1.5, f.d / 2 + 1.5);
  });

  // Glowing NYC bollards
  const bolPos = [];
  for (let z = -52; z <= 52; z += 13) bolPos.push([-23, z], [23, z]);
  const dummy = new THREE.Object3D();
  const bolIM = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.24, 0.28, 1.05, 8), darkSteel, bolPos.length);
  const bolCap = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.25, 0.25, 0.14, 8), new THREE.MeshBasicMaterial({ color: 0xffd166 }), bolPos.length);
  bolPos.forEach(([x, z], i) => {
    dummy.position.set(x, 0.52, z); dummy.scale.set(1, 1, 1); dummy.rotation.set(0, 0, 0); dummy.updateMatrix(); bolIM.setMatrixAt(i, dummy.matrix);
    dummy.position.set(x, 1.06, z); dummy.updateMatrix(); bolCap.setMatrixAt(i, dummy.matrix);
  });
  bolIM.instanceMatrix.needsUpdate = true; bolCap.instanceMatrix.needsUpdate = true;
  tsGroup.add(bolIM, bolCap);
  scene.add(tsGroup);

  // =========================================================================
  // 1,520 REAL OSM BUILDINGS — MICRO-WINDOW PBR + SETBACKS + STOREFRONTS + CRANES!
  // =========================================================================
  onProgress?.('Building 1,500+ micro-window Manhattan skyscrapers…');
  const boxGeo = new THREE.BoxGeometry(1, 1, 1);
  const buckets = { obs: [], stl: [], chp: [], col: [], brk: [] };
  const setbacks = [], storefronts = [], beacons = [];

  // Exact Manhattan + Brooklyn dry-land polygons so ZERO skyscrapers ever stand in NY Harbor!
  const onManhattanLand = (x, z) => {
    if (z < -500 || z > 895) return false;
    if (x < -275 || x > 325) return false;
    // Narrow lower tip south of z=550
    if (z > 550) {
      const t = (z - 550) / 345;
      const minX = -265 + t * 135;
      const maxX = 240 - t * 315;
      if (x < minX || x > maxX) return false;
    }
    return true;
  };
  const onBrooklynLand = (x, z) => x >= 390 && x <= 960 && z >= 390 && z <= 1180;

  const clearPad = (x, z, w, d) => {
    if (!onManhattanLand(x, z) && !onBrooklynLand(x, z)) return false;
    if (Math.hypot(x + 510, z - 1055) < 160) return false; // Liberty Island open harbor!
    if (Math.abs(x) < 38 && z > -98 && z < 138) return false;
    if (Math.abs(x) < 23 && z > -490 && z < 360) return false;
    if (Math.abs(z) < 20 && Math.abs(x) < 250) return false;
    if (Math.abs(z - 300) < 20 && Math.abs(x) < 280) return false;
    if (Math.abs(z + 230) < 20 && Math.abs(x) < 260) return false;
    if (Math.abs(x + 255) < 22) return false;
    if (z < -235 && x > -190 && x < 260) return false;
    if (Math.hypot(x + 52, z - 342) < 58) return false;
    if (Math.hypot(x - 255, z - 270) < 48) return false;
    if (Math.hypot(x + 195, z - 725) < 60) return false;
    if (Math.hypot(x + 140, z - 740) < 48) return false;
    if (x > 80 && x < 395 && z > 690 && z < 860) return false;
    return w <= 110 && d <= 110;
  };

  (gis.buildings || []).forEach((b, idx) => {
    const [wx, wz] = mapRealXZ(b.cx, b.cz);
    const w = Math.max(12, Math.min(54, (b.w || 28) * 0.42));
    const d = Math.max(12, Math.min(54, (b.d || 28) * 0.42));
    const h = Math.max(22, Math.min(280, (b.h || 60) * 0.72));
    if (!clearPad(wx, wz, w, d)) return;
    const key = b.zone === 'soho_chelsea' && idx % 2 === 0 ? 'brk'
      : idx % 4 === 0 ? 'obs' : idx % 4 === 1 ? 'stl' : idx % 4 === 2 ? 'col' : 'chp';
    buckets[key].push({ x: wx, z: wz, w, h, d });
    if (h > 55 && idx % 2 === 0) setbacks.push({ x: wx, y: h, z: wz, w: w * 0.66, d: d * 0.66, h: 12 + (idx % 5) * 6 });
    if (idx % 3 === 0) storefronts.push({ x: wx, z: wz, w: w + 0.4, d: d + 0.4 });
    if (h > 110 && idx % 3 === 0) beacons.push([wx, h + 22, wz]);
    if (Math.hypot(wx, wz) < 520) addCollider(wx, wz, w * 0.5, d * 0.5);
  });

  // Extra dense iconic Brooklyn/DUMBO & Midtown waterfront framing
  [
    [-110, 160, 34, 112, 32, 'obs'], [110, 150, 38, 128, 30, 'chp'],
    [-145, 420, 38, 96, 36, 'stl'], [120, 440, 40, 84, 34, 'chp'],
    [185, -140, 38, 138, 36, 'obs'], [-175, -150, 40, 148, 36, 'col'],
    [540, 680, 48, 86, 42, 'chp'], [580, 760, 52, 118, 44, 'obs'],
    [560, 895, 52, 132, 44, 'col'], [650, 975, 48, 92, 42, 'stl'],
  ].forEach(([x, z, w, h, d, k]) => {
    buckets[k].push({ x, z, w, h, d });
    setbacks.push({ x, y: h, z, w: w * 0.65, d: d * 0.65, h: 16 });
    addCollider(x, z, w * 0.5, d * 0.5);
  });

  const mMap = { obs: matObs, stl: matStl, chp: matChp, col: matCol, brk: matBrickWall };
  Object.entries(buckets).forEach(([k, arr]) => {
    if (!arr.length) return;
    const im = new THREE.InstancedMesh(boxGeo, mMap[k], arr.length);
    im.castShadow = false; im.receiveShadow = true;
    arr.forEach((b, i) => {
      dummy.position.set(b.x, b.h / 2, b.z); dummy.scale.set(b.w, b.h, b.d); dummy.rotation.set(0, 0, 0); dummy.updateMatrix();
      im.setMatrixAt(i, dummy.matrix);
    });
    im.instanceMatrix.needsUpdate = true; im.computeBoundingSphere();
    scene.add(im);
  });

  // Setback mechanical crowns (real Manhattan skyline silhouette!)
  if (setbacks.length) {
    const sbIM = new THREE.InstancedMesh(boxGeo, matStl, setbacks.length);
    setbacks.forEach((s, i) => {
      dummy.position.set(s.x, s.y + s.h / 2, s.z); dummy.scale.set(s.w, s.h, s.d); dummy.rotation.set(0, 0, 0); dummy.updateMatrix();
      sbIM.setMatrixAt(i, dummy.matrix);
    });
    sbIM.instanceMatrix.needsUpdate = true; scene.add(sbIM);
  }
  // Street-level warm retail storefronts!
  if (storefronts.length) {
    const sfIM = new THREE.InstancedMesh(boxGeo, matStore, storefronts.length);
    storefronts.forEach((s, i) => {
      dummy.position.set(s.x, 3.2, s.z); dummy.scale.set(s.w, 6.4, s.d); dummy.rotation.set(0, 0, 0); dummy.updateMatrix();
      sfIM.setMatrixAt(i, dummy.matrix);
    });
    sfIM.instanceMatrix.needsUpdate = true; scene.add(sfIM);
  }
  // Pulsing red rooftop aviation beacons
  if (beacons.length) {
    const bMat = new THREE.MeshBasicMaterial({ color: 0xff2244 }); world.beaconMat = bMat;
    const bIM = new THREE.InstancedMesh(new THREE.SphereGeometry(1.15, 6, 4), bMat, beacons.length);
    beacons.forEach(([x, y, z], i) => { dummy.position.set(x, y, z); dummy.scale.set(1, 1, 1); dummy.updateMatrix(); bIM.setMatrixAt(i, dummy.matrix); });
    bIM.instanceMatrix.needsUpdate = true; scene.add(bIM);
  }

  // --- IMAGE-2 SIGNATURE: Giant Waterfront Ferris Wheel, Tower Cranes, Searchlights & Airliners ---
  const fw = buildFerrisWheel(-300, 815);
  world.ferrisWheel = fw.wheel;
  scene.add(fw.group);

  scene.add(buildTowerCrane(-122, 165, 650, 0.4));
  scene.add(buildTowerCrane(148, 130, 120, -0.8));

  const slSpecs = [
    [-65, 20, '#00f0ff', 0.0],
    [65, -20, '#ff3ca6', 1.7],
    [-190, 725, '#8ab4ff', 3.1],
    [250, 270, '#ffb703', 4.4],
  ];
  slSpecs.forEach(([x, z, col, ph]) => {
    const sl = buildSearchlight(x, z, col, ph);
    world.searchlights.push(sl);
    scene.add(sl.mesh);
  });

  // Two commercial airliners gliding across the blazing golden sunset sky!
  for (let i = 0; i < 2; i++) {
    const pl = buildAirliner();
    world.planes.push({ ...pl, angle: i * Math.PI + 0.5, rad: 950 + i * 260, alt: 280 + i * 55, speed: 0.045 + i * 0.015 });
    scene.add(pl.group);
  }

  // --- Outer 360° NYC Borough Skyline Ring (with micro-window PBR!) ---
  const ringCount = 96;
  const horizonIM = new THREE.InstancedMesh(boxGeo, matObs, ringCount);
  for (let i = 0; i < ringCount; i++) {
    const a = (i / ringCount) * Math.PI * 2;
    const dist = 1320 + (i % 5) * 95;
    const h = 48 + ((i * 41) % 155);
    dummy.position.set(Math.cos(a) * dist, h / 2 - 2.2, 320 + Math.sin(a) * dist);
    dummy.scale.set(48 + (i % 5) * 12, h, 38); dummy.rotation.set(0, -a, 0); dummy.updateMatrix();
    horizonIM.setMatrixAt(i, dummy.matrix);
  }
  horizonIM.instanceMatrix.needsUpdate = true; horizonIM.frustumCulled = false;
  scene.add(horizonIM);

  // --- Dense Golden Street-Light Carpet (Image-2 City Light River!) ---
  const lampPos = [];
  for (let z = -460; z <= 860; z += 34) lampPos.push([-14, z], [14, z]);
  for (let x = -220; x <= 260; x += 38) lampPos.push([x, 11], [x, -11], [x, 290]);
  for (let i = 0; i <= 8; i++) {
    const t = i / 8;
    lampPos.push([-160 + (-432 - -160) * t + 8, 875 + (1024 - 875) * t]);
  }
  const poleIM = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.14, 0.2, 7.8, 6), darkSteel, lampPos.length);
  const bulbIM = new THREE.InstancedMesh(new THREE.SphereGeometry(0.58, 6, 4), new THREE.MeshBasicMaterial({ color: 0xffd28a }), lampPos.length);
  const poolIM = new THREE.InstancedMesh(
    new THREE.CircleGeometry(4.2, 10),
    new THREE.MeshBasicMaterial({ color: 0xffb355, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false }),
    lampPos.length
  );
  lampPos.forEach(([x, z], i) => {
    dummy.position.set(x, 3.9, z); dummy.scale.set(1, 1, 1); dummy.rotation.set(0, 0, 0); dummy.updateMatrix(); poleIM.setMatrixAt(i, dummy.matrix);
    dummy.position.set(x, 8.0, z); dummy.updateMatrix(); bulbIM.setMatrixAt(i, dummy.matrix);
    dummy.position.set(x, 0.14, z); dummy.rotation.set(-Math.PI / 2, 0, 0); dummy.updateMatrix(); poolIM.setMatrixAt(i, dummy.matrix);
  });
  poleIM.instanceMatrix.needsUpdate = true; bulbIM.instanceMatrix.needsUpdate = true; poolIM.instanceMatrix.needsUpdate = true;
  scene.add(poleIM, bulbIM, poolIM);

  // Central Park Trees
  const treePos = [];
  for (let i = 0; i < 84; i++) {
    const tx = -170 + ((i * 53) % 390), tz = -255 - ((i * 37) % 215);
    treePos.push([tx, tz]);
  }
  const trunks = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.45, 0.75, 5.2, 6), new THREE.MeshStandardMaterial({ color: 0x3b2a20, roughness: 0.9 }), treePos.length);
  const canopies = new THREE.InstancedMesh(new THREE.DodecahedronGeometry(4.6, 0), new THREE.MeshStandardMaterial({ color: 0x225536, roughness: 0.88 }), treePos.length);
  treePos.forEach(([x, z], i) => {
    const sc = 0.75 + ((i * 17) % 7) * 0.1;
    dummy.position.set(x, 2.6, z); dummy.scale.set(1, 1, 1); dummy.rotation.set(0, i, 0); dummy.updateMatrix(); trunks.setMatrixAt(i, dummy.matrix);
    dummy.position.set(x, 7.0 * sc, z); dummy.scale.set(sc, sc * 0.95, sc); dummy.updateMatrix(); canopies.setMatrixAt(i, dummy.matrix);
  });
  trunks.instanceMatrix.needsUpdate = true; canopies.instanceMatrix.needsUpdate = true;
  scene.add(trunks, canopies);

  // Unmanned Shops & Collectible Golden Spoke Stars
  SHOPS.forEach((s) => {
    const g = new THREE.Group(); g.position.set(s.x, 0, s.z);
    const col = new THREE.Color(s.color);
    const kiosk = new THREE.Mesh(new THREE.BoxGeometry(7.2, 4.2, 5.4), darkSteel); kiosk.position.y = 2.1; g.add(kiosk);
    const canopy = new THREE.Mesh(new THREE.BoxGeometry(9.2, 0.55, 7.2), new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 1.4, roughness: 0.2 })); canopy.position.y = 4.4; g.add(canopy);
    const ring = new THREE.Mesh(new THREE.RingGeometry(4.2, 4.85, 32), new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.85 }));
    ring.rotation.x = -Math.PI / 2; ring.position.y = 0.14; g.add(ring);
    scene.add(g);
  });

  // Shoreline necklace of glowing golden waterfront lights (Image 2 signature!)
  const shorePts = [];
  for (let z = -420; z <= 820; z += 42) shorePts.push([-272, z]);
  for (let t = 0; t <= 1; t += 0.08) shorePts.push([-265 + t * 135, 550 + t * 345]);
  for (let t = 0; t <= 1; t += 0.08) shorePts.push([240 - t * 315, 550 + t * 345]);
  for (let z = 440; z <= 1060; z += 55) shorePts.push([388, z]);
  const shoreIM = new THREE.InstancedMesh(new THREE.SphereGeometry(1.15, 6, 4), new THREE.MeshBasicMaterial({ color: 0xffc864 }), shorePts.length);
  shorePts.forEach(([x, z], i) => {
    dummy.position.set(x, 2.2, z); dummy.scale.set(1, 1, 1); dummy.rotation.set(0, 0, 0); dummy.updateMatrix();
    shoreIM.setMatrixAt(i, dummy.matrix);
  });
  shoreIM.instanceMatrix.needsUpdate = true;
  scene.add(shoreIM);

  const starCoords = [
    [0, -36], [0, -140], [20, -290], [0, 180], [0, 295],
    [120, 300], [215, 275], [-60, 510], [-135, 735],
    [160, 765], [270, 785], [395, 810],
    [-230, 915], [-330, 970], [-420, 1020], [-465, 1045],
  ];
  const starMat = new THREE.MeshStandardMaterial({ color: 0xffd166, emissive: 0xffa800, emissiveIntensity: 0.65, metalness: 0.9, roughness: 0.2 });
  const starGeo = new THREE.OctahedronGeometry(1.15, 0);
  starCoords.forEach(([sx, sz], i) => {
    const m = new THREE.Mesh(starGeo, starMat); m.position.set(sx, 1.9, sz); scene.add(m);
    world.stars.push({ id: i, x: sx, z: sz, collected: false, mesh: m });
  });

  const res = await Promise.all(heroJobs);
  world.heroLoaded = res.filter(Boolean).length;
  return world;
}

export function applyWorldMood(world, mood) {
  if (world.water) {
    world.water.material.uniforms.sunDirection.value.set(...mood.sunPos).normalize();
    world.water.material.uniforms.sunColor.value.set(mood.waterSunTint);
    world.water.material.uniforms.waterColor.value.set(mood.waterDeep);
  }
  if (world.asphaltMat) world.asphaltMat.roughness = mood.asphaltRoughness;
  world.windowEmissiveMats.forEach(({ mat, mult }) => { mat.emissiveIntensity = mood.windowEmissive * mult; });
  world.billboardMats.forEach(({ mat, mult }) => { mat.emissiveIntensity = mood.billboardBoost * mult; });
  world.neonMats.forEach(({ mat, mult }) => { mat.emissiveIntensity = mood.neonEmissive * mult; });
  world.searchlights.forEach((sl) => { sl.mat.uniforms.uOpacity.value = mood.searchlightOp; });
}

export function resolveCollisions(x, z, radius, colliders) {
  let nx = x, nz = z;
  for (let i = 0; i < colliders.length; i++) {
    const c = colliders[i];
    const cx = Math.max(c.minX, Math.min(nx, c.maxX));
    const cz = Math.max(c.minZ, Math.min(nz, c.maxZ));
    const dx = nx - cx, dz = nz - cz;
    const d2 = dx * dx + dz * dz;
    if (d2 < radius * radius) {
      const dist = Math.sqrt(d2) || 0.001;
      nx += (dx / dist) * (radius - dist); nz += (dz / dist) * (radius - dist);
    }
  }
  return [nx, nz];
}
