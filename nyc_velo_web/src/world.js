// All-NYC Open World Builder V2:
// Real 520-building OSM GIS Spine + ALL 6 Real Blender 5.0.1 Hero Landmarks (.glb)
// + Nano Banana Times Square LED Billboards + Rooftop Penthouses + Aviation Beacons
// + Frustum/LOD Culling & GPU Instancing for Android Tablet 60fps
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import {
  createFacadeSet,
  createWetAsphaltSet,
  createRoadStripeTexture,
  createCrosswalkTexture,
  createProceduralBillboard,
} from './textures.js';

export function mapRealXZ(rx, rz) {
  const cx = Math.abs(rx) <= 220 ? rx : Math.sign(rx) * (220 + (Math.abs(rx) - 220) * 0.24);
  const cz = Math.abs(rz) <= 220 ? rz : Math.sign(rz) * (220 + (Math.abs(rz) - 220) * 0.145);
  return [cx, cz];
}

export const DISTRICTS = [
  { id: 'times_square', name: 'TIMES SQUARE BOWTIE', x: 0, z: 0, r: 170 },
  { id: 'central_park', name: 'CENTRAL PARK SOUTH', x: 40, z: -320, r: 170 },
  { id: 'midtown', name: 'MIDTOWN · EMPIRE STATE', x: 0, z: 320, r: 180 },
  { id: 'chrysler', name: 'EAST MIDTOWN · CHRYSLER', x: 255, z: 270, r: 140 },
  { id: 'fidi', name: 'FINANCIAL DISTRICT · ONE WTC', x: -165, z: 740, r: 210 },
  { id: 'brooklyn_bridge', name: 'BROOKLYN BRIDGE · EAST RIVER', x: 230, z: 775, r: 240 },
  { id: 'dumbo', name: 'DUMBO · BROOKLYN WATERFRONT', x: 480, z: 810, r: 170 },
  { id: 'liberty', name: 'LIBERTY ISLAND · NY HARBOR', x: -510, z: 1055, r: 170 },
];

export const SHOPS = [
  { id: 'velo_lab', name: 'Broadway Velo Lab', kind: 'bike', x: -48, z: -12, radius: 14, color: '#00f0ff', subtitle: 'Paint · Underglow · Lights' },
  { id: 'espresso_kiosk', name: 'Duffy Espresso Kiosk', kind: 'kiosk', x: 34, z: -36, radius: 13, color: '#ff2e97', subtitle: 'Nitro Boost · Brass Bell' },
  { id: 'harbor_pier', name: 'Liberty Harbor Pier', kind: 'warp', x: -436, z: 1038, radius: 16, color: '#ffb703', subtitle: 'Scenic Warp Beacons' },
];

export const WARP_POINTS = [
  { id: 'times_square', label: 'Times Square', x: 0, z: 24, yaw: 0 },
  { id: 'central_park', label: 'Central Park', x: 20, z: -290, yaw: Math.PI },
  { id: 'empire_state', label: 'Empire State', x: 18, z: 295, yaw: 0 },
  { id: 'one_wtc', label: 'One WTC', x: -115, z: 720, yaw: Math.PI * 0.5 },
  { id: 'brooklyn_bridge', label: 'Brooklyn Bridge', x: 175, z: 765, yaw: -Math.PI * 0.45 },
  { id: 'liberty', label: 'Statue of Liberty', x: -452, z: 1042, yaw: 0.9 },
];

function placeGLBGrounded(loader, url, { x, z, y = 0, rotY = 0, scale = 1, boostEmissive = false }, parent) {
  return new Promise((resolve) => {
    loader.load(
      url,
      (gltf) => {
        const root = gltf.scene;
        root.scale.setScalar(scale);
        root.rotation.y = rotY;
        root.position.set(x, 0, z);
        root.updateMatrixWorld(true);
        const box = new THREE.Box3().setFromObject(root);
        root.position.y += y - box.min.y;
        root.traverse((o) => {
          if (o.isMesh) {
            o.castShadow = false; // Tablet 60fps perf budget
            o.receiveShadow = true;
            if (boostEmissive && o.material && o.material.emissiveIntensity !== undefined && o.material.emissiveIntensity > 0) {
              o.material.emissiveIntensity = Math.min(2.2, o.material.emissiveIntensity * 1.15);
            }
          }
        });
        parent.add(root);
        resolve(root);
      },
      undefined,
      () => resolve(null)
    );
  });
}

export async function buildNYCWorld(scene, mood, onProgress) {
  onProgress?.('Loading real OpenStreetMap NYC data…');
  let gis = { buildings: [], roads: [], parks: [] };
  try {
    const res = await fetch('assets/nyc_gis_data.json');
    if (res.ok) gis = await res.json();
  } catch {}

  const world = {
    colliders: [],
    lodGroups: [],
    stars: [],
    billboardMats: [],
    neonMats: [],
    windowEmissiveMats: [],
    waterUniforms: null,
    asphaltMat: null,
    nyBall: null,
    torchFlame: null,
    beaconMat: null,
    heroLoaded: 0,
    gisStats: { realBuildings: gis.buildings?.length || 0, realRoads: gis.roads?.length || 0 },
    shops: SHOPS,
    warpPoints: WARP_POINTS,
    districts: DISTRICTS,
    minimapRoads: [],
  };

  const facadeGlass = createFacadeSet('glass', 101);
  const facadeDeco = createFacadeSet('deco', 202);
  const facadeBrick = createFacadeSet('brick', 303);
  const facadeFidi = createFacadeSet('fidi', 404);
  const asphaltTex = createWetAsphaltSet();
  const roadAveTex = createRoadStripeTexture('avenue');
  const roadBridgeTex = createRoadStripeTexture('bridge');
  const roadCauseTex = createRoadStripeTexture('causeway');
  const crosswalkTex = createCrosswalkTexture();

  const makeFacadeMat = (set, tint, rough, metal, emInt = 1.0) => {
    const m = new THREE.MeshStandardMaterial({
      color: tint, map: set.map,
      emissive: new THREE.Color('#ffdfb0'), emissiveMap: set.emissiveMap,
      emissiveIntensity: mood.windowEmissive * emInt,
      roughness: rough, roughnessMap: set.roughnessMap, metalness: metal,
    });
    world.windowEmissiveMats.push({ mat: m, mult: emInt });
    return m;
  };
  const matGlass = makeFacadeMat(facadeGlass, '#b7d4f2', 0.26, 0.56, 1.15);
  const matDeco = makeFacadeMat(facadeDeco, '#d8cab4', 0.68, 0.14, 0.72);
  const matBrick = makeFacadeMat(facadeBrick, '#c99382', 0.78, 0.08, 0.62);
  const matFidi = makeFacadeMat(facadeFidi, '#a4c4e8', 0.20, 0.68, 1.05);

  const registerLod = (obj, maxDist = 0, radius = 60) => {
    world.lodGroups.push({ obj, maxDist, radius, center: obj.position.clone() });
  };
  const addCollider = (cx, cz, hw, hd) => {
    world.colliders.push({ minX: cx - hw, maxX: cx + hw, minZ: cz - hd, maxZ: cz + hd });
  };

  // --- Animated GLSL NY Harbor / Hudson / East River Water ---
  const waterUniforms = {
    uTime: { value: 0 },
    uDeep: { value: new THREE.Color(mood.waterDeep) },
    uShallow: { value: new THREE.Color(mood.waterShallow) },
    uSunTint: { value: new THREE.Color(mood.waterSunTint) },
    uSunDir: { value: new THREE.Vector3(...mood.sunPos).normalize() },
    uFogColor: { value: new THREE.Color(mood.fogColor) },
    uFogDensity: { value: mood.fogDensity },
  };
  world.waterUniforms = waterUniforms;
  const water = new THREE.Mesh(
    new THREE.PlaneGeometry(5400, 5400, 1, 1),
    new THREE.ShaderMaterial({
      uniforms: waterUniforms,
      vertexShader: `varying vec3 vWorld; void main() { vec4 wp = modelMatrix * vec4(position, 1.0); vWorld = wp.xyz; gl_Position = projectionMatrix * viewMatrix * wp; }`,
      fragmentShader: `
        uniform float uTime; uniform vec3 uDeep; uniform vec3 uShallow; uniform vec3 uSunTint;
        uniform vec3 uSunDir; uniform vec3 uFogColor; uniform float uFogDensity; varying vec3 vWorld;
        void main() {
          vec2 p = vWorld.xz * 0.045;
          float w1 = sin(p.x * 1.7 + uTime * 1.1 + cos(p.y * 1.3 - uTime * 0.8));
          float w2 = cos(p.y * 2.3 - uTime * 1.4 + sin(p.x * 1.9 + uTime * 0.6));
          float w3 = sin((p.x + p.y) * 3.1 + uTime * 2.0);
          vec3 n = normalize(vec3((w1 + w3 * 0.5) * 0.075, 1.0, (w2 - w3 * 0.5) * 0.075));
          vec3 v = normalize(cameraPosition - vWorld);
          float fres = pow(1.0 - max(dot(v, n), 0.0), 3.6);
          vec3 h = normalize(normalize(uSunDir) + v);
          float spec = pow(max(dot(n, h), 0.0), 110.0);
          float dist = length(cameraPosition - vWorld);
          vec3 col = mix(uDeep, uShallow, fres * 0.78 + 0.14);
          col += uSunTint * (spec * 1.55 + fres * 0.28);
          float fogAmt = 1.0 - exp(-uFogDensity * uFogDensity * dist * dist);
          col = mix(col, uFogColor, clamp(fogAmt, 0.0, 1.0));
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    })
  );
  water.rotation.x = -Math.PI / 2; water.position.y = -2.2; water.frustumCulled = false;
  scene.add(water);

  // --- Manhattan Island Deck ---
  const asphaltMat = new THREE.MeshStandardMaterial({
    color: 0x3b4254, map: asphaltTex.map, roughnessMap: asphaltTex.roughnessMap,
    roughness: mood.asphaltRoughness, metalness: 0.26,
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

  const bkMat = new THREE.MeshStandardMaterial({ color: 0x242a38, roughness: 0.74, metalness: 0.1 });
  const brooklynLand = new THREE.Mesh(new THREE.BoxGeometry(580, 2.2, 820), bkMat);
  brooklynLand.position.set(660, -1.1, 795); brooklynLand.receiveShadow = true;
  scene.add(brooklynLand);

  const trimMat = new THREE.MeshStandardMaterial({ color: 0xc8c2b8, roughness: 0.62, metalness: 0.12 });
  const grassMat = new THREE.MeshStandardMaterial({ color: 0x245438, roughness: 0.92 });
  const parkGround = new THREE.Mesh(new THREE.BoxGeometry(440, 0.35, 290), grassMat);
  parkGround.position.set(35, 0.06, -370); parkGround.receiveShadow = true;
  scene.add(parkGround);
  const pond = new THREE.Mesh(new THREE.CircleGeometry(52, 24), new THREE.MeshStandardMaterial({ color: 0x10385e, roughness: 0.10, metalness: 0.85 }));
  pond.rotation.x = -Math.PI / 2; pond.position.set(95, 0.28, -395); scene.add(pond);

  // --- Rideable Main Boulevards & Zebra Crosswalks ---
  const addRoad = (x1, z1, x2, z2, width, tex, y = 0.06) => {
    const len = Math.hypot(x2 - x1, z2 - z1);
    const mat = new THREE.MeshStandardMaterial({ map: tex.clone(), roughness: 0.34, metalness: 0.24 });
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
  // Brooklyn Bridge scenic timber boardwalk spanning East River!
  addRoad(95, 755, 430, 815, 20, roadBridgeTex, 0.36);
  // Liberty Island Scenic Harbor Bike Causeway (cleanly terminates before island center!)
  addRoad(-160, 875, -432, 1024, 16, roadCauseTex, 0.32);

  // 42nd St / Times Square crisp zebra crosswalks
  const cwMat = new THREE.MeshBasicMaterial({ map: crosswalkTex, transparent: true, opacity: 0.9, depthWrite: false });
  [[0, 14, 0], [0, -14, 0], [16, 0, Math.PI / 2], [-16, 0, Math.PI / 2]].forEach(([x, z, rot]) => {
    const cw = new THREE.Mesh(new THREE.PlaneGeometry(24, 4.2), cwMat);
    cw.rotation.x = -Math.PI / 2; cw.rotation.z = rot; cw.position.set(x, 0.085, z);
    scene.add(cw);
  });

  // Causeway deck underside + clean non-clipping cyan rails!
  const causeLen = Math.hypot(-432 - -160, 1024 - 875) - 18;
  const causeAngle = Math.atan2(-432 - -160, 1024 - 875);
  const railMat = new THREE.MeshStandardMaterial({
    color: 0x00f0ff, emissive: 0x00d9ff, emissiveIntensity: mood.neonEmissive * 0.85, roughness: 0.25,
  });
  world.neonMats.push({ mat: railMat, mult: 0.85 });
  const causeGroup = new THREE.Group();
  causeGroup.position.set((-160 - 432) / 2, 0.08, (875 + 1024) / 2);
  causeGroup.rotation.y = causeAngle;
  const deckBase = new THREE.Mesh(new THREE.BoxGeometry(17.5, 1.4, causeLen), bkMat);
  deckBase.position.y = -0.58; causeGroup.add(deckBase);
  [-8.1, 8.1].forEach((rx) => {
    const rail = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.32, causeLen), railMat);
    rail.position.set(rx, 0.95, 0); causeGroup.add(rail);
  });
  for (let i = -3; i <= 3; i++) {
    const pier = new THREE.Mesh(new THREE.CylinderGeometry(1.05, 1.35, 5.2, 8), trimMat);
    pier.position.set(0, -3.2, (i / 3.5) * causeLen * 0.5); causeGroup.add(pier);
  }
  scene.add(causeGroup);

  // --- Liberty Island ---
  const libGroup = new THREE.Group();
  libGroup.position.set(-510, 0, 1055);
  const libLand = new THREE.Mesh(new THREE.CylinderGeometry(94, 102, 2.8, 28), grassMat);
  libLand.position.y = -1.2; libLand.receiveShadow = true; libGroup.add(libLand);
  const libPlaza = new THREE.Mesh(new THREE.CylinderGeometry(66, 66, 0.42, 28), trimMat);
  libPlaza.position.y = 0.06; libPlaza.receiveShadow = true; libGroup.add(libPlaza);
  scene.add(libGroup);

  // =========================================================================
  // LOAD ALL 6 REAL BLENDER 5.0.1 HERO LANDMARKS (.glb)
  // =========================================================================
  onProgress?.('Loading Blender 5.0.1 hero landmarks (.glb)…');
  const gltfLoader = new GLTFLoader();
  const heroGroup = new THREE.Group();
  scene.add(heroGroup);

  const heroJobs = [
    // One Times Square + Curved LED canyon behind Bowtie
    placeGLBGrounded(gltfLoader, 'assets/models/times_square_hero.glb', { x: 0, z: 108, rotY: Math.PI, scale: 1.0, boostEmissive: true }, heroGroup),
    // Statue of Liberty & Fort Wood star bastion (facing Manhattan!)
    placeGLBGrounded(gltfLoader, 'assets/models/statue_of_liberty.glb', { x: -510, z: 1055, rotY: Math.PI * 0.28, scale: 1.45, boostEmissive: true }, heroGroup),
    // Empire State Building (Art Deco setbacks + lit mast)
    placeGLBGrounded(gltfLoader, 'assets/models/empire_state.glb', { x: -52, z: 342, rotY: 0, scale: 2.35, boostEmissive: true }, heroGroup),
    // One World Trade Center (rotating chamfered glass obelisk)
    placeGLBGrounded(gltfLoader, 'assets/models/one_wtc.glb', { x: -195, z: 725, rotY: Math.PI / 8, scale: 2.45, boostEmissive: true }, heroGroup),
    // Chrysler Building (7-tier stainless sunburst crown)
    placeGLBGrounded(gltfLoader, 'assets/models/chrysler.glb', { x: 255, z: 270, rotY: 0, scale: 2.45, boostEmissive: true }, heroGroup),
    // Brooklyn Bridge (Gothic twin stone arches + catenary cables grounded cleanly in East River!)
    placeGLBGrounded(gltfLoader, 'assets/models/brooklyn_bridge.glb', { x: 262, z: 785, y: -2.2, rotY: Math.atan2(430 - 95, 815 - 755) + Math.PI / 2, scale: 2.75 }, heroGroup),
  ];

  // Colliders matched cleanly to hero landmarks
  addCollider(0, 108, 22, 18);        // One Times Square
  addCollider(-510, 1055, 29, 29);    // Liberty Fort Wood
  addCollider(-52, 342, 32, 22);      // Empire State
  addCollider(-195, 725, 24, 24);     // One WTC
  addCollider(255, 270, 22, 22);      // Chrysler

  // Glowing golden torch light atop Lady Liberty
  const torchGlow = new THREE.PointLight(0xffb740, 85, 180, 1.4);
  torchGlow.position.set(-496, 92, 1044);
  scene.add(torchGlow);

  // =========================================================================
  // TIMES SQUARE BOWTIE: Nano Banana LED Billboards + TKTS Red Glass Steps + Bollards
  // =========================================================================
  const tsGroup = new THREE.Group();
  const texLoader = new THREE.TextureLoader();
  const bbFiles = [
    'assets/billboards/ts_billboard_fashion.png',
    'assets/billboards/ts_billboard_ocean.png',
    'assets/billboards/ts_billboard_velo.png',
    'assets/billboards/ts_billboard_sunset.png',
  ];
  const bbTextures = bbFiles.map((path, i) => {
    const fallback = createProceduralBillboard(i);
    texLoader.load(path, (loaded) => {
      loaded.colorSpace = THREE.SRGBColorSpace;
      loaded.anisotropy = 4;
      world.billboardMats.filter((b) => b.idx === i).forEach((b) => {
        b.mat.map = loaded; b.mat.emissiveMap = loaded; b.mat.needsUpdate = true;
      });
    }, undefined, () => {});
    return fallback;
  });

  const makeBBMat = (idx, mult = 1.0) => {
    const m = new THREE.MeshStandardMaterial({
      map: bbTextures[idx], emissive: new THREE.Color('#ffffff'),
      emissiveMap: bbTextures[idx], emissiveIntensity: mood.billboardBoost * mult,
      roughness: 0.18, metalness: 0.12,
    });
    world.billboardMats.push({ idx, mat: m, mult });
    return m;
  };

  // TKTS Duffy Square — Detailed glowing ruby-red stepped glass staircase + steel rails
  const tktsGroup = new THREE.Group();
  tktsGroup.position.set(0, 0, -68);
  const tktsRedMat = new THREE.MeshPhysicalMaterial({
    color: 0xe11d48, emissive: 0xff0d3c, emissiveIntensity: mood.neonEmissive * 1.1,
    roughness: 0.14, metalness: 0.18, clearcoat: 1.0,
  });
  world.neonMats.push({ mat: tktsRedMat, mult: 1.1 });
  const darkSteelMat = new THREE.MeshStandardMaterial({ color: 0x121622, roughness: 0.35, metalness: 0.85 });
  const steps = 18;
  for (let i = 0; i < steps; i++) {
    const w = 15 + (i / steps) * 11;
    const step = new THREE.Mesh(new THREE.BoxGeometry(w, 0.38, 1.15), tktsRedMat);
    step.position.set(0, 0.2 + i * 0.38, 11 - i * 1.1);
    tktsGroup.add(step);
    // Dark riser reveal line for crisp staircase readability!
    const riser = new THREE.Mesh(new THREE.BoxGeometry(w + 0.1, 0.08, 1.22), darkSteelMat);
    riser.position.set(0, 0.39 + i * 0.38, 11 - i * 1.1);
    tktsGroup.add(riser);
  }
  const tktsCore = new THREE.Mesh(new THREE.BoxGeometry(26, 6.8, 6.5), darkSteelMat);
  tktsCore.position.set(0, 3.4, -10.5); tktsGroup.add(tktsCore);
  tsGroup.add(tktsGroup);
  addCollider(0, -74, 14, 14);

  // Flanking Times Square skyscraper walls wrapped in Nano Banana OLED billboards
  const flankSpecs = [
    { x: -46, z: 24, w: 30, h: 128, d: 34, side: 1, bb: 0 },
    { x: -48, z: -26, w: 32, h: 142, d: 36, side: 1, bb: 1 },
    { x: -46, z: -76, w: 30, h: 118, d: 32, side: 1, bb: 2 },
    { x: 46, z: 24, w: 30, h: 136, d: 34, side: -1, bb: 3 },
    { x: 48, z: -26, w: 32, h: 130, d: 36, side: -1, bb: 0 },
    { x: 46, z: -76, w: 30, h: 148, d: 32, side: -1, bb: 1 },
  ];
  flankSpecs.forEach((f, idx) => {
    const tower = new THREE.Mesh(new THREE.BoxGeometry(f.w, f.h, f.d), idx % 2 === 0 ? matGlass : matFidi);
    tower.position.set(f.x, f.h / 2, f.z); tower.receiveShadow = true;
    tsGroup.add(tower);

    // Lower framed OLED display + dark bezel backing
    const bezel = new THREE.Mesh(new THREE.BoxGeometry(0.6, 30, f.d * 0.90), darkSteelMat);
    bezel.position.set(f.x + f.side * (f.w / 2 + 0.3), 24, f.z); tsGroup.add(bezel);
    const screen = new THREE.Mesh(new THREE.PlaneGeometry(f.d * 0.85, 27.5), makeBBMat(f.bb, 1.18));
    screen.position.set(f.x + f.side * (f.w / 2 + 0.68), 24, f.z);
    screen.rotation.y = f.side > 0 ? Math.PI / 2 : -Math.PI / 2;
    tsGroup.add(screen);

    // Upper OLED display
    const upper = new THREE.Mesh(new THREE.PlaneGeometry(f.d * 0.72, 20), makeBBMat((f.bb + 2) % 4, 1.0));
    upper.position.set(f.x + f.side * (f.w / 2 + 0.68), 54, f.z);
    upper.rotation.y = f.side > 0 ? Math.PI / 2 : -Math.PI / 2;
    tsGroup.add(upper);

    // Sleek vertical edge glow trim (replaces bulky flat horizontal strip!)
    const trimCol = idx % 2 === 0 ? '#00f0ff' : '#ff2e97';
    const edgeMat = new THREE.MeshBasicMaterial({ color: trimCol });
    const edge = new THREE.Mesh(new THREE.BoxGeometry(0.45, 58, 0.45), edgeMat);
    edge.position.set(f.x + f.side * (f.w / 2 + 0.55), 34, f.z + f.d * 0.48);
    tsGroup.add(edge);

    addCollider(f.x, f.z, f.w / 2 + 1.5, f.d / 2 + 1.5);
  });

  // Glowing NYC plaza bollards (GPU Instanced)
  const bollardPos = [];
  for (let z = -52; z <= 52; z += 13) bollardPos.push([-22, z], [22, z]);
  const bolIM = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.24, 0.28, 1.05, 8), darkSteelMat, bollardPos.length);
  const bolCapIM = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.25, 0.25, 0.14, 8), new THREE.MeshBasicMaterial({ color: 0xffd166 }), bollardPos.length);
  const dummy = new THREE.Object3D();
  bollardPos.forEach(([x, z], i) => {
    dummy.position.set(x, 0.52, z); dummy.scale.set(1, 1, 1); dummy.rotation.set(0, 0, 0); dummy.updateMatrix();
    bolIM.setMatrixAt(i, dummy.matrix);
    dummy.position.set(x, 1.06, z); dummy.updateMatrix();
    bolCapIM.setMatrixAt(i, dummy.matrix);
  });
  bolIM.instanceMatrix.needsUpdate = true; bolCapIM.instanceMatrix.needsUpdate = true;
  tsGroup.add(bolIM, bolCapIM);

  // Subtle colored bounce lights on wet Broadway asphalt (anti-hotspot tuned!)
  const addGlow = (col, x, y, z, int, dist) => {
    const pl = new THREE.PointLight(col, int, dist, 1.8);
    pl.position.set(x, y, z); tsGroup.add(pl);
  };
  addGlow(0xff2e97, 24, 22, -14, 18, 115);
  addGlow(0x00e5ff, -24, 22, 12, 18, 115);
  addGlow(0xffb703, 0, 18, 48, 14, 95);
  scene.add(tsGroup);

  // =========================================================================
  // REAL OPENSTREETMAP MANHATTAN BUILDINGS + ROOFTOP PENTHOUSES & BEACONS
  // =========================================================================
  onProgress?.('Extruding 520 real OSM Manhattan footprints…');
  const boxGeo = new THREE.BoxGeometry(1, 1, 1);
  const buckets = { glass: [], deco: [], brick: [], fidi: [] };
  const roofs = [];
  const beacons = [];

  const clearOfRoadOrHero = (x, z, w, d) => {
    if (Math.abs(x) < 34 && z > -92 && z < 130) return false;
    if (Math.abs(x) < 21 && z > -490 && z < 355) return false;
    if (Math.abs(z) < 18 && Math.abs(x) < 250) return false;
    if (Math.abs(z - 300) < 18 && Math.abs(x) < 280) return false;
    if (Math.abs(z + 230) < 18 && Math.abs(x) < 260) return false;
    if (Math.abs(x + 255) < 18) return false;
    if (z < -235 && x > -190 && x < 260) return false;
    if (Math.hypot(x + 52, z - 342) < 54) return false;
    if (Math.hypot(x - 255, z - 270) < 46) return false;
    if (Math.hypot(x + 195, z - 725) < 58) return false;
    if (Math.hypot(x + 140, z - 740) < 48) return false;
    if (x > 80 && z > 690 && z < 860) return false;
    if (w > 110 || d > 110) return false;
    return true;
  };

  (gis.buildings || []).forEach((b, idx) => {
    const [wx, wz] = mapRealXZ(b.cx, b.cz);
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    b.pts.forEach((p) => {
      const [px, pz] = mapRealXZ(p[0], p[1]);
      if (px < minX) minX = px; if (px > maxX) maxX = px;
      if (pz < minZ) minZ = pz; if (pz > maxZ) maxZ = pz;
    });
    const w = Math.max(12, Math.min(54, maxX - minX));
    const d = Math.max(12, Math.min(54, maxZ - minZ));
    const h = Math.max(18, Math.min(240, b.h * 0.68));
    if (!clearOfRoadOrHero(wx, wz, w, d)) return;
    const bucket = b.zone === 'fidi_wtc'
      ? (idx % 3 === 0 ? 'deco' : 'fidi')
      : b.zone === 'times_square' ? (idx % 4 === 0 ? 'brick' : 'glass') : (idx % 2 === 0 ? 'deco' : 'brick');
    buckets[bucket].push({ x: wx, z: wz, w, h, d });
    if (idx % 2 === 0) roofs.push({ x: wx, y: h, z: wz, w: w * 0.56, d: d * 0.56, h: 4 + (idx % 5) * 2.2 });
    if (h > 95 && idx % 3 === 0) beacons.push([wx, h + 12, wz]);
    if (Math.hypot(wx, wz) < 520) addCollider(wx, wz, w * 0.5, d * 0.5);
  });

  // Fill realistic Midtown/SoHo corridor density
  [
    [-110, 160, 34, 92, 32, 'glass'], [110, 150, 38, 108, 30, 'deco'],
    [-145, 420, 38, 86, 36, 'brick'], [120, 440, 40, 74, 34, 'brick'],
    [-165, 560, 42, 62, 38, 'brick'], [80, 560, 38, 68, 34, 'deco'],
    [185, -140, 38, 118, 36, 'glass'], [-175, -150, 40, 128, 36, 'glass'],
    [-195, 120, 38, 112, 36, 'glass'], [190, 95, 36, 134, 36, 'fidi'],
    [540, 680, 46, 58, 42, 'brick'], [580, 760, 48, 76, 42, 'glass'],
    [560, 895, 52, 98, 44, 'fidi'], [650, 975, 48, 68, 42, 'brick'],
  ].forEach(([x, z, w, h, d, k]) => {
    buckets[k].push({ x, z, w, h, d });
    roofs.push({ x, y: h, z, w: w * 0.55, d: d * 0.55, h: 6 });
    addCollider(x, z, w * 0.5, d * 0.5);
  });

  const matMap = { glass: matGlass, deco: matDeco, brick: matBrick, fidi: matFidi };
  Object.entries(buckets).forEach(([key, arr]) => {
    if (!arr.length) return;
    const im = new THREE.InstancedMesh(boxGeo, matMap[key], arr.length);
    im.castShadow = false; im.receiveShadow = true;
    arr.forEach((b, i) => {
      dummy.position.set(b.x, b.h / 2, b.z); dummy.scale.set(b.w, b.h, b.d); dummy.rotation.set(0, 0, 0); dummy.updateMatrix();
      im.setMatrixAt(i, dummy.matrix);
    });
    im.instanceMatrix.needsUpdate = true; im.computeBoundingSphere();
    scene.add(im);
  });

  // Rooftop mechanical penthouses + setbacks (Instanced = 1 draw call!)
  if (roofs.length) {
    const roofIM = new THREE.InstancedMesh(boxGeo, darkSteelMat, roofs.length);
    roofs.forEach((r, i) => {
      dummy.position.set(r.x, r.y + r.h / 2, r.z); dummy.scale.set(r.w, r.h, r.d); dummy.rotation.set(0, 0, 0); dummy.updateMatrix();
      roofIM.setMatrixAt(i, dummy.matrix);
    });
    roofIM.instanceMatrix.needsUpdate = true;
    scene.add(roofIM);
  }
  // Pulsing red rooftop aviation beacons (Instanced = 1 draw call!)
  if (beacons.length) {
    const bMat = new THREE.MeshBasicMaterial({ color: 0xff2244 });
    world.beaconMat = bMat;
    const bIM = new THREE.InstancedMesh(new THREE.SphereGeometry(0.95, 6, 4), bMat, beacons.length);
    beacons.forEach(([x, y, z], i) => {
      dummy.position.set(x, y, z); dummy.scale.set(1, 1, 1); dummy.updateMatrix();
      bIM.setMatrixAt(i, dummy.matrix);
    });
    bIM.instanceMatrix.needsUpdate = true;
    scene.add(bIM);
  }

  // --- 360° Outer NYC Borough Skyline Ring ---
  const horizonMat = new THREE.MeshStandardMaterial({
    color: 0x16243d, emissive: 0x455a8a, emissiveIntensity: 0.45, roughness: 0.65, metalness: 0.3,
  });
  const ringCount = 92;
  const horizonIM = new THREE.InstancedMesh(boxGeo, horizonMat, ringCount);
  for (let i = 0; i < ringCount; i++) {
    const a = (i / ringCount) * Math.PI * 2;
    const dist = 1280 + (i % 5) * 95;
    const h = 44 + ((i * 37) % 145);
    const w = 46 + ((i * 19) % 50);
    dummy.position.set(Math.cos(a) * dist, h / 2 - 2.2, 320 + Math.sin(a) * dist);
    dummy.scale.set(w, h, 38); dummy.rotation.set(0, -a, 0); dummy.updateMatrix();
    horizonIM.setMatrixAt(i, dummy.matrix);
  }
  horizonIM.instanceMatrix.needsUpdate = true; horizonIM.frustumCulled = false;
  scene.add(horizonIM);

  // --- Central Park Trees & Avenue Streetlamps (Instanced) ---
  const treePositions = [];
  for (let i = 0; i < 72; i++) {
    const tx = -170 + ((i * 53) % 390), tz = -260 - ((i * 37) % 210);
    if (Math.hypot(tx - 95, tz + 395) < 62) continue;
    treePositions.push([tx, tz]);
  }
  const trunks = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.45, 0.75, 5.2, 6), new THREE.MeshStandardMaterial({ color: 0x3e2c22, roughness: 0.9 }), treePositions.length);
  const canopies = new THREE.InstancedMesh(new THREE.DodecahedronGeometry(4.6, 0), new THREE.MeshStandardMaterial({ color: 0x2f7447, roughness: 0.85 }), treePositions.length);
  treePositions.forEach(([x, z], i) => {
    const sc = 0.75 + ((i * 17) % 7) * 0.1;
    dummy.position.set(x, 2.6, z); dummy.scale.set(1, 1, 1); dummy.rotation.set(0, i, 0); dummy.updateMatrix(); trunks.setMatrixAt(i, dummy.matrix);
    dummy.position.set(x, 7.0 * sc, z); dummy.scale.set(sc, sc * 0.95, sc); dummy.updateMatrix(); canopies.setMatrixAt(i, dummy.matrix);
  });
  trunks.instanceMatrix.needsUpdate = true; canopies.instanceMatrix.needsUpdate = true;
  scene.add(trunks, canopies);
  registerLod(canopies, 950, 260);

  const lampPos = [];
  for (let z = -440; z <= 320; z += 44) lampPos.push([-14, z], [14, z]);
  for (let i = 0; i <= 5; i++) {
    const t = i / 5;
    lampPos.push([-160 + (-432 - -160) * t + 7, 875 + (1024 - 875) * t]);
  }
  const poleIM = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.14, 0.2, 7.8, 6), darkSteelMat, lampPos.length);
  const bulbIM = new THREE.InstancedMesh(new THREE.SphereGeometry(0.52, 8, 6), new THREE.MeshBasicMaterial({ color: 0xffe4b0 }), lampPos.length);
  lampPos.forEach(([x, z], i) => {
    dummy.position.set(x, 3.9, z); dummy.scale.set(1, 1, 1); dummy.updateMatrix(); poleIM.setMatrixAt(i, dummy.matrix);
    dummy.position.set(x, 7.9, z); dummy.updateMatrix(); bulbIM.setMatrixAt(i, dummy.matrix);
  });
  poleIM.instanceMatrix.needsUpdate = true; bulbIM.instanceMatrix.needsUpdate = true;
  scene.add(poleIM, bulbIM);

  // --- Explorable Unmanned Shop Kiosks ---
  SHOPS.forEach((s) => {
    const g = new THREE.Group(); g.position.set(s.x, 0, s.z);
    const col = new THREE.Color(s.color);
    const kiosk = new THREE.Mesh(new THREE.BoxGeometry(7.2, 4.2, 5.4), darkSteelMat);
    kiosk.position.y = 2.1; g.add(kiosk);
    const canopy = new THREE.Mesh(new THREE.BoxGeometry(9.2, 0.55, 7.2), new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 1.8, roughness: 0.2 }));
    canopy.position.y = 4.4; g.add(canopy);
    const ring = new THREE.Mesh(new THREE.RingGeometry(4.2, 4.85, 32), new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.88 }));
    ring.rotation.x = -Math.PI / 2; ring.position.y = 0.14; g.add(ring);
    const beacon = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.16, 22, 8), new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.26 }));
    beacon.position.y = 11; g.add(beacon);
    scene.add(g);
  });

  // --- Collectible Golden Spoke Stars ---
  const starCoords = [
    [0, -18], [0, -140], [20, -290], [0, 180], [0, 295],
    [120, 300], [215, 275], [-60, 510], [-135, 735],
    [160, 765], [270, 785], [395, 810],
    [-230, 915], [-330, 970], [-420, 1020], [-465, 1045],
  ];
  const starMat = new THREE.MeshStandardMaterial({ color: 0xffd166, emissive: 0xffa800, emissiveIntensity: 0.72, metalness: 0.88, roughness: 0.22 });
  const starGeo = new THREE.OctahedronGeometry(1.45, 0);
  starCoords.forEach(([sx, sz], i) => {
    const m = new THREE.Mesh(starGeo, starMat);
    m.position.set(sx, 1.9, sz); scene.add(m);
    world.stars.push({ id: i, x: sx, z: sz, collected: false, mesh: m });
  });

  const results = await Promise.all(heroJobs);
  world.heroLoaded = results.filter(Boolean).length;
  return world;
}

export function applyWorldMood(world, mood) {
  if (world.waterUniforms) {
    world.waterUniforms.uDeep.value.set(mood.waterDeep);
    world.waterUniforms.uShallow.value.set(mood.waterShallow);
    world.waterUniforms.uSunTint.value.set(mood.waterSunTint);
    world.waterUniforms.uSunDir.value.set(...mood.sunPos).normalize();
    world.waterUniforms.uFogColor.value.set(mood.fogColor);
    world.waterUniforms.uFogDensity.value = mood.fogDensity;
  }
  if (world.asphaltMat) world.asphaltMat.roughness = mood.asphaltRoughness;
  world.windowEmissiveMats.forEach(({ mat, mult }) => { mat.emissiveIntensity = mood.windowEmissive * mult; });
  world.billboardMats.forEach(({ mat, mult }) => { mat.emissiveIntensity = mood.billboardBoost * mult; });
  world.neonMats.forEach(({ mat, mult }) => { mat.emissiveIntensity = mood.neonEmissive * mult; });
}

export function resolveCollisions(x, z, radius, colliders) {
  let nx = x, nz = z;
  for (let i = 0; i < colliders.length; i++) {
    const c = colliders[i];
    const cx = Math.max(c.minX, Math.min(nx, c.maxX));
    const cz = Math.max(c.minZ, Math.min(nz, c.maxZ));
    const dx = nx - cx, dz = nz - cz;
    const distSq = dx * dx + dz * dz;
    if (distSq < radius * radius) {
      const dist = Math.sqrt(distSq) || 0.001;
      const push = radius - dist;
      nx += (dx / dist) * push; nz += (dz / dist) * push;
    }
  }
  return [nx, nz];
}
