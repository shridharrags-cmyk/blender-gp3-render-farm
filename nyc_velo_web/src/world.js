// All-NYC Open World Builder: Real OSM GIS Footprints + Hand-Crafted Hero Landmarks
// + Frustum/Distance LOD Culling + GPU Instancing for Tablet 60fps
import * as THREE from '../vendor/three.module.js';
import {
  createFacadeSet,
  createWetAsphaltSet,
  createRoadStripeTexture,
  createProceduralBillboard,
} from './textures.js';

// Harmonious real-to-game coordinate compression:
// 1:1 scale inside Times Square hero zone, compressed smoothly across Manhattan & Harbor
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
  { id: 'brooklyn_bridge', name: 'BROOKLYN BRIDGE · EAST RIVER', x: 185, z: 760, r: 220 },
  { id: 'dumbo', name: 'DUMBO · BROOKLYN WATERFRONT', x: 420, z: 810, r: 170 },
  { id: 'liberty', name: 'LIBERTY ISLAND · NY HARBOR', x: -510, z: 1055, r: 170 },
];

export const SHOPS = [
  { id: 'velo_lab', name: 'Broadway Velo Lab', kind: 'bike', x: -48, z: -12, radius: 14, color: '#00f0ff', subtitle: 'Paint · Underglow · Lights' },
  { id: 'espresso_kiosk', name: 'Duffy Espresso Kiosk', kind: 'kiosk', x: 38, z: -34, radius: 13, color: '#ff2e97', subtitle: 'Nitro Boost · Brass Bell' },
  { id: 'harbor_pier', name: 'Liberty Harbor Pier', kind: 'warp', x: -445, z: 1030, radius: 16, color: '#ffb703', subtitle: 'Scenic Warp Beacons' },
];

export const WARP_POINTS = [
  { id: 'times_square', label: 'Times Square', x: 0, z: 18, yaw: 0 },
  { id: 'central_park', label: 'Central Park', x: 20, z: -290, yaw: Math.PI },
  { id: 'empire_state', label: 'Empire State', x: 22, z: 300, yaw: 0 },
  { id: 'one_wtc', label: 'One WTC', x: -115, z: 720, yaw: Math.PI * 0.5 },
  { id: 'brooklyn_bridge', label: 'Brooklyn Bridge', x: 160, z: 755, yaw: -Math.PI * 0.5 },
  { id: 'liberty', label: 'Statue of Liberty', x: -458, z: 1045, yaw: Math.PI * 0.72 },
];

export async function buildNYCWorld(scene, mood, onProgress) {
  onProgress?.('Loading real OpenStreetMap NYC data…');
  let gis = { buildings: [], roads: [], parks: [] };
  try {
    const res = await fetch('assets/nyc_gis_data.json');
    if (res.ok) gis = await res.json();
  } catch {
    // Fallback gracefully if JSON missing
  }

  const world = {
    colliders: [],
    lodGroups: [],
    stars: [],
    billboardMats: [],
    neonMats: [],
    facadeMats: [],
    windowEmissiveMats: [],
    waterUniforms: null,
    asphaltMat: null,
    lampMats: [],
    nyBall: null,
    torchFlame: null,
    starMeshes: [],
    gisStats: {
      realBuildings: gis.buildings?.length || 0,
      realRoads: gis.roads?.length || 0,
    },
    shops: SHOPS,
    warpPoints: WARP_POINTS,
    districts: DISTRICTS,
    minimapRoads: [],
  };

  // --- Shared procedural PBR textures ---
  const facadeGlass = createFacadeSet('glass', 101);
  const facadeDeco = createFacadeSet('deco', 202);
  const facadeBrick = createFacadeSet('brick', 303);
  const facadeFidi = createFacadeSet('fidi', 404);
  const asphaltTex = createWetAsphaltSet();
  const roadAveTex = createRoadStripeTexture('avenue');
  const roadBridgeTex = createRoadStripeTexture('bridge');
  const roadCauseTex = createRoadStripeTexture('causeway');

  const makeFacadeMat = (set, tint, rough, metal, emInt = 1.0) => {
    const m = new THREE.MeshStandardMaterial({
      color: tint,
      map: set.map,
      emissive: new THREE.Color('#ffdfb0'),
      emissiveMap: set.emissiveMap,
      emissiveIntensity: mood.windowEmissive * emInt,
      roughness: rough,
      roughnessMap: set.roughnessMap,
      metalness: metal,
    });
    world.windowEmissiveMats.push({ mat: m, mult: emInt });
    world.facadeMats.push(m);
    return m;
  };

  const matGlass = makeFacadeMat(facadeGlass, '#b7d4f2', 0.28, 0.55, 1.15);
  const matDeco = makeFacadeMat(facadeDeco, '#d8cab4', 0.68, 0.14, 0.72);
  const matBrick = makeFacadeMat(facadeBrick, '#c99382', 0.78, 0.08, 0.65);
  const matFidi = makeFacadeMat(facadeFidi, '#a4c4e8', 0.22, 0.66, 1.05);

  const registerLod = (obj, maxDist = 0, radius = 60) => {
    world.lodGroups.push({ obj, maxDist, radius, center: obj.position.clone() });
  };
  const addCollider = (cx, cz, hw, hd) => {
    world.colliders.push({ minX: cx - hw, maxX: cx + hw, minZ: cz - hd, maxZ: cz + hd });
  };

  // --- Animated GLSL NY Harbor / Hudson / East River Water ---
  const waterGeo = new THREE.PlaneGeometry(5200, 5200, 1, 1);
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
  const waterMat = new THREE.ShaderMaterial({
    uniforms: waterUniforms,
    vertexShader: `
      varying vec3 vWorld;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorld = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform vec3 uDeep;
      uniform vec3 uShallow;
      uniform vec3 uSunTint;
      uniform vec3 uSunDir;
      uniform vec3 uFogColor;
      uniform float uFogDensity;
      varying vec3 vWorld;
      void main() {
        vec2 p = vWorld.xz * 0.045;
        float w1 = sin(p.x * 1.7 + uTime * 1.2 + cos(p.y * 1.3 - uTime * 0.8));
        float w2 = cos(p.y * 2.3 - uTime * 1.5 + sin(p.x * 1.9 + uTime * 0.6));
        float w3 = sin((p.x + p.y) * 3.1 + uTime * 2.1);
        vec3 n = normalize(vec3((w1 + w3 * 0.5) * 0.075, 1.0, (w2 - w3 * 0.5) * 0.075));
        vec3 v = normalize(cameraPosition - vWorld);
        float fres = pow(1.0 - max(dot(v, n), 0.0), 3.6);
        vec3 h = normalize(normalize(uSunDir) + v);
        float spec = pow(max(dot(n, h), 0.0), 96.0);
        float dist = length(cameraPosition - vWorld);
        vec3 col = mix(uDeep, uShallow, fres * 0.78 + 0.14);
        col += uSunTint * (spec * 1.4 + fres * 0.25);
        float fogAmt = 1.0 - exp(-uFogDensity * uFogDensity * dist * dist);
        col = mix(col, uFogColor, clamp(fogAmt, 0.0, 1.0));
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  const water = new THREE.Mesh(waterGeo, waterMat);
  water.rotation.x = -Math.PI / 2;
  water.position.y = -2.2;
  water.frustumCulled = false;
  scene.add(water);

  // --- Manhattan Island Deck (Battery Park to Central Park) ---
  const asphaltMat = new THREE.MeshStandardMaterial({
    color: 0x3b4252,
    map: asphaltTex.map,
    roughnessMap: asphaltTex.roughnessMap,
    roughness: mood.asphaltRoughness,
    metalness: 0.22,
  });
  world.asphaltMat = asphaltMat;

  const manhattanShape = new THREE.Shape();
  manhattanShape.moveTo(-290, -520); // Upper West
  manhattanShape.lineTo(350, -520);  // Upper East
  manhattanShape.lineTo(340, 260);   // Midtown East
  manhattanShape.lineTo(240, 620);   // Lower East Side
  manhattanShape.lineTo(75, 840);    // Brooklyn Bridge Approach
  manhattanShape.lineTo(-140, 915);  // Battery Park Tip
  manhattanShape.lineTo(-275, 790);  // Hudson Pier South
  manhattanShape.lineTo(-300, 320);  // Chelsea / Hudson Yards
  manhattanShape.closePath();

  const manhattanGeo = new THREE.ExtrudeGeometry(manhattanShape, { depth: 2.2, bevelEnabled: false });
  manhattanGeo.rotateX(Math.PI / 2);
  const manhattan = new THREE.Mesh(manhattanGeo, asphaltMat);
  manhattan.position.y = 0.0;
  manhattan.receiveShadow = true;
  scene.add(manhattan);

  // Brooklyn / DUMBO waterfront landmass across East River
  const bkMat = new THREE.MeshStandardMaterial({ color: 0x262c38, roughness: 0.72, metalness: 0.1 });
  const brooklynLand = new THREE.Mesh(new THREE.BoxGeometry(580, 2.2, 820), bkMat);
  brooklynLand.position.set(610, -1.1, 790);
  brooklynLand.receiveShadow = true;
  scene.add(brooklynLand);

  // Seawall glowing edge strip along Battery Park & Hudson Greenway
  const trimMat = new THREE.MeshStandardMaterial({
    color: 0xd0d6e0,
    roughness: 0.5,
    metalness: 0.2,
  });
  const seawall = new THREE.Mesh(new THREE.BoxGeometry(595, 0.7, 3.2), trimMat);
  seawall.position.set(30, 0.2, -518);
  scene.add(seawall);

  // --- Central Park South (Lush lawn, paved bike loop, trees) ---
  const parkGroup = new THREE.Group();
  const grassMat = new THREE.MeshStandardMaterial({ color: 0x234f36, roughness: 0.92, metalness: 0.0 });
  const parkGround = new THREE.Mesh(new THREE.BoxGeometry(440, 0.35, 290), grassMat);
  parkGround.position.set(35, 0.06, -370);
  parkGround.receiveShadow = true;
  parkGroup.add(parkGround);

  // Central Park Reservoir lake
  const pond = new THREE.Mesh(
    new THREE.CircleGeometry(52, 24),
    new THREE.MeshStandardMaterial({ color: 0x103354, roughness: 0.12, metalness: 0.78 })
  );
  pond.rotation.x = -Math.PI / 2;
  pond.position.set(95, 0.28, -395);
  parkGroup.add(pond);
  scene.add(parkGroup);

  // --- Rideable Main Boulevards & Connectors ---
  const addRoad = (x1, z1, x2, z2, width, tex, y = 0.05) => {
    const len = Math.hypot(x2 - x1, z2 - z1);
    const mat = new THREE.MeshStandardMaterial({
      map: tex.clone(),
      roughness: 0.42,
      metalness: 0.2,
    });
    mat.map.needsUpdate = true;
    mat.map.repeat.set(1, Math.max(1, len / 18));
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, len), mat);
    mesh.rotation.x = -Math.PI / 2;
    mesh.rotation.z = -Math.atan2(x2 - x1, z2 - z1);
    mesh.position.set((x1 + x2) / 2, y, (z1 + z2) / 2);
    mesh.receiveShadow = true;
    scene.add(mesh);
    world.minimapRoads.push([x1, z1, x2, z2, width]);
    return mesh;
  };

  // Broadway / 7th Ave spine (Times Square -> ESB -> FiDi -> Battery Park)
  addRoad(0, -490, 0, 340, 26, roadAveTex);         // Midtown spine
  addRoad(0, 340, -140, 740, 24, roadAveTex);       // Broadway south to One WTC
  addRoad(-140, 740, -160, 880, 24, roadAveTex);    // Battery Park
  addRoad(-240, 0, 240, 0, 22, roadAveTex);         // 42nd Street crosstown
  addRoad(-200, 300, 280, 300, 20, roadAveTex);     // 34th Street / Empire State
  addRoad(-210, -230, 250, -230, 20, roadAveTex);   // Central Park South
  addRoad(-255, -450, -255, 810, 18, roadAveTex);   // Hudson River Greenway
  addRoad(250, -460, 250, 320, 18, roadAveTex);     // Lexington/Park Ave
  addRoad(-150, 740, 110, 755, 22, roadAveTex);     // FiDi -> Brooklyn Bridge
  // Brooklyn Bridge scenic timber bikeway crossing East River!
  addRoad(110, 755, 430, 815, 20, roadBridgeTex, 0.25);
  // Liberty Island Scenic Harbor Bike Causeway (ride directly to Statue of Liberty!)
  addRoad(-160, 875, -455, 1045, 16, roadCauseTex, 0.35);

  // Causeway deck underside & glowing cyan railing lights
  const causeLen = Math.hypot(-455 - -160, 1045 - 875);
  const causeAngle = Math.atan2(-455 - -160, 1045 - 875);
  const railMat = new THREE.MeshStandardMaterial({
    color: 0x00f0ff,
    emissive: 0x00d9ff,
    emissiveIntensity: mood.neonEmissive * 0.75,
    roughness: 0.25,
  });
  world.neonMats.push({ mat: railMat, mult: 0.75 });
  const causeGroup = new THREE.Group();
  causeGroup.position.set((-160 - 455) / 2, 0.1, (875 + 1045) / 2);
  causeGroup.rotation.y = causeAngle;
  const deckBase = new THREE.Mesh(new THREE.BoxGeometry(17.5, 1.4, causeLen), bkMat);
  deckBase.position.y = -0.55;
  causeGroup.add(deckBase);
  [-8.2, 8.2].forEach((rx) => {
    const rail = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.35, causeLen), railMat);
    rail.position.set(rx, 0.95, 0);
    causeGroup.add(rail);
  });
  for (let i = -3; i <= 3; i++) {
    const pier = new THREE.Mesh(new THREE.CylinderGeometry(1.1, 1.4, 5.2, 8), trimMat);
    pier.position.set(0, -3.2, (i / 3.5) * causeLen * 0.5);
    causeGroup.add(pier);
  }
  scene.add(causeGroup);

  // --- Liberty Island (Circular seawall + promenade) ---
  const libGroup = new THREE.Group();
  libGroup.position.set(-510, 0, 1055);
  const libLand = new THREE.Mesh(new THREE.CylinderGeometry(92, 98, 2.8, 24), grassMat);
  libLand.position.y = -1.2;
  libLand.receiveShadow = true;
  libGroup.add(libLand);
  const libPlaza = new THREE.Mesh(new THREE.CylinderGeometry(64, 64, 0.4, 24), trimMat);
  libPlaza.position.y = 0.08;
  libPlaza.receiveShadow = true;
  libGroup.add(libPlaza);
  scene.add(libGroup);

  // =========================================================================
  // HERO LANDMARK 1: TIMES SQUARE BOWTIE (One Times Square + TKTS + LEDs)
  // =========================================================================
  onProgress?.('Sculpting Times Square Bowtie & LED canyons…');
  const tsGroup = new THREE.Group();
  tsGroup.name = 'TimesSquareHero';

  // Load AI Studio / Nano Banana billboard textures (fallback to crisp procedural!)
  const texLoader = new THREE.TextureLoader();
  const bbFiles = [
    'assets/billboards/ts_billboard_fashion.png',
    'assets/billboards/ts_billboard_ocean.png',
    'assets/billboards/ts_billboard_velo.png',
    'assets/billboards/ts_billboard_sunset.png',
  ];
  const bbTextures = bbFiles.map((path, i) => {
    const fallback = createProceduralBillboard(i);
    texLoader.load(
      path,
      (loaded) => {
        loaded.colorSpace = THREE.SRGBColorSpace;
        loaded.anisotropy = 4;
        world.billboardMats.filter((b) => b.idx === i).forEach((b) => {
          b.mat.map = loaded;
          b.mat.emissiveMap = loaded;
          b.mat.needsUpdate = true;
        });
      },
      undefined,
      () => {}
    );
    return fallback;
  });

  const makeBBMat = (idx, mult = 1.0) => {
    const m = new THREE.MeshStandardMaterial({
      map: bbTextures[idx],
      emissive: new THREE.Color('#ffffff'),
      emissiveMap: bbTextures[idx],
      emissiveIntensity: mood.billboardBoost * mult,
      roughness: 0.2,
      metalness: 0.1,
    });
    world.billboardMats.push({ idx, mat: m, mult });
    return m;
  };

  // One Times Square tapered billboard stack (south end of Bowtie, clear of road!)
  const ots = new THREE.Group();
  ots.position.set(0, 0, 82);
  const otsBase = new THREE.Mesh(new THREE.BoxGeometry(24, 96, 18), matGlass);
  otsBase.position.y = 48;
  otsBase.castShadow = true;
  ots.add(otsBase);
  const otsTop = new THREE.Mesh(new THREE.BoxGeometry(19, 26, 14), matDeco);
  otsTop.position.y = 109;
  ots.add(otsTop);
  // Iconic billboard stack facing north down the Bowtie!
  for (let i = 0; i < 4; i++) {
    const screen = new THREE.Mesh(new THREE.PlaneGeometry(22.5, 19), makeBBMat(i, 1.15));
    screen.position.set(0, 22 + i * 21, -9.3);
    screen.rotation.y = Math.PI;
    ots.add(screen);
  }
  // Pole + glowing New Year's Ball!
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.7, 28, 10), new THREE.MeshStandardMaterial({ color: 0xdfe6ee, metalness: 0.9, roughness: 0.2 }));
  pole.position.y = 136;
  ots.add(pole);
  const nyBallMat = new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0x8be9fd, emissiveIntensity: 3.0, roughness: 0.1, metalness: 0.8 });
  const nyBall = new THREE.Mesh(new THREE.IcosahedronGeometry(3.6, 1), nyBallMat);
  nyBall.position.y = 148;
  ots.add(nyBall);
  world.nyBall = nyBall;
  tsGroup.add(ots);
  addCollider(0, 82, 14, 11);

  // TKTS Duffy Square glowing ruby-red stepped glass staircase (north of Bowtie!)
  const tktsGroup = new THREE.Group();
  tktsGroup.position.set(0, 0, -68);
  const tktsRedMat = new THREE.MeshPhysicalMaterial({
    color: 0xe11d48,
    emissive: 0xff0f43,
    emissiveIntensity: mood.neonEmissive * 0.92,
    roughness: 0.16,
    metalness: 0.15,
    clearcoat: 1.0,
  });
  world.neonMats.push({ mat: tktsRedMat, mult: 0.92 });
  const steps = 16;
  for (let i = 0; i < steps; i++) {
    const w = 16 + (i / steps) * 10;
    const step = new THREE.Mesh(new THREE.BoxGeometry(w, 0.42, 1.4), tktsRedMat);
    step.position.set(0, 0.21 + i * 0.42, 11 - i * 1.25);
    tktsGroup.add(step);
  }
  const tktsCore = new THREE.Mesh(
    new THREE.BoxGeometry(24, 6.2, 6),
    new THREE.MeshStandardMaterial({ color: 0x151822, roughness: 0.35, metalness: 0.6 })
  );
  tktsCore.position.set(0, 3.1, -11.5);
  tktsGroup.add(tktsCore);
  tsGroup.add(tktsGroup);
  addCollider(0, -76, 14, 14);

  // Flanking Times Square skyscraper walls with giant curved & flat animated LED screens!
  const flankSpecs = [
    { x: -46, z: 24, w: 30, h: 122, d: 34, side: 1, bb: 0 },
    { x: -48, z: -26, w: 32, h: 138, d: 36, side: 1, bb: 1 },
    { x: -46, z: -76, w: 30, h: 112, d: 32, side: 1, bb: 2 },
    { x: 46, z: 24, w: 30, h: 134, d: 34, side: -1, bb: 3 },
    { x: 48, z: -26, w: 32, h: 126, d: 36, side: -1, bb: 0 },
    { x: 46, z: -76, w: 30, h: 145, d: 32, side: -1, bb: 1 },
  ];
  flankSpecs.forEach((f, idx) => {
    const tower = new THREE.Mesh(new THREE.BoxGeometry(f.w, f.h, f.d), idx % 2 === 0 ? matGlass : matFidi);
    tower.position.set(f.x, f.h / 2, f.z);
    tower.castShadow = true;
    tower.receiveShadow = true;
    tsGroup.add(tower);

    // Lower curved/angled giant LED billboard wrap facing Broadway!
    const screen = new THREE.Mesh(new THREE.PlaneGeometry(f.d * 0.88, 28), makeBBMat(f.bb, 1.1));
    screen.position.set(f.x + f.side * (f.w / 2 + 0.45), 24, f.z);
    screen.rotation.y = f.side > 0 ? Math.PI / 2 : -Math.PI / 2;
    tsGroup.add(screen);

    const upperScreen = new THREE.Mesh(new THREE.PlaneGeometry(f.d * 0.72, 20), makeBBMat((f.bb + 2) % 4, 0.95));
    upperScreen.position.set(f.x + f.side * (f.w / 2 + 0.45), 54, f.z);
    upperScreen.rotation.y = f.side > 0 ? Math.PI / 2 : -Math.PI / 2;
    tsGroup.add(upperScreen);

    // Glowing neon ticker ribbon
    const ribbonCol = idx % 2 === 0 ? '#00f0ff' : '#ff2e97';
    const rMat = new THREE.MeshBasicMaterial({ color: ribbonCol });
    const ribbon = new THREE.Mesh(new THREE.BoxGeometry(0.6, 1.4, f.d + 0.6), rMat);
    ribbon.position.set(f.x + f.side * (f.w / 2 + 0.4), 8.2, f.z);
    tsGroup.add(ribbon);

    addCollider(f.x, f.z, f.w / 2 + 1.5, f.d / 2 + 1.5);
  });

  // Ground-level subtle ambient billboard bounce pools (ZERO shadow cost!)
  const tsPinkGlow = new THREE.PointLight(0xff2e97, 36, 110, 1.6);
  tsPinkGlow.position.set(22, 18, -12);
  tsGroup.add(tsPinkGlow);
  const tsCyanGlow = new THREE.PointLight(0x00e5ff, 36, 110, 1.6);
  tsCyanGlow.position.set(-22, 18, 12);
  tsGroup.add(tsCyanGlow);
  const tsGoldGlow = new THREE.PointLight(0xffb703, 28, 95, 1.6);
  tsGoldGlow.position.set(0, 14, 52);
  tsGroup.add(tsGoldGlow);

  scene.add(tsGroup);

  // =========================================================================
  // HERO LANDMARK 2: STATUE OF LIBERTY & FORT WOOD STAR PEDESTAL
  // =========================================================================
  onProgress?.('Sculpting Statue of Liberty & NY Harbor…');
  const liberty = new THREE.Group();
  liberty.position.set(-510, 0, 1055);
  liberty.rotation.y = Math.PI * 0.25; // Facing Manhattan skyline & harbor

  const stoneMat = new THREE.MeshStandardMaterial({ color: 0xbcb3a4, roughness: 0.78, metalness: 0.08 });
  const graniteMat = new THREE.MeshStandardMaterial({ color: 0xcabfaf, roughness: 0.68, metalness: 0.1 });
  const copperMat = new THREE.MeshStandardMaterial({ color: 0x5aa392, roughness: 0.44, metalness: 0.36 });
  const goldMat = new THREE.MeshStandardMaterial({ color: 0xffd166, emissive: 0xff9f1c, emissiveIntensity: 2.2, roughness: 0.18, metalness: 0.9 });

  // 11-pointed Fort Wood star bastion
  const starShape = new THREE.Shape();
  const pts = 11;
  for (let i = 0; i < pts * 2; i++) {
    const r = i % 2 === 0 ? 34 : 24;
    const a = (i / (pts * 2)) * Math.PI * 2;
    if (i === 0) starShape.moveTo(Math.cos(a) * r, Math.sin(a) * r);
    else starShape.lineTo(Math.cos(a) * r, Math.sin(a) * r);
  }
  starShape.closePath();
  const fortGeo = new THREE.ExtrudeGeometry(starShape, { depth: 11, bevelEnabled: false });
  fortGeo.rotateX(Math.PI / 2);
  const fort = new THREE.Mesh(fortGeo, stoneMat);
  fort.position.y = 11;
  fort.castShadow = true;
  fort.receiveShadow = true;
  liberty.add(fort);

  // Neoclassical granite pedestal tiers
  const ped1 = new THREE.Mesh(new THREE.BoxGeometry(24, 24, 24), graniteMat);
  ped1.position.y = 23;
  ped1.castShadow = true;
  liberty.add(ped1);
  const pedCornice = new THREE.Mesh(new THREE.BoxGeometry(27, 4, 27), stoneMat);
  pedCornice.position.y = 36;
  liberty.add(pedCornice);
  const ped2 = new THREE.Mesh(new THREE.BoxGeometry(19, 10, 19), graniteMat);
  ped2.position.y = 43;
  liberty.add(ped2);

  // Lady Liberty sculpted draped figure (layered tapered cylinders + flute folds)
  const robeBot = new THREE.Mesh(new THREE.CylinderGeometry(5.6, 8.8, 22, 16), copperMat);
  robeBot.position.y = 58;
  robeBot.castShadow = true;
  liberty.add(robeBot);
  const robeTop = new THREE.Mesh(new THREE.CylinderGeometry(4.2, 5.8, 18, 14), copperMat);
  robeTop.position.y = 77;
  liberty.add(robeTop);
  // Classical draped cloak flutes
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    const fold = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 1.35, 34, 8), copperMat);
    fold.position.set(Math.cos(a) * 5.2, 66, Math.sin(a) * 5.2);
    fold.rotation.z = Math.cos(a) * -0.06;
    liberty.add(fold);
  }
  // Head & iconic 7-ray sunburst crown
  const head = new THREE.Mesh(new THREE.SphereGeometry(3.4, 16, 12), copperMat);
  head.position.y = 90;
  liberty.add(head);
  for (let i = -3; i <= 3; i++) {
    const ray = new THREE.Mesh(new THREE.ConeGeometry(0.45, 5.6, 5), copperMat);
    const a = i * 0.36;
    ray.position.set(Math.sin(a) * 4.4, 92.8 + Math.cos(a) * 1.4, 1.1);
    ray.rotation.z = -a * 1.05;
    ray.rotation.x = 0.25;
    liberty.add(ray);
  }
  // Raised right arm & golden glowing torch flame!
  const rightArm = new THREE.Mesh(new THREE.CylinderGeometry(1.15, 1.75, 22, 10), copperMat);
  rightArm.position.set(6.5, 96, 1.0);
  rightArm.rotation.z = -0.18;
  liberty.add(rightArm);
  const torchCup = new THREE.Mesh(new THREE.CylinderGeometry(1.9, 0.85, 3.2, 10), goldMat);
  torchCup.position.set(8.6, 107.5, 1.0);
  liberty.add(torchCup);
  const flame = new THREE.Mesh(new THREE.ConeGeometry(2.1, 6.2, 10), goldMat);
  flame.position.set(8.6, 112.0, 1.0);
  liberty.add(flame);
  world.torchFlame = flame;
  const torchGlow = new THREE.PointLight(0xffb740, 48, 120, 1.5);
  torchGlow.position.set(8.6, 114, 1.0);
  liberty.add(torchGlow);
  // Left arm & tabula ansata tablet
  const leftArm = new THREE.Mesh(new THREE.CylinderGeometry(1.2, 1.5, 11, 8), copperMat);
  leftArm.position.set(-5.5, 81, 2.2);
  leftArm.rotation.z = 0.52;
  liberty.add(leftArm);
  const tablet = new THREE.Mesh(new THREE.BoxGeometry(3.2, 6.2, 1.1), copperMat);
  tablet.position.set(-6.4, 80, 4.2);
  tablet.rotation.set(0.2, 0.4, 0.15);
  liberty.add(tablet);

  scene.add(liberty);
  addCollider(-510, 1055, 32, 32);

  // =========================================================================
  // HERO LANDMARK 3: EMPIRE STATE BUILDING (Art Deco setbacks + lit spire)
  // =========================================================================
  const esb = new THREE.Group();
  esb.position.set(-48, 0, 340);
  const esbTiers = [
    { w: 54, d: 38, h: 48, y: 24 },
    { w: 42, d: 30, h: 118, y: 107 },
    { w: 28, d: 22, h: 46, y: 189 },
    { w: 18, d: 16, h: 24, y: 224 },
  ];
  esbTiers.forEach((t) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(t.w, t.h, t.d), matDeco);
    m.position.y = t.y;
    m.castShadow = true;
    esb.add(m);
  });
  const esbMast = new THREE.Mesh(new THREE.CylinderGeometry(2.5, 6.5, 48, 12), new THREE.MeshStandardMaterial({ color: 0xe6edf5, emissive: 0xffd166, emissiveIntensity: 0.75, metalness: 0.85, roughness: 0.25 }));
  esbMast.position.y = 260;
  esb.add(esbMast);
  const esbSpire = new THREE.Mesh(new THREE.CylinderGeometry(0.4, 1.2, 38, 8), new THREE.MeshBasicMaterial({ color: 0xffe6a0 }));
  esbSpire.position.y = 300;
  esb.add(esbSpire);
  scene.add(esb);
  addCollider(-48, 340, 29, 21);

  // =========================================================================
  // HERO LANDMARK 4: CHRYSLER BUILDING (7-Arch Sunburst Crown)
  // =========================================================================
  const chrys = new THREE.Group();
  chrys.position.set(255, 0, 270);
  const cBase = new THREE.Mesh(new THREE.BoxGeometry(36, 130, 36), matDeco);
  cBase.position.y = 65;
  chrys.add(cBase);
  const cMid = new THREE.Mesh(new THREE.BoxGeometry(24, 52, 24), matDeco);
  cMid.position.y = 156;
  chrys.add(cMid);
  const crownMat = new THREE.MeshStandardMaterial({ color: 0xdfe7f0, emissive: 0xc2e9ff, emissiveIntensity: 0.55, metalness: 0.94, roughness: 0.16 });
  for (let i = 0; i < 6; i++) {
    const r = 13 - i * 1.9;
    const dome = new THREE.Mesh(new THREE.SphereGeometry(r, 12, 8, 0, Math.PI * 2, 0, Math.PI * 0.55), crownMat);
    dome.position.y = 182 + i * 7.5;
    chrys.add(dome);
  }
  const cNeedle = new THREE.Mesh(new THREE.ConeGeometry(1.1, 46, 6), crownMat);
  cNeedle.position.y = 248;
  chrys.add(cNeedle);
  scene.add(chrys);
  addCollider(255, 270, 20, 20);

  // =========================================================================
  // HERO LANDMARK 5: ONE WORLD TRADE CENTER (Chamfered Rotating Obelisk)
  // =========================================================================
  const owtc = new THREE.Group();
  owtc.position.set(-195, 0, 725);
  const wtcPod = new THREE.Mesh(new THREE.BoxGeometry(44, 42, 44), new THREE.MeshStandardMaterial({ color: 0x9fb2c7, metalness: 0.65, roughness: 0.3 }));
  wtcPod.position.y = 21;
  owtc.add(wtcPod);
  const wtcShaft = new THREE.Mesh(new THREE.CylinderGeometry(19, 28, 248, 8), matFidi);
  wtcShaft.position.y = 166;
  wtcShaft.rotation.y = Math.PI / 8;
  wtcShaft.castShadow = true;
  owtc.add(wtcShaft);
  const wtcSpire = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 2.1, 68, 8), new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0x80d8ff, emissiveIntensity: 1.6, metalness: 0.9, roughness: 0.15 }));
  wtcSpire.position.y = 324;
  owtc.add(wtcSpire);
  scene.add(owtc);
  addCollider(-195, 725, 24, 24);

  // =========================================================================
  // HERO LANDMARK 6: BROOKLYN BRIDGE (Gothic Twin Towers + Catenary Cables)
  // =========================================================================
  const bb = new THREE.Group();
  const bbAngle = Math.atan2(430 - 110, 815 - 755);
  const bbLen = Math.hypot(430 - 110, 815 - 755);
  bb.position.set((110 + 430) / 2, 0, (755 + 815) / 2);
  bb.rotation.y = bbAngle;

  const towerOffsets = [-bbLen * 0.25, bbLen * 0.25];
  towerOffsets.forEach((tz) => {
    const tGroup = new THREE.Group();
    tGroup.position.set(0, 0, tz);
    // Three Gothic stone piers creating iconic twin arches!
    [-10.5, 0, 10.5].forEach((px) => {
      const pier = new THREE.Mesh(new THREE.BoxGeometry(3.8, 62, 7.5), stoneMat);
      pier.position.set(px, 29, 0);
      pier.castShadow = true;
      tGroup.add(pier);
    });
    const lintel = new THREE.Mesh(new THREE.BoxGeometry(26, 11, 8.2), stoneMat);
    lintel.position.set(0, 56, 0);
    tGroup.add(lintel);
    const cornice = new THREE.Mesh(new THREE.BoxGeometry(28.5, 2.8, 9.5), stoneMat);
    cornice.position.set(0, 62.5, 0);
    tGroup.add(cornice);
    bb.add(tGroup);
  });

  // Main sweeping suspension cables + diagonal stay cables
  const cableMat = new THREE.MeshBasicMaterial({ color: 0xffe4b5 });
  [-10.2, 10.2].forEach((cx) => {
    const ptsArr = [];
    for (let i = 0; i <= 24; i++) {
      const t = i / 24;
      const z = (t - 0.5) * bbLen;
      const norm = Math.abs(t - 0.5) * 2;
      let y;
      if (norm < 0.5) y = 16 + Math.pow(norm * 2, 1.8) * 44;
      else y = 10 + Math.pow((1 - norm) * 2, 1.8) * 50;
      ptsArr.push(new THREE.Vector3(cx, y, z));
    }
    const curve = new THREE.CatmullRomCurve3(ptsArr);
    const cable = new THREE.Mesh(new THREE.TubeGeometry(curve, 32, 0.42, 6, false), cableMat);
    bb.add(cable);

    // Subtle vertical suspender rods
    for (let i = 1; i < 24; i += 2) {
      const pt = ptsArr[i];
      const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, pt.y - 1, 4), cableMat);
      rod.position.set(cx, pt.y / 2, pt.z);
      bb.add(rod);
    }
  });
  scene.add(bb);

  // =========================================================================
  // REAL OPENSTREETMAP MANHATTAN BUILDINGS (Instanced / Batched for Tablet 60fps!)
  // =========================================================================
  onProgress?.('Building real OpenStreetMap Manhattan skyline…');
  const boxGeo = new THREE.BoxGeometry(1, 1, 1);
  const buckets = { glass: [], deco: [], brick: [], fidi: [] };

  const clearOfRoadOrHero = (x, z, w, d) => {
    // Keep Times Square bowtie & main rideable corridors wide open!
    if (Math.abs(x) < 34 && z > -92 && z < 98) return false;
    if (Math.abs(x) < 21 && z > -490 && z < 355) return false; // Broadway/7th Ave
    if (Math.abs(z) < 18 && Math.abs(x) < 250) return false;     // 42nd St
    if (Math.abs(z - 300) < 18 && Math.abs(x) < 280) return false; // 34th St
    if (Math.abs(z + 230) < 18 && Math.abs(x) < 260) return false; // Central Park South
    if (Math.abs(x + 255) < 18) return false;                    // Hudson Greenway
    if (z < -235 && x > -190 && x < 260) return false;           // Central Park interior
    if (Math.hypot(x + 48, z - 340) < 48) return false;          // ESB pad
    if (Math.hypot(x - 255, z - 270) < 42) return false;         // Chrysler pad
    if (Math.hypot(x + 195, z - 725) < 55) return false;         // One WTC pad
    if (Math.hypot(x + 140, z - 740) < 48) return false;         // FiDi plaza
    if (x > 95 && z > 690 && z < 840) return false;              // East River / Bridge mouth
    if (w > 110 || d > 110) return false;
    return true;
  };

  (gis.buildings || []).forEach((b, idx) => {
    const [wx, wz] = mapRealXZ(b.cx, b.cz);
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    b.pts.forEach((p) => {
      const [px, pz] = mapRealXZ(p[0], p[1]);
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (pz < minZ) minZ = pz;
      if (pz > maxZ) maxZ = pz;
    });
    const w = Math.max(12, Math.min(54, maxX - minX));
    const d = Math.max(12, Math.min(54, maxZ - minZ));
    const h = Math.max(18, Math.min(240, b.h * 0.68));
    if (!clearOfRoadOrHero(wx, wz, w, d)) return;

    const bucket = b.zone === 'fidi_wtc'
      ? (idx % 3 === 0 ? 'deco' : 'fidi')
      : b.zone === 'times_square'
        ? (idx % 4 === 0 ? 'brick' : 'glass')
        : (idx % 2 === 0 ? 'deco' : 'brick');
    buckets[bucket].push({ x: wx, z: wz, w, h, d });
    if (Math.hypot(wx, wz) < 520) addCollider(wx, wz, w * 0.5, d * 0.5);
  });

  // Fill realistic Midtown/SoHo corridor density between real GIS clusters
  const fillCoords = [
    [-110, 160, 34, 92, 32, 'glass'], [110, 150, 38, 108, 30, 'deco'],
    [-145, 420, 38, 86, 36, 'brick'], [120, 440, 40, 74, 34, 'brick'],
    [-165, 560, 42, 62, 38, 'brick'], [80, 560, 38, 68, 34, 'deco'],
    [185, -140, 38, 118, 36, 'glass'], [-175, -150, 40, 128, 36, 'glass'],
    [-195, 120, 38, 112, 36, 'glass'], [190, 95, 36, 134, 36, 'fidi'],
    [520, 680, 46, 58, 42, 'brick'], [560, 760, 48, 72, 42, 'glass'],
    [540, 890, 52, 92, 44, 'fidi'], [620, 960, 48, 64, 42, 'brick'],
  ];
  fillCoords.forEach(([x, z, w, h, d, k]) => {
    buckets[k].push({ x, z, w, h, d });
    addCollider(x, z, w * 0.5, d * 0.5);
  });

  // GPU InstancedMesh per facade material = ONLY 4 draw calls for 500+ real NYC skyscrapers!
  const matMap = { glass: matGlass, deco: matDeco, brick: matBrick, fidi: matFidi };
  const dummy = new THREE.Object3D();
  Object.entries(buckets).forEach(([key, arr]) => {
    if (!arr.length) return;
    const im = new THREE.InstancedMesh(boxGeo, matMap[key], arr.length);
    im.castShadow = false; // Tablet 60fps perf budget!
    im.receiveShadow = true;
    arr.forEach((b, i) => {
      dummy.position.set(b.x, b.h / 2, b.z);
      dummy.scale.set(b.w, b.h, b.d);
      dummy.rotation.set(0, 0, 0);
      dummy.updateMatrix();
      im.setMatrixAt(i, dummy.matrix);
    });
    im.instanceMatrix.needsUpdate = true;
    im.computeBoundingSphere();
    scene.add(im);
  });

  // --- 360° Outer NYC Borough Skyline Ring (NJ, Queens, Brooklyn, Bronx, Staten Island) ---
  const horizonMat = new THREE.MeshStandardMaterial({
    color: 0x162238,
    emissive: 0x3b4d75,
    emissiveIntensity: 0.4,
    roughness: 0.65,
    metalness: 0.3,
  });
  const ringCount = 86;
  const horizonIM = new THREE.InstancedMesh(boxGeo, horizonMat, ringCount);
  for (let i = 0; i < ringCount; i++) {
    const a = (i / ringCount) * Math.PI * 2;
    const dist = 1220 + (i % 5) * 90;
    const h = 42 + ((i * 37) % 135);
    const w = 44 + ((i * 19) % 48);
    dummy.position.set(Math.cos(a) * dist, h / 2 - 2.2, 320 + Math.sin(a) * dist);
    dummy.scale.set(w, h, 38);
    dummy.rotation.set(0, -a, 0);
    dummy.updateMatrix();
    horizonIM.setMatrixAt(i, dummy.matrix);
  }
  horizonIM.instanceMatrix.needsUpdate = true;
  horizonIM.frustumCulled = false;
  scene.add(horizonIM);

  // --- GPU Instanced Central Park Trees & Avenue Streetlamps (ultra low draw calls!) ---
  const treePositions = [];
  for (let i = 0; i < 68; i++) {
    const tx = -170 + ((i * 53) % 390);
    const tz = -260 - ((i * 37) % 210);
    if (Math.hypot(tx - 95, tz + 395) < 62) continue;
    treePositions.push([tx, tz]);
  }
  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x3e2c22, roughness: 0.9 });
  const canopyMat = new THREE.MeshStandardMaterial({ color: 0x2e6f45, roughness: 0.85 });
  const trunks = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.45, 0.75, 5.2, 6), trunkMat, treePositions.length);
  const canopies = new THREE.InstancedMesh(new THREE.DodecahedronGeometry(4.6, 0), canopyMat, treePositions.length);
  treePositions.forEach(([x, z], i) => {
    const sc = 0.75 + ((i * 17) % 7) * 0.1;
    dummy.position.set(x, 2.6, z);
    dummy.scale.set(1, 1, 1);
    dummy.rotation.set(0, i, 0);
    dummy.updateMatrix();
    trunks.setMatrixAt(i, dummy.matrix);
    dummy.position.set(x, 7.0 * sc, z);
    dummy.scale.set(sc, sc * 0.95, sc);
    dummy.updateMatrix();
    canopies.setMatrixAt(i, dummy.matrix);
  });
  trunks.instanceMatrix.needsUpdate = true;
  canopies.instanceMatrix.needsUpdate = true;
  scene.add(trunks, canopies);
  registerLod(canopies, 950, 260);

  // Streetlamps lining Broadway spine & Harbor Causeway
  const lampPos = [];
  for (let z = -440; z <= 320; z += 44) {
    lampPos.push([-14, z], [14, z]);
  }
  for (let i = 0; i <= 6; i++) {
    const t = i / 6;
    lampPos.push([-160 + (-455 - -160) * t + 7, 875 + (1045 - 875) * t]);
  }
  const poleIM = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.14, 0.2, 7.8, 6), bkMat, lampPos.length);
  const bulbMat = new THREE.MeshBasicMaterial({ color: 0xffe4b0 });
  world.lampMats.push(bulbMat);
  const bulbIM = new THREE.InstancedMesh(new THREE.SphereGeometry(0.45, 8, 6), bulbMat, lampPos.length);
  lampPos.forEach(([x, z], i) => {
    dummy.position.set(x, 3.9, z);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    poleIM.setMatrixAt(i, dummy.matrix);
    dummy.position.set(x, 7.9, z);
    dummy.updateMatrix();
    bulbIM.setMatrixAt(i, dummy.matrix);
  });
  poleIM.instanceMatrix.needsUpdate = true;
  bulbIM.instanceMatrix.needsUpdate = true;
  scene.add(poleIM, bulbIM);

  // --- Explorable Unmanned Shop Kiosks (Zero NPCs!) ---
  SHOPS.forEach((s) => {
    const g = new THREE.Group();
    g.position.set(s.x, 0, s.z);
    const col = new THREE.Color(s.color);
    const kiosk = new THREE.Mesh(
      new THREE.BoxGeometry(7.2, 4.2, 5.4),
      new THREE.MeshStandardMaterial({ color: 0x151a26, roughness: 0.3, metalness: 0.7 })
    );
    kiosk.position.y = 2.1;
    g.add(kiosk);
    const canopy = new THREE.Mesh(
      new THREE.BoxGeometry(9.2, 0.55, 7.2),
      new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 1.5, roughness: 0.2 })
    );
    canopy.position.y = 4.4;
    g.add(canopy);
    // Glowing ground pickup ring
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(4.2, 4.9, 32),
      new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.8 })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.14;
    g.add(ring);
    const beacon = new THREE.Mesh(
      new THREE.CylinderGeometry(0.18, 0.18, 22, 8),
      new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.28 })
    );
    beacon.position.y = 11;
    g.add(beacon);
    scene.add(g);
  });

  // --- Collectible Golden Spoke Stars along iconic sightseeing lines ---
  const starCoords = [
    [0, -18], [0, -140], [20, -290], [0, 180], [0, 300],
    [120, 300], [215, 275], [-60, 510], [-135, 735],
    [155, 760], [270, 785], [390, 810],
    [-230, 915], [-330, 975], [-430, 1030], [-470, 1045],
  ];
  const starMat = new THREE.MeshStandardMaterial({
    color: 0xffd166,
    emissive: 0xffaa00,
    emissiveIntensity: 1.65,
    metalness: 0.88,
    roughness: 0.18,
  });
  const starGeo = new THREE.OctahedronGeometry(1.45, 0);
  starCoords.forEach(([sx, sz], i) => {
    const m = new THREE.Mesh(starGeo, starMat);
    m.position.set(sx, 1.9, sz);
    scene.add(m);
    world.stars.push({ id: i, x: sx, z: sz, collected: false, mesh: m });
  });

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
  if (world.asphaltMat) {
    world.asphaltMat.roughness = mood.asphaltRoughness;
  }
  world.windowEmissiveMats.forEach(({ mat, mult }) => {
    mat.emissiveIntensity = mood.windowEmissive * mult;
  });
  world.billboardMats.forEach(({ mat, mult }) => {
    mat.emissiveIntensity = mood.billboardBoost * mult;
  });
  world.neonMats.forEach(({ mat, mult }) => {
    mat.emissiveIntensity = mood.neonEmissive * mult;
  });
}

export function resolveCollisions(x, z, radius, colliders) {
  let nx = x, nz = z;
  for (let i = 0; i < colliders.length; i++) {
    const c = colliders[i];
    const cx = Math.max(c.minX, Math.min(nx, c.maxX));
    const cz = Math.max(c.minZ, Math.min(nz, c.maxZ));
    const dx = nx - cx;
    const dz = nz - cz;
    const distSq = dx * dx + dz * dz;
    if (distSq < radius * radius) {
      const dist = Math.sqrt(distSq) || 0.001;
      const push = radius - dist;
      nx += (dx / dist) * push;
      nz += (dz / dist) * push;
    }
  }
  return [nx, nz];
}
