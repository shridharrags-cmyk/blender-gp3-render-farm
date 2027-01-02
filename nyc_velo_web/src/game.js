// NYC Velo V2 — Main Engine, Half-Res Selective Bloom, Hero GLB Bike, Radio & Local MP3/MP4 Slot
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { MOODS, MOOD_ORDER, BIKE_PAINTS, UNDERGLOW_COLORS, HEADLIGHT_TINTS } from './presets.js';
import { BikeAudio } from './audio.js';
import { createSkyAndEnv } from './textures.js';
import { createHeroBike } from './bike.js';
import { buildNYCWorld, applyWorldMood, resolveCollisions } from './world.js';

const $ = (id) => document.getElementById(id);
const CAM_LABELS = ['Chase', 'Cinema', 'Handlebar', 'Orbit'];

const state = {
  moodIdx: 0, camMode: 0, quality: 'balanced',
  coins: 120, ownedPaints: new Set(['teal']), ownedGlows: new Set(['off']), ownedLights: new Set(['ice']),
  hasBrassBell: false, stamina: 100, starsFound: 0, district: '', nearbyShop: null, shopOpen: null,
  x: 0, y: 0, z: 24, yaw: 0, vy: 0, speed: 0, steer: 0, lean: 0, wheelie: 0,
  crankAngle: 0, wheelAngle: 0, airborne: false, orbitAngle: 0.4, time: 0,
  fps: 60, fpsAcc: 0, fpsFrames: 0,
};

const keys = Object.create(null);
const touch = { left: 0, right: 0, gas: false, brake: false, sprint: false };

const canvas = $('game-canvas');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance', preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.35));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;

const scene = new THREE.Scene();
let mood = MOODS[MOOD_ORDER[state.moodIdx]];
scene.fog = new THREE.FogExp2(mood.fogColor, mood.fogDensity);
renderer.toneMappingExposure = mood.exposure;

const camera = new THREE.PerspectiveCamera(62, window.innerWidth / window.innerHeight, 0.2, 3400);

// Selective Half-Res Bloom Post-Processing (GTA 6 glow on billboards, torch, TKTS & LEDs!)
const composer = new EffectComposer(renderer);
const renderPass = new RenderPass(scene, camera);
const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(Math.floor(window.innerWidth * 0.5), Math.floor(window.innerHeight * 0.5)),
  mood.bloomStrength, mood.bloomRadius, mood.bloomThreshold
);
const outputPass = new OutputPass();
composer.addPass(renderPass);
composer.addPass(bloomPass);
composer.addPass(outputPass);

const hemi = new THREE.HemisphereLight(mood.hemiSky, mood.hemiGround, mood.hemiIntensity);
scene.add(hemi);
const sun = new THREE.DirectionalLight(mood.sunColor, mood.sunIntensity);
sun.position.set(...mood.sunPos);
sun.castShadow = true; sun.shadow.mapSize.set(1024, 1024); sun.shadow.bias = -0.0005; sun.shadow.normalBias = 0.04;
const sc = sun.shadow.camera; sc.near = 10; sc.far = 420; sc.left = -85; sc.right = 85; sc.top = 85; sc.bottom = -85;
scene.add(sun); scene.add(sun.target);
const rim = new THREE.DirectionalLight(mood.rimColor, mood.rimIntensity);
rim.position.set(180, 90, -240); scene.add(rim);

const skyPack = createSkyAndEnv(renderer, mood);
scene.add(skyPack.skyMesh);
scene.environment = skyPack.bakeEnv();
scene.environmentIntensity = mood.envIntensity;
skyPack.loadHDRI(scene); // Real CC0 golden-hour HDRI metallic/glass reflections!

// Pooled rain streak system
const RAIN_COUNT = 520;
const rainGeo = new THREE.BufferGeometry();
const rainPos = new Float32Array(RAIN_COUNT * 6);
const rainSeeds = new Float32Array(RAIN_COUNT * 3);
for (let i = 0; i < RAIN_COUNT; i++) {
  rainSeeds[i * 3] = (Math.random() - 0.5) * 90;
  rainSeeds[i * 3 + 1] = Math.random() * 44;
  rainSeeds[i * 3 + 2] = (Math.random() - 0.5) * 90;
}
rainGeo.setAttribute('position', new THREE.BufferAttribute(rainPos, 3));
const rainMat = new THREE.LineBasicMaterial({ color: 0xaad4ff, transparent: true, opacity: mood.rainIntensity * 0.42, depthWrite: false });
const rainLines = new THREE.LineSegments(rainGeo, rainMat);
rainLines.frustumCulled = false; scene.add(rainLines);

const audio = new BikeAudio();
const bike = createHeroBike(mood);
scene.add(bike.root);
bike.loadGLB(); // Auto-upgrades to Blender 5.0.1 hero_bike.glb if present

let world = null;
let customTrackEl = null;
let paused = false;
let lastSceneCalls = 0, lastSceneTris = 0;

function renderFrame() {
  if (state.quality === 'tablet') {
    renderer.render(scene, camera);
    lastSceneCalls = renderer.info.render.calls;
    lastSceneTris = renderer.info.render.triangles;
  } else {
    composer.render();
    // Capture scene-pass stats cleanly (OutputPass alone shows calls=1)
    lastSceneCalls = renderer.info.render.calls;
    lastSceneTris = renderer.info.render.triangles;
  }
}

function applyMood(idx) {
  state.moodIdx = ((idx % MOOD_ORDER.length) + MOOD_ORDER.length) % MOOD_ORDER.length;
  mood = MOODS[MOOD_ORDER[state.moodIdx]];
  scene.fog.color.set(mood.fogColor); scene.fog.density = mood.fogDensity;
  renderer.toneMappingExposure = mood.exposure;
  hemi.color.set(mood.hemiSky); hemi.groundColor.set(mood.hemiGround); hemi.intensity = mood.hemiIntensity;
  sun.color.set(mood.sunColor); sun.intensity = mood.sunIntensity;
  rim.color.set(mood.rimColor); rim.intensity = mood.rimIntensity;
  skyPack.skyMat.uniforms.uTop.value.set(mood.skyTop);
  skyPack.skyMat.uniforms.uMid.value.set(mood.skyMid);
  skyPack.skyMat.uniforms.uHorizon.value.set(mood.skyHorizon);
  skyPack.skyMat.uniforms.uHorizonWarm.value.set(mood.skyHorizonWarm || mood.skyHorizon);
  skyPack.skyMat.uniforms.uCloudDark.value.set(mood.cloudDark || mood.skyMid);
  skyPack.skyMat.uniforms.uGround.value.set(mood.skyGround);
  skyPack.skyMat.uniforms.uSunDir.value.set(...mood.sunPos).normalize();
  skyPack.skyMat.uniforms.uSunColor.value.set(mood.sunColor);
  skyPack.skyMat.uniforms.uStarOp.value = mood.starOpacity;
  scene.environment = skyPack.bakeEnv(); // Leak-free disposal inside bakeEnv()!
  scene.environmentIntensity = mood.envIntensity;
  bloomPass.strength = mood.bloomStrength;
  bloomPass.threshold = mood.bloomThreshold;
  bloomPass.radius = mood.bloomRadius;
  rainMat.opacity = mood.rainIntensity * 0.42;
  rainLines.visible = mood.rainIntensity > 0.02;
  bike.applyMood(mood);
  if (world) applyWorldMood(world, mood);
  const mb = $('btn-mood'); if (mb) mb.textContent = mood.label;
}

function setQuality(q) {
  state.quality = q;
  const dpr = window.devicePixelRatio || 1;
  const pr = q === 'tablet' ? Math.min(dpr, 1.1) : q === 'balanced' ? Math.min(dpr, 1.35) : Math.min(dpr, 1.85);
  renderer.setPixelRatio(pr);
  renderer.setSize(window.innerWidth, window.innerHeight);
  composer.setSize(window.innerWidth, window.innerHeight);
  bloomPass.resolution.set(Math.floor(window.innerWidth * 0.5), Math.floor(window.innerHeight * 0.5));
  const qb = $('btn-quality');
  if (qb) qb.textContent = q === 'tablet' ? '60fps' : q === 'balanced' ? 'Bloom' : 'Ultra';
}

let toastTimer = null;
function showToast(text, ms = 2400) {
  const el = $('toast'); if (!el) return;
  el.textContent = text; el.classList.add('show');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => el.classList.remove('show'), ms);
}

function openShop(shop) {
  state.shopOpen = shop;
  const drawer = $('shop-drawer'), title = $('shop-title'), body = $('shop-body');
  if (!drawer || !body) return;
  title.textContent = shop.name; body.innerHTML = '';
  const mkRow = (label, active, priceLabel, onClick) => {
    const btn = document.createElement('button');
    btn.className = 'shop-item' + (active ? ' active' : '');
    btn.innerHTML = `<span>${label}</span><span class="price">${priceLabel}</span>`;
    btn.onclick = () => { audio.unlock(); onClick(); openShop(shop); updateHud(); };
    body.appendChild(btn);
  };
  if (shop.kind === 'bike') {
    const h1 = document.createElement('div'); h1.className = 'shop-sec'; h1.textContent = 'Frame Paint'; body.appendChild(h1);
    BIKE_PAINTS.forEach((p) => {
      const owned = state.ownedPaints.has(p.id);
      const active = bike.frameMat.color.getHexString() === new THREE.Color(p.color).getHexString();
      mkRow(p.name, active, owned ? 'EQUIP' : `$${p.price}`, () => {
        if (!owned) { if (state.coins < p.price) return showToast('Collect Golden Spoke Stars!'); state.coins -= p.price; state.ownedPaints.add(p.id); audio.chime(720); }
        bike.setPaint(p.color, p.accent); showToast(`Equipped ${p.name}`);
      });
    });
    const h2 = document.createElement('div'); h2.className = 'shop-sec'; h2.textContent = 'Underglow LED'; body.appendChild(h2);
    UNDERGLOW_COLORS.forEach((g) => {
      const owned = state.ownedGlows.has(g.id);
      mkRow(g.name, false, owned ? 'EQUIP' : `$${g.price}`, () => {
        if (!owned) { if (state.coins < g.price) return showToast('Need more coins!'); state.coins -= g.price; state.ownedGlows.add(g.id); audio.chime(820); }
        bike.setUnderglow(g.color); showToast(`Underglow: ${g.name}`);
      });
    });
    const h3 = document.createElement('div'); h3.className = 'shop-sec'; h3.textContent = 'Headlight Beam'; body.appendChild(h3);
    HEADLIGHT_TINTS.forEach((lt) => {
      const owned = state.ownedLights.has(lt.id);
      mkRow(lt.name, false, owned ? 'EQUIP' : `$${lt.price}`, () => {
        if (!owned) { if (state.coins < lt.price) return showToast('Need more coins!'); state.coins -= lt.price; state.ownedLights.add(lt.id); audio.chime(780); }
        bike.setHeadlight(lt.color);
      });
    });
  } else if (shop.kind === 'kiosk') {
    mkRow('Espresso Nitro Shot (100% Stamina)', state.stamina > 95, '$10', () => {
      if (state.coins < 10) return showToast('Need $10!'); state.coins -= 10; state.stamina = 100; audio.chime(880); showToast('Espresso Nitro Charged ⚡');
    });
    mkRow('Classic NYC Brass Bell', state.hasBrassBell, state.hasBrassBell ? 'OWNED' : '$25', () => {
      if (state.hasBrassBell) return audio.bell(true);
      if (state.coins < 25) return showToast('Need $25!'); state.coins -= 25; state.hasBrassBell = true; audio.bell(true); showToast('Brass Bell Fitted! Press B');
    });
  }
  if (world) {
    const hw = document.createElement('div'); hw.className = 'shop-sec'; hw.textContent = 'Fast Travel Beacons'; body.appendChild(hw);
    world.warpPoints.forEach((wp) => mkRow(wp.label, false, 'WARP', () => { warpTo(wp.id); closeShop(); }));
  }
  drawer.classList.add('open');
}

function closeShop() { state.shopOpen = null; $('shop-drawer')?.classList.remove('open'); }
function warpTo(id) {
  if (!world) return;
  const wp = world.warpPoints.find((w) => w.id === id); if (!wp) return;
  state.x = wp.x; state.z = wp.z; state.y = 0; state.vy = 0; state.speed = 0; state.yaw = wp.yaw; state.lean = 0;
  showToast(wp.label.toUpperCase());
}

const _camDesired = new THREE.Vector3(), _camLook = new THREE.Vector3(), _cockpitW = new THREE.Vector3();
const _frustum = new THREE.Frustum(), _projScreen = new THREE.Matrix4();

window.addEventListener('keydown', (e) => {
  audio.unlock();
  const k = e.key.toLowerCase();
  keys[k] = true;
  if (k === 'c') { state.camMode = (state.camMode + 1) % CAM_LABELS.length; $('btn-cam').textContent = CAM_LABELS[state.camMode]; showToast(`Camera: ${CAM_LABELS[state.camMode]}`); }
  else if (k === 't') { applyMood(state.moodIdx + 1); showToast(mood.label); }
  else if (k === 'b') { audio.bell(state.hasBrassBell); }
  else if (k === 'm') { const on = audio.toggle(); $('btn-audio').textContent = on ? 'SFX' : 'Mute'; if (customTrackEl) customTrackEl.muted = !on; }
  else if (k === 'r') {
    const st = audio.radio.nextStation();
    const rb = $('btn-radio'); if (rb) rb.textContent = st.id === 'off' ? 'Radio Off' : st.id === 'boombap' ? 'Boom-Bap' : st.id === 'chill' ? 'Chill' : 'Dusk FM';
    showToast(`📻 ${st.name}`);
  } else if (k === 'e') { if (state.shopOpen) closeShop(); else if (state.nearbyShop) openShop(state.nearbyShop); }
  else if (k === 'escape') closeShop();
  else if (k === ' ' && !state.airborne) { state.vy = 5.6; state.airborne = true; audio.hop(); }
});
window.addEventListener('keyup', (e) => { keys[e.key.toLowerCase()] = false; });
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  composer.setSize(window.innerWidth, window.innerHeight);
  bloomPass.resolution.set(Math.floor(window.innerWidth * 0.5), Math.floor(window.innerHeight * 0.5));
});

const miniCanvas = $('minimap'), mg = miniCanvas ? miniCanvas.getContext('2d') : null;
function drawMinimap() {
  if (!mg || !world) return;
  const w = miniCanvas.width, h = miniCanvas.height;
  mg.clearRect(0, 0, w, h); mg.fillStyle = 'rgba(8, 13, 28, 0.84)'; mg.fillRect(0, 0, w, h);
  const scale = 0.095, tx = (wx) => w / 2 + (wx - state.x) * scale, ty = (wz) => h / 2 + (wz - state.z) * scale;
  mg.fillStyle = 'rgba(34, 139, 86, 0.45)'; mg.fillRect(tx(-185), ty(-515), 440 * scale, 290 * scale);
  mg.fillStyle = 'rgba(56, 189, 152, 0.5)'; mg.beginPath(); mg.arc(tx(-510), ty(1055), 94 * scale, 0, Math.PI * 2); mg.fill();
  mg.strokeStyle = 'rgba(180, 200, 235, 0.5)'; mg.lineWidth = 2.2;
  world.minimapRoads.forEach(([x1, z1, x2, z2]) => { mg.beginPath(); mg.moveTo(tx(x1), ty(z1)); mg.lineTo(tx(x2), ty(z2)); mg.stroke(); });
  world.shops.forEach((s) => { mg.fillStyle = s.color; mg.beginPath(); mg.arc(tx(s.x), ty(s.z), 4, 0, Math.PI * 2); mg.fill(); });
  mg.fillStyle = '#ffd166'; world.stars.forEach((st) => { if (!st.collected) mg.fillRect(tx(st.x) - 1.5, ty(st.z) - 1.5, 3, 3); });
  mg.save(); mg.translate(w / 2, h / 2); mg.rotate(-state.yaw); mg.fillStyle = '#00f0ff';
  mg.beginPath(); mg.moveTo(0, -6); mg.lineTo(4.5, 5); mg.lineTo(0, 2.5); mg.lineTo(-4.5, 5); mg.closePath(); mg.fill(); mg.restore();
}

function updateHud() {
  $('speed-val').textContent = String(Math.round(Math.abs(state.speed) * 3.6));
  $('coins-val').textContent = `$${state.coins}`;
  $('stars-val').textContent = `${state.starsFound}/${world ? world.stars.length : 16}`;
  $('stamina-fill').style.width = `${Math.max(0, Math.min(100, state.stamina))}%`;
  const promptEl = $('shop-prompt');
  if (state.nearbyShop && !state.shopOpen) { promptEl.textContent = `[E] ${state.nearbyShop.name} · ${state.nearbyShop.subtitle}`; promptEl.classList.add('show'); }
  else promptEl.classList.remove('show');
}

function stepPhysics(dt) {
  const fwd = (keys['w'] || keys['arrowup'] || touch.gas ? 1 : 0) - (keys['s'] || keys['arrowdown'] || touch.brake ? 1 : 0);
  const steerIn = (keys['a'] || keys['arrowleft'] ? 1 : 0) - (keys['d'] || keys['arrowright'] ? 1 : 0) + (touch.left - touch.right);
  const sprinting = (keys['shift'] || touch.sprint) && fwd > 0 && state.stamina > 2;
  const maxSpeed = sprinting ? 28.5 : 19.5, accel = sprinting ? 22.0 : 12.8;
  if (fwd > 0) { state.speed += accel * dt; if (sprinting) state.stamina = Math.max(0, state.stamina - 22 * dt); }
  else if (fwd < 0) state.speed -= 18.0 * dt;
  else { state.speed *= Math.exp(-0.92 * dt); if (Math.abs(state.speed) < 0.08) state.speed = 0; }
  if (!sprinting) state.stamina = Math.min(100, state.stamina + 11 * dt);
  state.speed = Math.max(-6.5, Math.min(maxSpeed, state.speed));
  const sf = Math.min(1, Math.abs(state.speed) / 4.5);
  state.steer += (steerIn * 0.62 - state.steer) * Math.min(1, dt * 11);
  state.yaw += state.steer * sf * 2.15 * dt * (state.speed >= -0.1 ? 1 : -1);
  state.lean += (-state.steer * Math.min(1, Math.abs(state.speed) / 14) * 0.34 - state.lean) * Math.min(1, dt * 9);
  state.wheelie += ((keys['q'] && state.speed > 4 ? 0.24 : 0) - state.wheelie) * Math.min(1, dt * 7);
  const [rx, rz] = resolveCollisions(state.x - Math.sin(state.yaw) * state.speed * dt, state.z - Math.cos(state.yaw) * state.speed * dt, 1.35, world.colliders);
  state.x = Math.max(-680, Math.min(760, rx)); state.z = Math.max(-510, Math.min(1150, rz));
  if (state.airborne || state.y > 0) { state.vy -= 17.5 * dt; state.y += state.vy * dt; if (state.y <= 0) { state.y = 0; state.vy = 0; state.airborne = false; } }
  const dA = (state.speed * dt) / bike.wheelRadius; state.wheelAngle -= dA;
  if (fwd > 0 && !state.airborne) state.crankAngle -= dA * 0.52;
  for (let i = 0; i < world.stars.length; i++) {
    const st = world.stars[i];
    if (!st.collected && Math.hypot(state.x - st.x, state.z - st.z) < 4.5) {
      st.collected = true; st.mesh.visible = false; state.starsFound++; state.coins += 25; audio.chime(980);
      showToast(`Golden Spoke Star! +$25 (${state.starsFound}/${world.stars.length})`);
    }
  }
  let dName = 'MANHATTAN', best = Infinity;
  for (const d of world.districts) { const dd = Math.hypot(state.x - d.x, state.z - d.z); if (dd < d.r && dd < best) { best = dd; dName = d.name; } }
  if (dName !== state.district) { state.district = dName; showToast(dName, 2600); }
  state.nearbyShop = world.shops.find((s) => Math.hypot(state.x - s.x, state.z - s.z) < s.radius) || null;
  audio.update(dt, state.speed, fwd <= 0, mood.rainIntensity, state.airborne);
}

function updateCamera(dt) {
  const sinY = Math.sin(state.yaw), cosY = Math.cos(state.yaw), sr = Math.min(1, Math.abs(state.speed) / 28);
  if (state.camMode === 0) {
    camera.fov += (62 + sr * 14 - camera.fov) * Math.min(1, dt * 6); camera.updateProjectionMatrix();
    const back = 5.4 + sr * 1.1;
    _camDesired.set(state.x + sinY * back, state.y + 2.45, state.z + cosY * back);
    _camLook.set(state.x - sinY * 14, state.y + 1.9, state.z - cosY * 14);
    camera.position.lerp(_camDesired, Math.min(1, dt * 8)); camera.lookAt(_camLook);
  } else if (state.camMode === 1) {
    camera.fov = 54; camera.updateProjectionMatrix();
    _camDesired.set(state.x + sinY * 4.4 + cosY * 2.2, state.y + 0.95, state.z + cosY * 4.4 - sinY * 2.2);
    _camLook.set(state.x - sinY * 18, state.y + 7.5, state.z - cosY * 18);
    camera.position.lerp(_camDesired, Math.min(1, dt * 7)); camera.lookAt(_camLook);
  } else if (state.camMode === 2) {
    camera.fov = 72 + sr * 10; camera.updateProjectionMatrix();
    bike.cockpitAnchor.getWorldPosition(_cockpitW); camera.position.copy(_cockpitW);
    _camLook.set(state.x - sinY * 28, state.y + 1.65, state.z - cosY * 28); camera.lookAt(_camLook);
  } else {
    camera.fov = 52; camera.updateProjectionMatrix(); state.orbitAngle += dt * 0.25;
    camera.position.set(state.x + Math.cos(state.orbitAngle) * 18, state.y + 7.2, state.z + Math.sin(state.orbitAngle) * 18);
    camera.lookAt(state.x, state.y + 2.8, state.z);
  }
}

function updateLODAndEffects(dt) {
  state.time += dt;
  skyPack.skyMat.uniforms.uTime.value = state.time;
  if (world.water) world.water.material.uniforms.time.value += dt * 0.65;
  if (world.ferrisWheel) world.ferrisWheel.rotation.z += dt * 0.08;
  for (let i = 0; i < world.searchlights.length; i++) {
    const sl = world.searchlights[i];
    sl.mesh.rotation.z = Math.sin(state.time * 0.35 + sl.phase) * 0.28;
    sl.mesh.rotation.x = Math.cos(state.time * 0.27 + sl.phase) * 0.16;
  }
  for (let i = 0; i < world.planes.length; i++) {
    const p = world.planes[i];
    p.angle += dt * p.speed;
    p.group.position.set(Math.cos(p.angle) * p.rad, p.alt, 320 + Math.sin(p.angle) * p.rad);
    p.group.rotation.y = -p.angle;
    p.strobe.visible = Math.sin(state.time * 6.5 + i * 2) > 0.55;
  }
  if (world.beaconMat) world.beaconMat.color.setHex(Math.sin(state.time * 3.2) > 0 ? 0xff2244 : 0x440610);
  for (let i = 0; i < world.stars.length; i++) {
    const st = world.stars[i]; if (!st.collected) { st.mesh.rotation.y += dt * 1.9; st.mesh.position.y = 1.9 + Math.sin(state.time * 2.8 + i) * 0.35; }
  }
  sun.position.set(state.x + mood.sunPos[0] * 0.45, Math.max(40, mood.sunPos[1] * 0.8), state.z + mood.sunPos[2] * 0.45);
  sun.target.position.set(state.x, 0, state.z);
  _projScreen.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  _frustum.setFromProjectionMatrix(_projScreen);
  for (let i = 0; i < world.lodGroups.length; i++) {
    const lg = world.lodGroups[i];
    if (lg.maxDist > 0) lg.obj.visible = Math.hypot(camera.position.x - lg.center.x, camera.position.z - lg.center.z) < lg.maxDist + lg.radius;
  }
  if (rainLines.visible) {
    const arr = rainGeo.attributes.position.array;
    for (let i = 0; i < RAIN_COUNT; i++) {
      let y = (rainSeeds[i * 3 + 1] - state.time * 38) % 44; if (y < 0) y += 44;
      const rx = camera.position.x + rainSeeds[i * 3], rz = camera.position.z + rainSeeds[i * 3 + 2], b = i * 6;
      arr[b] = rx; arr[b + 1] = y; arr[b + 2] = rz; arr[b + 3] = rx - 0.14; arr[b + 4] = y - 1.7; arr[b + 5] = rz;
    }
    rainGeo.attributes.position.needsUpdate = true;
  }
}

function bindUI() {
  $('btn-mood').onclick = () => { audio.unlock(); applyMood(state.moodIdx + 1); showToast(mood.label); };
  $('btn-cam').onclick = () => { audio.unlock(); state.camMode = (state.camMode + 1) % CAM_LABELS.length; $('btn-cam').textContent = CAM_LABELS[state.camMode]; };
  $('btn-radio').onclick = () => { audio.unlock(); const st = audio.radio.nextStation(); $('btn-radio').textContent = st.id === 'off' ? 'Radio Off' : st.id === 'boombap' ? 'Boom-Bap' : st.id === 'chill' ? 'Chill' : 'Dusk FM'; showToast(`📻 ${st.name}`); };
  $('btn-audio').onclick = () => { audio.unlock(); const on = audio.toggle(); $('btn-audio').textContent = on ? 'SFX' : 'Mute'; if (customTrackEl) customTrackEl.muted = !on; };
  $('btn-quality').onclick = () => setQuality(state.quality === 'tablet' ? 'balanced' : state.quality === 'balanced' ? 'ultra' : 'tablet');
  $('btn-map').onclick = () => { audio.unlock(); openShop({ name: 'NYC Fast Travel', kind: 'warp' }); };
  $('shop-close').onclick = closeShop;
  $('shop-prompt').onclick = () => { if (state.nearbyShop) openShop(state.nearbyShop); };

  // Legal local MP3 / MP4 / M4A / WAV custom soundtrack loader!
  const fileIn = $('music-file');
  const musicBtn = $('btn-music');
  if (musicBtn && fileIn) {
    musicBtn.onclick = () => fileIn.click();
    fileIn.onchange = () => {
      const f = fileIn.files?.[0]; if (!f) return;
      audio.unlock();
      if (customTrackEl) { customTrackEl.pause(); URL.revokeObjectURL(customTrackEl.src); }
      customTrackEl = new Audio(URL.createObjectURL(f));
      customTrackEl.loop = true; customTrackEl.volume = 0.55;
      customTrackEl.play().catch(() => {});
      if (audio.radio.current.id !== 'off') { audio.radio.stationIdx = 3; $('btn-radio').textContent = 'Custom'; }
      showToast(`♫ ${f.name.replace(/\.[^.]+$/, '')}`);
    };
  }

  const hold = (id, fn) => {
    const el = $(id); if (!el) return;
    el.addEventListener('pointerdown', (e) => { e.preventDefault(); audio.unlock(); fn(true); });
    el.addEventListener('pointerup', () => fn(false)); el.addEventListener('pointercancel', () => fn(false)); el.addEventListener('pointerleave', () => fn(false));
  };
  hold('t-left', (v) => { touch.left = v ? 1 : 0; }); hold('t-right', (v) => { touch.right = v ? 1 : 0; });
  hold('t-gas', (v) => { touch.gas = v; }); hold('t-brake', (v) => { touch.brake = v; }); hold('t-sprint', (v) => { touch.sprint = v; });
  $('t-bell').onclick = () => { audio.unlock(); audio.bell(state.hasBrassBell); };
  $('t-hop').onclick = () => { audio.unlock(); if (!state.airborne) { state.vy = 5.6; state.airborne = true; audio.hop(); } };
}

let lastT = performance.now(), acc = 0;
function tick(now) {
  if (paused) return;
  const rawDt = Math.min(0.05, Math.max(0.001, (now - lastT) / 1000)); lastT = now; acc += rawDt;
  while (acc >= 1 / 120) { stepPhysics(1 / 120); acc -= 1 / 120; }
  bike.root.position.set(state.x, state.y, state.z); bike.root.rotation.y = state.yaw;
  bike.leanGroup.rotation.z = state.lean; bike.leanGroup.rotation.x = state.wheelie;
  bike.steerPivot.rotation.y = state.steer * 0.42;
  bike.frontWheel.rotation.x = state.wheelAngle; bike.rearWheel.rotation.x = state.wheelAngle;
  bike.crankGroup.rotation.x = state.crankAngle;
  updateCamera(rawDt); updateLODAndEffects(rawDt); skyPack.skyMesh.position.copy(camera.position);
  renderFrame();
  state.fpsAcc += rawDt; state.fpsFrames += 1;
  if (state.fpsAcc >= 0.25) { state.fps = Math.round(state.fpsFrames / state.fpsAcc); state.fpsAcc = 0; state.fpsFrames = 0; }
  drawMinimap(); updateHud();
  requestAnimationFrame(tick);
}

async function init() {
  bindUI();
  world = await buildNYCWorld(scene, mood, (msg) => { const el = $('load-msg'); if (el) el.textContent = msg; });
  $('loading')?.classList.add('done');
  showToast('TIMES SQUARE BOWTIE', 2800);

  window.__NYCVELO_DEBUG__ = {
    stats: () => ({
      fps: state.fps, drawCalls: renderer.info.render.calls, triangles: renderer.info.render.triangles,
      geometries: renderer.info.memory.geometries, textures: renderer.info.memory.textures,
      pos: [Number(state.x.toFixed(1)), Number(state.y.toFixed(1)), Number(state.z.toFixed(1))],
      district: state.district, mood: mood.id, camMode: state.camMode,
      realBuildings: world.gisStats.realBuildings, realRoads: world.gisStats.realRoads,
      heroLoaded: world.heroLoaded, bikeGLB: bike.usingGLB, coins: state.coins, stars: state.starsFound,
    }),
    setMood: (id) => { const i = MOOD_ORDER.indexOf(id); if (i >= 0) applyMood(i); },
    setCam: (m) => { state.camMode = m; $('btn-cam').textContent = CAM_LABELS[m] || 'Chase'; },
    setPose: (x, z, yaw = 0, camMode = 0) => {
      state.x = x; state.z = z; state.yaw = yaw; state.speed = 0; state.y = 0; state.camMode = camMode;
      updateCamera(1.0); renderFrame();
    },
    openShop: (k = 'bike') => openShop(world.shops.find((x) => x.kind === k) || world.shops[0]),
    closeShop,
    lookAt: (cx, cy, cz, tx, ty, tz) => { camera.fov = 54; camera.updateProjectionMatrix(); camera.position.set(cx, cy, cz); camera.lookAt(tx, ty, tz); renderFrame(); },
    pause: () => { paused = true; },
    resume: () => { if (paused) { paused = false; lastT = performance.now(); requestAnimationFrame(tick); } },
    renderOnce: () => {
      if (world) {
        sun.position.set(state.x + mood.sunPos[0] * 0.45, Math.max(40, mood.sunPos[1] * 0.8), state.z + mood.sunPos[2] * 0.45);
        sun.target.position.set(state.x, 0, state.z);
        skyPack.skyMesh.position.copy(camera.position);
        bike.root.position.set(state.x, state.y, state.z);
        bike.root.rotation.y = state.yaw;
      }
      renderFrame();
    },
  };
  requestAnimationFrame(tick);
}

init().catch((err) => { console.error('NYC Velo init failed:', err); const el = $('load-msg'); if (el) el.textContent = 'Init error: ' + err.message; });
