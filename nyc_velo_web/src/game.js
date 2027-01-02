// NYC Velo — Main Engine, Fixed-Timestep Bike Physics, Culling, Shops, Minimap & Debug Hook
import * as THREE from '../vendor/three.module.js';
import { MOODS, MOOD_ORDER, BIKE_PAINTS, UNDERGLOW_COLORS, HEADLIGHT_TINTS } from './presets.js';
import { BikeAudio } from './audio.js';
import { createSkyAndEnv } from './textures.js';
import { createHeroBike } from './bike.js';
import { buildNYCWorld, applyWorldMood, resolveCollisions } from './world.js';

const $ = (id) => document.getElementById(id);

const CAM_LABELS = ['Chase', 'Cinema', 'Handlebar', 'Orbit'];

// Game state
const state = {
  moodIdx: 0, // Vice Dusk default (GTA 6 showcase vibe!)
  camMode: 0,
  quality: 'tablet', // 'tablet' | 'balanced' | 'ultra'
  coins: 120, // starter pocket money so players can test shops right away
  ownedPaints: new Set(['teal']),
  ownedGlows: new Set(['off']),
  ownedLights: new Set(['ice']),
  hasBrassBell: false,
  stamina: 100,
  starsFound: 0,
  district: '',
  nearbyShop: null,
  shopOpen: null,
  mapOpen: false,
  // Bike kinematics
  x: 0,
  y: 0,
  z: 24,
  yaw: 0, // 0 = facing north (-Z) toward Times Square Bowtie & TKTS!
  vx: 0,
  vy: 0,
  speed: 0,
  steer: 0,
  lean: 0,
  wheelie: 0,
  crankAngle: 0,
  wheelAngle: 0,
  airborne: false,
  orbitAngle: 0.4,
  time: 0,
  fps: 60,
  fpsAcc: 0,
  fpsFrames: 0,
};

const keys = Object.create(null);
const touch = { left: 0, right: 0, gas: false, brake: false, sprint: false };

// Renderer & scene
const canvas = $('game-canvas');
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  powerPreference: 'high-performance',
  preserveDrawingBuffer: true,
});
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

// Lighting rig (1 shadow-casting directional sun + hemisphere fill + cool/cyan rim)
const hemi = new THREE.HemisphereLight(mood.hemiSky, mood.hemiGround, mood.hemiIntensity);
scene.add(hemi);

const sun = new THREE.DirectionalLight(mood.sunColor, mood.sunIntensity);
sun.position.set(...mood.sunPos);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
sun.shadow.bias = -0.0005;
sun.shadow.normalBias = 0.04;
const sc = sun.shadow.camera;
sc.near = 10; sc.far = 420;
sc.left = -85; sc.right = 85; sc.top = 85; sc.bottom = -85;
scene.add(sun);
scene.add(sun.target);

const rim = new THREE.DirectionalLight(mood.rimColor, mood.rimIntensity);
rim.position.set(180, 90, -240);
scene.add(rim);

const skyPack = createSkyAndEnv(renderer, mood);
scene.add(skyPack.skyMesh);
let envTex = skyPack.bakeEnv();
scene.environment = envTex;
scene.environmentIntensity = mood.envIntensity;

// Pooled rain streak system (zero per-frame allocations!)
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
const rainMat = new THREE.LineBasicMaterial({
  color: 0xaad4ff,
  transparent: true,
  opacity: mood.rainIntensity * 0.42,
  depthWrite: false,
});
const rainLines = new THREE.LineSegments(rainGeo, rainMat);
rainLines.frustumCulled = false;
scene.add(rainLines);

const audio = new BikeAudio();
const bike = createHeroBike(mood);
scene.add(bike.root);

let world = null;

function applyMood(idx) {
  state.moodIdx = ((idx % MOOD_ORDER.length) + MOOD_ORDER.length) % MOOD_ORDER.length;
  mood = MOODS[MOOD_ORDER[state.moodIdx]];

  scene.fog.color.set(mood.fogColor);
  scene.fog.density = mood.fogDensity;
  renderer.toneMappingExposure = mood.exposure;

  hemi.color.set(mood.hemiSky);
  hemi.groundColor.set(mood.hemiGround);
  hemi.intensity = mood.hemiIntensity;
  sun.color.set(mood.sunColor);
  sun.intensity = mood.sunIntensity;
  rim.color.set(mood.rimColor);
  rim.intensity = mood.rimIntensity;

  skyPack.skyMat.uniforms.uTop.value.set(mood.skyTop);
  skyPack.skyMat.uniforms.uMid.value.set(mood.skyMid);
  skyPack.skyMat.uniforms.uHorizon.value.set(mood.skyHorizon);
  skyPack.skyMat.uniforms.uGround.value.set(mood.skyGround);
  skyPack.skyMat.uniforms.uSunDir.value.set(...mood.sunPos).normalize();
  skyPack.skyMat.uniforms.uSunColor.value.set(mood.sunColor);
  skyPack.skyMat.uniforms.uStarOp.value = mood.starOpacity;

  if (envTex) envTex.dispose();
  envTex = skyPack.bakeEnv();
  scene.environment = envTex;
  scene.environmentIntensity = mood.envIntensity;

  rainMat.opacity = mood.rainIntensity * 0.42;
  rainLines.visible = mood.rainIntensity > 0.02;

  bike.applyMood(mood);
  if (world) applyWorldMood(world, mood);
  const mb = $('btn-mood');
  if (mb) mb.textContent = mood.label;
}

function setQuality(q) {
  state.quality = q;
  if (q === 'tablet') {
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.15));
    sun.shadow.mapSize.set(1024, 1024);
  } else if (q === 'balanced') {
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    sun.shadow.mapSize.set(1024, 1024);
  } else {
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2.0));
    sun.shadow.mapSize.set(2048, 2048);
  }
  if (sun.shadow.map) { sun.shadow.map.dispose(); sun.shadow.map = null; }
  renderer.setSize(window.innerWidth, window.innerHeight);
  const qb = $('btn-quality');
  if (qb) qb.textContent = q === 'tablet' ? '60fps' : q === 'balanced' ? 'Bal' : 'Ultra';
}

// Toast helper
let toastTimer = null;
function showToast(text, ms = 2400) {
  const el = $('toast');
  if (!el) return;
  el.textContent = text;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), ms);
}

// Shop & Warp Drawer UI
function openShop(shop) {
  state.shopOpen = shop;
  const drawer = $('shop-drawer');
  const title = $('shop-title');
  const body = $('shop-body');
  if (!drawer || !body) return;
  title.textContent = shop.name;
  body.innerHTML = '';

  const mkRow = (label, active, priceLabel, onClick) => {
    const btn = document.createElement('button');
    btn.className = 'shop-item' + (active ? ' active' : '');
    btn.innerHTML = `<span>${label}</span><span class="price">${priceLabel}</span>`;
    btn.onclick = () => {
      audio.unlock();
      onClick();
      openShop(shop);
      updateHud();
    };
    body.appendChild(btn);
  };

  if (shop.kind === 'bike') {
    const h1 = document.createElement('div'); h1.className = 'shop-sec'; h1.textContent = 'Frame Paint'; body.appendChild(h1);
    BIKE_PAINTS.forEach((p) => {
      const owned = state.ownedPaints.has(p.id);
      const active = bike.frameMat.color.getHexString() === new THREE.Color(p.color).getHexString();
      mkRow(p.name, active, owned ? 'EQUIP' : `$${p.price}`, () => {
        if (!owned) {
          if (state.coins < p.price) return showToast('Collect Golden Spoke Stars for coins!');
          state.coins -= p.price;
          state.ownedPaints.add(p.id);
          audio.chime(720);
        }
        bike.setPaint(p.color, p.accent);
        showToast(`Equipped ${p.name}`);
      });
    });
    const h2 = document.createElement('div'); h2.className = 'shop-sec'; h2.textContent = 'Underglow LED'; body.appendChild(h2);
    UNDERGLOW_COLORS.forEach((g) => {
      const owned = state.ownedGlows.has(g.id);
      mkRow(g.name, false, owned ? 'EQUIP' : `$${g.price}`, () => {
        if (!owned) {
          if (state.coins < g.price) return showToast('Need more coins!');
          state.coins -= g.price;
          state.ownedGlows.add(g.id);
          audio.chime(820);
        }
        bike.setUnderglow(g.color);
        showToast(`Underglow: ${g.name}`);
      });
    });
    const h3 = document.createElement('div'); h3.className = 'shop-sec'; h3.textContent = 'Headlight Beam'; body.appendChild(h3);
    HEADLIGHT_TINTS.forEach((lt) => {
      const owned = state.ownedLights.has(lt.id);
      mkRow(lt.name, false, owned ? 'EQUIP' : `$${lt.price}`, () => {
        if (!owned) {
          if (state.coins < lt.price) return showToast('Need more coins!');
          state.coins -= lt.price;
          state.ownedLights.add(lt.id);
          audio.chime(780);
        }
        bike.setHeadlight(lt.color);
      });
    });
  } else if (shop.kind === 'kiosk') {
    mkRow('Espresso Nitro Shot (100% Stamina)', state.stamina > 95, '$10', () => {
      if (state.coins < 10) return showToast('Need $10!');
      state.coins -= 10;
      state.stamina = 100;
      audio.chime(880);
      showToast('Espresso Nitro Charged ⚡');
    });
    mkRow('Classic NYC Brass Bell', state.hasBrassBell, state.hasBrassBell ? 'OWNED' : '$25', () => {
      if (state.hasBrassBell) return audio.bell(true);
      if (state.coins < 25) return showToast('Need $25!');
      state.coins -= 25;
      state.hasBrassBell = true;
      audio.bell(true);
      showToast('Brass Bell Fitted! Press B');
    });
  }

  // Always offer fast-travel warp shortcuts from any kiosk/pier
  if (world) {
    const hw = document.createElement('div'); hw.className = 'shop-sec'; hw.textContent = 'Fast Travel Beacons'; body.appendChild(hw);
    world.warpPoints.forEach((wp) => {
      mkRow(wp.label, false, 'WARP', () => {
        warpTo(wp.id);
        closeShop();
      });
    });
  }
  drawer.classList.add('open');
}

function closeShop() {
  state.shopOpen = null;
  $('shop-drawer')?.classList.remove('open');
}

function warpTo(id) {
  if (!world) return;
  const wp = world.warpPoints.find((w) => w.id === id);
  if (!wp) return;
  state.x = wp.x;
  state.z = wp.z;
  state.y = 0;
  state.vy = 0;
  state.speed = 0;
  state.yaw = wp.yaw;
  state.lean = 0;
  showToast(wp.label.toUpperCase());
}

// Pre-allocated scratch objects (zero GC pressure!)
const _camDesired = new THREE.Vector3();
const _camLook = new THREE.Vector3();
const _cockpitW = new THREE.Vector3();
const _frustum = new THREE.Frustum();
const _projScreen = new THREE.Matrix4();

// Input bindings
window.addEventListener('keydown', (e) => {
  audio.unlock();
  const k = e.key.toLowerCase();
  keys[k] = true;
  if (k === 'c') {
    state.camMode = (state.camMode + 1) % CAM_LABELS.length;
    $('btn-cam').textContent = CAM_LABELS[state.camMode];
    showToast(`Camera: ${CAM_LABELS[state.camMode]}`);
  } else if (k === 't') {
    applyMood(state.moodIdx + 1);
    showToast(mood.label);
  } else if (k === 'b') {
    audio.bell(state.hasBrassBell);
  } else if (k === 'm') {
    const on = audio.toggle();
    $('btn-audio').textContent = on ? 'SFX' : 'Mute';
  } else if (k === 'r') {
    const st = audio.radio.nextStation();
    const rb = $('btn-radio');
    if (rb) rb.textContent = st.id === 'off' ? 'Radio Off' : st.id === 'boombap' ? 'Boom-Bap' : st.id === 'chill' ? 'Chill' : 'Dusk FM';
    showToast(`📻 ${st.name}`);
  } else if (k === 'e') {
    if (state.shopOpen) closeShop();
    else if (state.nearbyShop) openShop(state.nearbyShop);
  } else if (k === 'escape') {
    closeShop();
  } else if (k === ' ' && !state.airborne) {
    state.vy = 5.6;
    state.airborne = true;
    audio.hop();
  }
});
window.addEventListener('keyup', (e) => {
  keys[e.key.toLowerCase()] = false;
});
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// Minimap renderer
const miniCanvas = $('minimap');
const mg = miniCanvas ? miniCanvas.getContext('2d') : null;
function drawMinimap() {
  if (!mg || !world) return;
  const w = miniCanvas.width, h = miniCanvas.height;
  mg.clearRect(0, 0, w, h);
  mg.fillStyle = 'rgba(8, 13, 28, 0.82)';
  mg.fillRect(0, 0, w, h);

  const scale = 0.095;
  const tx = (wx) => w / 2 + (wx - state.x) * scale;
  const ty = (wz) => h / 2 + (wz - state.z) * scale;

  // Central Park patch
  mg.fillStyle = 'rgba(34, 139, 86, 0.45)';
  mg.fillRect(tx(-185), ty(-515), 440 * scale, 290 * scale);

  // Liberty Island
  mg.fillStyle = 'rgba(56, 189, 152, 0.5)';
  mg.beginPath();
  mg.arc(tx(-510), ty(1055), 92 * scale, 0, Math.PI * 2);
  mg.fill();

  // Real/spine roads
  mg.strokeStyle = 'rgba(180, 200, 235, 0.48)';
  mg.lineWidth = 2.2;
  world.minimapRoads.forEach(([x1, z1, x2, z2]) => {
    mg.beginPath();
    mg.moveTo(tx(x1), ty(z1));
    mg.lineTo(tx(x2), ty(z2));
    mg.stroke();
  });

  // Shops
  world.shops.forEach((s) => {
    mg.fillStyle = s.color;
    mg.beginPath();
    mg.arc(tx(s.x), ty(s.z), 4, 0, Math.PI * 2);
    mg.fill();
  });

  // Uncollected stars
  mg.fillStyle = '#ffd166';
  world.stars.forEach((st) => {
    if (st.collected) return;
    mg.fillRect(tx(st.x) - 1.5, ty(st.z) - 1.5, 3, 3);
  });

  // Player heading arrow
  mg.save();
  mg.translate(w / 2, h / 2);
  mg.rotate(-state.yaw);
  mg.fillStyle = '#00f0ff';
  mg.beginPath();
  mg.moveTo(0, -6);
  mg.lineTo(4.5, 5);
  mg.lineTo(0, 2.5);
  mg.lineTo(-4.5, 5);
  mg.closePath();
  mg.fill();
  mg.restore();
}

function updateHud() {
  const kmh = Math.round(Math.abs(state.speed) * 3.6);
  $('speed-val').textContent = String(kmh);
  $('coins-val').textContent = `$${state.coins}`;
  $('stars-val').textContent = `${state.starsFound}/${world ? world.stars.length : 16}`;
  $('stamina-fill').style.width = `${Math.max(0, Math.min(100, state.stamina))}%`;

  const promptEl = $('shop-prompt');
  if (state.nearbyShop && !state.shopOpen) {
    promptEl.textContent = `[E] ${state.nearbyShop.name} · ${state.nearbyShop.subtitle}`;
    promptEl.classList.add('show');
  } else {
    promptEl.classList.remove('show');
  }
}

// Fixed-timestep physics step (1/120 s)
function stepPhysics(dt) {
  const fwd = (keys['w'] || keys['arrowup'] || touch.gas ? 1 : 0) - (keys['s'] || keys['arrowdown'] || touch.brake ? 1 : 0);
  const steerIn = (keys['a'] || keys['arrowleft'] ? 1 : 0) - (keys['d'] || keys['arrowright'] ? 1 : 0) + (touch.left - touch.right);
  const sprinting = (keys['shift'] || touch.sprint) && fwd > 0 && state.stamina > 2;

  const maxSpeed = sprinting ? 28.5 : 19.5; // ~70–102 km/h exhilarating arcade road-bike feel!
  const accel = sprinting ? 22.0 : 12.8;

  if (fwd > 0) {
    state.speed += accel * dt;
    if (sprinting) state.stamina = Math.max(0, state.stamina - 22 * dt);
  } else if (fwd < 0) {
    state.speed -= 18.0 * dt;
  } else {
    // Natural coasting drag
    state.speed *= Math.exp(-0.92 * dt);
    if (Math.abs(state.speed) < 0.08) state.speed = 0;
  }
  if (!sprinting) state.stamina = Math.min(100, state.stamina + 11 * dt);
  state.speed = Math.max(-6.5, Math.min(maxSpeed, state.speed));

  const speedFactor = Math.min(1, Math.abs(state.speed) / 4.5);
  const steerTarget = steerIn * 0.62;
  state.steer += (steerTarget - state.steer) * Math.min(1, dt * 11);
  state.yaw += state.steer * speedFactor * 2.15 * dt * (state.speed >= -0.1 ? 1 : -1);

  const leanTarget = -state.steer * Math.min(1, Math.abs(state.speed) / 14) * 0.34;
  state.lean += (leanTarget - state.lean) * Math.min(1, dt * 9);
  const wheelieTarget = keys['q'] && state.speed > 4 ? 0.24 : 0;
  state.wheelie += (wheelieTarget - state.wheelie) * Math.min(1, dt * 7);

  // Move forward along -Z local axis
  const nx = state.x - Math.sin(state.yaw) * state.speed * dt;
  const nz = state.z - Math.cos(state.yaw) * state.speed * dt;

  // Collisions & world safety bounds (keep rider out of deep open water off piers)
  const [rx, rz] = resolveCollisions(nx, nz, 1.35, world.colliders);
  state.x = Math.max(-680, Math.min(760, rx));
  state.z = Math.max(-510, Math.min(1150, rz));

  // Hop gravity
  if (state.airborne || state.y > 0) {
    state.vy -= 17.5 * dt;
    state.y += state.vy * dt;
    if (state.y <= 0) {
      state.y = 0;
      state.vy = 0;
      state.airborne = false;
    }
  }

  // Spinning wheels & cranks synced cleanly to ground speed
  const dAngle = (state.speed * dt) / bike.wheelRadius;
  state.wheelAngle -= dAngle;
  if (fwd > 0 && !state.airborne) state.crankAngle -= dAngle * 0.52;

  // Check stars
  for (let i = 0; i < world.stars.length; i++) {
    const st = world.stars[i];
    if (st.collected) continue;
    if (Math.hypot(state.x - st.x, state.z - st.z) < 4.5) {
      st.collected = true;
      st.mesh.visible = false;
      state.starsFound += 1;
      state.coins += 25;
      audio.chime(980);
      showToast(`Golden Spoke Star! +$25 (${state.starsFound}/${world.stars.length})`);
    }
  }

  // District detection
  let dName = 'MANHATTAN';
  let bestDist = Infinity;
  for (const d of world.districts) {
    const dist = Math.hypot(state.x - d.x, state.z - d.z);
    if (dist < d.r && dist < bestDist) {
      bestDist = dist;
      dName = d.name;
    }
  }
  if (dName !== state.district) {
    state.district = dName;
    showToast(dName, 2600);
  }

  // Nearby unmanned shop
  state.nearbyShop = null;
  for (const s of world.shops) {
    if (Math.hypot(state.x - s.x, state.z - s.z) < s.radius) {
      state.nearbyShop = s;
      break;
    }
  }

  audio.update(dt, state.speed, fwd <= 0, mood.rainIntensity, state.airborne);
}

function updateCamera(dt) {
  const sinY = Math.sin(state.yaw);
  const cosY = Math.cos(state.yaw);
  const speedRatio = Math.min(1, Math.abs(state.speed) / 28);

  if (state.camMode === 0) {
    // Dynamic GTA 5/6 Chase with speed FOV kick
    camera.fov += (62 + speedRatio * 14 - camera.fov) * Math.min(1, dt * 6);
    camera.updateProjectionMatrix();
    const back = 5.4 + speedRatio * 1.1;
    _camDesired.set(state.x + sinY * back, state.y + 2.45, state.z + cosY * back);
    _camLook.set(state.x - sinY * 14, state.y + 1.9, state.z - cosY * 14);
    camera.position.lerp(_camDesired, Math.min(1, dt * 8));
    camera.lookAt(_camLook);
  } else if (state.camMode === 1) {
    // Low Cinema Hero Angle (skyline towering overhead!)
    camera.fov = 54;
    camera.updateProjectionMatrix();
    _camDesired.set(state.x + sinY * 4.4 + cosY * 2.2, state.y + 0.95, state.z + cosY * 4.4 - sinY * 2.2);
    _camLook.set(state.x - sinY * 18, state.y + 7.5, state.z - cosY * 18);
    camera.position.lerp(_camDesired, Math.min(1, dt * 7));
    camera.lookAt(_camLook);
  } else if (state.camMode === 2) {
    // First-Person Handlebar POV
    camera.fov = 72 + speedRatio * 10;
    camera.updateProjectionMatrix();
    bike.cockpitAnchor.getWorldPosition(_cockpitW);
    camera.position.copy(_cockpitW);
    _camLook.set(state.x - sinY * 28, state.y + 1.65, state.z - cosY * 28);
    camera.lookAt(_camLook);
  } else {
    // Scenic Drone Orbit
    camera.fov = 52;
    camera.updateProjectionMatrix();
    state.orbitAngle += dt * 0.25;
    _camDesired.set(state.x + Math.cos(state.orbitAngle) * 18, state.y + 7.2, state.z + Math.sin(state.orbitAngle) * 18);
    _camLook.set(state.x, state.y + 2.8, state.z);
    camera.position.copy(_camDesired);
    camera.lookAt(_camLook);
  }
}

function updateLODAndEffects(dt) {
  state.time += dt;
  skyPack.skyMat.uniforms.uTime.value = state.time;
  if (world.waterUniforms) world.waterUniforms.uTime.value = state.time;
  if (world.nyBall) world.nyBall.rotation.y += dt * 0.5;
  if (world.torchFlame) {
    const f = 0.92 + Math.sin(state.time * 9.0) * 0.12 + Math.cos(state.time * 15.0) * 0.08;
    world.torchFlame.scale.set(f, f * 1.08, f);
  }

  // Animate Collectible Stars
  for (let i = 0; i < world.stars.length; i++) {
    const st = world.stars[i];
    if (st.collected) continue;
    st.mesh.rotation.y += dt * 1.9;
    st.mesh.position.y = 1.9 + Math.sin(state.time * 2.8 + i) * 0.35;
  }

  // Move directional shadow frustum with the player (crisp shadows anywhere in NYC!)
  sun.position.set(state.x + mood.sunPos[0] * 0.45, Math.max(40, mood.sunPos[1] * 0.8), state.z + mood.sunPos[2] * 0.45);
  sun.target.position.set(state.x, 0, state.z);

  // Frustum & distance LOD culling
  _projScreen.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  _frustum.setFromProjectionMatrix(_projScreen);
  for (let i = 0; i < world.lodGroups.length; i++) {
    const lg = world.lodGroups[i];
    if (lg.maxDist > 0) {
      const dist = Math.hypot(camera.position.x - lg.center.x, camera.position.z - lg.center.z);
      lg.obj.visible = dist < lg.maxDist + lg.radius;
    }
  }

  // Rain streaks pooled around camera
  if (rainLines.visible) {
    const attr = rainGeo.attributes.position;
    const arr = attr.array;
    const speed = 38;
    for (let i = 0; i < RAIN_COUNT; i++) {
      let y = (rainSeeds[i * 3 + 1] - state.time * speed) % 44;
      if (y < 0) y += 44;
      const rx = camera.position.x + rainSeeds[i * 3];
      const rz = camera.position.z + rainSeeds[i * 3 + 2];
      const base = i * 6;
      arr[base] = rx; arr[base + 1] = y; arr[base + 2] = rz;
      arr[base + 3] = rx - 0.14; arr[base + 4] = y - 1.7; arr[base + 5] = rz;
    }
    attr.needsUpdate = true;
  }
}

// UI button wiring
function bindUI() {
  $('btn-mood').onclick = () => { audio.unlock(); applyMood(state.moodIdx + 1); showToast(mood.label); };
  $('btn-cam').onclick = () => { audio.unlock(); state.camMode = (state.camMode + 1) % CAM_LABELS.length; $('btn-cam').textContent = CAM_LABELS[state.camMode]; };
  $('btn-audio').onclick = () => { audio.unlock(); const on = audio.toggle(); $('btn-audio').textContent = on ? 'SFX' : 'Mute'; };
  const br = $('btn-radio'); if (br) br.onclick = () => {
    audio.unlock();
    const st = audio.radio.nextStation();
    br.textContent = st.id === 'off' ? 'Radio Off' : st.id === 'boombap' ? 'Boom-Bap' : st.id === 'chill' ? 'Chill' : 'Dusk FM';
    showToast(`📻 ${st.name}`);
  };
  $('btn-quality').onclick = () => { setQuality(state.quality === 'tablet' ? 'balanced' : state.quality === 'balanced' ? 'ultra' : 'tablet'); };
  $('btn-map').onclick = () => { audio.unlock(); openShop({ name: 'NYC Fast Travel', kind: 'warp' }); };
  $('shop-close').onclick = closeShop;
  $('shop-prompt').onclick = () => { if (state.nearbyShop) openShop(state.nearbyShop); };

  // Touch buttons
  const hold = (id, fn) => {
    const el = $(id);
    if (!el) return;
    el.addEventListener('pointerdown', (e) => { e.preventDefault(); audio.unlock(); fn(true); });
    el.addEventListener('pointerup', () => fn(false));
    el.addEventListener('pointercancel', () => fn(false));
    el.addEventListener('pointerleave', () => fn(false));
  };
  hold('t-left', (v) => { touch.left = v ? 1 : 0; });
  hold('t-right', (v) => { touch.right = v ? 1 : 0; });
  hold('t-gas', (v) => { touch.gas = v; });
  hold('t-brake', (v) => { touch.brake = v; });
  hold('t-sprint', (v) => { touch.sprint = v; });
  const tBell = $('t-bell'); if (tBell) tBell.onclick = () => { audio.unlock(); audio.bell(state.hasBrassBell); };
  const tHop = $('t-hop'); if (tHop) tHop.onclick = () => { audio.unlock(); if (!state.airborne) { state.vy = 5.6; state.airborne = true; audio.hop(); } };
}

let lastT = performance.now();
let acc = 0;
const FIXED = 1 / 120;

function tick(now) {
  const rawDt = Math.min(0.05, Math.max(0.001, (now - lastT) / 1000));
  lastT = now;
  acc += rawDt;

  while (acc >= FIXED) {
    stepPhysics(FIXED);
    acc -= FIXED;
  }

  bike.root.position.set(state.x, state.y, state.z);
  bike.root.rotation.y = state.yaw;
  bike.leanGroup.rotation.z = state.lean;
  bike.leanGroup.rotation.x = state.wheelie;
  bike.steerPivot.rotation.y = state.steer * 0.42;
  bike.frontWheel.rotation.x = state.wheelAngle;
  bike.rearWheel.rotation.x = state.wheelAngle;
  bike.crankGroup.rotation.x = state.crankAngle;

  updateCamera(rawDt);
  updateLODAndEffects(rawDt);
  skyPack.skyMesh.position.copy(camera.position);

  renderer.render(scene, camera);

  // Throttled HUD & minimap update
  state.fpsAcc += rawDt;
  state.fpsFrames += 1;
  if (state.fpsAcc >= 0.25) {
    state.fps = Math.round(state.fpsFrames / state.fpsAcc);
    state.fpsAcc = 0;
    state.fpsFrames = 0;
  }
  drawMinimap();
  updateHud();
  requestAnimationFrame(tick);
}

async function init() {
  bindUI();
  world = await buildNYCWorld(scene, mood, (msg) => {
    const el = $('load-msg');
    if (el) el.textContent = msg;
  });
  $('loading')?.classList.add('done');
  showToast('TIMES SQUARE BOWTIE', 2800);

  // Headless Playwright QA & inspection hook
  window.__NYCVELO_DEBUG__ = {
    stats: () => ({
      fps: state.fps,
      drawCalls: renderer.info.render.calls,
      triangles: renderer.info.render.triangles,
      geometries: renderer.info.memory.geometries,
      textures: renderer.info.memory.textures,
      pos: [Number(state.x.toFixed(1)), Number(state.y.toFixed(1)), Number(state.z.toFixed(1))],
      district: state.district,
      mood: mood.id,
      camMode: state.camMode,
      realBuildings: world.gisStats.realBuildings,
      realRoads: world.gisStats.realRoads,
      coins: state.coins,
      stars: state.starsFound,
    }),
    setMood: (id) => {
      const i = MOOD_ORDER.indexOf(id);
      if (i >= 0) applyMood(i);
    },
    setCam: (mode) => {
      state.camMode = mode;
      $('btn-cam').textContent = CAM_LABELS[mode] || 'Chase';
    },
    setPose: (x, z, yaw = 0, camMode = 0) => {
      state.x = x; state.z = z; state.yaw = yaw; state.speed = 0; state.y = 0; state.camMode = camMode;
      updateCamera(1.0);
      renderer.render(scene, camera);
    },
    openShop: (kind = 'bike') => {
      const s = world.shops.find((x) => x.kind === kind) || world.shops[0];
      openShop(s);
    },
    closeShop,
    lookAt: (cx, cy, cz, tx, ty, tz) => {
      camera.fov = 56;
      camera.updateProjectionMatrix();
      camera.position.set(cx, cy, cz);
      camera.lookAt(tx, ty, tz);
      renderer.render(scene, camera);
    },
    renderOnce: () => renderer.render(scene, camera),
  };

  requestAnimationFrame(tick);
}

init().catch((err) => {
  console.error('NYC Velo init failed:', err);
  const el = $('load-msg');
  if (el) el.textContent = 'Init error: ' + err.message;
});
