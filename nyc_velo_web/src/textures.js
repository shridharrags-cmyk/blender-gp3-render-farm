// NYC Velo RTX Textures & Image-2 Cinematic Sky Engine
// High-Res 1024x1024 Micro-Window Skyscraper PBR (Diffuse + Emissive + Roughness + Carved Mullion NormalMap)
// + Real Poly Haven CC0 1K PBR Maps + Real sunset_1k.hdr IBL + Multi-Octave Volumetric Sunset Clouds
import * as THREE from 'three';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';

function mkCanvas(w, h) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  return [c, c.getContext('2d')];
}
function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}

/**
 * Generates ultra-dense, photoreal Manhattan skyscraper facade PBR atlases
 * inspired directly by Image 2: obsidian/charcoal reflective glass towers packed with
 * THOUSANDS of razor-sharp micro-scale warm office lights, louver bands, and deep mullions!
 */
export function createMicroFacadePBR(style = 'obsidian', seed = 101) {
  const W = 512, H = 1024;
  const [cd, gd] = mkCanvas(W, H);
  const [ce, ge] = mkCanvas(W, H);
  const [cr, gr] = mkCanvas(W, H);
  const [cn, gn] = mkCanvas(W, H);
  const rand = rng(seed);

  const pal = {
    obsidian: { wall: '#090e1a', mullion: '#192233', roughWall: 140, roughGlass: 16, winW: 5, winH: 7, gapX: 2, gapY: 5, litRate: 0.46, warmBias: 0.82 },
    steel:    { wall: '#101622', mullion: '#283548', roughWall: 110, roughGlass: 15, winW: 6, winH: 6, gapX: 2, gapY: 4, litRate: 0.42, warmBias: 0.66 },
    champagne:{ wall: '#241f1c', mullion: '#473e34', roughWall: 165, roughGlass: 22, winW: 5, winH: 8, gapX: 3, gapY: 6, litRate: 0.48, warmBias: 0.92 },
    cool:     { wall: '#0c1424', mullion: '#213148', roughWall: 120, roughGlass: 14, winW: 6, winH: 7, gapX: 1, gapY: 5, litRate: 0.44, warmBias: 0.50 },
    terracotta:{ wall: '#2e1d19', mullion: '#4a2f28', roughWall: 185, roughGlass: 24, winW: 6, winH: 9, gapX: 4, gapY: 6, litRate: 0.45, warmBias: 0.94 },
  }[style] || { wall: '#090e1a', mullion: '#192233', roughWall: 140, roughGlass: 16, winW: 5, winH: 7, gapX: 2, gapY: 5, litRate: 0.46, warmBias: 0.82 };

  gd.fillStyle = pal.wall; gd.fillRect(0, 0, W, H);
  ge.fillStyle = '#000000'; ge.fillRect(0, 0, W, H);
  gr.fillStyle = `rgb(${pal.roughWall},${pal.roughWall},${pal.roughWall})`; gr.fillRect(0, 0, W, H);
  gn.fillStyle = 'rgb(128,128,255)'; gn.fillRect(0, 0, W, H);

  const warmCols = ['#ffefcc', '#ffdf9e', '#ffc875', '#ffb35c', '#fff4df', '#ffe6ba'];
  const coolCols = ['#cfe8ff', '#a8d4ff', '#e4f0ff', '#ffd6f2'];

  const stepX = pal.winW + pal.gapX;
  const stepY = pal.winH + pal.gapY;
  let floorIdx = 0;

  for (let y = 0; y < H; y += stepY) {
    floorIdx++;
    // Real skyscraper mechanical louver band every ~18 floors
    const isMech = floorIdx % 18 === 0;
    if (isMech) {
      gd.fillStyle = '#070a12';
      gd.fillRect(0, y, W, stepY + 3);
      for (let ly = y; ly < y + stepY; ly += 2) {
        gd.fillStyle = 'rgba(255,255,255,0.06)';
        gd.fillRect(0, ly, W, 1);
        gn.fillStyle = 'rgb(128,165,255)';
        gn.fillRect(0, ly, W, 1);
      }
      continue;
    }

    // Floor slab spandrel bevel in diffuse & normal map
    gd.fillStyle = pal.mullion;
    gd.fillRect(0, y, W, Math.max(2, pal.gapY - 2));
    gn.fillStyle = 'rgb(128,96,245)';
    gn.fillRect(0, y, W, 2);

    const floorLit = rand() < 0.78;
    const floorStrength = 0.25 + rand() * 0.75;
    // Office bay grouping (realistic clusters of lit desks vs dark empty suites!)
    let clusterOn = rand() < pal.litRate;
    let clusterLeft = 2 + Math.floor(rand() * 8);

    for (let x = 0; x < W; x += stepX) {
      if (clusterLeft-- <= 0) {
        clusterOn = rand() < pal.litRate;
        clusterLeft = 2 + Math.floor(rand() * 9);
      }
      // Subtle dark glass reflection gradient inside each tiny pane
      const glassB = 26 + Math.floor(rand() * 24);
      gd.fillStyle = `rgb(${Math.floor(glassB * 0.55)}, ${Math.floor(glassB * 0.85)}, ${Math.floor(glassB * 1.45)})`;
      gd.fillRect(x, y + pal.gapY - 1, pal.winW, pal.winH);

      gr.fillStyle = `rgb(${pal.roughGlass},${pal.roughGlass},${pal.roughGlass})`;
      gr.fillRect(x, y + pal.gapY - 1, pal.winW, pal.winH);

      // Vertical mullion normal bevel
      gn.fillStyle = 'rgb(96,128,245)';
      gn.fillRect(x - 1, y + pal.gapY - 1, 1, pal.winH);
      gn.fillStyle = 'rgb(162,128,245)';
      gn.fillRect(x + pal.winW, y + pal.gapY - 1, 1, pal.winH);

      if (floorLit && clusterOn && rand() < 0.82) {
        const isWarm = rand() < pal.warmBias;
        const c = isWarm
          ? warmCols[Math.floor(rand() * warmCols.length)]
          : coolCols[Math.floor(rand() * coolCols.length)];
        ge.globalAlpha = floorStrength * (0.45 + rand() * 0.55);
        ge.fillStyle = c;
        ge.fillRect(x, y + pal.gapY - 1, pal.winW, pal.winH);
        // Subtle interior ceiling/desk band shadow
        if (rand() < 0.55) {
          ge.fillStyle = 'rgba(0,0,0,0.42)';
          ge.fillRect(x, y + pal.gapY + pal.winH * 0.55, pal.winW, 2);
        }
        ge.globalAlpha = 1;
      }
    }
  }

  // Warm bright ground-floor lobby strip if tiled at bottom
  const wrap = (tex, srgb) => {
    tex.wrapS = THREE.RepeatWrapping; tex.wrapT = THREE.RepeatWrapping;
    tex.anisotropy = 8;
    if (srgb) tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  };
  return {
    map: wrap(new THREE.CanvasTexture(cd), true),
    emissiveMap: wrap(new THREE.CanvasTexture(ce), true),
    roughnessMap: wrap(new THREE.CanvasTexture(cr), false),
    normalMap: wrap(new THREE.CanvasTexture(cn), false),
  };
}

/**
 * Loads real CC0 Poly Haven 1K PBR sets (asphalt, concrete, brick) safely with RepeatWrapping.
 */
export function loadRealPBR(repeatX = 28, repeatY = 28, prefix = 'asphalt') {
  const loader = new THREE.TextureLoader();
  const prep = (url, srgb) => {
    const t = loader.load(url);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(repeatX, repeatY);
    t.anisotropy = 8;
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    return t;
  };
  const set = {
    map: prep(`assets/pbr/${prefix}_diff.jpg`, true),
    normalMap: prep(`assets/pbr/${prefix}_nor.jpg`, false),
  };
  if (prefix === 'asphalt') {
    set.roughnessMap = prep(`assets/pbr/${prefix}_rough.jpg`, false);
  }
  return set;
}

/**
 * Glowing warm retail storefront arcade atlas for street-level ground floors!
 */
export function createStorefrontAtlas() {
  const W = 512, H = 128;
  const [cd, gd] = mkCanvas(W, H);
  const [ce, ge] = mkCanvas(W, H);
  const rand = rng(777);
  gd.fillStyle = '#14171e'; gd.fillRect(0, 0, W, H);
  ge.fillStyle = '#000000'; ge.fillRect(0, 0, W, H);

  const glows = ['#ffcf88', '#ffe6b8', '#ffa966', '#9ae7ff', '#ff80bf', '#fff0d0'];
  for (let x = 8; x < W - 40; x += 64) {
    const sw = 48 + Math.floor(rand() * 8);
    // Dark granite pilasters
    gd.fillStyle = '#252932'; gd.fillRect(x - 6, 0, 6, H);
    // Awning bar
    gd.fillStyle = rand() < 0.5 ? '#1c2536' : '#3a1d28';
    gd.fillRect(x, 18, sw, 14);
    // Lit storefront glass bay
    const col = glows[Math.floor(rand() * glows.length)];
    const grad = ge.createLinearGradient(0, 34, 0, H - 6);
    grad.addColorStop(0, col);
    grad.addColorStop(1, '#3b2416');
    ge.globalAlpha = 0.72 + rand() * 0.28;
    ge.fillStyle = grad;
    ge.fillRect(x + 2, 36, sw - 4, H - 46);
    gd.fillStyle = col;
    gd.fillRect(x + 2, 36, sw - 4, H - 46);
    // Door frame mullions
    ge.fillStyle = '#000000';
    ge.fillRect(x + sw * 0.5 - 1, 36, 2, H - 46);
    ge.globalAlpha = 1;
  }
  const map = new THREE.CanvasTexture(cd); map.wrapS = map.wrapT = THREE.RepeatWrapping; map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 8;
  const em = new THREE.CanvasTexture(ce); em.wrapS = em.wrapT = THREE.RepeatWrapping; em.colorSpace = THREE.SRGBColorSpace; em.anisotropy = 8;
  return { map, emissiveMap: em };
}

export function createRoadStripeTexture(kind = 'avenue') {
  const w = 512, h = 512;
  const [c, g] = mkCanvas(w, h);
  g.fillStyle = 'rgba(20,24,32,0.0)'; g.fillRect(0, 0, w, h);

  if (kind === 'avenue') {
    g.fillStyle = '#eab308';
    g.fillRect(w / 2 - 9, 0, 5, h); g.fillRect(w / 2 + 4, 0, 5, h);
    g.fillStyle = 'rgba(241,245,249,0.72)';
    for (let y = 0; y < h; y += 72) {
      g.fillRect(w * 0.26 - 2, y, 5, 36);
      g.fillRect(w * 0.74 - 2, y, 5, 36);
    }
    // Crisp NYC green bike lane paint along right edge
    g.fillStyle = 'rgba(16, 148, 108, 0.78)';
    g.fillRect(w - 58, 0, 44, h);
    g.fillStyle = 'rgba(255,255,255,0.82)';
    g.fillRect(w - 62, 0, 4, h); g.fillRect(w - 14, 0, 4, h);
  } else if (kind === 'bridge') {
    g.fillStyle = '#5c4632'; g.fillRect(0, 0, w, h);
    for (let y = 0; y < h; y += 16) {
      g.fillStyle = y % 32 === 0 ? 'rgba(30,20,12,0.45)' : 'rgba(128,96,68,0.22)';
      g.fillRect(0, y, w, 14);
    }
    g.fillStyle = 'rgba(255,230,175,0.85)';
    g.fillRect(16, 0, 6, h); g.fillRect(w - 22, 0, 6, h);
  } else {
    g.fillStyle = '#202b3a'; g.fillRect(0, 0, w, h);
    g.fillStyle = 'rgba(20, 200, 180, 0.85)';
    g.fillRect(18, 0, 8, h); g.fillRect(w - 26, 0, 8, h);
    g.fillStyle = 'rgba(241,245,249,0.75)';
    for (let y = 0; y < h; y += 64) g.fillRect(w / 2 - 3, y, 6, 30);
  }
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}

export function createCrosswalkTexture() {
  const [c, g] = mkCanvas(512, 128);
  g.clearRect(0, 0, 512, 128);
  g.fillStyle = 'rgba(235, 240, 248, 0.82)';
  for (let x = 16; x < 496; x += 52) g.fillRect(x, 12, 30, 104);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}

/**
 * Image-2 Blazing Golden/Coral/Indigo Volumetric Backlit Sunset Sky Dome + Real HDRI Loader!
 */
export function createSkyAndEnv(renderer, mood) {
  const skyGeo = new THREE.SphereGeometry(3200, 40, 24);
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uTop: { value: new THREE.Color(mood.skyTop) },
      uMid: { value: new THREE.Color(mood.skyMid) },
      uHorizon: { value: new THREE.Color(mood.skyHorizon) },
      uHorizonWarm: { value: new THREE.Color(mood.skyHorizonWarm) },
      uGround: { value: new THREE.Color(mood.skyGround) },
      uSunDir: { value: new THREE.Vector3(...mood.sunPos).normalize() },
      uSunColor: { value: new THREE.Color(mood.sunColor) },
      uStarOp: { value: mood.starOpacity },
      uCloudDark: { value: new THREE.Color(mood.cloudDark) },
      uTime: { value: 0 },
    },
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vDir = position;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform vec3 uTop; uniform vec3 uMid; uniform vec3 uHorizon; uniform vec3 uHorizonWarm;
      uniform vec3 uGround; uniform vec3 uSunDir; uniform vec3 uSunColor; uniform float uStarOp;
      uniform vec3 uCloudDark; uniform float uTime; varying vec3 vDir;

      float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123); }
      float noise(vec2 p) {
        vec2 i = floor(p); vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
                   mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
      }
      float fbm(vec2 p) {
        float v = 0.0; float a = 0.5;
        for (int i = 0; i < 5; i++) {
          v += a * noise(p);
          p = p * 2.06 + vec2(1.7, 9.2);
          a *= 0.5;
        }
        return v;
      }

      void main() {
        vec3 d = normalize(vDir);
        float y = d.y;
        vec3 sDir = normalize(uSunDir);
        float sunAz = pow(max(dot(normalize(vec2(d.x, d.z)), normalize(vec2(sDir.x, sDir.z))), 0.0), 1.6);
        vec3 horCol = mix(uHorizon, uHorizonWarm, 0.45 + sunAz * 0.55);

        vec3 col;
        if (y >= 0.0) {
          float h1 = pow(clamp(y, 0.0, 1.0), 0.30);
          float h2 = pow(clamp(y, 0.0, 1.0), 0.92);
          col = mix(horCol, uMid, h1);
          col = mix(col, uTop, h2);
        } else {
          col = mix(horCol * 0.65, uGround, pow(clamp(-y, 0.0, 1.0), 0.45));
        }

        // Intense Image-2 golden sunset horizon band
        float band = exp(-pow((y - 0.045) / 0.14, 2.0));
        col += mix(uHorizonWarm, uSunColor, 0.55) * band * (0.35 + sunAz * 0.45);

        // Mie solar corona + sharp sun disc
        float sunDot = max(dot(d, sDir), 0.0);
        col += uSunColor * (pow(sunDot, 12.0) * 0.42 + pow(sunDot, 280.0) * 1.8);

        // Rich multi-octave backlit FBM cumulus/stratocumulus clouds (Image 2 signature!)
        if (y > 0.015) {
          vec2 uv = d.xz / (y + 0.13) * 1.45 + vec2(uTime * 0.0045, uTime * 0.002);
          float n = fbm(uv);
          float nLit = fbm(uv + sDir.xz * 0.22);
          float density = smoothstep(0.42, 0.78, n) * smoothstep(0.015, 0.11, y) * (1.0 - smoothstep(0.55, 0.94, y));
          float rimLit = clamp((n - nLit) * 3.8 + 0.55, 0.0, 1.0);
          vec3 cloudCol = mix(uCloudDark, mix(uHorizonWarm, uSunColor, 0.55) * 1.28, rimLit * (0.42 + sunAz * 0.58));
          col = mix(col, cloudCol, density * 0.84);
        }

        // High-altitude stars visible in indigo zenith
        if (uStarOp > 0.01 && y > 0.16) {
          vec2 suv = floor(d.xz / (y + 0.01) * 190.0);
          float st = step(0.9974, hash(suv));
          col += vec3(0.88, 0.93, 1.0) * st * uStarOp * smoothstep(0.16, 0.48, y);
        }

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });

  const skyMesh = new THREE.Mesh(skyGeo, skyMat);
  skyMesh.frustumCulled = false;

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.add(new THREE.Mesh(new THREE.SphereGeometry(20, 20, 12), skyMat));

  let currentRT = null;
  let hdriRT = null;
  const bakeEnv = () => {
    const nextRT = pmrem.fromScene(envScene, 0.035);
    if (currentRT) currentRT.dispose();
    currentRT = nextRT;
    return nextRT.texture;
  };

  // Load real golden-hour HDRI for crisp physical metallic/glass IBL reflections
  const loadHDRI = (scene) => {
    new HDRLoader().load('assets/pbr/sunset_1k.hdr', (hdr) => {
      hdr.mapping = THREE.EquirectangularReflectionMapping;
      const rt = pmrem.fromEquirectangular(hdr);
      if (hdriRT) hdriRT.dispose();
      hdriRT = rt;
      hdr.dispose();
      scene.environment = rt.texture;
    }, undefined, () => {});
  };

  return { skyMesh, skyMat, bakeEnv, loadHDRI, pmrem };
}
