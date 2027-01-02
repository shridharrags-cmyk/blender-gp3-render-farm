// Procedural PBR Texture Atlases, Wet Asphalt Maps, Crosswalks & Leak-Free PMREM Sky
import * as THREE from 'three';

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return [c, c.getContext('2d')];
}

function seededRand(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export function createFacadeSet(style = 'glass', seed = 101) {
  const w = 256, h = 512;
  const [cd, gd] = makeCanvas(w, h);
  const [ce, ge] = makeCanvas(w, h);
  const [cr, gr] = makeCanvas(w, h);
  const rand = seededRand(seed);

  const palettes = {
    glass: { base: '#16253b', frame: '#2a415e', rough: 0.24, winW: 12, winH: 18, padX: 4, padY: 6 },
    deco: { base: '#8e8474', frame: '#6a6255', rough: 0.68, winW: 10, winH: 16, padX: 6, padY: 10 },
    brick: { base: '#5e3c32', frame: '#3d2822', rough: 0.78, winW: 10, winH: 16, padX: 6, padY: 8 },
    fidi: { base: '#1d2b3d', frame: '#3d5168', rough: 0.20, winW: 14, winH: 14, padX: 2, padY: 4 },
  };
  const pal = palettes[style] || palettes.glass;

  gd.fillStyle = pal.base; gd.fillRect(0, 0, w, h);
  ge.fillStyle = '#000000'; ge.fillRect(0, 0, w, h);
  const rVal = Math.round(pal.rough * 255);
  gr.fillStyle = `rgb(${rVal},${rVal},${rVal})`; gr.fillRect(0, 0, w, h);

  for (let x = 0; x < w; x += pal.winW + pal.padX) {
    gd.fillStyle = pal.frame;
    gd.fillRect(x, 0, Math.max(1, pal.padX - 1), h);
  }

  const warm = ['#ffcf8c', '#ffe8bc', '#ffad66', '#9ed8ff', '#cceeff', '#ffc0e6'];
  for (let y = pal.padY; y < h - pal.winH; y += pal.winH + pal.padY) {
    gd.fillStyle = 'rgba(0,0,0,0.24)';
    gd.fillRect(0, y - Math.min(3, pal.padY), w, Math.min(3, pal.padY));
    const litFloor = rand() < 0.74;
    for (let x = pal.padX; x < w - pal.winW; x += pal.winW + pal.padX) {
      gd.fillStyle = style === 'glass' || style === 'fidi'
        ? `rgba(${28 + Math.floor(rand() * 38)}, ${68 + Math.floor(rand() * 58)}, ${112 + Math.floor(rand() * 68)}, 0.92)`
        : `rgba(${18 + Math.floor(rand() * 20)}, ${28 + Math.floor(rand() * 28)}, ${46 + Math.floor(rand() * 34)}, 0.94)`;
      gd.fillRect(x, y, pal.winW, pal.winH);
      gr.fillStyle = '#141414';
      gr.fillRect(x, y, pal.winW, pal.winH);

      if (litFloor && rand() < (style === 'glass' ? 0.52 : 0.38)) {
        ge.globalAlpha = 0.4 + rand() * 0.6;
        ge.fillStyle = warm[Math.floor(rand() * warm.length)];
        ge.fillRect(x + 1, y + 1, pal.winW - 2, pal.winH - 2);
        if (rand() < 0.45) {
          ge.fillStyle = 'rgba(0,0,0,0.36)';
          ge.fillRect(x + 1, y + pal.winH * 0.55, pal.winW - 2, 2);
        }
        ge.globalAlpha = 1;
      }
    }
  }

  const wrap = (tex, srgb) => {
    tex.wrapS = THREE.RepeatWrapping; tex.wrapT = THREE.RepeatWrapping;
    tex.anisotropy = 4;
    if (srgb) tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  };
  return {
    map: wrap(new THREE.CanvasTexture(cd), true),
    emissiveMap: wrap(new THREE.CanvasTexture(ce), true),
    roughnessMap: wrap(new THREE.CanvasTexture(cr), false),
  };
}

export function createWetAsphaltSet() {
  const s = 512;
  const [cd, gd] = makeCanvas(s, s);
  const [cr, gr] = makeCanvas(s, s);
  const rand = seededRand(4242);

  gd.fillStyle = '#1a1e28'; gd.fillRect(0, 0, s, s);
  gr.fillStyle = 'rgb(142,142,142)'; gr.fillRect(0, 0, s, s);

  for (let i = 0; i < 7500; i++) {
    const x = rand() * s, y = rand() * s;
    const v = 20 + Math.floor(rand() * 34);
    gd.fillStyle = `rgb(${v},${v + 2},${v + 8})`;
    gd.fillRect(x, y, 2, 2);
  }
  for (let i = 0; i < 18; i++) {
    const px = rand() * s, py = rand() * s;
    const rx = 32 + rand() * 92, ry = 22 + rand() * 68;
    const grad = gr.createRadialGradient(px, py, 4, px, py, Math.max(rx, ry));
    grad.addColorStop(0, 'rgba(12,12,12,0.94)');
    grad.addColorStop(0.55, 'rgba(38,38,38,0.68)');
    grad.addColorStop(1, 'rgba(142,142,142,0)');
    gr.fillStyle = grad;
    gr.beginPath(); gr.ellipse(px, py, rx, ry, rand() * Math.PI, 0, Math.PI * 2); gr.fill();
  }

  const map = new THREE.CanvasTexture(cd);
  map.wrapS = map.wrapT = THREE.RepeatWrapping; map.repeat.set(42, 42);
  map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 4;
  const roughnessMap = new THREE.CanvasTexture(cr);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.RepeatWrapping; roughnessMap.repeat.set(42, 42);
  roughnessMap.anisotropy = 4;
  return { map, roughnessMap };
}

export function createRoadStripeTexture(kind = 'avenue') {
  const w = 256, h = 512;
  const [c, g] = makeCanvas(w, h);
  g.fillStyle = '#1b202b'; g.fillRect(0, 0, w, h);
  g.fillStyle = 'rgba(10,12,18,0.35)';
  g.fillRect(34, 0, 32, h); g.fillRect(w - 66, 0, 32, h);

  if (kind === 'avenue') {
    g.fillStyle = '#f0bc1d';
    g.fillRect(w / 2 - 7, 0, 4, h); g.fillRect(w / 2 + 3, 0, 4, h);
    g.fillStyle = 'rgba(241,245,249,0.78)';
    for (let y = 0; y < h; y += 64) { g.fillRect(w * 0.25 - 2, y, 4, 34); g.fillRect(w * 0.75 - 2, y, 4, 34); }
    // Iconic NYC emerald bike lane
    g.fillStyle = 'rgba(14, 165, 118, 0.88)';
    g.fillRect(w - 30, 0, 22, h);
    g.fillStyle = '#f8fafc';
    g.fillRect(w - 33, 0, 3, h); g.fillRect(w - 8, 0, 3, h);
  } else if (kind === 'bridge') {
    g.fillStyle = '#6f553d'; g.fillRect(0, 0, w, h);
    for (let y = 0; y < h; y += 16) {
      g.fillStyle = y % 32 === 0 ? 'rgba(46,32,20,0.48)' : 'rgba(135,106,80,0.25)';
      g.fillRect(0, y, w, 14);
    }
    g.fillStyle = '#f8fafc'; g.fillRect(w / 2 - 3, 0, 6, h);
    g.fillStyle = 'rgba(255,214,120,0.85)';
    g.fillRect(8, 0, 4, h); g.fillRect(w - 12, 0, 4, h);
  } else if (kind === 'causeway') {
    g.fillStyle = '#223144'; g.fillRect(0, 0, w, h);
    g.fillStyle = '#14b8a6';
    g.fillRect(14, 0, 6, h); g.fillRect(w - 20, 0, 6, h);
    g.fillStyle = 'rgba(226,232,240,0.85)';
    for (let y = 0; y < h; y += 56) g.fillRect(w / 2 - 2, y, 4, 28);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 4;
  return tex;
}

export function createCrosswalkTexture() {
  const [c, g] = makeCanvas(256, 64);
  g.clearRect(0, 0, 256, 64);
  g.fillStyle = 'rgba(241, 245, 249, 0.85)';
  for (let x = 8; x < 248; x += 28) g.fillRect(x, 6, 16, 52);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export function createProceduralBillboard(variant = 0) {
  const [c, g] = makeCanvas(512, 256);
  const styles = [
    ['#ff1e8e', '#00e5ff', '#ffb703'],
    ['#0b132b', '#00f5d4', '#ff5400'],
    ['#3a0ca3', '#f72585', '#4cc9f0'],
    ['#1d3557', '#ff9f1c', '#e63946'],
  ];
  const [c1, c2, c3] = styles[variant % styles.length];
  const grad = g.createLinearGradient(0, 0, 512, 256);
  grad.addColorStop(0, c1); grad.addColorStop(0.55, c2); grad.addColorStop(1, c3);
  g.fillStyle = grad; g.fillRect(0, 0, 512, 256);
  g.strokeStyle = 'rgba(255,255,255,0.45)'; g.lineWidth = 6;
  for (let i = 0; i < 4; i++) {
    g.beginPath(); g.arc(256, 128, 42 + i * 32, 0.2, Math.PI * 1.45); g.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 4;
  return tex;
}

export function createSkyAndEnv(renderer, mood) {
  const skyGeo = new THREE.SphereGeometry(2800, 32, 20);
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uTop: { value: new THREE.Color(mood.skyTop) },
      uMid: { value: new THREE.Color(mood.skyMid) },
      uHorizon: { value: new THREE.Color(mood.skyHorizon) },
      uHorizonWarm: { value: new THREE.Color(mood.skyHorizonWarm || mood.skyHorizon) },
      uGround: { value: new THREE.Color(mood.skyGround) },
      uSunDir: { value: new THREE.Vector3(...mood.sunPos).normalize() },
      uSunColor: { value: new THREE.Color(mood.sunColor) },
      uStarOp: { value: mood.starOpacity },
      uTime: { value: 0 },
    },
    vertexShader: `
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform vec3 uTop;
      uniform vec3 uMid;
      uniform vec3 uHorizon;
      uniform vec3 uHorizonWarm;
      uniform vec3 uGround;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform float uStarOp;
      uniform float uTime;
      varying vec3 vWorldPos;

      float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

      void main() {
        vec3 d = normalize(vWorldPos);
        float y = d.y;
        float sunSide = pow(max(dot(normalize(vec2(d.x, d.z)), normalize(vec2(uSunDir.x, uSunDir.z))), 0.0), 1.8);
        vec3 horCol = mix(uHorizon, uHorizonWarm, sunSide * 0.72);
        vec3 col;
        if (y >= 0.0) {
          float h1 = pow(clamp(y, 0.0, 1.0), 0.36);
          float h2 = pow(clamp(y, 0.0, 1.0), 1.15);
          col = mix(horCol, uMid, h1);
          col = mix(col, uTop, h2);
        } else {
          col = mix(horCol, uGround, pow(clamp(-y, 0.0, 1.0), 0.55));
        }

        // Mie solar scatter & crisp disc
        float sunDot = max(dot(d, normalize(uSunDir)), 0.0);
        col += uSunColor * (pow(sunDot, 7.0) * 0.32 + pow(sunDot, 190.0) * 1.15);

        // Layered GTA 6 backlit dusk cirrus/cumulus wisps
        if (y > 0.025) {
          vec2 cuv = d.xz / (y + 0.16) * 2.1 + vec2(uTime * 0.006, uTime * 0.003);
          float w = sin(cuv.x * 1.6 + cos(cuv.y * 1.4)) * 0.5 + 0.5;
          float w2 = cos(cuv.y * 2.9 - sin(cuv.x * 2.2) + 1.1) * 0.5 + 0.5;
          float w3 = sin((cuv.x - cuv.y) * 4.2) * 0.5 + 0.5;
          float cloud = smoothstep(0.54, 0.88, w * 0.5 + w2 * 0.35 + w3 * 0.15)
                      * smoothstep(0.025, 0.16, y) * (1.0 - smoothstep(0.45, 0.88, y));
          vec3 cloudCol = mix(uMid * 1.35, uSunColor * 1.18, 0.38 + sunSide * 0.52);
          col = mix(col, cloudCol, cloud * 0.34);
        }

        // Crisp high-altitude stars
        if (uStarOp > 0.01 && y > 0.08) {
          vec2 suv = floor(d.xz / (y + 0.01) * 150.0);
          float st = step(0.9968, hash(suv));
          col += vec3(0.86, 0.93, 1.0) * st * uStarOp * smoothstep(0.08, 0.38, y);
        }
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  const skyMesh = new THREE.Mesh(skyGeo, skyMat);
  skyMesh.frustumCulled = false;

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  const envSky = new THREE.Mesh(new THREE.SphereGeometry(20, 16, 10), skyMat);
  envScene.add(envSky);

  let currentRT = null;
  const bakeEnv = () => {
    const nextRT = pmrem.fromScene(envScene, 0.04);
    if (currentRT) currentRT.dispose(); // Zero VRAM leak on mood switches!
    currentRT = nextRT;
    return nextRT.texture;
  };

  return { skyMesh, skyMat, bakeEnv, pmrem };
}
