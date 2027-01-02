// Procedural PBR Texture Atlases, Wet Asphalt Maps, & Procedural Billboard Fallbacks
import * as THREE from '../vendor/three.module.js';

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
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
    glass: { base: '#1a2738', frame: '#2a3c52', rough: 0.28, winW: 12, winH: 18, padX: 4, padY: 6 },
    deco: { base: '#8e8476', frame: '#6e6559', rough: 0.68, winW: 10, winH: 16, padX: 6, padY: 10 },
    brick: { base: '#5a3a31', frame: '#3d2822', rough: 0.78, winW: 10, winH: 16, padX: 6, padY: 8 },
    fidi: { base: '#212b38', frame: '#3b4a5e', rough: 0.24, winW: 14, winH: 14, padX: 2, padY: 4 },
  };
  const pal = palettes[style] || palettes.glass;

  gd.fillStyle = pal.base;
  gd.fillRect(0, 0, w, h);
  ge.fillStyle = '#000000';
  ge.fillRect(0, 0, w, h);
  const rVal = Math.round(pal.rough * 255);
  gr.fillStyle = `rgb(${rVal},${rVal},${rVal})`;
  gr.fillRect(0, 0, w, h);

  // Subtle vertical pilasters / weathering
  for (let x = 0; x < w; x += pal.winW + pal.padX) {
    gd.fillStyle = pal.frame;
    gd.fillRect(x, 0, Math.max(1, pal.padX - 1), h);
  }

  const warm = ['#ffcf8c', '#ffe6b8', '#ffad66', '#9ed8ff', '#cceeff', '#ffc0e6'];
  for (let y = pal.padY; y < h - pal.winH; y += pal.winH + pal.padY) {
    // Floor spandrel band
    gd.fillStyle = 'rgba(0,0,0,0.22)';
    gd.fillRect(0, y - Math.min(3, pal.padY), w, Math.min(3, pal.padY));
    const litFloor = rand() < 0.72;
    for (let x = pal.padX; x < w - pal.winW; x += pal.winW + pal.padX) {
      const glassTone = style === 'glass' || style === 'fidi'
        ? `rgba(${30 + Math.floor(rand() * 35)}, ${65 + Math.floor(rand() * 55)}, ${105 + Math.floor(rand() * 65)}, 0.92)`
        : `rgba(${18 + Math.floor(rand() * 20)}, ${28 + Math.floor(rand() * 28)}, ${46 + Math.floor(rand() * 34)}, 0.94)`;
      gd.fillStyle = glassTone;
      gd.fillRect(x, y, pal.winW, pal.winH);
      gr.fillStyle = '#181818'; // glossy glass panes
      gr.fillRect(x, y, pal.winW, pal.winH);

      if (litFloor && rand() < (style === 'glass' ? 0.56 : 0.42)) {
        const c = warm[Math.floor(rand() * warm.length)];
        const alpha = 0.45 + rand() * 0.55;
        ge.globalAlpha = alpha;
        ge.fillStyle = c;
        ge.fillRect(x + 1, y + 1, pal.winW - 2, pal.winH - 2);
        // Venetian blind streak
        if (rand() < 0.45) {
          ge.fillStyle = 'rgba(0,0,0,0.35)';
          ge.fillRect(x + 1, y + pal.winH * 0.55, pal.winW - 2, 2);
        }
        ge.globalAlpha = 1;
      }
    }
  }

  const wrap = (tex, srgb) => {
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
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

  gd.fillStyle = '#1d2028';
  gd.fillRect(0, 0, s, s);
  gr.fillStyle = 'rgb(148,148,148)';
  gr.fillRect(0, 0, s, s);

  // Fine aggregate grain
  for (let i = 0; i < 6500; i++) {
    const x = rand() * s, y = rand() * s;
    const v = 22 + Math.floor(rand() * 34);
    gd.fillStyle = `rgb(${v},${v + 2},${v + 7})`;
    gd.fillRect(x, y, 2, 2);
  }
  // Organic puddle mirrors (dark glossy patches in roughness map)
  for (let i = 0; i < 16; i++) {
    const px = rand() * s, py = rand() * s;
    const rx = 28 + rand() * 88, ry = 20 + rand() * 64;
    const grad = gr.createRadialGradient(px, py, 4, px, py, Math.max(rx, ry));
    grad.addColorStop(0, 'rgba(18,18,18,0.92)');
    grad.addColorStop(0.55, 'rgba(42,42,42,0.65)');
    grad.addColorStop(1, 'rgba(148,148,148,0)');
    gr.fillStyle = grad;
    gr.beginPath();
    gr.ellipse(px, py, rx, ry, rand() * Math.PI, 0, Math.PI * 2);
    gr.fill();

    gd.fillStyle = 'rgba(10,12,18,0.16)';
    gd.beginPath();
    gd.ellipse(px, py, rx * 0.85, ry * 0.85, 0, 0, Math.PI * 2);
    gd.fill();
  }

  const map = new THREE.CanvasTexture(cd);
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(36, 36);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;

  const roughnessMap = new THREE.CanvasTexture(cr);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.repeat.set(36, 36);
  roughnessMap.anisotropy = 4;

  return { map, roughnessMap };
}

export function createRoadStripeTexture(kind = 'avenue') {
  const w = 256, h = 512;
  const [c, g] = makeCanvas(w, h);
  g.fillStyle = '#1c2029';
  g.fillRect(0, 0, w, h);

  // Subtle tire wear lanes
  g.fillStyle = 'rgba(12,14,18,0.35)';
  g.fillRect(36, 0, 32, h);
  g.fillRect(w - 68, 0, 32, h);

  if (kind === 'avenue') {
    // Double yellow NYC centerline
    g.fillStyle = '#eab308';
    g.fillRect(w / 2 - 7, 0, 4, h);
    g.fillRect(w / 2 + 3, 0, 4, h);
    // Dashed white lane dividers
    g.fillStyle = 'rgba(241,245,249,0.75)';
    for (let y = 0; y < h; y += 64) {
      g.fillRect(w * 0.25 - 2, y, 4, 34);
      g.fillRect(w * 0.75 - 2, y, 4, 34);
    }
    // Iconic NYC emerald bike lane along right shoulder
    g.fillStyle = 'rgba(16, 155, 110, 0.85)';
    g.fillRect(w - 30, 0, 22, h);
    g.fillStyle = '#f8fafc';
    g.fillRect(w - 33, 0, 3, h);
    g.fillRect(w - 8, 0, 3, h);
  } else if (kind === 'bridge') {
    // Warm timber plank boardwalk deck for Brooklyn Bridge bike path
    g.fillStyle = '#6c523c';
    g.fillRect(0, 0, w, h);
    for (let y = 0; y < h; y += 16) {
      g.fillStyle = y % 32 === 0 ? 'rgba(50,36,24,0.45)' : 'rgba(125,98,74,0.22)';
      g.fillRect(0, y, w, 14);
    }
    g.fillStyle = '#f8fafc';
    g.fillRect(w / 2 - 3, 0, 6, h);
    g.fillStyle = 'rgba(255,210,120,0.8)';
    g.fillRect(8, 0, 4, h);
    g.fillRect(w - 12, 0, 4, h);
  } else if (kind === 'causeway') {
    g.fillStyle = '#253142';
    g.fillRect(0, 0, w, h);
    g.fillStyle = '#14b8a6';
    g.fillRect(14, 0, 6, h);
    g.fillRect(w - 20, 0, 6, h);
    g.fillStyle = 'rgba(226,232,240,0.82)';
    for (let y = 0; y < h; y += 56) g.fillRect(w / 2 - 2, y, 4, 28);
  }

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

export function createProceduralBillboard(variant = 0) {
  const [c, g] = makeCanvas(512, 256);
  const styles = [
    ['#ff1e8e', '#00e5ff', '#ffb703', 'MIDTOWN VELO', 'RIDE THE SKYLINE'],
    ['#0b132b', '#00f5d4', '#ff5400', 'NYC 24/7', 'BROADWAY BOWTIE'],
    ['#3a0ca3', '#f72585', '#4cc9f0', 'LIBERTY PIER', 'HARBOR CYCLING'],
    ['#1d3557', '#ff9f1c', '#e63946', 'DUSK LAB', 'CARBON SERIES'],
  ];
  const [c1, c2, c3, t1, t2] = styles[variant % styles.length];
  const grad = g.createLinearGradient(0, 0, 512, 256);
  grad.addColorStop(0, c1);
  grad.addColorStop(0.55, c2);
  grad.addColorStop(1, c3);
  g.fillStyle = grad;
  g.fillRect(0, 0, 512, 256);

  // Geometric kinetic arcs
  g.strokeStyle = 'rgba(255,255,255,0.45)';
  g.lineWidth = 6;
  for (let i = 0; i < 4; i++) {
    g.beginPath();
    g.arc(410 - i * 40, 128, 60 + i * 28, 0.2, Math.PI * 1.4);
    g.stroke();
  }
  g.fillStyle = 'rgba(6,8,20,0.45)';
  g.fillRect(24, 58, 330, 140);
  g.fillStyle = '#ffffff';
  g.font = 'bold 42px system-ui, sans-serif';
  g.fillText(t1, 42, 120);
  g.fillStyle = 'rgba(255,255,255,0.88)';
  g.font = '600 22px system-ui, sans-serif';
  g.fillText(t2, 42, 162);

  // Subtle LED pixel scanline grid
  g.fillStyle = 'rgba(0,0,0,0.14)';
  for (let y = 0; y < 256; y += 4) g.fillRect(0, y, 512, 1);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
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
      uniform vec3 uGround;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform float uStarOp;
      uniform float uTime;
      varying vec3 vWorldPos;

      float hash(vec2 p) {
        return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
      }

      void main() {
        vec3 d = normalize(vWorldPos);
        float y = d.y;
        vec3 col;
        if (y >= 0.0) {
          float h1 = pow(clamp(y, 0.0, 1.0), 0.42);
          float h2 = pow(clamp(y, 0.0, 1.0), 1.35);
          col = mix(uHorizon, uMid, h1);
          col = mix(col, uTop, h2);
        } else {
          col = mix(uHorizon, uGround, pow(clamp(-y, 0.0, 1.0), 0.55));
        }

        // Mie solar halo + crisp disc
        float sunDot = max(dot(d, normalize(uSunDir)), 0.0);
        col += uSunColor * (pow(sunDot, 10.0) * 0.38 + pow(sunDot, 160.0) * 1.15);

        // Soft drifting sunset clouds
        if (y > 0.03) {
          vec2 cuv = d.xz / (y + 0.18) * 1.8 + vec2(uTime * 0.008, uTime * 0.004);
          float n = sin(cuv.x * 2.1 + cos(cuv.y * 1.7)) * 0.5 + 0.5;
          float n2 = cos(cuv.y * 3.4 - sin(cuv.x * 2.5)) * 0.5 + 0.5;
          float cloud = smoothstep(0.56, 0.92, n * n2) * smoothstep(0.03, 0.25, y) * (1.0 - smoothstep(0.5, 0.95, y));
          col = mix(col, mix(uHorizon, uSunColor, 0.45) * 1.15, cloud * 0.36);
        }

        // Crisp high-altitude stars
        if (uStarOp > 0.01 && y > 0.08) {
          vec2 suv = floor(d.xz / (y + 0.01) * 140.0);
          float st = step(0.9965, hash(suv));
          col += vec3(0.85, 0.92, 1.0) * st * uStarOp * smoothstep(0.08, 0.38, y);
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

  const bakeEnv = () => {
    const rt = pmrem.fromScene(envScene, 0.04);
    return rt.texture;
  };

  return { skyMesh, skyMat, bakeEnv, pmrem };
}
