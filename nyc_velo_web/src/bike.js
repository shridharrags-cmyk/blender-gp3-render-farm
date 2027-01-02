// Flagship Aero Carbon Road Bicycle Rig V2
// Soft Volumetric Fresnel Headlight Shader + Optional hero_bike.glb Auto-Upgrade!
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export function createHeroBike(mood) {
  const root = new THREE.Group();
  root.name = 'HeroBikeRoot';

  const frameMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#0d9488'),
    metalness: 0.65,
    roughness: 0.20,
    clearcoat: 0.92,
    clearcoatRoughness: 0.12,
  });
  const carbonMat = new THREE.MeshStandardMaterial({ color: 0x151922, metalness: 0.38, roughness: 0.36 });
  const tireMat = new THREE.MeshStandardMaterial({ color: 0x12141a, metalness: 0.05, roughness: 0.66 });
  const metalMat = new THREE.MeshStandardMaterial({ color: 0xc8d2de, metalness: 0.92, roughness: 0.22 });
  const accentMat = new THREE.MeshStandardMaterial({
    color: 0x2dd4bf, metalness: 0.55, roughness: 0.26, emissive: 0x0b4a45, emissiveIntensity: 0.35,
  });
  const headlightMat = new THREE.MeshStandardMaterial({
    color: 0xffffff, emissive: 0xeef7ff, emissiveIntensity: 3.6, roughness: 0.08,
  });
  const taillightMat = new THREE.MeshStandardMaterial({
    color: 0xff2244, emissive: 0xff1133, emissiveIntensity: 3.8, roughness: 0.12,
  });
  const underglowMat = new THREE.MeshBasicMaterial({
    color: 0x00f0ff, transparent: true, opacity: 0.0, blending: THREE.AdditiveBlending, depthWrite: false,
  });

  const leanGroup = new THREE.Group();
  root.add(leanGroup);

  const WHEEL_R = 0.34;
  const REAR_Z = 0.50;
  const FRONT_Z = -0.50;
  const BB_Y = 0.28;
  const BB_Z = 0.08;

  // Fallback high-detail procedural rig (replaced cleanly if hero_bike.glb loads!)
  const procGroup = new THREE.Group();
  leanGroup.add(procGroup);

  const tubeBetween = (p1, p2, r1, r2, mat, parent, segs = 12) => {
    const a = new THREE.Vector3(...p1);
    const b = new THREE.Vector3(...p2);
    const dir = new THREE.Vector3().subVectors(b, a);
    const len = dir.length();
    const mesh = new THREE.Mesh(new THREE.CylinderGeometry(r2, r1, len, segs), mat);
    mesh.position.copy(a).addScaledVector(dir, 0.5);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
    mesh.castShadow = true;
    parent.add(mesh);
    return mesh;
  };

  const frameGroup = new THREE.Group();
  procGroup.add(frameGroup);
  const headTop = [0, 0.87, -0.35], headBot = [0, 0.72, -0.40], seatTop = [0, 0.84, 0.22];
  tubeBetween(headBot, headTop, 0.028, 0.026, frameMat, frameGroup, 14);
  tubeBetween([0, BB_Y, BB_Z], headBot, 0.032, 0.028, frameMat, frameGroup, 14).scale.set(0.75, 1, 1.3);
  tubeBetween(seatTop, headTop, 0.022, 0.025, frameMat, frameGroup, 14);
  tubeBetween([0, BB_Y, BB_Z], seatTop, 0.026, 0.023, frameMat, frameGroup, 14);
  [-0.055, 0.055].forEach((sx) => {
    tubeBetween([sx * 0.4, 0.72, 0.18], [sx, WHEEL_R, REAR_Z], 0.011, 0.009, frameMat, frameGroup, 8);
    tubeBetween([sx * 0.45, BB_Y, BB_Z], [sx, WHEEL_R, REAR_Z], 0.015, 0.011, carbonMat, frameGroup, 8);
  });
  const bbShell = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.036, 0.09, 16), carbonMat);
  bbShell.rotation.z = Math.PI / 2; bbShell.position.set(0, BB_Y, BB_Z); frameGroup.add(bbShell);
  tubeBetween(seatTop, [0, 1.03, 0.28], 0.016, 0.015, carbonMat, frameGroup, 10);
  const saddle = new THREE.Mesh(new THREE.BoxGeometry(0.135, 0.026, 0.28), carbonMat);
  saddle.position.set(0, 1.045, 0.27); saddle.castShadow = true; frameGroup.add(saddle);
  const tailLed = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.075, 0.018), taillightMat);
  tailLed.position.set(0, 0.94, 0.275); tailLed.rotation.x = -0.32; frameGroup.add(tailLed);

  const makeWheel = (name) => {
    const wg = new THREE.Group(); wg.name = name;
    const tire = new THREE.Mesh(new THREE.TorusGeometry(WHEEL_R - 0.018, 0.019, 12, 32), tireMat);
    tire.rotation.y = Math.PI / 2; tire.castShadow = true; wg.add(tire);
    const rim = new THREE.Mesh(new THREE.TorusGeometry(WHEEL_R - 0.048, 0.028, 10, 32), carbonMat);
    rim.rotation.y = Math.PI / 2; rim.scale.set(0.42, 1, 1); wg.add(rim);
    const stripe = new THREE.Mesh(new THREE.TorusGeometry(WHEEL_R - 0.048, 0.005, 8, 32), accentMat);
    stripe.rotation.y = Math.PI / 2; stripe.position.x = 0.012; wg.add(stripe);
    const s2 = stripe.clone(); s2.position.x = -0.012; wg.add(s2);
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 0.085, 12), carbonMat);
    hub.rotation.z = Math.PI / 2; wg.add(hub);
    const rotorMat = metalMat.clone(); rotorMat.side = THREE.DoubleSide;
    const rotor = new THREE.Mesh(new THREE.RingGeometry(0.042, 0.082, 18), rotorMat);
    rotor.rotation.y = Math.PI / 2; rotor.position.x = -0.044; wg.add(rotor);
    const spokeGeo = new THREE.CylinderGeometry(0.0018, 0.0018, (WHEEL_R - 0.055) * 2, 4);
    for (let i = 0; i < 10; i++) {
      const sp = new THREE.Mesh(spokeGeo, metalMat);
      sp.rotation.x = (i / 10) * Math.PI;
      wg.add(sp);
    }
    return wg;
  };

  let rearWheel = makeWheel('Wheel_R');
  rearWheel.position.set(0, WHEEL_R, REAR_Z);
  procGroup.add(rearWheel);

  let steerPivot = new THREE.Group();
  steerPivot.position.set(0, 0.78, -0.375);
  procGroup.add(steerPivot);

  let frontWheel = makeWheel('Wheel_F');
  frontWheel.position.set(0, WHEEL_R - 0.78, FRONT_Z + 0.375);
  steerPivot.add(frontWheel);

  [-0.052, 0.052].forEach((sx) => {
    tubeBetween([sx * 0.5, -0.05, -0.01], [sx, WHEEL_R - 0.78, FRONT_Z + 0.375], 0.015, 0.011, frameMat, steerPivot, 10);
  });
  tubeBetween([0, 0.09, 0.025], [0, 0.14, -0.09], 0.02, 0.019, carbonMat, steerPivot, 10);
  const barTop = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.42, 12), carbonMat);
  barTop.rotation.z = Math.PI / 2; barTop.position.set(0, 0.145, -0.095); steerPivot.add(barTop);
  [-0.21, 0.21].forEach((bx) => {
    const drop = new THREE.Mesh(new THREE.TorusGeometry(0.068, 0.015, 8, 16, Math.PI * 1.15), tireMat);
    drop.rotation.y = Math.PI / 2; drop.rotation.z = Math.PI * 0.5;
    drop.position.set(bx, 0.077, -0.095); steerPivot.add(drop);
    const hood = new THREE.Mesh(new THREE.BoxGeometry(0.032, 0.085, 0.048), carbonMat);
    hood.position.set(bx, 0.185, -0.155); hood.rotation.x = -0.25; steerPivot.add(hood);
  });

  let crankGroup = new THREE.Group();
  crankGroup.position.set(0, BB_Y, BB_Z);
  procGroup.add(crankGroup);
  const crMat = metalMat.clone(); crMat.side = THREE.DoubleSide;
  const chainring = new THREE.Mesh(new THREE.RingGeometry(0.06, 0.105, 22), crMat);
  chainring.rotation.y = Math.PI / 2; chainring.position.x = 0.048; crankGroup.add(chainring);
  [-1, 1].forEach((side) => {
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.175, 0.028), carbonMat);
    arm.position.set(side * 0.068, side * 0.085, 0); crankGroup.add(arm);
    const pedal = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.016, 0.06), accentMat);
    pedal.position.set(side * 0.105, side * 0.168, 0); crankGroup.add(pedal);
  });

  // Soft Volumetric Fresnel Headlight Cone (eliminates hard flat bubble!)
  const lampHousing = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.026, 0.07, 12), carbonMat);
  lampHousing.rotation.x = Math.PI / 2;
  lampHousing.position.set(0, 0.895, -0.51);
  leanGroup.add(lampHousing);
  const lampLens = new THREE.Mesh(new THREE.CircleGeometry(0.02, 12), headlightMat);
  lampLens.rotation.y = Math.PI;
  lampLens.position.set(0, 0.895, -0.546);
  leanGroup.add(lampLens);

  const beamGeo = new THREE.ConeGeometry(2.6, 17, 20, 1, true);
  beamGeo.translate(0, -8.5, 0);
  beamGeo.rotateX(Math.PI / 2 - 0.12);
  const beamMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uColor: { value: new THREE.Color('#eef7ff') },
      uOpacity: { value: 0.14 * mood.headlightPower },
    },
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewPos;
      void main() {
        vUv = uv;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mv.xyz;
        vNormalView = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: `
      uniform vec3 uColor;
      uniform float uOpacity;
      varying vec2 vUv;
      varying vec3 vNormalView;
      varying vec3 vViewPos;
      void main() {
        float axial = pow(vUv.y, 1.85);
        float tip = smoothstep(0.99, 0.82, vUv.y);
        float fres = pow(abs(dot(normalize(vNormalView), normalize(vViewPos))), 1.5);
        float a = axial * tip * fres * uOpacity;
        gl_FragColor = vec4(uColor, a);
      }
    `,
  });
  const beamCone = new THREE.Mesh(beamGeo, beamMat);
  beamCone.position.set(0, 0.89, -0.55);
  leanGroup.add(beamCone);

  const headlight = new THREE.SpotLight(0xeef7ff, 20 * mood.headlightPower, 44, Math.PI * 0.22, 0.72, 1.4);
  headlight.position.set(0, 0.92, -0.56);
  headlight.target.position.set(0, -0.15, -15);
  leanGroup.add(headlight);
  leanGroup.add(headlight.target);

  const underglow = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 2.3), underglowMat);
  underglow.rotation.x = -Math.PI / 2; underglow.position.set(0, 0.02, 0); leanGroup.add(underglow);
  const underLight = new THREE.PointLight(0x00f0ff, 0, 7, 1.5);
  underLight.position.set(0, 0.22, 0); leanGroup.add(underLight);
  const tailLight = new THREE.PointLight(0xff2244, 2.6, 6.5, 1.8);
  tailLight.position.set(0, 0.92, 0.45); leanGroup.add(tailLight);

  const cockpitAnchor = new THREE.Object3D();
  cockpitAnchor.position.set(0, 1.24, -0.08);
  leanGroup.add(cockpitAnchor);

  const api = {
    root, leanGroup, frontWheel, rearWheel, steerPivot, crankGroup,
    frameMat, accentMat, headlight, headlightMat, beamMat, underglowMat, underLight, tailLight, cockpitAnchor,
    wheelRadius: WHEEL_R,
    usingGLB: false,
    glbPaintMats: [],
    setPaint(color, accent) {
      frameMat.color.set(color);
      accentMat.color.set(accent);
      accentMat.emissive.set(accent).multiplyScalar(0.32);
      api.glbPaintMats.forEach((m) => m.color.set(color));
    },
    setUnderglow(color) {
      const isOff = color === '#000000';
      underglowMat.color.set(color); underglowMat.opacity = isOff ? 0 : 0.42;
      underLight.color.set(color); underLight.intensity = isOff ? 0 : 4.2;
    },
    setHeadlight(color) {
      headlight.color.set(color); headlightMat.emissive.set(color); beamMat.uniforms.uColor.value.set(color);
    },
    applyMood(m) {
      headlight.intensity = 20 * m.headlightPower;
      beamMat.uniforms.uOpacity.value = 0.14 * m.headlightPower;
      tailLight.intensity = 1.6 + m.headlightPower * 1.8;
    },
    loadGLB() {
      return new Promise((resolve) => {
        new GLTFLoader().load(
          'assets/models/hero_bike.glb',
          (gltf) => {
            const model = gltf.scene;
            model.rotation.y = Math.PI; // build_hero_bike.py +Z forward -> Three.js -Z forward
            model.traverse((o) => {
              if (o.isMesh) {
                o.castShadow = true;
                const mats = Array.isArray(o.material) ? o.material : [o.material];
                mats.forEach((m) => {
                  if (m && /MAT_FramePaint/i.test(m.name)) api.glbPaintMats.push(m);
                });
              }
            });
            const fW = model.getObjectByName('Wheel_F_Group');
            const rW = model.getObjectByName('Wheel_R_Group');
            const fS = model.getObjectByName('Fork_Steer_Group');
            const cG = model.getObjectByName('Crank_Group');
            if (fW) api.frontWheel = fW;
            if (rW) api.rearWheel = rW;
            if (fS) api.steerPivot = fS;
            if (cG) api.crankGroup = cG;
            procGroup.visible = false;
            leanGroup.add(model);
            api.usingGLB = true;
            resolve(true);
          },
          undefined,
          () => resolve(false)
        );
      });
    },
  };
  return api;
}
