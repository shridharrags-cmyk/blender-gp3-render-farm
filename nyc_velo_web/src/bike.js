// Flagship Aero Carbon Road Bicycle Rig (Procedural high-detail + optional hero_bike.glb auto-upgrade)
import * as THREE from '../vendor/three.module.js';

export function createHeroBike(mood) {
  const root = new THREE.Group();
  root.name = 'HeroBikeRoot';

  const frameMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#0d9488'),
    metalness: 0.62,
    roughness: 0.22,
    clearcoat: 0.92,
    clearcoatRoughness: 0.14,
  });
  const carbonMat = new THREE.MeshStandardMaterial({
    color: 0x151921,
    metalness: 0.35,
    roughness: 0.38,
  });
  const tireMat = new THREE.MeshStandardMaterial({
    color: 0x12141a,
    metalness: 0.05,
    roughness: 0.68,
  });
  const metalMat = new THREE.MeshStandardMaterial({
    color: 0xc8d2de,
    metalness: 0.92,
    roughness: 0.24,
  });
  const accentMat = new THREE.MeshStandardMaterial({
    color: 0x2dd4bf,
    metalness: 0.55,
    roughness: 0.28,
    emissive: 0x0b4a45,
    emissiveIntensity: 0.35,
  });
  const headlightMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    emissive: 0xeef7ff,
    emissiveIntensity: 3.2,
    roughness: 0.1,
  });
  const taillightMat = new THREE.MeshStandardMaterial({
    color: 0xff2244,
    emissive: 0xff1133,
    emissiveIntensity: 3.4,
    roughness: 0.15,
  });
  const underglowMat = new THREE.MeshBasicMaterial({
    color: 0x00f0ff,
    transparent: true,
    opacity: 0.0,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });

  // Roll/lean pivot resting on ground contact y=0
  const leanGroup = new THREE.Group();
  root.add(leanGroup);

  // Bike forward axis = -Z (standard Three.js forward)
  const WHEEL_R = 0.34;
  const REAR_Z = 0.50;
  const FRONT_Z = -0.50;
  const BB_Y = 0.28;
  const BB_Z = 0.08;

  const tubeBetween = (p1, p2, r1, r2, mat, parent, segs = 12) => {
    const a = new THREE.Vector3(...p1);
    const b = new THREE.Vector3(...p2);
    const dir = new THREE.Vector3().subVectors(b, a);
    const len = dir.length();
    const geo = new THREE.CylinderGeometry(r2, r1, len, segs);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.copy(a).addScaledVector(dir, 0.5);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
    mesh.castShadow = true;
    parent.add(mesh);
    return mesh;
  };

  // Frame diamond (clean aero carbon road geometry)
  const frameGroup = new THREE.Group();
  leanGroup.add(frameGroup);
  const headTop = [0, 0.87, -0.35];
  const headBot = [0, 0.72, -0.40];
  const seatTop = [0, 0.84, 0.22];
  const rearAxle = [0, WHEEL_R, REAR_Z];

  tubeBetween(headBot, headTop, 0.028, 0.026, frameMat, frameGroup, 14);
  tubeBetween([0, BB_Y, BB_Z], headBot, 0.032, 0.028, frameMat, frameGroup, 14).scale.set(0.75, 1, 1.3);
  tubeBetween(seatTop, headTop, 0.022, 0.025, frameMat, frameGroup, 14);
  tubeBetween([0, BB_Y, BB_Z], seatTop, 0.026, 0.023, frameMat, frameGroup, 14);
  // Dropped aero seatstays & chainstays
  [-0.055, 0.055].forEach((sx) => {
    tubeBetween([sx * 0.4, 0.72, 0.18], [sx, WHEEL_R, REAR_Z], 0.011, 0.009, frameMat, frameGroup, 8);
    tubeBetween([sx * 0.45, BB_Y, BB_Z], [sx, WHEEL_R, REAR_Z], 0.015, 0.011, carbonMat, frameGroup, 8);
  });
  // Bottom bracket shell
  const bbShell = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.036, 0.09, 16), carbonMat);
  bbShell.rotation.z = Math.PI / 2;
  bbShell.position.set(0, BB_Y, BB_Z);
  frameGroup.add(bbShell);

  // Aero seatpost & racing cutout saddle
  tubeBetween(seatTop, [0, 1.03, 0.28], 0.016, 0.015, carbonMat, frameGroup, 10);
  const saddle = new THREE.Mesh(new THREE.BoxGeometry(0.135, 0.026, 0.28), carbonMat);
  saddle.position.set(0, 1.045, 0.27);
  saddle.castShadow = true;
  frameGroup.add(saddle);
  const saddleAccent = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.008, 0.22), accentMat);
  saddleAccent.position.set(0, 1.06, 0.28);
  frameGroup.add(saddleAccent);

  // Rear ruby aero taillight blade
  const tailLed = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.075, 0.018), taillightMat);
  tailLed.position.set(0, 0.94, 0.275);
  tailLed.rotation.x = -0.32;
  frameGroup.add(tailLed);

  // Water bottle + aero cage
  const bottle = new THREE.Mesh(new THREE.CylinderGeometry(0.034, 0.032, 0.19, 12), accentMat);
  bottle.position.set(0, 0.52, -0.09);
  bottle.rotation.x = 0.68;
  frameGroup.add(bottle);

  // Subtle rear cassette & derailleur
  for (let i = 0; i < 4; i++) {
    const cog = new THREE.Mesh(new THREE.CylinderGeometry(0.048 - i * 0.008, 0.048 - i * 0.008, 0.004, 16), metalMat);
    cog.rotation.z = Math.PI / 2;
    cog.position.set(0.035 + i * 0.005, WHEEL_R, REAR_Z);
    frameGroup.add(cog);
  }

  // Wheels factory (deep-section 60mm aero carbon rims + 28mm slick tire + 20 spokes + disc rotor)
  const makeWheel = (name) => {
    const wg = new THREE.Group();
    wg.name = name;
    const tire = new THREE.Mesh(new THREE.TorusGeometry(WHEEL_R - 0.018, 0.019, 12, 36), tireMat);
    tire.rotation.y = Math.PI / 2;
    tire.castShadow = true;
    wg.add(tire);
    const rim = new THREE.Mesh(new THREE.TorusGeometry(WHEEL_R - 0.048, 0.028, 10, 36), carbonMat);
    rim.rotation.y = Math.PI / 2;
    rim.scale.set(0.42, 1, 1);
    wg.add(rim);
    const rimStripe = new THREE.Mesh(new THREE.TorusGeometry(WHEEL_R - 0.048, 0.005, 8, 36), accentMat);
    rimStripe.rotation.y = Math.PI / 2;
    rimStripe.position.x = 0.012;
    wg.add(rimStripe);
    const rimStripe2 = rimStripe.clone();
    rimStripe2.position.x = -0.012;
    wg.add(rimStripe2);

    const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 0.085, 14), carbonMat);
    hub.rotation.z = Math.PI / 2;
    wg.add(hub);

    // Disc brake rotor
    const rotor = new THREE.Mesh(new THREE.RingGeometry(0.042, 0.082, 20), metalMat);
    rotor.material = metalMat.clone();
    rotor.material.side = THREE.DoubleSide;
    rotor.rotation.y = Math.PI / 2;
    rotor.position.x = -0.044;
    wg.add(rotor);

    // Bladed stainless spokes (radial/cross)
    const spokeGeo = new THREE.CylinderGeometry(0.0018, 0.0018, (WHEEL_R - 0.055) * 2, 4);
    for (let i = 0; i < 10; i++) {
      const sp = new THREE.Mesh(spokeGeo, metalMat);
      sp.rotation.x = (i / 10) * Math.PI;
      wg.add(sp);
    }
    return wg;
  };

  const rearWheel = makeWheel('Wheel_R');
  rearWheel.position.set(0, WHEEL_R, REAR_Z);
  leanGroup.add(rearWheel);

  // Fork + Steerable Drop Handlebars + Headlight
  const steerPivot = new THREE.Group();
  steerPivot.position.set(0, 0.78, -0.375);
  leanGroup.add(steerPivot);

  const frontWheel = makeWheel('Wheel_F');
  frontWheel.position.set(0, WHEEL_R - 0.78, FRONT_Z + 0.375);
  steerPivot.add(frontWheel);

  [-0.052, 0.052].forEach((sx) => {
    tubeBetween([sx * 0.5, -0.05, -0.01], [sx, WHEEL_R - 0.78, FRONT_Z + 0.375], 0.015, 0.011, frameMat, steerPivot, 10);
  });
  // Integrated aero stem & tops bar
  tubeBetween([0, 0.09, 0.025], [0, 0.14, -0.09], 0.02, 0.019, carbonMat, steerPivot, 10);
  const barTop = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.42, 12), carbonMat);
  barTop.rotation.z = Math.PI / 2;
  barTop.position.set(0, 0.145, -0.095);
  steerPivot.add(barTop);

  // Curved drop horns + STI hoods
  [-0.21, 0.21].forEach((bx) => {
    const drop = new THREE.Mesh(new THREE.TorusGeometry(0.068, 0.015, 8, 16, Math.PI * 1.15), tireMat);
    drop.rotation.y = Math.PI / 2;
    drop.rotation.z = Math.PI * 0.5;
    drop.position.set(bx, 0.077, -0.095);
    steerPivot.add(drop);
    const hood = new THREE.Mesh(new THREE.BoxGeometry(0.032, 0.085, 0.048), carbonMat);
    hood.position.set(bx, 0.185, -0.155);
    hood.rotation.x = -0.25;
    steerPivot.add(hood);
  });

  // Front LED projector headlight + volumetric beam cone
  const lampHousing = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.026, 0.07, 12), carbonMat);
  lampHousing.rotation.x = Math.PI / 2;
  lampHousing.position.set(0, 0.115, -0.135);
  steerPivot.add(lampHousing);
  const lampLens = new THREE.Mesh(new THREE.CircleGeometry(0.02, 12), headlightMat);
  lampLens.rotation.y = Math.PI;
  lampLens.position.set(0, 0.115, -0.171);
  steerPivot.add(lampLens);

  const beamGeo = new THREE.ConeGeometry(2.8, 18, 18, 1, true);
  beamGeo.translate(0, -9, 0);
  beamGeo.rotateX(Math.PI / 2 - 0.14);
  const beamMat = new THREE.MeshBasicMaterial({
    color: 0xeef7ff,
    transparent: true,
    opacity: 0.09 * mood.headlightPower,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const beamCone = new THREE.Mesh(beamGeo, beamMat);
  beamCone.position.set(0, 0.11, -0.18);
  steerPivot.add(beamCone);

  const headlight = new THREE.SpotLight(0xeef7ff, 22 * mood.headlightPower, 46, Math.PI * 0.22, 0.65, 1.4);
  headlight.position.set(0, 0.18, -0.22);
  headlight.target.position.set(0, -0.2, -16);
  steerPivot.add(headlight);
  steerPivot.add(headlight.target);

  // Crankset + chainring + twin crank arms + pedals
  const crankGroup = new THREE.Group();
  crankGroup.position.set(0, BB_Y, BB_Z);
  leanGroup.add(crankGroup);
  const chainring = new THREE.Mesh(new THREE.RingGeometry(0.06, 0.105, 24), metalMat);
  chainring.material = metalMat.clone();
  chainring.material.side = THREE.DoubleSide;
  chainring.rotation.y = Math.PI / 2;
  chainring.position.x = 0.048;
  crankGroup.add(chainring);
  [-1, 1].forEach((side) => {
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.175, 0.028), carbonMat);
    arm.position.set(side * 0.068, side * 0.085, 0);
    crankGroup.add(arm);
    const pedal = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.016, 0.06), accentMat);
    pedal.position.set(side * 0.105, side * 0.168, 0);
    crankGroup.add(pedal);
  });

  // Ground neon underglow pad
  const underglow = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 2.3), underglowMat);
  underglow.rotation.x = -Math.PI / 2;
  underglow.position.set(0, 0.02, 0);
  leanGroup.add(underglow);
  const underLight = new THREE.PointLight(0x00f0ff, 0, 7, 1.5);
  underLight.position.set(0, 0.22, 0);
  leanGroup.add(underLight);

  // Sleek riderless aero silhouette taillight halo
  const tailLight = new THREE.PointLight(0xff2244, 2.8, 7, 1.8);
  tailLight.position.set(0, 0.92, 0.45);
  leanGroup.add(tailLight);

  // Camera target anchors
  const cockpitAnchor = new THREE.Object3D();
  cockpitAnchor.position.set(0, 1.24, -0.08);
  leanGroup.add(cockpitAnchor);

  return {
    root,
    leanGroup,
    frontWheel,
    rearWheel,
    steerPivot,
    crankGroup,
    frameMat,
    accentMat,
    headlight,
    headlightMat,
    beamMat,
    underglowMat,
    underLight,
    tailLight,
    cockpitAnchor,
    wheelRadius: WHEEL_R,
    setPaint(color, accent) {
      frameMat.color.set(color);
      accentMat.color.set(accent);
      accentMat.emissive.set(accent).multiplyScalar(0.32);
    },
    setUnderglow(color) {
      const isOff = color === '#000000';
      underglowMat.color.set(color);
      underglowMat.opacity = isOff ? 0 : 0.42;
      underLight.color.set(color);
      underLight.intensity = isOff ? 0 : 4.2;
    },
    setHeadlight(color) {
      headlight.color.set(color);
      headlightMat.emissive.set(color);
      beamMat.color.set(color);
    },
    applyMood(m) {
      headlight.intensity = 22 * m.headlightPower;
      beamMat.opacity = 0.085 * m.headlightPower;
      tailLight.intensity = 1.6 + m.headlightPower * 1.8;
    },
  };
}
