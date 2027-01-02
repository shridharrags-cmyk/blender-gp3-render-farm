// Zero-asset Web Audio foley synthesizer + GTA-style NYC Radio for NYC Velo
import { NYCRadio } from './radio.js';

export class BikeAudio {
  constructor() {
    this.ctx = null;
    this.enabled = true;
    this.unlocked = false;
    this.tireGain = null;
    this.tireFilter = null;
    this.windGain = null;
    this.windFilter = null;
    this.rainGain = null;
    this.musicEl = null;
    this.ratchetTimer = 0;
    this.radio = new NYCRadio();
  }

  unlock() {
    if (this.unlocked) {
      if (this.ctx && this.ctx.state === 'suspended') this.ctx.resume().catch(() => {});
      return;
    }
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      this.ctx = new AC();
      this.unlocked = true;

      // Shared white-noise buffer
      const sr = this.ctx.sampleRate;
      const buf = this.ctx.createBuffer(1, sr * 2, sr);
      const data = buf.getChannelData(0);
      for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;

      const makeNoise = (type, freq, q) => {
        const src = this.ctx.createBufferSource();
        src.buffer = buf;
        src.loop = true;
        const filt = this.ctx.createBiquadFilter();
        filt.type = type;
        filt.frequency.value = freq;
        filt.Q.value = q;
        const gain = this.ctx.createGain();
        gain.gain.value = 0;
        src.connect(filt).connect(gain).connect(this.ctx.destination);
        src.start();
        return { filt, gain };
      };

      const tire = makeNoise('bandpass', 520, 0.9);
      this.tireFilter = tire.filt;
      this.tireGain = tire.gain;

      const wind = makeNoise('lowpass', 320, 0.7);
      this.windFilter = wind.filt;
      this.windGain = wind.gain;

      const rain = makeNoise('highpass', 1800, 0.5);
      this.rainGain = rain.gain;
      this.radio.attach(this.ctx);

      // Auto-load AI Studio music loop if present
      const audio = new Audio('assets/audio/nyc_ride.mp3');
      audio.loop = true;
      audio.volume = 0.28;
      audio.play().then(() => { this.musicEl = audio; }).catch(() => {});
    } catch {
      // Ignore audio errors in restricted headless contexts
    }
  }

  toggle() {
    this.enabled = !this.enabled;
    this.radio.setMuted(!this.enabled);
    if (this.musicEl) this.musicEl.muted = !this.enabled;
    if (!this.enabled && this.ctx) {
      if (this.tireGain) this.tireGain.gain.value = 0;
      if (this.windGain) this.windGain.gain.value = 0;
      if (this.rainGain) this.rainGain.gain.value = 0;
    }
    return this.enabled;
  }

  update(dt, speedMs, coasting, rainAmount, airborne) {
    if (!this.unlocked || !this.ctx || !this.enabled) return;
    const t = this.ctx.currentTime;
    const s = Math.min(1, Math.abs(speedMs) / 22);
    const tireTarget = airborne ? 0 : s * (0.022 + rainAmount * 0.032);
    this.tireGain.gain.setTargetAtTime(tireTarget, t, 0.08);
    this.tireFilter.frequency.setTargetAtTime(340 + s * 900 + rainAmount * 700, t, 0.08);

    this.windGain.gain.setTargetAtTime(s * s * 0.048, t, 0.1);
    this.windFilter.frequency.setTargetAtTime(220 + s * 1100, t, 0.1);

    this.rainGain.gain.setTargetAtTime(rainAmount * 0.014, t, 0.25);

    // Authentic road-bike freehub ratchet click when coasting above walking speed
    if (coasting && !airborne && speedMs > 3.2) {
      this.ratchetTimer += dt * (12 + s * 32);
      if (this.ratchetTimer >= 1) {
        this.ratchetTimer -= Math.floor(this.ratchetTimer);
        this._tick(t, 0.018 * s);
      }
    }
  }

  _tick(t, vol) {
    const o = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    o.type = 'triangle';
    o.frequency.setValueAtTime(2950, t);
    o.frequency.exponentialRampToValueAtTime(1100, t + 0.012);
    g.gain.setValueAtTime(vol, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.016);
    o.connect(g).connect(this.ctx.destination);
    o.start(t);
    o.stop(t + 0.018);
  }

  bell(brass = false) {
    if (!this.unlocked || !this.ctx || !this.enabled) return;
    const t = this.ctx.currentTime;
    const freqs = brass ? [1760, 2637, 3520] : [2093, 3136];
    for (let ring = 0; ring < 2; ring++) {
      const rt = t + ring * 0.14;
      freqs.forEach((f, i) => {
        const o = this.ctx.createOscillator();
        const g = this.ctx.createGain();
        o.type = 'sine';
        o.frequency.setValueAtTime(f, rt);
        g.gain.setValueAtTime((brass ? 0.09 : 0.07) / (i + 1), rt);
        g.gain.exponentialRampToValueAtTime(0.0001, rt + 0.55);
        o.connect(g).connect(this.ctx.destination);
        o.start(rt);
        o.stop(rt + 0.58);
      });
    }
  }

  chime(pitch = 660) {
    if (!this.unlocked || !this.ctx || !this.enabled) return;
    const t = this.ctx.currentTime;
    [pitch, pitch * 1.25, pitch * 1.5].forEach((f, idx) => {
      const o = this.ctx.createOscillator();
      const g = this.ctx.createGain();
      o.type = 'triangle';
      const st = t + idx * 0.055;
      o.frequency.setValueAtTime(f, st);
      g.gain.setValueAtTime(0.06, st);
      g.gain.exponentialRampToValueAtTime(0.0001, st + 0.28);
      o.connect(g).connect(this.ctx.destination);
      o.start(st);
      o.stop(st + 0.3);
    });
  }

  hop() {
    if (!this.unlocked || !this.ctx || !this.enabled) return;
    const t = this.ctx.currentTime;
    const o = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    o.type = 'sine';
    o.frequency.setValueAtTime(140, t);
    o.frequency.exponentialRampToValueAtTime(52, t + 0.11);
    g.gain.setValueAtTime(0.09, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.13);
    o.connect(g).connect(this.ctx.destination);
    o.start(t);
    o.stop(t + 0.14);
  }
}
