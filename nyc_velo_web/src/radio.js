// GTA-Style Original Royalty-Free 3-Station Web Audio Radio for NYC Velo
// (Zero copyrighted downloads — 100% live procedural grooves tailored to cycling!)
export const STATIONS = [
  { id: 'dusk', name: '104.3 Midtown Dusk FM', bpm: 102, vibe: 'synth' },
  { id: 'boombap', name: '98.7 Brooklyn Boom-Bap', bpm: 92, vibe: 'boombap' },
  { id: 'chill', name: '91.1 Hudson Chill', bpm: 78, vibe: 'chill' },
  { id: 'off', name: 'Radio Off', bpm: 0, vibe: 'off' },
];

// Jazz / Indie-Pop / Synthwave chord voicings (MIDI notes)
const CHORDS = {
  // Fmaj7 -> Em7 -> Dm7 -> Cmaj9 (warm indie-funk / bedroom-pop dusk progression!)
  synth: [
    [53, 57, 60, 64],
    [52, 55, 59, 62],
    [50, 53, 57, 60],
    [48, 55, 59, 62],
  ],
  // Am9 -> Dm7 -> G13 -> Cmaj7 (classic NYC jazz boom-bap!)
  boombap: [
    [45, 52, 55, 59, 62],
    [50, 53, 57, 60],
    [43, 53, 59, 64],
    [48, 52, 55, 59],
  ],
  // Ebmaj7 -> Cm9 -> Abmaj7 -> Bb6 (late-night Hudson river glide)
  chill: [
    [51, 55, 58, 62],
    [48, 55, 58, 62],
    [44, 48, 51, 55],
    [46, 50, 53, 55],
  ],
};

const BASS = {
  synth: [41, 41, 40, 40, 38, 38, 36, 36],
  boombap: [33, 33, 38, 38, 31, 31, 36, 36],
  chill: [39, 39, 36, 36, 32, 32, 34, 34],
};

const midiFreq = (m) => 440 * Math.pow(2, (m - 69) / 12);

export class NYCRadio {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.stationIdx = 0; // Start on Midtown Dusk FM
    this.step = 0;
    this.timer = null;
    this.muted = false;
    this.noiseBuf = null;
  }

  attach(audioCtx) {
    if (this.ctx || !audioCtx) return;
    this.ctx = audioCtx;
    this.master = this.ctx.createGain();
    this.master.gain.value = 0.28;
    const comp = this.ctx.createDynamicsCompressor();
    comp.threshold.value = -16;
    comp.ratio.value = 3.5;
    this.master.connect(comp).connect(this.ctx.destination);

    // Noise buffer for snares & hi-hats
    const sr = this.ctx.sampleRate;
    this.noiseBuf = this.ctx.createBuffer(1, sr * 0.5, sr);
    const d = this.noiseBuf.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;

    this._schedule();
  }

  setMuted(m) {
    this.muted = m;
    if (this.master && this.ctx) {
      this.master.gain.setTargetAtTime(m ? 0 : 0.28, this.ctx.currentTime, 0.08);
    }
  }

  get current() {
    return STATIONS[this.stationIdx];
  }

  nextStation() {
    this.stationIdx = (this.stationIdx + 1) % STATIONS.length;
    this.step = 0;
    if (this.ctx) {
      clearTimeout(this.timer);
      this._schedule();
    }
    return this.current;
  }

  _schedule() {
    if (!this.ctx) return;
    const st = this.current;
    if (st.vibe === 'off') return;
    const stepMs = (60 / st.bpm / 4) * 1000; // 16th-note grid
    const swing = this.step % 2 === 1 ? (st.vibe === 'boombap' ? 0.14 : 0.05) : 0;
    this._playStep(st.vibe, this.step);
    this.step = (this.step + 1) % 64;
    this.timer = setTimeout(() => this._schedule(), stepMs * (1 + swing));
  }

  _kick(t, punch = 1.0) {
    const o = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    o.type = 'sine';
    o.frequency.setValueAtTime(145 * punch, t);
    o.frequency.exponentialRampToValueAtTime(42, t + 0.13);
    g.gain.setValueAtTime(0.46, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.24);
    o.connect(g).connect(this.master);
    o.start(t);
    o.stop(t + 0.25);
  }

  _snare(t, vol = 0.22) {
    const s = this.ctx.createBufferSource();
    s.buffer = this.noiseBuf;
    const f = this.ctx.createBiquadFilter();
    f.type = 'bandpass';
    f.frequency.value = 1850;
    f.Q.value = 0.9;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(vol, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.14);
    s.connect(f).connect(g).connect(this.master);
    s.start(t);
    s.stop(t + 0.16);
  }

  _hat(t, vol = 0.06, open = false) {
    const s = this.ctx.createBufferSource();
    s.buffer = this.noiseBuf;
    const f = this.ctx.createBiquadFilter();
    f.type = 'highpass';
    f.frequency.value = 7200;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(vol, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + (open ? 0.12 : 0.038));
    s.connect(f).connect(g).connect(this.master);
    s.start(t);
    s.stop(t + (open ? 0.14 : 0.045));
  }

  _chord(t, notes, dur, type = 'triangle', vol = 0.075) {
    const lp = this.ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(1600, t);
    lp.frequency.exponentialRampToValueAtTime(680, t + dur);
    lp.connect(this.master);

    notes.forEach((m, idx) => {
      const o = this.ctx.createOscillator();
      const g = this.ctx.createGain();
      o.type = type;
      o.frequency.value = midiFreq(m);
      o.detune.value = (idx - 1.5) * 3.5;
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(vol, t + 0.03);
      g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
      o.connect(g).connect(lp);
      o.start(t);
      o.stop(t + dur + 0.02);
    });
  }

  _bass(t, midi, dur, vol = 0.22) {
    const o = this.ctx.createOscillator();
    const lp = this.ctx.createBiquadFilter();
    const g = this.ctx.createGain();
    o.type = 'sawtooth';
    o.frequency.value = midiFreq(midi);
    lp.type = 'lowpass';
    lp.frequency.value = 340;
    g.gain.setValueAtTime(vol, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(lp).connect(g).connect(this.master);
    o.start(t);
    o.stop(t + dur + 0.02);
  }

  _playStep(vibe, s) {
    const t = this.ctx.currentTime + 0.02;
    const bar = Math.floor(s / 16) % 4;
    const b = s % 16;

    if (vibe === 'synth') {
      // Bouncy indie-funk / dusk synth groove (102 BPM)
      if (b === 0 || b === 4 || b === 8 || b === 12) this._kick(t, 1.0);
      if (b === 4 || b === 12) this._snare(t, 0.2);
      if (b % 2 === 0) this._hat(t, b % 4 === 2 ? 0.075 : 0.035, b === 14);
      if (b === 0) this._chord(t, CHORDS.synth[bar], 1.65, 'triangle', 0.075);
      if (b === 6 || b === 10) this._chord(t, CHORDS.synth[bar], 0.36, 'sawtooth', 0.032);
      if (b === 0 || b === 3 || b === 8 || b === 11) {
        this._bass(t, BASS.synth[bar * 2 + (b >= 8 ? 1 : 0)] + (b === 3 || b === 11 ? 12 : 0), 0.28, 0.16);
      }
    } else if (vibe === 'boombap') {
      // Authentic 92 BPM NYC Golden-Era Boom-Bap pocket!
      if (b === 0 || b === 7 || b === 10) this._kick(t, 1.15);
      if (b === 4 || b === 12) this._snare(t, 0.28);
      if (b % 2 === 0) this._hat(t, b % 4 === 0 ? 0.055 : 0.04, b === 10);
      if (b === 0) this._chord(t, CHORDS.boombap[bar], 1.5, 'sine', 0.085);
      if (b === 6) this._chord(t, CHORDS.boombap[bar], 0.45, 'triangle', 0.048);
      if (b === 0 || b === 7 || b === 10) this._bass(t, BASS.boombap[bar * 2], 0.34, 0.24);
    } else if (vibe === 'chill') {
      // Late-night Hudson River lo-fi pad glide (78 BPM)
      if (b === 0 || b === 10) this._kick(t, 0.85);
      if (b === 4 || b === 12) this._snare(t, 0.13);
      if (b % 4 === 2) this._hat(t, 0.032, false);
      if (b === 0) this._chord(t, CHORDS.chill[bar], 2.4, 'sine', 0.072);
      if (b === 0 || b === 8) this._bass(t, BASS.chill[bar * 2], 0.9, 0.15);
    }
  }
}
