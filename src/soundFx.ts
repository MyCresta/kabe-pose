export class SoundFx {
  private ctx: AudioContext | null = null;
  private muted = false;

  public isMuted(): boolean {
    return this.muted;
  }

  public setMuted(m: boolean): void {
    this.muted = m;
  }

  public toggleMute(): boolean {
    this.muted = !this.muted;
    return this.muted;
  }

  private ensureContext(): AudioContext | null {
    if (this.muted) return null;
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return null;
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  private tone(
    freq: number,
    startOffset: number,
    duration: number,
    type: OscillatorType = 'triangle',
    gainVal = 0.16,
    endFreq?: number
  ): void {
    const ctx = this.ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime + startOffset;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    if (endFreq !== undefined) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(20, endFreq), now + duration);
    }

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(gainVal, now + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + duration + 0.02);
  }

  public playCountdown(isGo: boolean): void {
    if (isGo) {
      this.tone(880, 0, 0.28, 'sawtooth', 0.14);
      this.tone(1318.5, 0.04, 0.34, 'triangle', 0.18);
    } else {
      this.tone(523.25, 0, 0.14, 'triangle', 0.15);
    }
  }

  public playWallLaunch(): void {
    this.tone(140, 0, 0.35, 'sawtooth', 0.09, 360);
    this.tone(280, 0.05, 0.25, 'sine', 0.08, 520);
  }

  public playFitLock(): void {
    this.tone(784, 0, 0.09, 'sine', 0.08);
    this.tone(1046.5, 0.06, 0.11, 'sine', 0.09);
  }

  public playPass(combo: number): void {
    // Classic Japanese TV game show "Pin-Pon! Pin-Pon!" fanfare
    const pitchBoost = Math.min(1.25, 1 + (combo - 1) * 0.04);
    this.tone(659.25 * pitchBoost, 0.0, 0.12, 'triangle', 0.18);
    this.tone(880.0 * pitchBoost, 0.09, 0.14, 'triangle', 0.18);
    this.tone(1046.5 * pitchBoost, 0.18, 0.16, 'triangle', 0.2);
    this.tone(1318.5 * pitchBoost, 0.27, 0.36, 'triangle', 0.22);
    this.tone(1318.5 * pitchBoost, 0.27, 0.36, 'sine', 0.12);
  }

  public playFail(): void {
    // Iconic comedic "BU-BUUU!" buzzer + thud
    this.tone(185, 0, 0.16, 'sawtooth', 0.16, 155);
    this.tone(140, 0.18, 0.42, 'sawtooth', 0.18, 92);
    this.tone(95, 0.0, 0.24, 'square', 0.14, 48);
  }

  public playSplash(): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const duration = 0.55;
    const bufferSize = Math.floor(ctx.sampleRate * duration);
    const buffer = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < bufferSize; i++) {
      data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (ctx.sampleRate * 0.18));
    }

    const noise = ctx.createBufferSource();
    noise.buffer = buffer;

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(1400, ctx.currentTime);
    filter.frequency.exponentialRampToValueAtTime(320, ctx.currentTime + duration);
    filter.Q.value = 1.1;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.28, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + duration);

    noise.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    noise.start();
  }

  public playGameOver(): void {
    const notes = [523.25, 493.88, 440, 392, 329.63];
    notes.forEach((n, idx) => {
      this.tone(n, idx * 0.13, 0.24, 'triangle', 0.16);
    });
  }
}
