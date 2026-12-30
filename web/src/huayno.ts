// A short tune in the manner of a huayno, for the dance (dance.ts): a flute, a small guitar, a drum and stamping feet.
// Made up for this and played by the browser; nothing is recorded.
import { BEAT, BEATS, FALLS, STAMPING } from "./dance.ts";

type Note = [pitch: number, beats: number]; // pitch in semitones from A4; the lines use A, C, D, E and G
const [A, C, D, E, G, HIGH, TOP] = [0, 3, 5, 7, 10, 12, 15];
// Long, short, short: the step of the dance.
const FIRST: Note[] = [[E, 0.5], [G, 0.25], [HIGH, 0.25], [HIGH, 0.5], [G, 0.25], [E, 0.25], [G, 0.5], [E, 0.25], [D, 0.25], [E, 1], [C, 0.5], [D, 0.25], [E, 0.25], [G, 0.5], [E, 0.25], [D, 0.25], [D, 0.5], [C, 0.25], [A, 0.25], [A, 1]];
const SECOND: Note[] = [[HIGH, 0.5], [TOP, 0.25], [HIGH, 0.25], [G, 0.5], [HIGH, 0.25], [G, 0.25], [E, 0.5], [G, 0.25], [E, 0.25], [D, 0.5], [E, 0.5], [C, 0.5], [E, 0.25], [D, 0.25], [C, 0.5], [D, 0.25], [C, 0.25], [A, 0.5], [C, 0.25], [D, 0.25], [A, 1]];
const LAST: Note[] = [[E, 0.5], [G, 0.5], [HIGH, 1.6]];
const [Am, Cm, Em, Fm, Gm] = [[-12, -5, 0, 3, 7], [-9, -2, 3, 7, 10], [-5, 2, 7, 10, 14], [-4, 0, 3, 8, 12], [-2, 2, 5, 10, 14]]; // the last four are major but for E
const UNDER_FIRST = [Am, Am, Cm, Cm, Cm, Cm, Em, Am];
const UNDER_SECOND = [Fm, Cm, Cm, Gm, Cm, Cm, Am, Am];
const CHORDS = [Am, Am, Am, Em, ...UNDER_FIRST, ...UNDER_FIRST, ...UNDER_SECOND, ...UNDER_SECOND, Em, Am];
const hertz = (pitch: number) => 440 * 2 ** (pitch / 12);

/** A string that is plucked: noise that runs around and gets softer. */
function pluck(audio: BaseAudioContext, pitch: number, seconds: number, bright: number) {
  const buffer = audio.createBuffer(1, Math.ceil(audio.sampleRate * seconds), audio.sampleRate);
  const out = buffer.getChannelData(0);
  const round = audio.sampleRate / hertz(pitch) - 0.5;
  const whole = Math.floor(round);
  const part = round - whole;
  let soft = 0;
  for (let i = 0; i < out.length; i++) {
    if (i <= whole + 1) out[i] = soft += (Math.random() * 2 - 1 - soft) * bright;
    else {
      const [a, b, c] = [out[i - whole], out[i - whole - 1], out[i - whole - 2] ?? 0];
      out[i] = 0.4975 * ((1 - part) * (a + b) + part * (b + c));
    }
  }
  return buffer;
}

function noise(audio: BaseAudioContext, seconds: number, fade: number) {
  const buffer = audio.createBuffer(1, Math.ceil(audio.sampleRate * seconds), audio.sampleRate);
  const out = buffer.getChannelData(0);
  for (let i = 0; i < out.length; i++) out[i] = (Math.random() * 2 - 1) * Math.exp((-i / audio.sampleRate) * fade);
  return buffer;
}

/** The whole tune as one piece of sound; worked out beside the drawing. */
export function compose(rate: number): Promise<AudioBuffer> {
  const audio = new OfflineAudioContext(1, Math.ceil((BEATS * BEAT + 2.2) * rate), rate);
  const all = audio.createGain();
  all.gain.value = 0.8;
  const level = audio.createDynamicsCompressor();
  all.connect(level).connect(audio.destination);
  const square = audio.createConvolver(); // walls around the plaza
  square.buffer = noise(audio, 1.4, 4.5);
  const echo = audio.createGain();
  echo.gain.value = 0.22;
  square.connect(echo).connect(level);

  const play = (buffer: AudioBuffer, beat: number, loud: number, late = 0) => {
    const source = audio.createBufferSource();
    source.buffer = buffer;
    const gain = audio.createGain();
    gain.gain.value = loud;
    source.connect(gain).connect(all);
    source.start(beat * BEAT + late);
  };

  const flute = (notes: Note[], from: number, loud: number, lower = false) => {
    const voice = audio.createOscillator();
    voice.type = "triangle";
    const breath = audio.createBufferSource();
    breath.buffer = noise(audio, 2, 0);
    breath.loop = true;
    const lips = audio.createBiquadFilter();
    lips.type = "bandpass";
    lips.Q.value = 6;
    const [blown, air] = [audio.createGain(), audio.createGain()];
    air.gain.value = 0.35;
    blown.gain.value = 0;
    voice.connect(blown);
    breath.connect(lips).connect(air).connect(blown);
    blown.connect(all);
    blown.connect(square);
    const shake = audio.createOscillator();
    shake.frequency.value = 5.4;
    const depth = audio.createGain();
    depth.gain.value = 0;
    shake.connect(depth).connect(voice.detune);
    let beat = from;
    for (const [pitch, long] of notes) {
      const at = beat * BEAT;
      const end = at + long * BEAT;
      // A third or a fourth below, within the five notes.
      const f = hertz(lower ? { [A]: -5, [C]: 0, [D]: 0, [E]: C, [G]: E, [HIGH]: E, [TOP]: HIGH }[pitch]! : pitch);
      voice.frequency.setValueAtTime(f * 0.965, at);
      voice.frequency.exponentialRampToValueAtTime(f, at + 0.045); // slides up into every note
      lips.frequency.setValueAtTime(f * 2, at);
      const strong = loud * (beat % 1 ? 0.8 : 1);
      blown.gain.setValueAtTime(0.0001, at);
      blown.gain.linearRampToValueAtTime(strong, at + 0.03);
      blown.gain.linearRampToValueAtTime(strong * 0.75, Math.max(at + 0.04, end - 0.05));
      blown.gain.linearRampToValueAtTime(0.0001, end - 0.008);
      depth.gain.setValueAtTime(0, at);
      if (long >= 1) depth.gain.linearRampToValueAtTime(22, at + 0.35);
      beat += long;
    }
    for (const source of [voice, shake, breath]) {
      source.start(from * BEAT);
      source.stop(beat * BEAT);
    }
  };
  flute(FIRST, 4, 0.3);
  flute(FIRST, 12, 0.3);
  flute(FIRST, 12, 0.15, true);
  flute(SECOND, 20, 0.32);
  flute(SECOND, 28, 0.32);
  flute(SECOND, 28, 0.17, true);
  flute(LAST, 36, 0.32);

  const strings = new Map<number, AudioBuffer>();
  const string = (pitch: number, long: number, bright: number) => strings.get(pitch) ?? strings.set(pitch, pluck(audio, pitch, long, bright)).get(pitch)!;
  CHORDS.forEach((chord, beat) => {
    const end = beat === BEATS - 1;
    for (const [when, loud, up] of end ? [[0, 0.2, 0] as const] : [[0, 0.17, 0], [0.5, 0.1, 1], [0.75, 0.13, 0]] as const)
      (up ? [...chord].reverse() : chord).forEach((pitch, k) => play(string(pitch + 12, 0.7, 0.7), beat + when, loud, k * 0.009));
    play(string(chord[0] - 12, 1.1, 0.25), beat, 0.5);
    if (!end) play(string((chord[0] === -12 ? -5 : chord[0]) - 12, 1.1, 0.25), beat + 0.5, 0.32);
  });

  const drum = (beat: number, loud: number) => {
    const skin = audio.createOscillator();
    const gain = audio.createGain();
    const at = beat * BEAT;
    skin.frequency.setValueAtTime(120, at);
    skin.frequency.exponentialRampToValueAtTime(62, at + 0.09);
    gain.gain.setValueAtTime(loud, at);
    gain.gain.exponentialRampToValueAtTime(0.001, at + 0.32);
    skin.connect(gain).connect(all);
    skin.start(at);
    skin.stop(at + 0.34);
  };
  const tap = noise(audio, 0.12, 55);
  for (let beat = 0; beat < BEATS; beat++) {
    drum(beat, 0.55);
    if (beat === BEATS - 1) break;
    play(tap, beat + 0.5, 0.05);
    play(tap, beat + 0.75, 0.07);
  }
  for (const beat of FALLS.flat()) if (beat >= STAMPING[0] && beat < STAMPING[1]) {
    drum(beat, 0.16);
    play(tap, beat, 0.2);
  }
  return audio.startRendering();
}

/** Half as loud at 32 metres, so that it can be heard all over the plaza. */
const loudness = (metres: number) => 0.49 / (1 + (metres / 32) ** 2);

/** Plays it, louder close by, and knows how far it has got. */
export class Tune {
  private readonly audio: AudioContext;
  private readonly source: AudioBufferSourceNode;
  private readonly gain: GainNode;
  private readonly start: number;

  constructor(audio: AudioContext, tune: AudioBuffer, metres: number) {
    this.audio = audio;
    this.source = audio.createBufferSource();
    this.source.buffer = tune;
    this.gain = audio.createGain();
    this.gain.gain.value = loudness(metres); // from the first note on
    this.source.connect(this.gain).connect(audio.destination);
    this.start = audio.currentTime + 0.05;
    this.source.start(this.start);
  }

  /** Seconds of it that have been heard; nothing if the browser keeps silent. */
  get time() {
    return this.audio.state === "running" ? this.audio.currentTime - this.start - (this.audio.outputLatency || 0) : undefined;
  }

  /** How far away the listener is, in metres. */
  hear(metres: number) {
    this.gain.gain.setTargetAtTime(loudness(metres), this.audio.currentTime, 0.1);
  }

  stop() {
    this.gain.gain.setTargetAtTime(0, this.audio.currentTime, 0.12);
    this.source.stop(this.audio.currentTime + 0.6);
  }
}
