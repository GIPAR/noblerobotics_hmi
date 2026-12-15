export const LANGUAGE_MODE_STORAGE_KEY = 'nara_language_mode';

export type SpeechLanguage = 'pt-BR' | 'en-US';
export type SpeechLanguageMode = 'auto' | 'pt-BR' | 'en-US';

export type VoiceProsody = {
  duration_ms: number;
  rms_peak: number;
  intensity_ratio: number;
  pitch_hz?: number;
  pitch_delta_hz: number;
  emphasis_score: number;
};

type SpeechResultCallback = (text: string, prosody?: VoiceProsody) => void;
type SpeechErrorCallback = (error: string) => void;

interface SpeechRecognitionInstance {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult:
    | ((event: {
        resultIndex?: number;
        results: {
          length: number;
          [index: number]: { isFinal?: boolean; [index: number]: { transcript: string } };
        };
      }) => void)
    | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

type SpeechWindow = {
  SpeechRecognition?: new () => SpeechRecognitionInstance;
  webkitSpeechRecognition?: new () => SpeechRecognitionInstance;
  localStorage?: Storage;
};

const LEADING_EMOJI_LINE_RE =
  /^(?:[\t ]*(?:[\p{Extended_Pictographic}\u2600-\u27BF][\uFE0E\uFE0F\u200D\p{Emoji_Modifier}]*))+[\t ]*/gmu;

const INLINE_STATUS_EMOJI_RE =
  /(?:[\p{Extended_Pictographic}\u2600-\u27BF][\uFE0E\uFE0F\u200D\p{Emoji_Modifier}]*)+/gu;

const PT_DIACRITICS_RE = /[ãõçáéíóúâêôà]/gi;

const PT_WORDS_RE =
  /\b(?:ola|voce|vc|nao|esta|estao|porta|portas|esquerda|direita|frente|atravessar|atravessando|aproximar|aproximacao|cadeira|ambiente|puxador|parei|parada|posso|ajudar|auxilio|seguranca|corredor|obstaculo|atencao|conexao|robo|vaga|mesa|entendi|nenhum|movimento|assistencia|reconhecimento|navegador|microfone|conversa|processando|vou|verificar|cheguei|identifiquei|confirmei|aberta|fechada|vidro|sensores|pronta)\b/g;

const EN_WORDS_RE =
  /\b(?:hello|hi|the|please|door|doors|doorway|left|right|front|ahead|forward|backward|wheelchair|stopped|cannot|can|will|would|could|you|your|around|safety|safely|obstacle|sensor|sensors|camera|glass|closed|open|handle|table|corridor|check|checking|help|voice|microphone|browser|listening|processing|connection|timed|failed|ready|stand|standing|cross|crossing|approaching|before|through)\b/g;

function isSpeechLanguageMode(value: unknown): value is SpeechLanguageMode {
  return value === 'auto' || value === 'pt-BR' || value === 'en-US';
}

function isSpeechLanguage(value: unknown): value is SpeechLanguage {
  return value === 'pt-BR' || value === 'en-US';
}

function foldAscii(text: string): string {
  return text
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase();
}

function scoreLanguages(text: string): { pt: number; en: number } {
  const clean = sanitizeForSpeech(text);
  if (!clean) return { pt: 0, en: 0 };
  const diacritics = clean.match(PT_DIACRITICS_RE);
  const folded = foldAscii(clean);
  const ptMatches = folded.match(PT_WORDS_RE);
  const enMatches = folded.match(EN_WORDS_RE);
  const pt = (ptMatches ? ptMatches.length : 0) + (diacritics ? Math.min(3, diacritics.length + 1) : 0);
  const en = enMatches ? enMatches.length : 0;
  return { pt, en };
}

/**
 * Strips leading status emojis (🗺️, ⚠️, ✅, 🛑, 👁️, etc.) and decorative pictographs
 * while preserving digits ("1: à esquerda"), punctuation, and natural sentence spacing.
 */
export function sanitizeForSpeech(text: string): string {
  if (!text) return '';
  return text
    .replace(LEADING_EMOJI_LINE_RE, '')
    .replace(INLINE_STATUS_EMOJI_RE, ' ')
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/ *\n */g, '\n')
    .trim();
}

/**
 * Lightweight zero-latency language heuristic ('pt-BR' | 'en-US') for TTS/STT fallback
 * when the backend response omits an explicit `language` tag.
 */
export function detectSpeechLanguage(
  text: string,
  fallback: SpeechLanguage = 'pt-BR',
): SpeechLanguage {
  const { pt, en } = scoreLanguages(text);
  if (en > pt) return 'en-US';
  if (pt > en) return 'pt-BR';
  return fallback;
}

function readStoredMode(): SpeechLanguageMode {
  try {
    const storage =
      typeof localStorage !== 'undefined'
        ? localStorage
        : typeof window !== 'undefined'
          ? (window as unknown as SpeechWindow).localStorage
          : undefined;
    const saved = storage?.getItem(LANGUAGE_MODE_STORAGE_KEY);
    if (isSpeechLanguageMode(saved)) return saved;
  } catch {
    /* storage may be disabled or unavailable in sandboxed contexts */
  }
  return 'auto';
}

function writeStoredMode(mode: SpeechLanguageMode): void {
  try {
    const storage =
      typeof localStorage !== 'undefined'
        ? localStorage
        : typeof window !== 'undefined'
          ? (window as unknown as SpeechWindow).localStorage
          : undefined;
    storage?.setItem(LANGUAGE_MODE_STORAGE_KEY, mode);
  } catch {
    /* optional persistence */
  }
}

const WATCHDOG_POLL_MS = 500;
const WATCHDOG_IDLE_GRACE_MS = 2500;
const WATCHDOG_QUIET_POLLS = 2;
const WATCHDOG_STALL_TIMEOUT_MS = 15000;
const WATCHDOG_MIN_TIMEOUT_MS = 4000;
const WATCHDOG_MAX_TIMEOUT_MS = 120000;

function clampUnit(value: number): number {
  return Math.max(0, Math.min(1, value));
}

/** Lightweight time-domain autocorrelation F0 pitch estimator (75-420 Hz). */
export function estimatePitchHz(samples: Float32Array, sampleRate: number): number | null {
  if (!samples.length || !Number.isFinite(sampleRate) || sampleRate < 8000) return null;
  let energy = 0;
  for (let i = 0; i < samples.length; i++) energy += samples[i] * samples[i];
  const rms = Math.sqrt(energy / samples.length);
  if (rms < 0.015) return null;

  const minLag = Math.max(2, Math.floor(sampleRate / 420));
  const maxLag = Math.min(samples.length >> 1, Math.floor(sampleRate / 75));
  if (maxLag <= minLag) return null;

  let bestLag = -1;
  let bestCorr = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let cross = 0;
    let normA = 0;
    let normB = 0;
    const limit = samples.length - lag;
    for (let i = 0; i < limit; i++) {
      const a = samples[i];
      const b = samples[i + lag];
      cross += a * b;
      normA += a * a;
      normB += b * b;
    }
    const denom = Math.sqrt(normA * normB);
    if (denom <= 1e-8) continue;
    const corr = cross / denom;
    if (corr > bestCorr) {
      bestCorr = corr;
      bestLag = lag;
    }
  }
  if (bestLag <= 0 || bestCorr < 0.45) return null;
  const hz = sampleRate / bestLag;
  return hz >= 65 && hz <= 450 ? hz : null;
}

class VoiceProsodyTracker {
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private analyser: AnalyserNode | null = null;
  private pollTimer: ReturnType<typeof setInterval> | undefined;
  private buffer: Float32Array<ArrayBuffer> | null = null;
  private noiseFloor = 0.012;
  private speechStartMs: number | null = null;
  private lastVoicedMs: number | null = null;
  private rmsPeak = 0;
  private pitchSum = 0;
  private pitchCount = 0;
  private pitchMin = Infinity;
  private pitchMax = -Infinity;
  private active = false;

  public start(): void {
    if (this.active) return;
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) return;
    const AudioCtx =
      typeof window !== 'undefined'
        ? (window.AudioContext ||
            (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext)
        : undefined;
    if (!AudioCtx) return;

    this.active = true;
    this.resetUtterance();
    void navigator.mediaDevices
      .getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: false,
        },
      })
      .then((stream) => {
        if (!this.active) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        const ctx = new AudioCtx();
        const source = ctx.createMediaStreamSource(stream);
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 2048;
        source.connect(analyser);
        this.stream = stream;
        this.ctx = ctx;
        this.analyser = analyser;
        this.buffer = new Float32Array(new ArrayBuffer(analyser.fftSize * 4));
        this.pollTimer = setInterval(() => this.sample(), 25);
      })
      .catch(() => {
        // Optional acoustic telemetry: speech recognition continues normally without mic analyser.
        this.active = false;
      });
  }

  public resetUtterance(): void {
    this.speechStartMs = null;
    this.lastVoicedMs = null;
    this.rmsPeak = 0;
    this.pitchSum = 0;
    this.pitchCount = 0;
    this.pitchMin = Infinity;
    this.pitchMax = -Infinity;
  }

  private sample(): void {
    if (!this.analyser || !this.buffer || !this.ctx) return;
    this.analyser.getFloatTimeDomainData(this.buffer);
    let sumSq = 0;
    for (let i = 0; i < this.buffer.length; i++) sumSq += this.buffer[i] * this.buffer[i];
    const rms = Math.sqrt(sumSq / this.buffer.length);
    const now = performance.now();
    const threshold = Math.max(0.015, this.noiseFloor * 2.1);

    if (rms < threshold) {
      this.noiseFloor = this.noiseFloor * 0.94 + Math.max(0.004, rms) * 0.06;
      return;
    }

    if (this.speechStartMs === null) {
      this.speechStartMs = now;
    }
    this.lastVoicedMs = now;
    if (rms > this.rmsPeak) this.rmsPeak = rms;
    const hz = estimatePitchHz(this.buffer, this.ctx.sampleRate);
    if (hz !== null) {
      this.pitchSum += hz;
      this.pitchCount += 1;
      if (hz < this.pitchMin) this.pitchMin = hz;
      if (hz > this.pitchMax) this.pitchMax = hz;
    }
  }

  public consumeUtterance(): VoiceProsody | undefined {
    if (this.speechStartMs === null || this.lastVoicedMs === null || this.rmsPeak <= 0) {
      this.resetUtterance();
      return undefined;
    }
    const durationMs = Math.max(50, Math.min(15000, this.lastVoicedMs - this.speechStartMs + 60));
    const intensityRatio = Math.min(50, this.rmsPeak / Math.max(0.008, this.noiseFloor));
    const pitchHz = this.pitchCount > 0 ? this.pitchSum / this.pitchCount : undefined;
    const pitchDeltaHz =
      this.pitchCount >= 2 && Number.isFinite(this.pitchMin) && Number.isFinite(this.pitchMax)
        ? Math.min(300, this.pitchMax - this.pitchMin)
        : 0;
    const durNorm = clampUnit((durationMs - 380) / 1100);
    const intNorm = clampUnit((intensityRatio - 1.8) / 4.5);
    const pitchNorm = clampUnit(pitchDeltaHz / 85);
    const emphasis = clampUnit(0.5 * durNorm + 0.3 * intNorm + 0.2 * pitchNorm);

    const summary: VoiceProsody = {
      duration_ms: Math.round(durationMs),
      rms_peak: Number(Math.min(1, this.rmsPeak).toFixed(4)),
      intensity_ratio: Number(intensityRatio.toFixed(2)),
      ...(pitchHz !== undefined ? { pitch_hz: Number(pitchHz.toFixed(1)) } : {}),
      pitch_delta_hz: Number(pitchDeltaHz.toFixed(1)),
      emphasis_score: Number(emphasis.toFixed(3)),
    };
    this.resetUtterance();
    return summary;
  }

  public stop(): void {
    this.active = false;
    if (this.pollTimer !== undefined) {
      clearInterval(this.pollTimer);
      this.pollTimer = undefined;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }
    this.analyser = null;
    this.buffer = null;
    this.resetUtterance();
  }
}

class SpeechService {
  private recognition: SpeechRecognitionInstance | null = null;
  private prosodyTracker = new VoiceProsodyTracker();
  private enabled = false;
  private speaking = false;
  private running = false;
  private continuous = false;
  private languageRestartPending = false;
  private muted = false;
  private languageMode: SpeechLanguageMode = 'auto';
  private sessionLanguage: SpeechLanguage = 'pt-BR';
  private timer: ReturnType<typeof setTimeout> | undefined;
  private speakWatchdog: ReturnType<typeof setTimeout> | undefined;
  private speechSerial = 0;
  private onState: ((active: boolean) => void) | undefined;

  constructor() {
    this.languageMode = readStoredMode();
    if (this.languageMode === 'en-US') {
      this.sessionLanguage = 'en-US';
    }
    if (typeof window === 'undefined') return;
    const api =
      (window as unknown as SpeechWindow).SpeechRecognition ||
      (window as unknown as SpeechWindow).webkitSpeechRecognition;
    if (api) {
      this.recognition = new api();
      this.recognition.lang = this.resolveRecognitionLanguage();
      // Restart after each utterance, so silence never silently disables the mode.
      this.recognition.continuous = false;
      this.recognition.interimResults = false;
      this.recognition.onend = () => {
        this.running = false;
        const restartingForLanguage = this.languageRestartPending;
        this.languageRestartPending = false;
        if (!this.enabled || this.speaking) return;
        if (!this.continuous && !restartingForLanguage) {
          this.stopListening();
          return;
        }
        this.schedule();
      };
    }
  }

  private resolveRecognitionLanguage(): SpeechLanguage {
    if (this.languageMode === 'en-US') return 'en-US';
    if (this.languageMode === 'pt-BR') return 'pt-BR';
    return this.sessionLanguage;
  }

  private applyRecognitionLanguage(restartActive = true): void {
    if (!this.recognition) return;
    const nextLang = this.resolveRecognitionLanguage();
    if (this.recognition.lang === nextLang) return;
    this.recognition.lang = nextLang;
    if (restartActive && this.enabled && this.running && !this.speaking) {
      this.languageRestartPending = true;
      try {
        this.recognition.stop();
      } catch {
        this.languageRestartPending = false;
        /* onend will reschedule when supported */
      }
    }
  }

  public getLanguageMode(): SpeechLanguageMode {
    return this.languageMode;
  }

  public setLanguageMode(mode: SpeechLanguageMode): void {
    const next: SpeechLanguageMode = isSpeechLanguageMode(mode) ? mode : 'auto';
    this.languageMode = next;
    writeStoredMode(next);
    if (next === 'en-US') {
      this.sessionLanguage = 'en-US';
    } else if (next === 'pt-BR') {
      this.sessionLanguage = 'pt-BR';
    }
    this.applyRecognitionLanguage(true);
  }

  public getSessionLanguage(): SpeechLanguage {
    return this.resolveRecognitionLanguage();
  }

  public setSessionLanguage(language: SpeechLanguage, restartActive = true): void {
    if (!isSpeechLanguage(language)) return;
    this.sessionLanguage = language;
    if (this.languageMode === 'auto') {
      this.applyRecognitionLanguage(restartActive);
    }
  }

  public resetSessionLanguage(): void {
    this.sessionLanguage = this.languageMode === 'en-US' ? 'en-US' : 'pt-BR';
    this.applyRecognitionLanguage(true);
  }

  public hintUserTextLanguage(text: string): void {
    if (this.languageMode !== 'auto') return;
    const { pt, en } = scoreLanguages(text);
    if (en > pt) {
      this.setSessionLanguage('en-US', true);
    } else if (pt > en) {
      this.setSessionLanguage('pt-BR', true);
    }
  }

  public supported(): boolean {
    return this.recognition !== null;
  }

  public isMuted(): boolean {
    return this.muted;
  }

  public setMuted(muted: boolean): void {
    this.muted = muted;
    if (muted) this.cancelSpeech();
  }

  private clearSpeakWatchdog(): void {
    if (this.speakWatchdog !== undefined) {
      clearTimeout(this.speakWatchdog);
      this.speakWatchdog = undefined;
    }
  }

  public cancelSpeech(): void {
    this.speechSerial++;
    this.clearSpeakWatchdog();
    this.speaking = false;
    if (typeof window !== 'undefined') {
      window.speechSynthesis?.cancel();
    }
    if (this.enabled && !this.running) this.schedule();
  }

  private schedule() {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => {
      if (!this.enabled || this.speaking || this.running || !this.recognition) return;
      try {
        this.recognition.lang = this.resolveRecognitionLanguage();
        this.recognition.start();
        this.running = true;
      } catch {
        this.stopListening();
      }
    }, 250);
  }

  public startListening(
    onResult: SpeechResultCallback,
    onError?: SpeechErrorCallback,
    continuous = false,
    onState?: (active: boolean) => void,
    onInterim?: (text: string) => void,
  ): void {
    if (!this.recognition) {
      onError?.(
        this.resolveRecognitionLanguage() === 'en-US'
          ? 'Voice recognition is not supported in this browser.'
          : 'Reconhecimento de voz não suportado neste navegador.',
      );
      return;
    }
    this.continuous = continuous;
    this.languageRestartPending = false;
    this.enabled = true;
    this.onState = onState;
    this.recognition.lang = this.resolveRecognitionLanguage();
    this.recognition.interimResults = Boolean(onInterim);
    this.prosodyTracker.start();
    onState?.(true);
    this.recognition.onresult = (event) => {
      if (!this.enabled || this.speaking) return;
      let interim = '';
      for (let i = event.resultIndex || 0; i < event.results.length; i++) {
        const transcript = event.results[i][0].transcript.trim();
        if (!transcript) continue;
        if (event.results[i].isFinal === false) {
          interim = interim ? `${interim} ${transcript}` : transcript;
          continue;
        }
        const prosody = this.prosodyTracker.consumeUtterance();
        onInterim?.('');
        if (!this.continuous) this.stopListening();
        onResult(transcript, prosody);
      }
      if (interim) onInterim?.(interim);
    };
    this.recognition.onerror = (event) => {
      if (event.error === 'no-speech' || event.error === 'aborted') return;
      // Permission, network or device errors require an explicit new attempt.
      onInterim?.('');
      this.stopListening();
      onError?.(event.error);
    };
    this.schedule();
  }

  public stopListening(): void {
    this.enabled = false;
    this.languageRestartPending = false;
    clearTimeout(this.timer);
    this.prosodyTracker.stop();
    this.onState?.(false);
    if (this.running) this.recognition?.stop();
  }

  public speak(text: string, language?: SpeechLanguage): void {
    const cleanText = sanitizeForSpeech(text);
    const fallbackLang = this.resolveRecognitionLanguage();
    const resolvedLang: SpeechLanguage = isSpeechLanguage(language)
      ? language
      : detectSpeechLanguage(cleanText, fallbackLang);

    if (this.languageMode === 'auto' && cleanText) {
      if (isSpeechLanguage(language)) {
        this.sessionLanguage = language;
      } else {
        const { pt, en } = scoreLanguages(cleanText);
        if (en > pt) this.sessionLanguage = 'en-US';
        else if (pt > en) this.sessionLanguage = 'pt-BR';
      }
    }

    if (
      !cleanText ||
      this.muted ||
      typeof window === 'undefined' ||
      !window.speechSynthesis ||
      typeof SpeechSynthesisUtterance === 'undefined'
    ) {
      this.applyRecognitionLanguage(true);
      return;
    }

    const serial = ++this.speechSerial;
    this.clearSpeakWatchdog();
    this.speaking = true;
    clearTimeout(this.timer);
    if (this.running) this.recognition?.stop();
    if (this.recognition) {
      this.recognition.lang = this.resolveRecognitionLanguage();
    }
    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.lang = resolvedLang;
    const voices = window.speechSynthesis.getVoices?.();
    if (Array.isArray(voices) && voices.length > 0) {
      const exact = voices.find((v) => v.lang?.toLowerCase() === resolvedLang.toLowerCase());
      const prefix = resolvedLang.slice(0, 2).toLowerCase();
      const partial = exact || voices.find((v) => v.lang?.toLowerCase().startsWith(prefix));
      if (partial) utterance.voice = partial;
    }

    const startedAt = Date.now();
    let lastProgressAt = startedAt;
    const estimatedDurationMs = Math.min(
      WATCHDOG_MAX_TIMEOUT_MS,
      Math.max(WATCHDOG_MIN_TIMEOUT_MS, cleanText.length * 140 + 4000),
    );
    let sawSpeaking = false;
    let sawBoundary = false;
    let quietPolls = 0;
    let settled = false;

    const resume = (cancelSynth = false) => {
      if (settled || serial !== this.speechSerial) return;
      settled = true;
      this.clearSpeakWatchdog();
      if (cancelSynth) {
        try {
          window.speechSynthesis?.cancel();
        } catch {
          /* ignore browser cancel failures */
        }
      }
      this.speaking = false;
      if (this.enabled) this.schedule();
    };

    const checkWatchdog = () => {
      if (settled || serial !== this.speechSerial || !this.speaking) return;
      const synth = typeof window !== 'undefined' ? window.speechSynthesis : undefined;
      const synthSpeaking = Boolean(synth?.speaking || synth?.pending);
      if (synthSpeaking) {
        sawSpeaking = true;
        quietPolls = 0;
      } else if (sawSpeaking) {
        quietPolls += 1;
      }
      const now = Date.now();
      const totalElapsed = now - startedAt;
      const sinceProgress = now - lastProgressAt;
      const finishedQuietly = sawSpeaking && !synthSpeaking && quietPolls >= WATCHDOG_QUIET_POLLS;
      const idleTooLong = !sawSpeaking && !synthSpeaking && totalElapsed >= WATCHDOG_IDLE_GRACE_MS;
      const stalledAfterBoundary = sawBoundary && sinceProgress >= WATCHDOG_STALL_TIMEOUT_MS;
      const exceededEstimateWithoutBoundary = !sawBoundary && totalElapsed >= estimatedDurationMs;
      const timedOut =
        totalElapsed >= WATCHDOG_MAX_TIMEOUT_MS ||
        stalledAfterBoundary ||
        exceededEstimateWithoutBoundary;
      if (finishedQuietly || idleTooLong || timedOut) {
        resume(timedOut);
        return;
      }
      this.speakWatchdog = setTimeout(checkWatchdog, WATCHDOG_POLL_MS);
    };

    utterance.onstart = () => {
      if (settled || serial !== this.speechSerial) return;
      sawSpeaking = true;
      quietPolls = 0;
      lastProgressAt = Date.now();
    };
    utterance.onboundary = () => {
      if (settled || serial !== this.speechSerial) return;
      sawSpeaking = true;
      sawBoundary = true;
      quietPolls = 0;
      lastProgressAt = Date.now();
    };
    utterance.onend = () => resume(false);
    utterance.onerror = () => resume(false);
    window.speechSynthesis.speak(utterance);
    if (window.speechSynthesis.speaking || window.speechSynthesis.pending) {
      sawSpeaking = true;
    }
    this.speakWatchdog = setTimeout(checkWatchdog, WATCHDOG_POLL_MS);
  }
}

export { SpeechService };
export const speechService = new SpeechService();
