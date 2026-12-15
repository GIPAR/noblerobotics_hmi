// Exercise the actual TypeScript service with browser speech boundaries mocked.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const ts=require('../frontend/node_modules/typescript');
const speechServicePath=path.resolve(__dirname,'..','frontend/src/services/SpeechService.ts');
let recognition,utterance;const timers=new Map();let id=0;
class Recognition {constructor(){recognition=this;this.starts=0;}start(){this.starts++;}stop(){this.onend?.();}}
const sandbox={exports:{},window:{SpeechRecognition:Recognition,speechSynthesis:{cancel(){},speak(u){utterance=u;}}},
 SpeechSynthesisUtterance:class {constructor(text){this.text=text;}},setTimeout(fn){timers.set(++id,fn);return id;},clearTimeout(i){timers.delete(i);}};
vm.runInNewContext(ts.transpileModule(fs.readFileSync(speechServicePath,'utf8'),{compilerOptions:{module:ts.ModuleKind.CommonJS}}).outputText,sandbox);
const service=sandbox.exports.speechService;
const tick=()=>{const pending=[...timers.values()];timers.clear();pending.forEach(f=>f());};
const heard=[],states=[],errors=[];
service.startListening(t=>heard.push(t),e=>errors.push(e),true,s=>states.push(s));tick();
assert.equal(recognition.starts,1);
recognition.onresult({results:[{0:{transcript:'a da esquerda'},isFinal:true}]});
assert.deepEqual(heard,['a da esquerda']);recognition.onend();tick();assert.equal(recognition.starts,2);
service.speak('Vou verificar a porta.');tick();assert.equal(recognition.starts,2);
recognition.onresult({results:[{0:{transcript:'eco da resposta'},isFinal:true}]});assert.equal(heard.length,1);
utterance.onend();tick();assert.equal(recognition.starts,3);
recognition.onend();service.stopListening();tick();assert.equal(recognition.starts,3);assert.equal(states.at(-1),false);
service.startListening(t=>heard.push(t),e=>errors.push(e),true);tick();
recognition.onerror({error:'not-allowed'});tick();assert.deepEqual(errors,['not-allowed']);assert.equal(timers.size,0);

// Watchdog recovery, debounce, long-utterance safety, and resume idempotency.
{
  let wdRec;
  let lastUtterance;
  const wdTimers = new Map();
  let wdId = 0;
  let nowMs = 1_000_000;
  let cancelCalls = 0;
  let fireErrorOnCancel = false;
  const synth = {
    speaking: false,
    pending: false,
    cancel() {
      cancelCalls++;
      this.speaking = false;
      this.pending = false;
      if (fireErrorOnCancel && lastUtterance) {
        const u = lastUtterance;
        lastUtterance = null;
        u.onerror?.();
      }
    },
    speak(u) {
      lastUtterance = u;
      this.speaking = true;
    },
  };
  class WatchdogRecognition {
    constructor() {
      wdRec = this;
      this.starts = 0;
    }
    start() {
      this.starts++;
    }
    stop() {
      this.onend?.();
    }
  }
  const wdSandbox = {
    exports: {},
    Date: { now: () => nowMs },
    window: {
      SpeechRecognition: WatchdogRecognition,
      speechSynthesis: synth,
    },
    SpeechSynthesisUtterance: class {
      constructor(text) {
        this.text = text;
      }
    },
    setTimeout(fn) {
      wdTimers.set(++wdId, fn);
      return wdId;
    },
    clearTimeout(i) {
      wdTimers.delete(i);
    },
  };
  vm.runInNewContext(
    ts.transpileModule(fs.readFileSync(speechServicePath, 'utf8'), {
      compilerOptions: { module: ts.ModuleKind.CommonJS },
    }).outputText,
    wdSandbox,
  );
  const wdService = wdSandbox.exports.speechService;
  const wdTick = () => {
    const pending = [...wdTimers.values()];
    wdTimers.clear();
    pending.forEach((f) => f());
  };
  const wdHeard = [];
  wdService.startListening((t) => wdHeard.push(t), () => {}, true);
  wdTick();
  assert.equal(wdRec.starts, 1);

  // Case 1: Dropped utterance.onend requires >= 2 consecutive !speaking polls before resuming (prevents echo) and ignores late onend.
  wdService.speak('A porta está aberta.');
  const droppedUtterance = lastUtterance;
  assert.equal(synth.speaking, true);
  nowMs += 500;
  wdTick();
  assert.equal(wdRec.starts, 1, 'Still speaking: STT stays paused');
  wdRec.onresult({ results: [{ 0: { transcript: 'eco' }, isFinal: true }] });
  assert.equal(wdHeard.length, 0, 'Echo remains suppressed while speaking');

  synth.speaking = false; // Dropped onend!
  nowMs += 500;
  wdTick(); // 1st quiet poll: must wait for 2nd consecutive quiet poll
  assert.equal(wdRec.starts, 1, 'Single quiet poll must not immediately release echo guard');
  wdRec.onresult({ results: [{ 0: { transcript: 'eco tardio' }, isFinal: true }] });
  assert.equal(wdHeard.length, 0, 'Echo stays suppressed on single transient !speaking poll');

  nowMs += 500;
  wdTick(); // 2nd consecutive quiet poll: recovers and schedules STT
  wdTick(); // Scheduled STT restarts
  assert.equal(wdRec.starts, 2, 'Watchdog recovers from dropped onend after 2 quiet polls');
  wdRec.onresult({ results: [{ 0: { transcript: 'prosseguir' }, isFinal: true }] });
  assert.deepEqual(wdHeard, ['prosseguir']);

  // Late utterance.onend after watchdog recovery must be a no-op (idempotent resume).
  droppedUtterance.onend();
  wdTick();
  assert.equal(wdRec.starts, 2, 'Late onend after watchdog recovery must not double-resume');

  // Case 2: Valid long active speech (>300 chars, >30s while speaking=true) must NOT be prematurely cancelled.
  const longReply =
    'Identifiquei duas portas ao longo do corredor principal: a porta um à esquerda está aberta e confirmada com largura livre adequada para a passagem segura da cadeira, enquanto a porta dois à direita aparenta ser uma porta de vidro de correr fechada; por segurança, posso me aproximar primeiro para confirmar os sensores frontais ou aguardar a sua autorização de acesso antes de avançar pelo vão.';
  assert.ok(longReply.length > 300, 'Long reply fixture exceeds 300 chars');
  const cancelsBeforeLong = cancelCalls;
  wdService.speak(longReply);
  const longUtterance = lastUtterance;
  assert.equal(synth.speaking, true);
  // Advance past 30s (35s total) without onboundary: scaled estimate > 50s must keep speaking cleanly.
  nowMs += 35_000;
  wdTick();
  assert.equal(cancelCalls, cancelsBeforeLong + 1, 'Valid long speech >30s must NOT be cancelled by watchdog');
  assert.equal(synth.speaking, true, 'Long speech remains active past 30s');
  assert.equal(wdRec.starts, 2, 'STT stays paused during active long speech');
  // Emit boundary progress and advance to 65s total (still < 120s max and < 15s since boundary).
  longUtterance.onboundary();
  nowMs += 10_000;
  wdTick();
  longUtterance.onboundary();
  nowMs += 10_000;
  wdTick();
  longUtterance.onboundary();
  nowMs += 10_000;
  wdTick();
  assert.equal(cancelCalls, cancelsBeforeLong + 1, 'Active boundary progress keeps long speech alive past 65s');
  assert.equal(synth.speaking, true);
  // Normal completion resumes STT once.
  synth.speaking = false;
  longUtterance.onend();
  wdTick();
  assert.equal(wdRec.starts, 3, 'Long speech normal onend resumes listening cleanly');

  // Case 3: Wedged speechSynthesis.speaking stays stuck true with no progress -> hard timeout cancels & resumes once even if cancel fires synchronous onerror.
  const cancelsBeforeStuck = cancelCalls;
  fireErrorOnCancel = true;
  wdService.speak('Mensagem travada no navegador.');
  assert.equal(synth.speaking, true);
  nowMs += 500;
  wdTick();
  assert.equal(wdRec.starts, 3);
  nowMs += 125_000;
  wdTick(); // Exceeds max timeout -> cancels stuck synth & schedules STT once
  assert.ok(cancelCalls > cancelsBeforeStuck + 1, 'Watchdog cancels wedged speechSynthesis on hard timeout');
  wdTick(); // Scheduled STT restarts exactly once
  assert.equal(wdRec.starts, 4, 'Watchdog hard timeout resumes listening cleanly once despite sync onerror');
  wdService.stopListening();
}

// Push-to-Talk (continuous=false): silence ('no-speech' + onend) closes mic cleanly instead of looping,
// while explicit language switch during an active PTT listen reschedules once cleanly.
{
  let pttRec;
  const pttTimers = new Map();
  let pttId = 0;
  class PttRecognition {
    constructor() {
      pttRec = this;
      this.starts = 0;
    }
    start() {
      this.starts++;
    }
    stop() {
      this.onend?.();
    }
  }
  const pttSandbox = {
    exports: {},
    window: {
      SpeechRecognition: PttRecognition,
      speechSynthesis: { cancel() {}, speak() {} },
    },
    SpeechSynthesisUtterance: class {
      constructor(text) {
        this.text = text;
      }
    },
    setTimeout(fn) {
      pttTimers.set(++pttId, fn);
      return pttId;
    },
    clearTimeout(i) {
      pttTimers.delete(i);
    },
  };
  vm.runInNewContext(
    ts.transpileModule(fs.readFileSync(speechServicePath, 'utf8'), {
      compilerOptions: { module: ts.ModuleKind.CommonJS },
    }).outputText,
    pttSandbox,
  );
  const pttService = pttSandbox.exports.speechService;
  const pttTick = () => {
    const pending = [...pttTimers.values()];
    pttTimers.clear();
    pending.forEach((f) => f());
  };
  const pttHeard = [];
  const pttStates = [];
  const pttErrors = [];

  // 1) Silence timeout in PTT mode: no-speech -> onend closes mic with 0 reschedule timers.
  pttService.startListening(
    (t) => pttHeard.push(t),
    (e) => pttErrors.push(e),
    false,
    (s) => pttStates.push(s),
  );
  assert.deepEqual(pttStates, [true]);
  pttTick();
  assert.equal(pttRec.starts, 1);
  pttRec.onerror({ error: 'no-speech' });
  pttRec.onend();
  pttTick();
  assert.equal(pttRec.starts, 1, 'PTT must NEVER reopen the microphone after silence');
  assert.equal(pttTimers.size, 0, 'No pending timer after PTT silence close');
  assert.equal(pttStates.at(-1), false, 'PTT notifies UI that voiceActive is false after silence');
  assert.equal(pttErrors.length, 0);

  // 2) Language switch while PTT is actively listening reschedules once in the new language, then closes on silence.
  pttStates.length = 0;
  pttService.startListening(
    (t) => pttHeard.push(t),
    (e) => pttErrors.push(e),
    false,
    (s) => pttStates.push(s),
  );
  pttTick();
  assert.equal(pttRec.starts, 2);
  assert.equal(pttRec.lang, 'pt-BR');
  pttService.setLanguageMode('en-US');
  pttTick();
  assert.equal(pttRec.starts, 3, 'Language mode switch restarts active PTT once in en-US');
  assert.equal(pttRec.lang, 'en-US');
  assert.equal(pttStates.at(-1), true, 'PTT remains active across language switch');
  pttRec.onend();
  pttTick();
  assert.equal(pttRec.starts, 3, 'Subsequent silence after language switch still closes PTT cleanly');
  assert.equal(pttStates.at(-1), false);
}

console.log('Speech: repeated utterances, TTS echo suppression, explicit stop, denied permission, Push-to-Talk silence close, long-speech safety and dropped-onend watchdog recovery passed.');
