import { useEffect, useRef, useState } from 'react';
import { askAssistantDetailed, type LanguageMode } from '../services/LLMService';
import { speechService, type VoiceProsody } from '../services/SpeechService';
import { useStore } from 'zustand';
import { ChatStore } from '../contexts/Store';
import {
  OperationalRuntimeStore,
  type HandleTelemetry,
  type MissionProposal,
  type RuntimeProfile,
} from '../services/useRobotControl';
import {
  cancelMotionProposal,
  confirmMotionProposal,
  formatGatewayError,
  isCallerAbortError,
} from '../services/GatewayAPI';
import {
  getChatQuickChips,
  getChatVoiceErrorMessage,
  getUiMessages,
  resolveUiLang,
  useUiLanguage,
  type UiMessageKey,
} from '../i18n/messages';
import { HandleFreshnessMeter } from './HandleFreshnessMeter';
import './Chat.css';
import { DoorAccessPanel } from './DoorAccessPanel';

const LANGUAGE_MODE_OPTIONS: readonly {
  value: LanguageMode;
  label: string;
  titleKey: Extract<UiMessageKey, 'chatLangAutoTitle' | 'chatLangPtTitle' | 'chatLangEnTitle'>;
}[] = [
  {
    value: 'auto',
    label: 'Auto',
    titleKey: 'chatLangAutoTitle',
  },
  {
    value: 'pt-BR',
    label: 'PT',
    titleKey: 'chatLangPtTitle',
  },
  {
    value: 'en-US',
    label: 'EN',
    titleKey: 'chatLangEnTitle',
  },
];

type ChatProps = {
  handleTelemetry?: HandleTelemetry | null;
  stopLatched?: boolean;
  controlPending?: boolean;
  onReleaseControl?: () => void;
  /** Optional overrides; by default read from the live `/api/state` runtime store. */
  missionProposal?: MissionProposal | null;
  runtimeProfile?: RuntimeProfile | null;
};

type ProposalNotice = { kind: 'ok' | 'error'; text: string };

export default function Chat({
  handleTelemetry,
  stopLatched = false,
  controlPending = false,
  onReleaseControl,
  missionProposal: missionProposalProp,
  runtimeProfile: runtimeProfileProp,
}: ChatProps) {
  const requestSerial = useRef(0);
  const activeControllersRef = useRef<Set<AbortController>>(new Set());
  const messageKeysRef = useRef<WeakMap<object, number>>(new WeakMap());
  const nextMessageKeyRef = useRef(0);
  const [Loading, setLoading] = useState(false);
  const [voiceActive, setVoiceActive] = useState(false);
  const [interimText, setInterimText] = useState('');
  const [reply, setreply] = useState('');
  const [question, setQuestion] = useState('');
  const [failedRequest, setFailedRequest] = useState<{ prompt: string; message: string } | null>(
    null,
  );

  const setHistory = useStore(ChatStore, (s) => s.setHistory);
  const history = useStore(ChatStore, (s) => s.History);
  const clearUnread = useStore(ChatStore, (s) => s.clearUnread);
  const ttsMuted = useStore(ChatStore, (s) => s.ttsMuted);
  const setTtsMuted = useStore(ChatStore, (s) => s.setTtsMuted);
  const lastReply = useStore(ChatStore, (s) => s.lastReply);
  const setLanguageMode = useStore(ChatStore, (s) => s.setLanguageMode);
  const { languageMode, lang, messages: ui } = useUiLanguage();

  const storeProposal = useStore(OperationalRuntimeStore, (s) => s.missionProposal);
  const storeProfile = useStore(OperationalRuntimeStore, (s) => s.runtimeProfile);
  const runtimeProfile = runtimeProfileProp !== undefined ? runtimeProfileProp : storeProfile;
  const missionProposal = missionProposalProp !== undefined ? missionProposalProp : storeProposal;
  const shadowMode = runtimeProfile?.shadow_mode === true;
  const pushToTalk = runtimeProfile?.push_to_talk_default === true;

  const [proposalBusy, setProposalBusy] = useState<'confirm' | 'cancel' | null>(null);
  const [resolvedProposalId, setResolvedProposalId] = useState<string | null>(null);
  const [proposalNotice, setProposalNotice] = useState<ProposalNotice | null>(null);
  const [proposalClock, setProposalClock] = useState<{
    id: string;
    deadline: number | null;
    now: number;
  } | null>(null);
  const proposalBusyRef = useRef(false);
  const proposalRemainingRef = useRef<number | null>(null);
  proposalRemainingRef.current =
    typeof missionProposal?.remaining_s === 'number' ? missionProposal.remaining_s : null;
  const proposalId = missionProposal?.proposal_id ?? null;
  const activeProposal =
    missionProposal && !shadowMode && missionProposal.proposal_id !== resolvedProposalId
      ? missionProposal
      : null;
  const proposalSecondsLeft =
    proposalClock && proposalClock.id === proposalId && proposalClock.deadline !== null
      ? Math.max(0, Math.ceil((proposalClock.deadline - proposalClock.now) / 1000))
      : null;
  const proposalExpired = proposalSecondsLeft === 0;

  const quickChips = getChatQuickChips(lang);

  const output = useRef<HTMLDivElement>(null);

  function getMessageKey(entry: object): number {
    let id = messageKeysRef.current.get(entry);
    if (id === undefined) {
      id = ++nextMessageKeyRef.current;
      messageKeysRef.current.set(entry, id);
    }
    return id;
  }

  useEffect(() => {
    clearUnread();
  }, [clearUnread, history.length]);

  useEffect(() => {
    if (lastReply) setreply(lastReply);
  }, [lastReply]);

  useEffect(() => {
    speechService.setLanguageMode(languageMode);
  }, [languageMode]);

  // Local countdown keyed by proposal id (idle snapshots never re-render <App />).
  useEffect(() => {
    if (!proposalId) {
      setProposalClock(null);
      return;
    }
    const remaining = proposalRemainingRef.current;
    const startedAt = Date.now();
    const deadline = remaining === null ? null : startedAt + remaining * 1000;
    setProposalClock({ id: proposalId, deadline, now: startedAt });
    setProposalNotice(null);
    if (deadline === null) return;
    const timer = setInterval(() => {
      const now = Date.now();
      setProposalClock((clock) => (clock && clock.id === proposalId ? { ...clock, now } : clock));
      if (now >= deadline) clearInterval(timer);
    }, 1000);
    return () => clearInterval(timer);
  }, [proposalId]);

  // Push-to-Talk on the physical chair: never keep a continuous microphone session open.
  useEffect(() => {
    if (pushToTalk) speechService.stopListening();
  }, [pushToTalk]);

  async function respondToProposal(kind: 'confirm' | 'cancel') {
    const proposal = activeProposal;
    if (!proposal || proposalBusyRef.current) return;
    if (kind === 'confirm' && proposalExpired) return;
    proposalBusyRef.current = true;
    setProposalBusy(kind);
    setProposalNotice(null);
    const reqUi = getUiMessages(resolveUiLang(ChatStore.getState().languageMode));
    const controller = new AbortController();
    activeControllersRef.current.add(controller);
    try {
      if (kind === 'confirm') {
        const res = await confirmMotionProposal(proposal.proposal_id, {
          signal: controller.signal,
        });
        const replyText = typeof res?.reply === 'string' ? res.reply.trim() : '';
        if (replyText) {
          const replyLang =
            res?.language === 'en-US' || res?.language === 'pt-BR' ? res.language : undefined;
          setHistory('assistant', replyText);
          setreply(replyText);
          speechService.speak(replyText, replyLang);
        }
        setResolvedProposalId(proposal.proposal_id);
        setProposalNotice({
          kind: res?.safety_approved === false ? 'error' : 'ok',
          text: replyText || reqUi.proposalConfirmed,
        });
      } else {
        const res = await cancelMotionProposal(proposal.proposal_id, {
          signal: controller.signal,
        });
        const replyText = typeof res?.reply === 'string' ? res.reply.trim() : '';
        setResolvedProposalId(proposal.proposal_id);
        setProposalNotice({
          kind: 'ok',
          text: replyText || reqUi.proposalCanceled,
        });
      }
    } catch (err) {
      if (isCallerAbortError(err, controller.signal)) return;
      setProposalNotice({
        kind: 'error',
        text: formatGatewayError(err, reqUi.proposalActionFailed, lang),
      });
    } finally {
      activeControllersRef.current.delete(controller);
      proposalBusyRef.current = false;
      setProposalBusy(null);
    }
  }

  useEffect(() => {
    if (output.current) output.current.scrollTop = output.current.scrollHeight;
  }, [history, Loading, reply]);

  useEffect(() => {
    const controllers = activeControllersRef.current;
    return () => {
      for (const controller of controllers) {
        controller.abort();
      }
      controllers.clear();
      speechService.stopListening();
    };
  }, []);

  function cancelInFlight() {
    const controllers = activeControllersRef.current;
    if (controllers.size === 0) return;
    for (const controller of controllers) {
      controller.abort();
    }
    controllers.clear();
    requestSerial.current += 1;
    setLoading(false);
    const currentUi = getUiMessages(resolveUiLang(ChatStore.getState().languageMode));
    const cancelMessage = currentUi.chatRequestCancelled;
    setreply(cancelMessage);
    setHistory('assistant', cancelMessage);
  }

  async function askAssistant(userQuestion: string, voiceProsody?: VoiceProsody) {
    const clean = userQuestion.trim();
    if (!clean) return;
    const serial = ++requestSerial.current;
    const currentMode = ChatStore.getState().languageMode;
    const reqUi = getUiMessages(resolveUiLang(currentMode));
    const controller = new AbortController();
    activeControllersRef.current.add(controller);

    speechService.hintUserTextLanguage(clean);
    setFailedRequest(null);
    setProposalNotice(null);
    setLoading(true);
    setQuestion('');
    setInterimText('');
    setHistory('user', clean);

    let detail;
    try {
      detail = await askAssistantDetailed(clean, currentMode, controller.signal, voiceProsody);
    } finally {
      activeControllersRef.current.delete(controller);
    }

    if (detail.aborted) {
      if (serial === requestSerial.current) {
        setLoading(false);
      }
      return;
    }

    const response = detail.reply;

    setHistory('assistant', response);
    // Preserve late mission results without hiding the answer to a newer query.
    setreply((previous) => {
      const base = previous || reqUi.chatGreeting;
      return serial === requestSerial.current
        ? response
        : `${base}\n\n${reqUi.chatLateResultPrefix} “${clean}”: ${response}`;
    });
    if (serial !== requestSerial.current) return;
    setLoading(false);

    if (!detail.ok) {
      setFailedRequest({ prompt: clean, message: response });
      return;
    }

    speechService.speak(response, detail.language);
  }

  function SpeechtoText() {
    if (voiceActive) {
      setInterimText('');
      speechService.stopListening();
      return;
    }
    const voiceLang = speechService.getSessionLanguage();
    const voiceUi = getUiMessages(resolveUiLang(voiceLang));
    if (!speechService.supported()) {
      const unsupportedMessage = voiceUi.chatVoiceUnsupported;
      setreply(unsupportedMessage);
      setHistory('assistant', unsupportedMessage);
      speechService.speak(unsupportedMessage, voiceLang);
      return;
    }

    setreply(voiceUi.chatVoiceActivePrompt);

    speechService.startListening(
      async (text, prosody) => {
        setInterimText('');
        setLoading(false);
        await askAssistant(text, prosody);
      },
      (error) => {
        const errLang = speechService.getSessionLanguage();
        const errorMessage = getChatVoiceErrorMessage(error, resolveUiLang(errLang));

        setInterimText('');
        setLoading(false);
        setreply(errorMessage);
        setHistory('assistant', errorMessage);
        speechService.speak(errorMessage, errLang);
      },
      !pushToTalk,
      setVoiceActive,
      setInterimText,
    );
  }

  function toggleMute() {
    const next = !ttsMuted;
    setTtsMuted(next);
    speechService.setMuted(next);
  }

  return (
    <aside className="chat" aria-label={ui.chatPanelAria}>
      <div className="chat-header">
        <h3 className="chat-title">{ui.chatTitle}</h3>
        <div className="chat-header-controls">
          <div className="chat-lang-switch" role="group" aria-label={ui.chatLangSwitchAria}>
            {LANGUAGE_MODE_OPTIONS.map((opt) => {
              const active = languageMode === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  className={`chat-lang-option${active ? ' active' : ''}`}
                  aria-pressed={active}
                  title={ui[opt.titleKey]}
                  onClick={() => setLanguageMode(opt.value)}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
          <span className="chat-turn-badge" aria-live="polite">
            {history.length > 0 ? `${history.length} msg` : ui.chatReadyBadge}
          </span>
        </div>
      </div>

      {shadowMode && (
        <div className="chat-shadow-badge" role="status" aria-live="polite">
          <strong className="chat-shadow-badge-title">{ui.shadowModeBadge}</strong>
          <span className="chat-shadow-badge-hint">{ui.shadowModeHint}</span>
        </div>
      )}

      {activeProposal && (
        <section
          className="chat-proposal-card"
          role="region"
          aria-label={ui.proposalRegionAria}
          aria-busy={proposalBusy !== null}
        >
          <h4 className="chat-proposal-title">{ui.proposalTitle}</h4>
          <p className="chat-proposal-summary">{activeProposal.summary}</p>
          {proposalExpired ? (
            <p className="chat-proposal-timer" role="status">
              {ui.proposalExpired}
            </p>
          ) : (
            proposalSecondsLeft !== null && (
              <p className="chat-proposal-timer">
                {ui.proposalExpiresIn} {proposalSecondsLeft} s
              </p>
            )
          )}
          <div className="chat-proposal-actions">
            <button
              type="button"
              className="chat-proposal-confirm"
              disabled={proposalBusy !== null || proposalExpired}
              aria-busy={proposalBusy === 'confirm'}
              onClick={() => void respondToProposal('confirm')}
            >
              {proposalBusy === 'confirm' ? ui.proposalSending : ui.proposalConfirmBtn}
            </button>
            <button
              type="button"
              className="chat-proposal-cancel"
              disabled={proposalBusy !== null}
              aria-busy={proposalBusy === 'cancel'}
              onClick={() => void respondToProposal('cancel')}
            >
              {proposalBusy === 'cancel' ? ui.proposalSending : ui.proposalCancelBtn}
            </button>
          </div>
        </section>
      )}

      {proposalNotice && (
        <div
          className={`chat-proposal-notice${proposalNotice.kind === 'error' ? ' error' : ''}`}
          role={proposalNotice.kind === 'error' ? 'alert' : 'status'}
        >
          {proposalNotice.text}
        </div>
      )}

      <DoorAccessPanel />
      {handleTelemetry && (
        <div className="chat-handle-wrap">
          <HandleFreshnessMeter telemetry={handleTelemetry} compact />
        </div>
      )}

      {voiceActive && (
        <div className="chat-voice-status" role="status" aria-live="polite">
          {interimText
            ? `${ui.chatListeningPrefix}: “${interimText}”`
            : ui.chatVoiceActiveBanner}
        </div>
      )}

      <div className="chat-box">
        <div
          ref={output}
          className="chat-box-output"
          role="log"
          aria-live="polite"
          aria-relevant="additions"
          aria-atomic={false}
          aria-label={ui.chatHistoryAria}
          tabIndex={0}
        >
          {history.length > 0 ? (
            <>
              {history.map((m, idx) => (
                <p
                  key={getMessageKey(m)}
                  style={{
                    margin: idx === 0 ? 0 : '0.75em 0 0',
                    whiteSpace: 'pre-wrap',
                    overflowWrap: 'anywhere',
                  }}
                >
                  <strong>{m.role === 'user' ? ui.chatUserPrefix : 'NARA'}:</strong> {m.content}
                </p>
              ))}
              {Loading && (
                <p
                  key="chat-loading-indicator"
                  style={{
                    margin: '0.75em 0 0',
                    whiteSpace: 'pre-wrap',
                    opacity: 0.85,
                  }}
                >
                  <strong>NARA:</strong> {ui.chatProcessing}
                </p>
              )}
            </>
          ) : (
            <p
              key="chat-empty-greeting"
              style={{
                margin: 0,
                whiteSpace: 'pre-wrap',
                overflowWrap: 'anywhere',
              }}
            >
              {reply || ui.chatGreeting}
            </p>
          )}
        </div>

        <div className="chat-quick-chips" role="group" aria-label={ui.chatQuickCommandsAria}>
          {quickChips.map((chip) => (
            <button
              key={chip.label}
              type="button"
              className={`chat-chip${chip.emergency ? ' chat-chip-emergency' : ''}`}
              disabled={Loading && !chip.emergency}
              onClick={() => void askAssistant(chip.prompt)}
            >
              {chip.label}
            </button>
          ))}
        </div>

        {stopLatched && !shadowMode && (
          <div className="chat-stop-banner" role="status" aria-live="polite">
            <span className="chat-stop-banner-text">{ui.chatStopLatchedBanner}</span>
            {onReleaseControl && (
              <button
                type="button"
                className="chat-stop-release-btn"
                disabled={controlPending}
                aria-busy={controlPending}
                onClick={onReleaseControl}
              >
                {controlPending ? ui.chatReleasing : ui.releaseControl}
              </button>
            )}
          </div>
        )}

        {failedRequest && !Loading && (
          <div className="chat-error-banner" role="alert">
            <span className="chat-error-banner-text">{failedRequest.message}</span>
            <button
              type="button"
              className="chat-retry-btn"
              onClick={() => void askAssistant(failedRequest.prompt)}
            >
              {ui.chatRetry}
            </button>
          </div>
        )}

        <div className="chat-compose">
          <textarea
            className="chat-box-input"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                e.stopPropagation();
                if (Loading || e.repeat || !question.trim()) return;
                void askAssistant(question);
              }
            }}
            aria-label={ui.chatCommandInputAria}
            placeholder={ui.chatCommandPlaceholder}
          />

          <div className="chat-box-options">
            {Loading && (
              <button type="button" className="chat-cancel-btn" onClick={cancelInFlight}>
                {ui.chatCancel}
              </button>
            )}
            <button
              type="button"
              className="chat-box-icon tts-toggle"
              aria-label={ttsMuted ? ui.chatUnmuteAria : ui.chatMuteAria}
              aria-pressed={ttsMuted}
              title={ttsMuted ? ui.chatUnmuteTitle : ui.chatMuteTitle}
              onClick={toggleMute}
            >
              {ttsMuted ? (
                <svg xmlns="http://www.w3.org/2000/svg" fill="currentColor" viewBox="0 0 256 256" aria-hidden="true">
                  <path d="M155.51,24.81a8,8,0,0,0-8.42.88L77.25,80H32A16,16,0,0,0,16,96v64a16,16,0,0,0,16,16H77.25l69.84,54.31A8,8,0,0,0,160,224V32A8,8,0,0,0,155.51,24.81ZM32,96H72v64H32Zm112,111.64L88,164.09V91.91l56-43.55Zm101.66-101.3a8,8,0,0,1,0,11.32L227.31,136l18.35,18.34a8,8,0,0,1-11.32,11.32L216,147.31l-18.34,18.35a8,8,0,0,1-11.32-11.32L204.69,136l-18.35-18.34a8,8,0,0,1,11.32-11.32L216,124.69l18.34-18.35A8,8,0,0,1,245.66,106.34Z" />
                </svg>
              ) : (
                <svg xmlns="http://www.w3.org/2000/svg" fill="currentColor" viewBox="0 0 256 256" aria-hidden="true">
                  <path d="M155.51,24.81a8,8,0,0,0-8.42.88L77.25,80H32A16,16,0,0,0,16,96v64a16,16,0,0,0,16,16H77.25l69.84,54.31A8,8,0,0,0,160,224V32A8,8,0,0,0,155.51,24.81ZM32,96H72v64H32Zm112,111.64L88,164.09V91.91l56-43.55ZM200,128a39.94,39.94,0,0,1-16.71,32.51,8,8,0,0,1-9.3-13A24,24,0,0,0,174,108.5a8,8,0,1,1,9.3-13A39.94,39.94,0,0,1,200,128Zm32,0a71.93,71.93,0,0,1-25.81,55.28,8,8,0,1,1-10.27-12.27,56,56,0,0,0,0-86,8,8,0,1,1,10.27-12.27A71.93,71.93,0,0,1,232,128Z" />
                </svg>
              )}
            </button>

            <button
              type="button"
              className="chat-box-icon microfone"
              aria-label={voiceActive ? ui.chatStopVoiceAria : ui.chatStartVoiceAria}
              aria-pressed={voiceActive}
              aria-describedby={pushToTalk ? 'chat-ptt-hint' : undefined}
              title={pushToTalk ? ui.pushToTalkMicTitle : undefined}
              onClick={SpeechtoText}
            >
              <svg xmlns="http://www.w3.org/2000/svg" fill="currentColor" viewBox="0 0 256 256" aria-hidden="true">
                <path d="M128,176a48.05,48.05,0,0,0,48-48V64a48,48,0,0,0-96,0v64A48.05,48.05,0,0,0,128,176ZM96,64a32,32,0,0,1,64,0v64a32,32,0,0,1-64,0Zm40,143.6V240a8,8,0,0,1-16,0V207.6A80.11,80.11,0,0,1,48,128a8,8,0,0,1,16,0,64,64,0,0,0,128,0,8,8,0,0,1,16,0A80.11,80.11,0,0,1,136,207.6Z" />
              </svg>
            </button>

            <button
              type="button"
              className="chat-box-icon enviar"
              aria-label={ui.chatSendCommandAria}
              disabled={Loading || !question.trim()}
              onClick={() => void askAssistant(question)}
            >
              {Loading ? (
                <svg xmlns="http://www.w3.org/2000/svg" fill="currentColor" viewBox="0 0 256 256" aria-hidden="true">
                  <path d="M240,56v48a8,8,0,0,1-8,8H184a8,8,0,0,1,0-16H211.4L184.81,71.64l-.25-.24a80,80,0,1,0-1.67,114.78,8,8,0,0,1,11,11.63A95.44,95.44,0,0,1,128,224h-1.32A96,96,0,1,1,195.75,60L224,85.8V56a8,8,0,1,1,16,0Z" />
                </svg>
              ) : (
                <svg xmlns="http://www.w3.org/2000/svg" fill="currentColor" viewBox="0 0 256 256" aria-hidden="true">
                  <path d="M208,32H48A16,16,0,0,0,32,48V208a16,16,0,0,0,16,16H208a16,16,0,0,0,16-16V48A16,16,0,0,0,208,32Zm0,176H48V48H208ZM80,128a8,8,0,0,1,8-8h60.69l-18.35-18.34a8,8,0,0,1,11.32-11.32l32,32a8,8,0,0,1,0,11.32l-32,32a8,8,0,0,1-11.32-11.32L148.69,136H88A8,8,0,0,1,80,128Z" />
                </svg>
              )}
            </button>
          </div>
          {pushToTalk && (
            <p id="chat-ptt-hint" className="chat-ptt-hint">
              {ui.pushToTalkActive}
            </p>
          )}
        </div>
      </div>
    </aside>
  );
}
