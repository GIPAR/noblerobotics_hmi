import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { useStore } from 'zustand';
import { useAtom, useSetAtom } from 'jotai';
import { Intro } from './Components/Intro';
import { Dashboard } from './Components/Dashboard/Dashboard';
import { ConfigurationMenu } from './Components/Configuration';
import { MessageLog } from './Components/MessageLog';
import { DoorHelpNotice } from './Components/DoorHelpNotice';
import { RobotSelection } from './Components/RobotSelection';
import { CognitiveExplainBanner } from './Components/CognitiveExplainBanner';
import { ChatStore, GlobalStore, ROStore } from './contexts/Store';
import {
  applyDocumentTheme,
  DashboardAtom,
  ShowTeleopAtom,
  ThemeAtom,
  type ThemeMode,
} from './contexts/Molecule';
import { gateway, isUnauthorizedError } from './services/GatewayAPI';
import { listRobots, type RobotProfile } from './services/RobotRegistry';
import {
  isLanguageMode,
  LANGUAGE_MODE_STORAGE_KEY,
  watchAssistantEvents,
} from './services/LLMService';
import { speechService } from './services/SpeechService';
import Chat from './Components/Chat';
import { PanelErrorBoundary } from './Components/PanelErrorBoundary';
import { useRobotControl } from './services/useRobotControl';
import { useUiLanguage } from './i18n/messages';
import './App.css';

const GraphPage = lazy(() =>
  import('./Components/LangGraphView').then((m) => ({ default: m.GraphPage })),
);
const ArchitecturePage = lazy(() =>
  import('./Components/ArchitecturePage').then((m) => ({ default: m.ArchitecturePage })),
);

function navigate(path: string) {
  history.pushState({}, '', path);
  window.dispatchEvent(new PopStateEvent('popstate'));
}

function App() {
  const [aiEnabled, setAiEnabled] = useState(false);
  const [chatOpen, setChatOpen] = useState(false);
  const chatOpenRef = useRef(false);
  const robotsFetchRef = useRef<Promise<{ robots: RobotProfile[]; ai_enabled: boolean }> | null>(
    null,
  );
  const [route, setRoute] = useState(location.pathname);
  const [checking, setChecking] = useState(true);
  const [message, setMessage] = useState('');

  const userConfig = useStore(GlobalStore, (s) => s.userConfig);
  const logout = useStore(GlobalStore, (s) => s.logout);
  const robot = useStore(ROStore, (s) => s.selectedRobot);
  const ros = useStore(ROStore, (s) => s.ros);
  const connected = useStore(ROStore, (s) => s.isConnected);
  const unreadCount = useStore(ChatStore, (s) => s.unreadCount);

  const [theme, setTheme] = useAtom(ThemeAtom);
  const [manual, setManual] = useAtom(ShowTeleopAtom);
  const setTeleop = useSetAtom(ShowTeleopAtom);
  const setDashboard = useSetAtom(DashboardAtom);
  const { messages: ui } = useUiLanguage();

  const gatewayActive = connected && robot?.transport === 'gateway';
  const control = useRobotControl(gatewayActive, ros.stopRobot, ros.syncMotionEpoch);
  const { stop: stopControl, release: releaseControl } = control;

  useEffect(() => {
    chatOpenRef.current = chatOpen;
  }, [chatOpen]);

  useEffect(() => {
    applyDocumentTheme(theme);
  }, [theme]);

  useEffect(() => {
    const onStorage = (event: StorageEvent) => {
      if (event.key === 'nara:theme' && (event.newValue === 'light' || event.newValue === 'dark')) {
        setTheme(event.newValue as ThemeMode);
      }
      if (event.key === LANGUAGE_MODE_STORAGE_KEY && isLanguageMode(event.newValue)) {
        ChatStore.getState().setLanguageMode(event.newValue);
      }
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, [setTheme]);

  useEffect(() => {
    const change = () => setRoute(location.pathname);
    window.addEventListener('popstate', change);
    return () => window.removeEventListener('popstate', change);
  }, []);

  useEffect(() => {
    let cancelled = false;
    gateway<{ username: string; role: string }>('/api/session')
      .then((session) => {
        if (!cancelled) {
          GlobalStore.getState().setuserConfig({
            Login: true,
            isAdmin: session.role === 'admin',
            Intro: false,
          });
        }
      })
      .catch((err) => {
        if (!cancelled && isUnauthorizedError(err)) {
          logout();
        }
      })
      .finally(() => !cancelled && setChecking(false));
    return () => {
      cancelled = true;
    };
  }, [logout]);

  useEffect(() => () => ros.disconnect(), [ros]);

  useEffect(() => {
    if (!userConfig.Login) {
      robotsFetchRef.current = null;
      setAiEnabled(false);
      return;
    }
    if (checking) return;
    let closed = false;
    const shouldRestoreRobot = route === '/operacao' && !robot;
    if (!robotsFetchRef.current) {
      robotsFetchRef.current = listRobots().catch((err) => {
        robotsFetchRef.current = null;
        throw err;
      });
    }
    void robotsFetchRef.current
      .then((data) => {
        if (closed) return;
        setAiEnabled(data.ai_enabled);
        if (shouldRestoreRobot) {
           let id = '';
           try {
             id = localStorage.getItem('nara:last-robot') || '';
           } catch {
             /* optional */
           }
           const profile = data.robots.find((r) => r.id === id);
           if (profile) {
             ROStore.getState().selectRobot(profile);
             void ros.connect();
           }
        }
      })
      .catch((err) => {
        if (closed) return;
        if (isUnauthorizedError(err)) {
          logout();
          return;
        }
        setAiEnabled(false);
      });
    return () => {
      closed = true;
    };
  }, [userConfig.Login, checking, route, robot, ros, logout]);

  useEffect(() => {
    if (robot?.transport === 'gateway' && !control.released && !control.pending) {
      setManual(false);
    }
  }, [robot, control.released, control.pending, setManual]);

  // Always-on proactive assistant event watcher while operating a gateway robot with AI enabled.
  useEffect(() => {
    if (!userConfig.Login || !aiEnabled || robot?.transport !== 'gateway') return;
    return watchAssistantEvents((event) => {
      const store = ChatStore.getState();
      store.setHistory('assistant', event.text);
      store.setLastReply(event.text);
      if (!chatOpenRef.current) store.incrementUnread();
      speechService.speak(event.text, event.language);
    });
  }, [userConfig.Login, aiEnabled, robot?.transport, robot?.id]);

  // Global Escape emergency-stop shortcut during active operation (never intercepts open <dialog>).
  useEffect(() => {
    if (route !== '/operacao' || robot?.transport !== 'gateway' || !connected) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) return;
      if (document.querySelector('dialog[open]')) return;
      event.preventDefault();
      setManual(false);
      setMessage('');
      void stopControl();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [route, robot?.transport, connected, setManual, stopControl]);

  function choose(profile: RobotProfile) {
    try {
      localStorage.setItem('nara:last-robot', profile.id);
    } catch {
      /* optional */
    }
    setTeleop(false);
    setMessage('');
    setDashboard({ main: 1, firstside: 2 });
    ROStore.getState().selectRobot(profile);
    navigate('/operacao');
    void ros.connect();
  }

  function selectAnother() {
    setTeleop(false);
    ros.disconnect();
    navigate('/robos');
  }

  async function enableManual() {
    try {
      if (!connected || control.pending) return;
      if (manual) {
        setManual(false);
        await control.stop();
        return;
      }
      if (robot?.transport === 'gateway' && !(await control.release())) return;
      setManual(true);
      setMessage('');
    } catch (error) {
      setMessage(error instanceof Error ? error.message : String(error));
    }
  }

  if (checking) {
    return (
      <div className="session-loading" role="status">
        {ui.checkingSession}
      </div>
    );
  }
  if (!userConfig.Login) return <Intro />;

  const globalDoorNotice =
    aiEnabled && userConfig.isAdmin ? (
      <PanelErrorBoundary title={ui.boundaryDoorNotice} resetKey={robot?.id || 'global'}>
        <DoorHelpNotice key={robot?.id || 'global'} robotName={robot?.name || 'NARA'} />
      </PanelErrorBoundary>
    ) : null;

  if (route === '/langgraph') {
    return (
      <div className={`app-ready ${theme}`}>
        {globalDoorNotice}
        <PanelErrorBoundary title={ui.boundaryLangGraph} resetKey={route}>
          <Suspense
            fallback={
              <div className="session-loading" role="status">
                {ui.loadingLangGraph}
              </div>
            }
          >
            <GraphPage onBack={() => navigate('/operacao')} />
          </Suspense>
        </PanelErrorBoundary>
      </div>
    );
  }

  if (route === '/codigo') {
    return (
      <div className={`app-ready ${theme}`}>
        {globalDoorNotice}
        <PanelErrorBoundary title={ui.boundaryArchitecture} resetKey={route}>
          <Suspense
            fallback={
              <div className="session-loading" role="status">
                {ui.loadingArchitecture}
              </div>
            }
          >
            <ArchitecturePage onBack={() => navigate('/operacao')} />
          </Suspense>
        </PanelErrorBoundary>
      </div>
    );
  }

  if (!robot || route !== '/operacao') {
    return (
      <>
        <PanelErrorBoundary title={ui.boundaryRobotSelection} resetKey={route}>
          <RobotSelection onChoose={choose} />
        </PanelErrorBoundary>
        {globalDoorNotice && <div className="floating-door-help">{globalDoorNotice}</div>}
      </>
    );
  }

  return (
    <div className={`App app-ready operating ${theme}`}>
      <header className="operation-bar">
        <div className="operation-title">
          <strong>{robot.name}</strong>
          <small>{connected ? ui.rosConnected : ui.rosDisconnected}</small>
        </div>
        <nav aria-label={ui.operationControlsAria}>
          {aiEnabled && robot.transport === 'gateway' && (
            <>
              <button
                type="button"
                aria-label={ui.assistant}
                aria-pressed={chatOpen}
                className={unreadCount > 0 && !chatOpen ? 'has-unread' : undefined}
                onClick={() => setChatOpen(!chatOpen)}
              >
                {ui.assistant}
                {unreadCount > 0 && !chatOpen && (
                  <span className="unread-dot" aria-hidden="true" />
                )}
              </button>
              <a className="operation-link" href="/langgraph" target="_blank" rel="noreferrer">
                {ui.langGraph}
              </a>
            </>
          )}
          <PanelErrorBoundary title={ui.boundaryCognitiveStatus} resetKey={robot.id} compact>
            <CognitiveExplainBanner
              state={control.state}
              enabled={gatewayActive}
              aiEnabled={aiEnabled}
              onOpenGraph={() => window.open('/langgraph', '_blank', 'noopener,noreferrer')}
            />
          </PanelErrorBoundary>
          <button
            type="button"
            onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}
            aria-label={theme === 'light' ? ui.enableDarkTheme : ui.enableLightTheme}
          >
            {theme === 'light' ? ui.darkTheme : ui.lightTheme}
          </button>
          <button type="button" onClick={selectAnother}>
            {ui.switchRobot}
          </button>
          {!connected && (
            <button type="button" onClick={() => void ros.connect()}>
              {ui.connect}
            </button>
          )}
          {robot.transport === 'gateway' && (
            <button
              type="button"
              disabled={!connected || control.pending}
              aria-pressed={control.released}
              aria-busy={control.pending}
              onClick={() => {
                setMessage('');
                if (control.released) {
                  setManual(false);
                  void control.stop();
                } else {
                  void control.release();
                }
              }}
            >
              {control.pending
                ? ui.awaitingConfirmation
                : control.released
                  ? ui.lockControl
                  : ui.releaseControl}
            </button>
          )}
          <button
            type="button"
            disabled={!connected || control.pending}
            aria-pressed={manual}
            onClick={() => void enableManual()}
          >
            {manual ? ui.disableWasd : ui.enableWasd}
          </button>
          <button
            type="button"
            className="stop-button"
            aria-keyshortcuts="Escape"
            title={ui.stopTitle}
            onClick={() => {
              setManual(false);
              setMessage('');
              void control.stop();
            }}
          >
            {ui.stop}
          </button>
        </nav>
      </header>

      <main>
        <MessageLog />
        {(control.error || message) && (
          <p className="operation-message" role="alert">
            {control.error || message}
          </p>
        )}
        {globalDoorNotice}
        <PanelErrorBoundary title={ui.boundarySettings} resetKey={robot.id}>
          <ConfigurationMenu
            onManual={() => void enableManual()}
            onStop={() => {
              setManual(false);
              setMessage('');
              void stopControl();
            }}
            onOpenArchitecture={() => navigate('/codigo')}
          />
        </PanelErrorBoundary>
        <div className="operation-workspace">
          <PanelErrorBoundary title={ui.boundaryDashboard} resetKey={robot.id}>
            <Dashboard />
          </PanelErrorBoundary>
          {aiEnabled && robot.transport === 'gateway' && chatOpen && (
            <PanelErrorBoundary title={ui.boundaryAssistant} resetKey={robot.id}>
              <Chat
                handleTelemetry={control.state?.handle_telemetry}
                stopLatched={Boolean(control.state?.stop_latched) && !control.released}
                controlPending={control.pending}
                onReleaseControl={() => {
                  setMessage('');
                  void releaseControl();
                }}
              />
            </PanelErrorBoundary>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
