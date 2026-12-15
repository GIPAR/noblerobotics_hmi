import { useState, useEffect, useRef, useCallback } from 'react';
import { BatteryView } from './Battery';
import { MessageLog } from './MessageLog';
import './Intro.css';
import 'bootstrap-icons/font/bootstrap-icons.css';

import { useStore } from 'zustand';
import { ChatStore, GlobalStore, ROStore } from '../contexts/Store';
import { useAtom, useSetAtom } from 'jotai';
import { LogAtom, ShowBatteryAtom } from '../contexts/Molecule';
import { gatewayURL } from '../services/GatewayAPI';
import { getUiMessages, resolveUiLang, useUiLanguage } from '../i18n/messages';

const MAX_FACE_ATTEMPTS = 3;
const FACE_RETRY_DELAY_MS = 4000;

type FaceStatusKind = 'starting' | 'unavailable' | 'invalid' | null;

interface LoginResponse {
  sucesso?: boolean;
  tipo_usuario?: string;
  username?: string;
  mensagem?: string;
  detail?: string;
}

async function parseLoginResponse(response: Response): Promise<LoginResponse | null> {
  try {
    return (await response.json()) as LoginResponse;
  } catch {
    return null;
  }
}

export const Intro = () => {
  const User = useStore(GlobalStore, (s) => s.User);
  const setUser = useStore(GlobalStore, (s) => s.setUser);
  const userConfig = useStore(GlobalStore, (s) => s.userConfig);
  const setuserConfig = useStore(GlobalStore, (s) => s.setuserConfig);
  const ros = useStore(ROStore, (s) => s.ros);
  const isConnected = useStore(ROStore, (s) => s.isConnected);
  const Battery = useStore(ROStore, (s) => s.batteryData);
  const [ShowBattery, setShowBattery] = useAtom(ShowBatteryAtom);
  const setLogData = useSetAtom(LogAtom);
  const { messages: ui } = useUiLanguage();

  const [password, setPassword] = useState('');
  const [isReturning, setIsReturning] = useState(false);
  const [LeaveIntro, setLeaveIntro] = useState(false);
  const [faceStatus, setFaceStatus] = useState<FaceStatusKind>(null);
  const loginRef = useRef<HTMLFormElement>(null);
  const passwordInputRef = useRef<HTMLInputElement>(null);
  const introsleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

  const faceAttemptsRef = useRef(0);
  const faceRecognitionStopped = useRef(false);

  useEffect(() => {
    const inputEl = passwordInputRef.current;
    return () => {
      setPassword('');
      if (inputEl) inputEl.value = '';
    };
  }, []);

  // Liga a webcam ao carregar a tela de login
  useEffect(() => {
    if (!navigator.mediaDevices?.getUserMedia) {
      console.warn('getUserMedia indisponível (contexto não seguro ou API ausente)');
      return;
    }

    let closed = false;
    let activeStream: MediaStream | undefined;
    navigator.mediaDevices
      .getUserMedia({ video: true })
      .then((stream) => {
        if (closed) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        activeStream = stream;
        const videoElement = document.getElementById('webcam-login') as HTMLVideoElement;
        if (videoElement) {
          videoElement.srcObject = stream;
        }
      })
      .catch((err) => console.error('Erro ao acessar a webcam da IHM: ', err));
    return () => {
      closed = true;
      activeStream?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  useEffect(() => {
    if (!userConfig.Login && isReturning && loginRef.current) {
      loginRef.current.style.setProperty('--anim-duration', '0.6s');
      loginRef.current.style.setProperty('--anim-delay', '0.1s');
      setIsReturning(false);
    }
  }, [userConfig.Login, isReturning]);

  const captureFrame = async (): Promise<Blob | null> => {
    const videoElement = document.getElementById('webcam-login') as HTMLVideoElement;
    if (!videoElement || videoElement.videoWidth === 0) return null;

    const canvas = document.createElement('canvas');
    canvas.width = videoElement.videoWidth;
    canvas.height = videoElement.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    ctx.drawImage(videoElement, 0, 0, canvas.width, canvas.height);
    return new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.85));
  };

  const applyLoginSuccess = useCallback(
    (data: LoginResponse) => {
      const isAdminUser = data.tipo_usuario === 'admin';
      const currentUi = getUiMessages(resolveUiLang(ChatStore.getState().languageMode));
      faceRecognitionStopped.current = true;
      setFaceStatus(null);
      setPassword('');
      if (passwordInputRef.current) passwordInputRef.current.value = '';

      setuserConfig({ Login: true, isAdmin: isAdminUser, Intro: false });
      setIsReturning(false);
      setLogData({
        msg: `${currentUi.introLoginValidPrefix} ${data.username || GlobalStore.getState().User.name}`,
        id: Date.now(),
        error: false,
      });
    },
    [setuserConfig, setLogData],
  );

  const TryFaceLogin = useCallback(
    async (signal: AbortSignal) => {
      if (faceRecognitionStopped.current || signal.aborted) return;

      try {
        const blob = await captureFrame();
        if (!blob || signal.aborted) return;

        const formData = new FormData();
        formData.append('file', blob, 'webcam_snapshot.jpg');

        setFaceStatus('starting');

        const response = await fetch(gatewayURL('/api/login-face'), {
          method: 'POST',
          body: formData,
          signal,
        });

        if (signal.aborted) return;

        if (!response.ok) {
          setFaceStatus('unavailable');
          faceAttemptsRef.current += 1;
          if (faceAttemptsRef.current >= MAX_FACE_ATTEMPTS) {
            faceRecognitionStopped.current = true;
            setFaceStatus(null);
          }
          return;
        }

        const data = await parseLoginResponse(response);
        if (signal.aborted) return;

        if (data?.sucesso) {
          applyLoginSuccess(data);
          return;
        }

        setFaceStatus('invalid');
        faceAttemptsRef.current += 1;
        if (faceAttemptsRef.current >= MAX_FACE_ATTEMPTS) {
          faceRecognitionStopped.current = true;
          setFaceStatus(null);
        }
      } catch (error) {
        if (signal.aborted || (error instanceof DOMException && error.name === 'AbortError')) {
          return;
        }
        console.error('Erro no reconhecimento facial:', error);
        faceAttemptsRef.current += 1;
        if (faceAttemptsRef.current >= MAX_FACE_ATTEMPTS) {
          faceRecognitionStopped.current = true;
          setFaceStatus(null);
        }
      }
    },
    [applyLoginSuccess],
  );

  useEffect(() => {
    if (userConfig.Login === true) return;

    const controller = new AbortController();
    let cancelled = false;
    let retryTimer: ReturnType<typeof setTimeout> | undefined;

    const waitRetry = () =>
      new Promise<void>((resolve) => {
        retryTimer = setTimeout(resolve, FACE_RETRY_DELAY_MS);
      });

    const loop = async () => {
      while (!cancelled && !faceRecognitionStopped.current && faceAttemptsRef.current < MAX_FACE_ATTEMPTS) {
        await TryFaceLogin(controller.signal);
        if (cancelled || faceRecognitionStopped.current) break;
        await waitRetry();
      }
    };

    const timeout = setTimeout(() => void loop(), 1000);

    return () => {
      cancelled = true;
      controller.abort();
      clearTimeout(timeout);
      if (retryTimer !== undefined) clearTimeout(retryTimer);
    };
  }, [userConfig.Login, TryFaceLogin]);

  const HandleLogin = useCallback(async () => {
    const currentUi = getUiMessages(resolveUiLang(ChatStore.getState().languageMode));
    try {
      const formData = new FormData();
      formData.append('username', User.name);
      formData.append('password', password);

      const blob = await captureFrame();
      if (blob) {
        formData.append('file', blob, 'webcam_snapshot.jpg');
      }

      const response = await fetch(gatewayURL('/api/login-form'), {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errorData = await parseLoginResponse(response);
        const errorMsg =
          errorData?.mensagem ||
          (typeof errorData?.detail === 'string' ? errorData.detail : '') ||
          `${currentUi.introLoginHttpErrorPrefix} (HTTP ${response.status})`;
        setLogData({ msg: errorMsg, id: Date.now(), error: true });
        return;
      }

      const data = await parseLoginResponse(response);

      if (data?.sucesso) {
        applyLoginSuccess(data);
      } else {
        setLogData({
          msg: data?.mensagem || currentUi.introInvalidCredentials,
          id: Date.now(),
          error: true,
        });
      }
    } catch (error) {
      console.error(error);
      setLogData({ msg: currentUi.introServerConnectionError, id: Date.now(), error: true });
    }
  }, [User.name, password, applyLoginSuccess, setLogData]);

  const HandleLeave = async () => {
    setLeaveIntro(true);
    await introsleep(600);
    setuserConfig({ ...userConfig, Intro: false });
  };

  const faceStatusMsg =
    faceStatus === 'starting'
      ? ui.introFaceStarting
      : faceStatus === 'unavailable'
        ? ui.introFaceUnavailable
        : faceStatus === 'invalid'
          ? ui.introFaceInvalid
          : null;

  return (
    <div className={`Intro ${LeaveIntro ? 'disappear' : 'start'}`}>
      <main>
        <video id="webcam-login" autoPlay playsInline muted style={{ display: 'none' }} />

        <div className="Intro-title">
          <h1>GIPAR</h1>
        </div>

        <MessageLog />

        {faceStatusMsg && (
          <div className="Intro-face-status" role="status" aria-live="polite">
            <i className="bi bi-webcam-fill" aria-hidden="true" />
            {faceStatusMsg}
          </div>
        )}

        {isConnected ? (
          <div className="Intro-Battery">
            <BatteryView />
          </div>
        ) : null}

        {userConfig.Login !== true ? (
          <form
            className="Intro-login"
            ref={loginRef}
            onSubmit={(e) => {
              e.preventDefault();
              void HandleLogin();
            }}
          >
            <div className="Intro-login-headerbar">
              <p>{ui.introLoginHeading}</p>
            </div>

            <div className="Intro-image" aria-hidden="true" />

            <div className="Intro-login-wrapper">
              <label className="Intro-login-label" htmlFor="intro-username">
                <span>{ui.introUsernameLabel}</span>
              </label>
              <input
                id="intro-username"
                type="text"
                autoComplete="username"
                placeholder={ui.introUsernamePlaceholder}
                value={User.name}
                onChange={(e) => setUser({ name: e.target.value })}
                className="Intro-login-bar"
              />
            </div>

            <div className="Intro-login-wrapper">
              <label className="Intro-login-label" htmlFor="intro-password">
                <span>{ui.introPasswordLabel}</span>
              </label>
              <input
                ref={passwordInputRef}
                id="intro-password"
                type="password"
                autoComplete="current-password"
                placeholder={ui.introPasswordPlaceholder}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="Intro-login-bar"
              />
            </div>

            <button type="submit" className="Intro-login-button">
              {ui.introSignInBtn}
            </button>
          </form>
        ) : (
          <>
            {userConfig.isAdmin === true ? (
              <>
                <div className="Intro-configbox">
                  <div className="Intro-configbox-headerbar">
                    <h2>
                      {ui.introWelcomePrefix} {User.name}!
                    </h2>
                  </div>

                  <div className="Intro-second-image" aria-hidden="true" />

                  <h3>
                    {ui.introInitialConfigHeading}
                    <br />
                    <br />
                  </h3>

                  <div className="Intro-configbox-textwrapper">
                    <p>
                      <span>
                        <strong>{ui.introShowBatteryLabel}</strong>
                      </span>
                    </p>

                    <button
                      type="button"
                      role="switch"
                      aria-checked={ShowBattery}
                      aria-label={ui.introShowBatteryAria}
                      className={`Intro-configbox-slider ${ShowBattery ? 'active' : ''}`}
                      onClick={() => setShowBattery(!ShowBattery)}
                    >
                      <span className={`Intro-configbox-slider-dot ${ShowBattery ? 'active' : 'inactive'}`} />
                    </button>
                  </div>

                  <span>
                    <br />
                  </span>

                  <div className="Intro-configbox-textwrapper">
                    <p>
                      <span>
                        <strong>{ui.introUserViewLabel}</strong>
                      </span>
                    </p>

                    <button
                      type="button"
                      role="switch"
                      aria-checked={!userConfig.isAdmin}
                      aria-label={ui.introUserViewAria}
                      className={`Intro-configbox-slider ${userConfig.isAdmin ? '' : 'active'}`}
                      onClick={() => {
                        setuserConfig({ ...userConfig, isAdmin: !userConfig.isAdmin });
                        setLogData({
                          msg: ui.introResearcherDisabledLog,
                          id: Date.now(),
                          error: false,
                        });
                      }}
                    >
                      <span className={`Intro-configbox-slider-dot ${userConfig.isAdmin ? 'inactive' : 'active'}`} />
                    </button>
                  </div>

                  <button type="button" className="Intro-login-button" onClick={() => void HandleLeave()}>
                    {ui.introContinueBtn}
                  </button>
                </div>

                <button
                  type="button"
                  className="Intro-backbutton"
                  aria-label={ui.introBackHomeAria}
                  onClick={() => {
                    setIsReturning(true);
                    setuserConfig({ Login: false, isAdmin: false, Intro: true });
                    setLogData({ msg: ui.introReturnedHomeLog, id: Date.now(), error: false });
                  }}
                >
                  &laquo;
                </button>
              </>
            ) : (
              <>
                <div className="Intro-configbox">
                  <div className="Intro-configbox-headerbar">
                    <h2>
                      {ui.introWelcomePrefix} {User.name}!
                    </h2>
                  </div>

                  <div className="Intro-second-image" aria-hidden="true" />

                  <h3>
                    {isConnected ? ui.introRobotConnectedHeading : ui.introConnectFirstHeading}
                    <br />
                    <br />
                  </h3>

                  <div className="Intro-configbox-textwrapper">
                    <p>
                      <span>
                        <strong>{ui.introRobotConnectionLabel}</strong>
                        {isConnected === true ? (
                          <span style={{ color: '#5ef2b6' }}>{ui.introOnline}</span>
                        ) : (
                          <span style={{ color: '#ffb4be' }}>{ui.introOffline}</span>
                        )}
                      </span>
                    </p>
                  </div>

                  <span>
                    <br />
                  </span>

                  <div className="Intro-configbox-textwrapper">
                    <p>
                      <span>
                        <strong>{ui.introBatteryStatusLabel}</strong>
                        {isConnected === true ? Battery.status : ui.introConnectRobotPrompt}
                      </span>
                    </p>
                  </div>

                  {isConnected === true ? (
                    <button type="button" className="Intro-login-button" onClick={() => void HandleLeave()}>
                      {ui.introContinueBtn}
                    </button>
                  ) : (
                    <button type="button" className="Intro-login-button" onClick={() => void ros.connect()}>
                      {ui.introConnectRobotBtn}
                    </button>
                  )}
                </div>

                <button
                  type="button"
                  className="Intro-backbutton"
                  aria-label={ui.introBackModesAria}
                  onClick={() => {
                    setIsReturning(true);
                    setuserConfig({ Login: false, isAdmin: false, Intro: true });
                    setLogData({ msg: ui.introReturnedModesLog, id: Date.now(), error: false });
                  }}
                >
                  &laquo;
                </button>
              </>
            )}
          </>
        )}
      </main>
    </div>
  );
};

export default Intro;
