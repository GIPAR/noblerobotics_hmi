import { useState, useEffect } from 'react';
import './Configuration.css';

import { useStore } from 'zustand';
import { GlobalStore, ROStore } from '../contexts/Store';
import { useAtom, useSetAtom } from 'jotai';
import {
  LogAtom,
  ShowMenuAtom,
  ShowTeleopAtom,
  ShowRosapiAtom,
  ThemeAtom,
  ShowMapAtom,
  ShowBatteryAtom,
} from '../contexts/Molecule';
import { useUiLanguage } from '../i18n/messages';

export const ConfigurationMenu = ({
  onManual,
  onStop,
  onOpenArchitecture,
}: {
  onManual: () => void;
  onStop?: () => void;
  onOpenArchitecture?: () => void;
}) => {
  const [ConfigOption, setConfigOption] = useState(1);

  const ros = useStore(ROStore, (s) => s.ros);
  const isConnected = useStore(ROStore, (s) => s.isConnected);
  const userConfig = useStore(GlobalStore, (s) => s.userConfig);
  const robot = useStore(ROStore, (state) => state.selectedRobot);
  const logout = useStore(GlobalStore, (state) => state.logout);
  const [ShowMenu, setShowMenu] = useAtom(ShowMenuAtom);
  const [ShowRosapi, setShowRosapi] = useAtom(ShowRosapiAtom);
  const [StartTeleop] = useAtom(ShowTeleopAtom);
  const [Theme, setTheme] = useAtom(ThemeAtom);
  const [ShowMap, setShowMap] = useAtom(ShowMapAtom);
  const [ShowBattery, setShowBattery] = useAtom(ShowBatteryAtom);
  const setLogData = useSetAtom(LogAtom);
  const { messages: ui } = useUiLanguage();

  useEffect(() => {
    if (isConnected === false) {
      setShowRosapi(false);
    }
  }, [isConnected, setShowRosapi]);

  return (
    <div className="Configuration">
      <button
        type="button"
        aria-label={ui.configToggleAria}
        aria-expanded={ShowMenu}
        className={`configuration-button ${ShowMenu ? 'enabled' : 'disabled'}`}
        onClick={() => setShowMenu(!ShowMenu)}
      >
        {'<'}
      </button>

      <div
        inert={!ShowMenu}
        className={`configuration-panel ${ShowMenu ? 'show' : 'hide'} ${Theme === 'light' ? 'light' : 'dark'}`}
      >
        <div className="configuration-options" role="tablist" aria-label={ui.configTabsAria}>
          <button
            type="button"
            role="tab"
            aria-selected={ConfigOption === 1}
            className={`configuration-options-button${ConfigOption === 1 ? ' active' : ''}`}
            onClick={() => setConfigOption(1)}
          >
            {ui.configTabMain}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={ConfigOption === 2}
            className={`configuration-options-button${ConfigOption === 2 ? ' active' : ''}`}
            onClick={() => setConfigOption(2)}
          >
            {ui.configTabTools}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={ConfigOption === 3}
            className={`configuration-options-button${ConfigOption === 3 ? ' active' : ''}`}
            onClick={() => setConfigOption(3)}
          >
            {ui.configTabAppearance}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={ConfigOption === 4}
            className={`configuration-options-button${ConfigOption === 4 ? ' active' : ''}`}
            onClick={() => setConfigOption(4)}
          >
            {ui.configTabAdvanced}
          </button>
        </div>

        {ConfigOption === 1 ? (
          <>
            <div className="configuration-header">
              <h1>{ui.configConnectionHeading}</h1>
            </div>

            <div className="configuration-box">
              <button
                type="button"
                aria-label={ui.configConnectRosAria}
                className={`configuration-box-button ${isConnected ? 'active' : ''}`}
                onClick={() => void ros.connect()}
              />
              <div className="configuration-box-text">
                {isConnected ? ui.configRosConnected : ui.configConnectRos}
              </div>
            </div>

            <div className="configuration-box">
              <button
                type="button"
                aria-label={ui.configDisconnectRosAria}
                className="configuration-box-button"
                onClick={ros.disconnect}
              />
              <div className="configuration-box-text">{ui.configDisconnect}</div>
            </div>

            <div className="configuration-box">
              <button
                type="button"
                aria-label={ui.configLogoutAria}
                className="configuration-box-button"
                onClick={() => {
                  logout();
                  setShowMenu(false);
                  setShowRosapi(false);
                  setLogData({ msg: ui.configReturnedHomeLog, id: Date.now(), error: false });
                }}
              />
              <div className="configuration-box-text">{ui.configLogout}</div>
            </div>

            <div className="configuration-header">
              <h1>{ui.configRobotHeading}</h1>
            </div>

            <div className="configuration-box">
              <button
                type="button"
                role="switch"
                aria-checked={StartTeleop}
                aria-label={ui.configToggleWasdAria}
                className={`configuration-box-button ${StartTeleop ? 'active' : ''}`}
                onClick={onManual}
              />
              <div className="configuration-box-text">
                {StartTeleop ? ui.configDisableKeyboard : ui.configEnableKeyboard}
              </div>
            </div>

            <div className="configuration-box">
              <button
                type="button"
                aria-label={ui.configSendStopAria}
                className="configuration-box-button"
                onClick={() => {
                  if (onStop) onStop();
                  else void ros.stopRobot().catch(() => {});
                }}
              />
              <div className="configuration-box-text">{ui.configStopRobot}</div>
            </div>
          </>
        ) : null}

        {ConfigOption === 2 ? (
          <>
            <div className="configuration-header">
              <h1>{ui.configGeneralToolsHeading}</h1>
            </div>

            <div className="configuration-box">
              <button
                type="button"
                role="switch"
                aria-checked={ShowBattery}
                aria-label={ui.configToggleBatteryAria}
                className={`configuration-box-button ${ShowBattery ? 'active' : ''}`}
                onClick={() => setShowBattery(!ShowBattery)}
              />
              <div className="configuration-box-text">
                {ShowBattery ? ui.configHideBattery : ui.configShowBattery}
              </div>
            </div>

            <div className="configuration-header">
              <h1>{ui.configRosToolsHeading}</h1>
            </div>

            {userConfig.isAdmin === true ? (
              <>
                <div className="configuration-box">
                  <button
                    type="button"
                    role="switch"
                    aria-checked={ShowMap}
                    aria-label={ui.configToggleSlamAria}
                    className={`configuration-box-button ${ShowMap ? 'active' : ''}`}
                    onClick={() => {
                      if (isConnected === false && ShowMap === false) {
                        setLogData({
                          msg: ui.configConnectRosFirst,
                          id: Date.now(),
                          error: true,
                        });
                      } else {
                        setShowMap(!ShowMap);
                      }
                    }}
                  />
                  <div className="configuration-box-text">
                    {ShowMap ? ui.configDisableSlam : ui.configEnableSlam}
                  </div>
                </div>

                <div className="configuration-box">
                  <button
                    type="button"
                    role="switch"
                    aria-checked={ShowRosapi}
                    aria-label={ui.configToggleRosMenuAria}
                    className={`configuration-box-button ${ShowRosapi ? 'active' : ''}`}
                    onClick={() => {
                      if (isConnected === false) {
                        setLogData({
                          msg: ui.configConnectRosFirst,
                          id: Date.now(),
                          error: true,
                        });
                      } else {
                        setShowRosapi(!ShowRosapi);
                      }
                    }}
                  />
                  <div className="configuration-box-text">
                    {ShowRosapi ? ui.configDisableRosMenu : ui.configEnableRosMenu}
                  </div>
                </div>
              </>
            ) : null}
          </>
        ) : null}

        {ConfigOption === 3 ? (
          <>
            <div className="configuration-header">
              <h1>{ui.configCustomizationHeading}</h1>
            </div>

            <div className="configuration-box">
              <button
                type="button"
                role="switch"
                aria-checked={Theme === 'dark'}
                aria-label={ui.configToggleThemeAria}
                className={`configuration-box-button ${Theme === 'dark' ? 'active' : ''}`}
                onClick={() => setTheme(Theme === 'light' ? 'dark' : 'light')}
              />
              <div className="configuration-box-text">
                {Theme === 'light' ? ui.configEnableDarkTheme : ui.configEnableLightTheme}
              </div>
            </div>
          </>
        ) : null}

        {ConfigOption === 4 ? (
          <section className="configuration-advanced">
            <h2>{ui.configSelectedProfileHeading}</h2>
            <p>
              <strong>{robot?.name}</strong>
            </p>
            <p>
              {robot?.transport} · {robot?.namespace}
            </p>
            <dl>
              {Object.entries(robot?.topics || {}).map(([key, value]) => (
                <div key={key}>
                  <dt>{key}</dt>
                  <dd>{value || ui.configNotConfigured}</dd>
                </div>
              ))}
            </dl>
            <p>{ui.configEditHint}</p>
            {onOpenArchitecture && (
              <button
                type="button"
                className="configuration-arch-link"
                onClick={() => {
                  setShowMenu(false);
                  onOpenArchitecture();
                }}
              >
                {ui.configOpenArchitecture}
              </button>
            )}
          </section>
        ) : null}
      </div>
    </div>
  );
};
