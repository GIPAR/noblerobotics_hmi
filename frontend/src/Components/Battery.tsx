import { useEffect } from 'react';
import { useStore } from 'zustand';
import { useAtom, useSetAtom } from 'jotai';
import { ChatStore, ROStore } from '../contexts/Store';
import { BatteryAtom, LogAtom } from '../contexts/Molecule';
import {
    BATTERY_STATUS_CANONICAL,
    formatBatteryStatus,
    getUiMessages,
    resolveBatteryStatusKey,
    resolveUiLang,
    useUiLanguage,
} from '../i18n/messages';
import './Battery.css';

type BatteryMessage = {
    voltage: number;
    percentage: number;
    power_supply_status: number;
};

export const BatteryView = () => {
    const isConnected = useStore(ROStore, s => s.isConnected);
    const ros = useStore(ROStore, s => s.ros);
    const battery = useStore(ROStore, s => s.batteryData);
    const topic = useStore(ROStore, s => s.robotData.topic_battery);
    const setBattery = useStore(ROStore, s => s.setbatteryData);
    const setLog = useSetAtom(LogAtom);
    const [expanded, setExpanded] = useAtom(BatteryAtom);
    const { lang, messages: ui } = useUiLanguage();

    useEffect(() => {
        // A new connection/profile must not display readings from another robot.
        setBattery({voltage: null, percentage: null, status: BATTERY_STATUS_CANONICAL.no_data});
        setExpanded(false);
        if (!isConnected || !topic) return;
        let active = true;
        const subscription = ros.subscribe(topic, 'sensor_msgs/msg/BatteryState', message => {
            if (!active) return;
            const sample = message as BatteryMessage;
            const percentage = Number.isFinite(sample.percentage) && sample.percentage >= 0 && sample.percentage <= 1
                ? Math.round(sample.percentage * 100) : null;
            const voltage = Number.isFinite(sample.voltage) && sample.voltage > 0 ? sample.voltage : null;
            const status = BATTERY_STATUS_CANONICAL[
                sample.power_supply_status === 1 ? 'charging' : resolveBatteryStatusKey(null, percentage)
            ];
            setBattery({percentage, voltage, status});
        });
        return () => { active = false; subscription.unsubscribe(); };
    }, [isConnected, topic, ros, setBattery, setExpanded]);

    const statusKey = resolveBatteryStatusKey(battery.status, battery.percentage);

    useEffect(() => {
        if (!isConnected) return;
        // Resolve the language at alert time so the log follows the active UI language.
        const alertUi = getUiMessages(resolveUiLang(ChatStore.getState().languageMode));
        if (statusKey === 'low') setLog({msg: alertUi.batteryLowAlert, id: Date.now(), error: true});
        if (statusKey === 'critical') setLog({msg: alertUi.batteryCriticalAlert, id: Date.now(), error: true});
    }, [isConnected, statusKey, setLog]);

    const hasReading = battery.percentage !== null || battery.voltage !== null;
    const statusLabel = formatBatteryStatus(battery.status, battery.percentage, lang);
    const warning = isConnected && hasReading && (statusKey === 'low' || statusKey === 'critical');
    const value = !isConnected
        ? ui.batteryDisconnected
        : battery.percentage === null
            ? (hasReading ? statusLabel : ui.batteryNoData)
            : `${battery.percentage}%`;
    return (
        <section className={`Battery${warning ? ' Battery-warning' : ''}`} aria-label={ui.batteryRegionAria}>
            <button className="Battery-summary" type="button" aria-expanded={expanded}
                onClick={() => setExpanded(value => !value)}>
                <svg className="Battery-symbol" viewBox="0 0 28 20" fill="none" aria-hidden="true">
                    <rect x="1" y="3" width="22" height="14" rx="2" stroke="currentColor" strokeWidth="1.6"/>
                    <path d="M26 7v6" stroke="currentColor" strokeWidth="2" strokeLinecap="round"/>
                    {isConnected && battery.percentage !== null && <rect x="4" y="6" width={16 * battery.percentage / 100} height="8" rx="1" fill="currentColor"/>}
                </svg>
                <span className="Battery-label">{ui.batteryLabel}</span>
                <span className="Battery-value">{value}</span>
                <svg className={`Battery-chevron${expanded ? ' expanded' : ''}`} viewBox="0 0 20 20" fill="none" aria-hidden="true">
                    <path d="m5 8 5 5 5-5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"/>
                </svg>
            </button>
            {expanded && <div className="Battery-details">
                <p>{!isConnected ? ui.batteryConnectHint : !hasReading ? ui.batteryWaiting : statusLabel}</p>
                {isConnected && hasReading && <dl>
                    <div><dt>{ui.batteryVoltage}</dt><dd>{battery.voltage === null ? ui.batteryNotReported : `${battery.voltage.toFixed(2)} V`}</dd></div>
                    <div><dt>{ui.batteryCharge}</dt><dd>{battery.percentage === null ? ui.batteryNotReported : `${battery.percentage}%`}</dd></div>
                </dl>}
            </div>}
        </section>
    );
};
