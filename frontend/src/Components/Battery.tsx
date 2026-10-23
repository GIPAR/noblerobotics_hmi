import { useEffect } from 'react';
import { useStore } from 'zustand';
import { useAtom, useSetAtom } from 'jotai';
import { ROStore } from '../contexts/Store';
import { BatteryAtom, LogAtom } from '../contexts/Molecule';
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

    useEffect(() => {
        // A new connection/profile must not display readings from another robot.
        setBattery({voltage: null, percentage: null, status: 'Sem dados'});
        setExpanded(false);
        if (!isConnected || !topic) return;
        let active = true;
        const subscription = ros.subscribe(topic, 'sensor_msgs/msg/BatteryState', message => {
            if (!active) return;
            const sample = message as BatteryMessage;
            const percentage = Number.isFinite(sample.percentage) && sample.percentage >= 0 && sample.percentage <= 1
                ? Math.round(sample.percentage * 100) : null;
            const voltage = Number.isFinite(sample.voltage) && sample.voltage > 0 ? sample.voltage : null;
            const status = sample.power_supply_status === 1 ? 'Carregando' : percentage === null ? 'Sem dados'
                : percentage >= 70 ? 'Carregada' : percentage >= 30 ? 'Boa' : percentage >= 15 ? 'Fraca' : 'Depletada';
            setBattery({percentage, voltage, status});
        });
        return () => { active = false; subscription.unsubscribe(); };
    }, [isConnected, topic, ros, setBattery, setExpanded]);

    useEffect(() => {
        if (!isConnected) return;
        if (battery.status === 'Fraca') setLog({msg: 'Bateria fraca, carregamento necessário!', id: Date.now(), error: true});
        if (battery.status === 'Depletada') setLog({msg: 'Bateria em estado crítico, carregue imediatamente!', id: Date.now(), error: true});
    }, [isConnected, battery.status, setLog]);

    const warning = isConnected && (battery.status === 'Fraca' || battery.status === 'Depletada');
    const value = !isConnected ? 'Sem conexão' : battery.percentage === null ? battery.status : `${battery.percentage}%`;
    return (
        <section className={`Battery${warning ? ' Battery-warning' : ''}`} aria-label="Bateria do robô">
            <button className="Battery-summary" type="button" aria-expanded={expanded}
                onClick={() => setExpanded(value => !value)}>
                <svg className="Battery-symbol" viewBox="0 0 28 20" fill="none" aria-hidden="true">
                    <rect x="1" y="3" width="22" height="14" rx="2" stroke="currentColor" strokeWidth="1.6"/>
                    <path d="M26 7v6" stroke="currentColor" strokeWidth="2" strokeLinecap="round"/>
                    {isConnected && battery.percentage !== null && <rect x="4" y="6" width={16 * battery.percentage / 100} height="8" rx="1" fill="currentColor"/>}
                </svg>
                <span className="Battery-label">Bateria</span>
                <span className="Battery-value">{value}</span>
                <svg className={`Battery-chevron${expanded ? ' expanded' : ''}`} viewBox="0 0 20 20" fill="none" aria-hidden="true">
                    <path d="m5 8 5 5 5-5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"/>
                </svg>
            </button>
            {expanded && <div className="Battery-details">
                <p>{!isConnected ? 'Conecte o robô para receber a leitura da bateria.' : battery.percentage === null && battery.voltage === null
                    ? 'Aguardando a leitura da bateria.' : battery.status}</p>
                {isConnected && (battery.percentage !== null || battery.voltage !== null) && <dl>
                    <div><dt>Tensão</dt><dd>{battery.voltage === null ? 'Não informada' : `${battery.voltage.toFixed(2)} V`}</dd></div>
                    <div><dt>Carga</dt><dd>{battery.percentage === null ? 'Não informada' : `${battery.percentage}%`}</dd></div>
                </dl>}
            </div>}
        </section>
    );
};
