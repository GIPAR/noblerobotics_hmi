import { useEffect, useState, useRef, useCallback } from 'react'
import { useStore } from 'zustand'
import { ROStore } from '../contexts/Store';
import { useAtomValue, useSetAtom } from 'jotai';
import { LogAtom, SpeedLimitAtom, ShowTeleopAtom } from '../contexts/Molecule';
import '../Components/Teleop.css';

export const Teleoperation = () => {
    const baseRef = useRef<HTMLDivElement>(null);
    const handleRef = useRef<HTMLDivElement>(null);
    const valueRef = useRef({ x: 0, y: 0 });
    const isDraggingRef = useRef(false);

    const baseRectRef = useRef<DOMRect | null>(null);
    const centerXRef = useRef(0);
    const centerYRef = useRef(0);
    const lastPublishRef = useRef({ linear: 0, angular: 0 });
    const publishRef = useRef({ n: 0, max: 5 });

    const [linear, setlinear] = useState(0);
    const [angular, setangular] = useState(0);
    const keysRef = useRef<Set<string>>(new Set());
    const reverseHeld = useRef(false);
    const [reversing,setReversing] = useState(false);
    const releaseReverse=()=>{
      if(reverseHeld.current){keysRef.current.clear();valueRef.current={x:0,y:0};}
      reverseHeld.current=false;setReversing(false);
    };
    const startReverse=()=>{
      keysRef.current.clear();valueRef.current={x:0,y:0};isDraggingRef.current=false;
      if(handleRef.current)handleRef.current.style.transform='translate(-50%, -50%)';
      reverseHeld.current=true;setReversing(true);
    };

    const ros = useStore(ROStore, (s) => s.ros)
    const isConnected = useStore(ROStore, (s) => s.isConnected)
    const MaxSpeed = useAtomValue(SpeedLimitAtom)
    const setLogData = useSetAtom(LogAtom)
    const setStartTeleop = useSetAtom(ShowTeleopAtom)


    const handlePointerDown = useCallback((e: React.PointerEvent) => {
      const handleEl = handleRef.current;
      if (!baseRef.current || !handleEl) return;

      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);

      const rect = baseRef.current.getBoundingClientRect();
      baseRectRef.current = rect;
      centerXRef.current = rect.left + (rect.width / 2);
      centerYRef.current = rect.top + (rect.height / 2);
      
      isDraggingRef.current = true;

      //Instant Move after Clicking
      let deltaX = e.clientX - centerXRef.current;
      let deltaY = e.clientY - centerYRef.current;

      const maxRadius = (baseRectRef.current?.width ?? 150) / 2;
      const distance = Math.hypot(deltaX, deltaY);
      const clampRatio = 1 / maxRadius;

      if (distance > maxRadius) {
        const scale = maxRadius / distance;
        deltaX *= scale;
        deltaY *= scale;
      }

      handleEl.style.transform = `translate(calc(-50% + ${deltaX}px), calc(-50% + ${deltaY}px))`;

      valueRef.current = { x: Math.round(((deltaX * clampRatio) + Number.EPSILON) * 100) / 100, y: -Math.round(((deltaY * clampRatio) + Number.EPSILON) * 100) / 100 };
    }, []);


    const handlePointerMove = useCallback((e: React.PointerEvent) => {
      const handleEl = handleRef.current;
      if (!isDraggingRef.current || !baseRef.current || !handleEl) return;
      
      let deltaX = e.clientX - centerXRef.current;
      let deltaY = e.clientY - centerYRef.current;

      const maxRadius = (baseRectRef.current?.width ?? 150) / 2;
      const distance = Math.hypot(deltaX, deltaY);
      const clampRatio = 1 / maxRadius;

      if (distance > maxRadius) {
        const scale = maxRadius / distance;
        deltaX *= scale;
        deltaY *= scale;
      }

      handleEl.style.transform = `translate(calc(-50% + ${deltaX}px), calc(-50% + ${deltaY}px))`;

      valueRef.current = { x: Math.round(((deltaX * clampRatio) + Number.EPSILON) * 100) / 100, y: -Math.round(((deltaY * clampRatio) + Number.EPSILON) * 100) / 100 };
    }, []);


    const handlePointerUp = useCallback((e: React.PointerEvent) => {
      const handleEl = handleRef.current;
      if (!isDraggingRef.current || !handleEl) return;
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch { /* Verificar se é realmente seguro ignorar esta parte */ }
      
      isDraggingRef.current = false;

      handleEl.style.transform = 'translate(-50%, -50%)';
      valueRef.current = { x: 0, y: 0 };
    }, []);

    // useEffect(() => {
    //   if(isConnected == false){
    //     setStartTeleop(false);
    //     return;
    //   }
      

    //   if( ros.advertise('/noblenara/alfa/cmd_vel', 'geometry_msgs/Twist', 'best_effort', 'volatile', 1) === false){
    //     setLogData({msg: "Impossível de manejar o tópico!", id: Date.now(), error: true});
    //     setStartTeleop(false);
    //     return;
    //    }

    //   return () => {
    //     ros.unadvertise('/noblenara/alfa/cmd_vel')
    //   };
    // }, [])

    useEffect(() => {
      if(isConnected == false){
        setLogData({msg: "Não há conexão com o ROS!", id: Date.now(), error: true});
        setStartTeleop(false);
        return;
      }

      const HandleKeyDown = (e: KeyboardEvent) => {
        if (e.defaultPrevented || e.ctrlKey || e.altKey || e.metaKey) return;
        const key = e.key.toLowerCase();
        if (key === ' ') {
          if (
            e.target instanceof HTMLElement &&
            (e.target.isContentEditable ||
              e.target.closest('button,a,[role="button"],input,textarea,select,[contenteditable]'))
          ) {
            return;
          }
          e.preventDefault();
          if (e.repeat) return;
          releaseReverse();
          keysRef.current.clear();
          valueRef.current = { x: 0, y: 0 };
          isDraggingRef.current = false;
          if (handleRef.current) {
            handleRef.current.style.transform = 'translate(-50%, -50%)';
          }
          void ros.stopRobot();
          return;
        }
        if (
          e.target instanceof HTMLElement &&
          (e.target.isContentEditable ||
            e.target.closest('input,textarea,select,[contenteditable]'))
        ) {
          return;
        }
        if (['w', 'a', 's', 'd'].includes(key)) {
          e.preventDefault();
          keysRef.current.add(key);
        }
      };
      const clearInput = () => {
        const wasMoving =
          reverseHeld.current ||
          keysRef.current.size > 0 ||
          isDraggingRef.current ||
          valueRef.current.x !== 0 ||
          valueRef.current.y !== 0;
        releaseReverse();
        keysRef.current.clear();
        valueRef.current = { x: 0, y: 0 };
        isDraggingRef.current = false;
        if (handleRef.current) {
          handleRef.current.style.transform = 'translate(-50%, -50%)';
        }
        if (wasMoving) void ros.stopRobot();
      };
      const visibility=()=>{if(document.hidden)clearInput();};
      window.addEventListener('blur',clearInput);document.addEventListener('visibilitychange',visibility);
      const HandleKeyUp = (e: KeyboardEvent) => keysRef.current.delete(e.key.toLowerCase());

      window.addEventListener('keydown', HandleKeyDown);
      window.addEventListener('keyup', HandleKeyUp);

      const PeriodicPublisher = setInterval(() => {
        const velocity = { linear: 0, angular: 0};
        const keys = keysRef.current;

        if(reverseHeld.current){velocity.linear=-.08;}
        else if(valueRef.current.x !== 0 || valueRef.current.y !== 0){
          velocity.linear = valueRef.current.y * MaxSpeed.linear;
          velocity.angular = -valueRef.current.x * MaxSpeed.angular;
        }
        else{
          if(keys.has('w')){velocity.linear = MaxSpeed.linear}
          if(keys.has('a')){velocity.angular = MaxSpeed.angular}
          if(keys.has('s')){velocity.linear = -MaxSpeed.linear}
          if(keys.has('d')){velocity.angular = -MaxSpeed.angular}
        }

        if(velocity.linear === 0 && velocity.angular === 0){
          publishRef.current.n = publishRef.current.n + 1; 
        }
        else{
          publishRef.current.n = 0;
        }

        if(publishRef.current.n < publishRef.current.max){
          ros.publishVelocity(velocity.linear, velocity.angular);
          lastPublishRef.current = {linear: velocity.linear, angular: velocity.angular};
        }

        setlinear(prev => (prev !== velocity.linear ? velocity.linear : prev));
        setangular(prev => (prev !== velocity.angular ? velocity.angular : prev));
      }, 100);

      return () => {
        window.removeEventListener('blur',clearInput);document.removeEventListener('visibilitychange',visibility);
        window.removeEventListener('keydown', HandleKeyDown);
        window.removeEventListener('keyup', HandleKeyUp);
        clearInput();
        clearInterval(PeriodicPublisher);
      };
    },[isConnected, setLogData, MaxSpeed, ros, setStartTeleop]);


    return (
      <div className='Teleop'>
        <div className='Control'>
          <div className='Control-info'> L: {linear.toFixed(2)} | A: {angular.toFixed(2)} </div>
          <div className='Control-tutorial'> Use 'w, a, s, d' para mover </div>
          <div className='Control-tutorial'> Pressione 'Espaço' para parar </div>
          <button className="reverse-hold" aria-pressed={reversing}
            title="Ré reta a 0,08 m/s, somente se os sensores confirmarem espaço. Solte para parar."
            onPointerDown={e=>{e.preventDefault();e.currentTarget.setPointerCapture(e.pointerId);startReverse();}}
            onPointerUp={releaseReverse} onPointerCancel={releaseReverse} onLostPointerCapture={releaseReverse}
            onKeyDown={e=>{if(e.key==='Enter'&&!e.repeat){e.preventDefault();e.stopPropagation();startReverse();}}}
            onKeyUp={e=>{if(e.key==='Enter'){e.preventDefault();releaseReverse();}}} onBlur={releaseReverse}>
            {reversing?'Recuando devagar…':'Recuar devagar — segure'}
          </button>
        </div>

        <div
          className={`Joystick-base`}
          ref={baseRef}
          role="application"
          aria-label="Joystick virtual de teleoperação"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onLostPointerCapture={handlePointerUp}
        >

          <div className="Joystick-handle" ref={handleRef}/>
        
        </div>

      </div>
    )
}
