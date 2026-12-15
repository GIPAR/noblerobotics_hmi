import { useStore } from 'zustand';

import { ROStore } from '../contexts/Store';
import './Rosapi.css';

export const RosapiMenu = () => {
  const ros = useStore(ROStore, (s) => s.ros);
  const Data = useStore(ROStore, (s) => s.rosapiData);

  return (
    <div className="rosapi">
      <div className="rosapi-options" role="group" aria-label="Consultas ROS 2">
        <button
          type="button"
          className="rosapi-options-button"
          onClick={() => void ros.callrosapi('topics')}
        >
          Tópicos
        </button>
        <button
          type="button"
          className="rosapi-options-button"
          onClick={() => void ros.callrosapi('services')}
        >
          Serviços
        </button>
        <button
          type="button"
          className="rosapi-options-button"
          onClick={() => void ros.callrosapi('nodes')}
        >
          Nós
        </button>
      </div>

      <div className="rosapi-data">
        {Object.entries(Data).map(([key, content]) => (
          <div key={key} style={{ marginBottom: '1rem' }}>
            <strong style={{ display: 'block', borderBottom: '1px solid var(--gipar-border, #a4ddc6)' }}>
              {key.toUpperCase()}
            </strong>

            {Array.isArray(content) ? (
              content.map((item, index) => (
                <div key={`${key}-${index}`} style={{ marginBottom: '0.5rem' }}>
                  {String(item)}
                </div>
              ))
            ) : (
              <div>{String(content)}</div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
};
