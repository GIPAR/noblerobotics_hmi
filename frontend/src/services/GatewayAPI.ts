export const gatewayURL = (path: string) => `${import.meta.env.VITE_GATEWAY_URL || ''}${path}`;
export async function gateway<T = Record<string, unknown>>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(gatewayURL(path), {method: body === undefined ? 'GET' : 'POST',
    headers: body === undefined ? undefined : {'Content-Type': 'application/json'},
    body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(path.includes('chat') ? 180000 : 10000)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || data.message || `Gateway: HTTP ${response.status}`);
  return data as T;
}
export type Telemetry = {x: number; y: number; yaw: number; laser: {front:number;left:number;right:number}; stop_latched?:boolean;motion_epoch?:number};
