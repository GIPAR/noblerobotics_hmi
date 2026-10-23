import { gateway } from './GatewayAPI';
export async function askAssistant(prompt: string): Promise<string> {
  try {return (await gateway<{reply:string}>('/api/chat',{message:prompt})).reply;}
  catch(error){return error instanceof Error?error.message:'Não foi possível consultar a NARA.';}
}
