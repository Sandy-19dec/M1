/**
 * Mentor — REST API client for session management.
 */

const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL ?? 'http://localhost:8000'
const WS_URL = process.env.NEXT_PUBLIC_WS_URL ?? 'ws://localhost:8000'

export interface SessionStartResponse {
  session_id: string
  anon_session_hash: string
  language: 'en' | 'hi'
}

export interface FeedbackRequest {
  session_id: string
  helpful: boolean
}

export async function startSession(
  language: 'en' | 'hi' = 'en',
  voice_gender: 'female' | 'male' = 'female',
  chat_mode: 'free_talk' | 'support' = 'free_talk',
  female_name = 'Maya',
  male_name = 'Aarav'
): Promise<SessionStartResponse> {
  const response = await fetch(`${BACKEND_URL}/api/session/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ language, voice_gender, chat_mode, female_name, male_name }),
  })
  if (!response.ok) {
    throw new Error(`Session start failed: ${response.status}`)
  }
  return response.json()
}

export async function endSessionApi(sessionId: string): Promise<void> {
  await fetch(`${BACKEND_URL}/api/session/end`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId }),
  })
}

export async function submitFeedback(feedback: FeedbackRequest): Promise<void> {
  await fetch(`${BACKEND_URL}/api/session/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(feedback),
  })
}

export function buildWsUrl(
  sessionId: string,
  language: 'en' | 'hi',
  voiceGender: 'female' | 'male' = 'female',
  chatMode: 'free_talk' | 'support' = 'free_talk',
  femaleName = 'Maya',
  maleName = 'Aarav'
): string {
  const qs = new URLSearchParams({
    language,
    voice_gender: voiceGender,
    chat_mode: chatMode,
    female_name: femaleName,
    male_name: maleName,
  })
  return `${WS_URL}/ws/${sessionId}?${qs.toString()}`
}
