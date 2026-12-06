/**
 * Mentor — WebSocket Voice Pipeline Hook.
 * Handles bidirectional messaging, sequential sentence MP3 playback,
 * emotion updates, crisis interception, and per-stage latency telemetry.
 */
import { useCallback, useEffect, useRef, useState } from 'react'

export type OrbState = 'idle' | 'listening' | 'thinking' | 'speaking' | 'crisis'

export interface EmotionUpdate {
  label: string
  confidence: number
}

export interface HelplineInfo {
  name: string
  number: string
  available?: string
}

export interface LatencyMetrics {
  stt_ms: number
  safety_ms: number
  emotion_ms: number
  llm_ttft_ms: number
  tts_first_ms: number
  e2e_first_audio_ms: number
  total_ms: number
}

export interface WsHookReturn {
  isConnected: boolean
  orbState: OrbState
  setOrbState: (state: OrbState) => void
  transcript: string
  agentText: string
  currentEmotion: EmotionUpdate | null
  personaUpdate: { voice_gender: 'female' | 'male'; female_name: string; male_name: string } | null
  latency: LatencyMetrics | null
  isCrisis: boolean
  helplines: HelplineInfo[]
  connect: (wsUrl: string) => Promise<void>
  disconnect: () => void
  sendAudioTurn: (wavBuffer: ArrayBuffer) => void
  sendTextTurn: (text: string) => void
  setLanguage: (lang: 'en' | 'hi') => void
  setPersona: (voiceGender: 'female' | 'male', chatMode: 'free_talk' | 'support') => void
  sendSessionEnd: () => void
}

export function useWebSocket(): WsHookReturn {
  const wsRef = useRef<WebSocket | null>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const audioQueueRef = useRef<ArrayBuffer[]>([])
  const isPlayingRef = useRef(false)
  const crisisRef = useRef(false)

  const [isConnected, setIsConnected] = useState(false)
  const [orbState, setOrbState] = useState<OrbState>('idle')
  const [transcript, setTranscript] = useState('')
  const [agentText, setAgentText] = useState('')
  const [currentEmotion, setCurrentEmotion] = useState<EmotionUpdate | null>(null)
  const [personaUpdate, setPersonaUpdate] = useState<{
    voice_gender: 'female' | 'male'
    female_name: string
    male_name: string
  } | null>(null)
  const [latency, setLatency] = useState<LatencyMetrics | null>(null)
  const [isCrisis, setIsCrisis] = useState(false)
  const [helplines, setHelplines] = useState<HelplineInfo[]>([])

  const getAudioContext = useCallback(async (): Promise<AudioContext> => {
    if (!audioContextRef.current || audioContextRef.current.state === 'closed') {
      audioContextRef.current = new AudioContext()
    }
    if (audioContextRef.current.state === 'suspended') {
      await audioContextRef.current.resume()
    }
    return audioContextRef.current
  }, [])

  const playNextChunk = useCallback(async () => {
    if (isPlayingRef.current || audioQueueRef.current.length === 0) return
    isPlayingRef.current = true
    setOrbState('speaking')

    const chunk = audioQueueRef.current.shift()!
    try {
      const ctx = await getAudioContext()
      const decoded = await ctx.decodeAudioData(chunk.slice(0))
      const source = ctx.createBufferSource()
      source.buffer = decoded
      source.connect(ctx.destination)
      source.onended = () => {
        isPlayingRef.current = false
        if (audioQueueRef.current.length > 0) {
          playNextChunk()
        } else if (!crisisRef.current) {
          setOrbState('idle')
        }
      }
      source.start()
    } catch {
      isPlayingRef.current = false
      if (audioQueueRef.current.length > 0) {
        playNextChunk()
      } else if (!crisisRef.current) {
        setOrbState('idle')
      }
    }
  }, [getAudioContext])

  const enqueueAudio = useCallback(
    (data: ArrayBuffer) => {
      audioQueueRef.current.push(data)
      playNextChunk()
    },
    [playNextChunk]
  )

  const handleMessage = useCallback(
    (event: MessageEvent) => {
      if (event.data instanceof ArrayBuffer || event.data instanceof Blob) {
        if (event.data instanceof ArrayBuffer) {
          enqueueAudio(event.data)
        } else {
          event.data.arrayBuffer().then(enqueueAudio)
        }
        return
      }

      try {
        const msg = JSON.parse(event.data as string)
        switch (msg.type) {
          case 'transcript':
            setTranscript(msg.payload.text ?? '')
            setAgentText('')
            setOrbState('thinking')
            break
          case 'emotion':
            setCurrentEmotion({
              label: msg.payload.label,
              confidence: msg.payload.confidence,
            })
            break
          case 'agent_chunk':
            setAgentText((prev) =>
              prev ? `${prev} ${msg.payload.text ?? ''}` : (msg.payload.text ?? '')
            )
            break
          case 'agent_text':
            setAgentText(msg.payload.text ?? '')
            break
          case 'persona_updated':
            setPersonaUpdate({
              voice_gender: msg.payload.voice_gender === 'male' ? 'male' : 'female',
              female_name: msg.payload.female_name ?? 'Maya',
              male_name: msg.payload.male_name ?? 'Aarav',
            })
            break
          case 'crisis':
            crisisRef.current = true
            setIsCrisis(true)
            setOrbState('crisis')
            setAgentText(msg.payload.text ?? '')
            setHelplines(msg.payload.helplines ?? [])
            break
          case 'latency':
            setLatency(msg.payload as LatencyMetrics)
            break
          case 'tts_done':
            if (!isPlayingRef.current && audioQueueRef.current.length === 0 && !crisisRef.current) {
              setOrbState('idle')
            }
            break
          case 'error':
            console.error('[Mentor WS] Error:', msg.payload.detail)
            setOrbState('idle')
            break
          default:
            break
        }
      } catch {
        // Ignore malformed messages
      }
    },
    [enqueueAudio]
  )

  const connect = useCallback(
    (wsUrl: string): Promise<void> => {
      return new Promise((resolve, reject) => {
        if (wsRef.current) {
          wsRef.current.close()
        }
        crisisRef.current = false
        setIsCrisis(false)
        setTranscript('')
        setAgentText('')
        setCurrentEmotion(null)

        const ws = new WebSocket(wsUrl)
        ws.binaryType = 'arraybuffer'
        ws.onopen = () => {
          setIsConnected(true)
          resolve()
        }
        ws.onmessage = handleMessage
        ws.onerror = (err) => {
          setIsConnected(false)
          reject(err)
        }
        ws.onclose = () => {
          setIsConnected(false)
          setOrbState('idle')
        }
        wsRef.current = ws
      })
    },
    [handleMessage]
  )

  const disconnect = useCallback(() => {
    wsRef.current?.close()
    wsRef.current = null
    setIsConnected(false)
    audioQueueRef.current = []
    isPlayingRef.current = false
    setOrbState('idle')
  }, [])

  const sendAudioTurn = useCallback((wavBuffer: ArrayBuffer) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      setOrbState('thinking')
      wsRef.current.send(wavBuffer)
      wsRef.current.send(JSON.stringify({ type: 'audio_end', payload: {} }))
    }
  }, [])

  const sendTextTurn = useCallback((text: string) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      setOrbState('thinking')
      wsRef.current.send(JSON.stringify({ type: 'text_input', payload: { text } }))
    }
  }, [])

  const setLanguage = useCallback((lang: 'en' | 'hi') => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'set_language', payload: { language: lang } }))
    }
  }, [])

  const setPersona = useCallback((voiceGender: 'female' | 'male', chatMode: 'free_talk' | 'support') => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(
        JSON.stringify({ type: 'set_persona', payload: { voice_gender: voiceGender, chat_mode: chatMode } })
      )
    }
  }, [])

  const sendSessionEnd = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'session_end', payload: {} }))
    }
  }, [])

  useEffect(() => () => disconnect(), [disconnect])

  return {
    isConnected,
    orbState,
    setOrbState,
    transcript,
    agentText,
    currentEmotion,
    personaUpdate,
    latency,
    isCrisis,
    helplines,
    connect,
    disconnect,
    sendAudioTurn,
    sendTextTurn,
    setLanguage,
    setPersona,
    sendSessionEnd,
  }
}
