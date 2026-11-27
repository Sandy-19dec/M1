/**
 * Mentor — Main Bilingual Voice-Orb Companion Page.
 */
'use client'
import { useState, useCallback, useEffect, FormEvent } from 'react'
import { motion } from 'framer-motion'
import { ShieldCheck, Send, PhoneOff } from 'lucide-react'
import { VoiceOrb } from '@/components/VoiceOrb'
import { TranscriptBubble } from '@/components/TranscriptBubble'
import { CrisisModal } from '@/components/CrisisModal'
import { FeedbackPrompt } from '@/components/FeedbackPrompt'
import { useWebSocket } from '@/hooks/useWebSocket'
import { useAudioCapture, VoiceCaptureMode } from '@/hooks/useAudioCapture'
import { startSession, endSessionApi, submitFeedback, buildWsUrl } from '@/lib/api'

type Language = 'en' | 'hi'

export default function MentorPage() {
  const [language, setLanguage] = useState<Language>('en')
  const [voiceMode, setVoiceMode] = useState<VoiceCaptureMode>('tap')
  const [sessionId, setSessionId] = useState<string | null>(null)
  const [showFeedback, setShowFeedback] = useState(false)
  const [crisisModalOpen, setCrisisModalOpen] = useState(false)
  const [textDraft, setTextDraft] = useState('')

  const ws = useWebSocket()
  const audio = useAudioCapture()

  useEffect(() => {
    if (ws.isCrisis) setCrisisModalOpen(true)
  }, [ws.isCrisis])

  // Auto-arm VAD listening after agent finishes speaking when in Hands-Free mode
  useEffect(() => {
    if (
      voiceMode === 'vad' &&
      ws.isConnected &&
      ws.orbState === 'idle' &&
      !audio.isRecording &&
      !ws.isCrisis
    ) {
      ws.setOrbState('listening')
      audio.startTurn('vad', (wav) => ws.sendAudioTurn(wav))
    }
  }, [voiceMode, ws, audio])

  const ensureSessionConnected = useCallback(async (): Promise<string> => {
    if (sessionId && ws.isConnected) return sessionId
    setShowFeedback(false)
    const session = await startSession(language)
    setSessionId(session.session_id)
    await ws.connect(buildWsUrl(session.session_id, language))
    return session.session_id
  }, [sessionId, language, ws])

  const handleOrbClick = useCallback(async () => {
    try {
      await ensureSessionConnected()
      if (audio.isRecording) {
        audio.finishTurn()
      } else {
        ws.setOrbState('listening')
        await audio.startTurn(voiceMode, (wav) => ws.sendAudioTurn(wav))
      }
    } catch (err) {
      console.error('Failed to start voice turn:', err)
    }
  }, [ensureSessionConnected, audio, ws, voiceMode])

  const handleEndSession = useCallback(async () => {
    audio.stopAll()
    ws.sendSessionEnd()
    ws.disconnect()
    if (sessionId) {
      await endSessionApi(sessionId)
    }
    setShowFeedback(true)
  }, [audio, ws, sessionId])

  const handleTextSubmit = useCallback(
    async (e: FormEvent) => {
      e.preventDefault()
      const clean = textDraft.trim()
      if (!clean) return
      setTextDraft('')
      await ensureSessionConnected()
      ws.sendTextTurn(clean)
    },
    [textDraft, ensureSessionConnected, ws]
  )

  const handleLanguageChange = useCallback(
    (lang: Language) => {
      setLanguage(lang)
      if (ws.isConnected) {
        ws.setLanguage(lang)
      }
    },
    [ws]
  )

  const handleFeedback = useCallback(
    async (helpful: boolean | null) => {
      setShowFeedback(false)
      if (sessionId && helpful !== null) {
        await submitFeedback({ session_id: sessionId, helpful })
      }
      setSessionId(null)
    },
    [sessionId]
  )

  const displayOrbState = audio.isRecording ? 'listening' : ws.orbState

  return (
    <main className="relative flex flex-col items-center justify-between min-h-screen py-6 px-4 overflow-y-auto">
      <div
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            'radial-gradient(ellipse 60% 50% at 50% 50%, rgba(124,106,247,0.09) 0%, transparent 70%)',
        }}
      />

      {/* Top Navigation & Privacy Controls */}
      <header className="relative z-10 w-full max-w-4xl flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold text-mentor-text tracking-tight">Mentor</h1>
          <p className="text-mentor-muted text-xs">Bilingual Emotion-Aware Voice Companion</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs text-emerald-400 bg-emerald-500/10 border border-emerald-500/25 px-3 py-1.5 rounded-full">
            <ShieldCheck size={14} /> Zero-Knowledge Ephemeral Mode
          </span>

          <div className="flex items-center gap-1 bg-mentor-surface border border-mentor-border rounded-xl p-1">
            {(['en', 'hi'] as Language[]).map((lang) => (
              <button
                key={lang}
                onClick={() => handleLanguageChange(lang)}
                className={`px-3 py-1 rounded-lg text-xs font-medium transition-all ${
                  language === lang
                    ? 'bg-mentor-accent text-white'
                    : 'text-mentor-muted hover:text-mentor-text'
                }`}
              >
                {lang === 'en' ? 'English' : 'Hindi / Hinglish'}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 bg-mentor-surface border border-mentor-border rounded-xl p-1">
            {(['tap', 'vad'] as VoiceCaptureMode[]).map((mode) => (
              <button
                key={mode}
                onClick={() => setVoiceMode(mode)}
                className={`px-3 py-1 rounded-lg text-xs font-medium transition-all ${
                  voiceMode === mode
                    ? 'bg-mentor-accent text-white'
                    : 'text-mentor-muted hover:text-mentor-text'
                }`}
              >
                {mode === 'tap' ? 'Tap Turn' : 'Hands-Free VAD'}
              </button>
            ))}
          </div>
        </div>
      </header>

      {/* Center Stage */}
      <section className="relative z-10 flex flex-col items-center gap-7 w-full max-w-xl my-auto py-6">
        <VoiceOrb
          state={displayOrbState}
          volume={audio.volume}
          onClick={handleOrbClick}
          disabled={audio.hasPermission === false}
        />

        {audio.hasPermission === false && (
          <p className="text-red-400 text-xs text-center">
            Microphone access denied — you can still type below or enable mic permissions.
          </p>
        )}

        <TranscriptBubble
          userText={ws.transcript}
          agentText={ws.agentText}
          emotionLabel={ws.currentEmotion?.label}
          emotionConfidence={ws.currentEmotion?.confidence}
        />

        {ws.latency && (
          <div className="flex flex-wrap justify-center gap-3 text-[11px] text-mentor-muted bg-mentor-surface border border-mentor-border px-4 py-1.5 rounded-full">
            <span>STT: {Math.round(ws.latency.stt_ms)}ms</span>
            <span>Safety: {ws.latency.safety_ms.toFixed(1)}ms</span>
            <span>Emotion: {ws.latency.emotion_ms.toFixed(1)}ms</span>
            <span>LLM TTFT: {Math.round(ws.latency.llm_ttft_ms)}ms</span>
            <span className="text-mentor-text font-medium">
              First Audio: {Math.round(ws.latency.e2e_first_audio_ms)}ms
            </span>
          </div>
        )}

        <FeedbackPrompt isVisible={showFeedback} onFeedback={handleFeedback} />

        {/* Text fallback / quick demo input */}
        <form onSubmit={handleTextSubmit} className="w-full flex items-center gap-2">
          <input
            type="text"
            value={textDraft}
            onChange={(e) => setTextDraft(e.target.value)}
            placeholder="Or type here in English, Hindi, or Hinglish…"
            className="flex-1 bg-mentor-surface border border-mentor-border rounded-xl px-4 py-2.5 text-sm text-mentor-text placeholder:text-mentor-muted focus:outline-none focus:border-mentor-accent"
          />
          <button
            type="submit"
            className="bg-mentor-accent hover:bg-mentor-accent/90 text-white p-2.5 rounded-xl transition-colors"
            aria-label="Send message"
          >
            <Send size={16} />
          </button>
          {ws.isConnected && (
            <button
              type="button"
              onClick={handleEndSession}
              className="bg-mentor-surface border border-mentor-border hover:border-red-500/50 text-mentor-muted hover:text-red-400 p-2.5 rounded-xl transition-colors"
              aria-label="End session"
              title="End & wipe session"
            >
              <PhoneOff size={16} />
            </button>
          )}
        </form>
      </section>

      <CrisisModal
        isOpen={crisisModalOpen}
        helplines={ws.helplines}
        onClose={() => setCrisisModalOpen(false)}
      />

      <motion.footer
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        className="relative z-10 text-mentor-muted text-xs text-center"
      >
        Non-diagnostic reflective companion · Transcripts stay encrypted in RAM and wipe on exit
      </motion.footer>
    </main>
  )
}
