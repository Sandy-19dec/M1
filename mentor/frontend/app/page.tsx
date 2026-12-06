/**
 * Mentor — Main Bilingual Laptop & Mobile Voice-Orb Page.
 */
'use client'
import { useState, useCallback, useEffect, FormEvent } from 'react'
import { motion } from 'framer-motion'
import { ShieldCheck, Send, PhoneOff, Sparkles } from 'lucide-react'
import { VoiceOrb } from '@/components/VoiceOrb'
import { TranscriptBubble } from '@/components/TranscriptBubble'
import { CrisisModal } from '@/components/CrisisModal'
import { FeedbackPrompt } from '@/components/FeedbackPrompt'
import { useWebSocket } from '@/hooks/useWebSocket'
import { useAudioCapture } from '@/hooks/useAudioCapture'
import { startSession, endSessionApi, submitFeedback, buildWsUrl } from '@/lib/api'

type Language = 'en' | 'hi'

const GUIDED_ROUTINES = [
  {
    id: 'calm_478',
    label: '4-7-8 Stress Reset',
    en: 'Guide me through a quick 4-7-8 breathing exercise to calm down right now.',
    hi: 'Abhi mujhe shant karne ke liye ek quick 4-7-8 breathing exercise guide karo.',
  },
  {
    id: 'ground_54321',
    label: '5-4-3-2-1 Grounding',
    en: 'Help me do a 5-4-3-2-1 grounding exercise because my mind is racing.',
    hi: 'Mera dimaag bahut tez chal raha hai, mujhe 5-4-3-2-1 grounding karao.',
  },
  {
    id: 'morning',
    label: 'Morning Check-In',
    en: 'Let us do a 1-minute morning emotional check-in and set one gentle priority for today.',
    hi: 'Chaliye aaj subah ka 1-minute check-in karte hain aur ek gentle priority set karte hain.',
  },
]

export default function MentorPage() {
  const [language, setLanguage] = useState<Language>('en')
  const [voiceGender, setVoiceGender] = useState<'female' | 'male'>('female')
  const [femaleName, setFemaleName] = useState('Maya')
  const [maleName, setMaleName] = useState('Aarav')
  const [chatMode, setChatMode] = useState<'free_talk' | 'support'>('free_talk')
  const [autoLoop, setAutoLoop] = useState(true)
  const [sessionId, setSessionId] = useState<string | null>(null)
  const [showFeedback, setShowFeedback] = useState(false)
  const [crisisModalOpen, setCrisisModalOpen] = useState(false)
  const [textDraft, setTextDraft] = useState('')

  const ws = useWebSocket()
  const audio = useAudioCapture()

  useEffect(() => {
    if (ws.personaUpdate) {
      setVoiceGender(ws.personaUpdate.voice_gender)
      setFemaleName(ws.personaUpdate.female_name)
      setMaleName(ws.personaUpdate.male_name)
    }
  }, [ws.personaUpdate])

  useEffect(() => {
    if (ws.isCrisis) {
      audio.stopAll()
      setCrisisModalOpen(true)
    }
  }, [ws.isCrisis, audio])

  const beginListeningTurn = useCallback(async () => {
    if (ws.isCrisis) return
    ws.setOrbState('listening')
    const startedSpeech = audio.startSpeechTurn(
      language,
      (spokenText) => ws.sendTextTurn(spokenText),
      () => audio.startWavTurn(autoLoop, (wav) => ws.sendAudioTurn(wav))
    )
    if (!startedSpeech) {
      await audio.startWavTurn(autoLoop, (wav) => ws.sendAudioTurn(wav))
    }
  }, [audio, ws, language, autoLoop])

  useEffect(() => {
    if (
      autoLoop &&
      ws.isConnected &&
      ws.orbState === 'idle' &&
      !audio.isRecording &&
      !ws.isCrisis &&
      ws.agentText
    ) {
      const timer = setTimeout(() => {
        beginListeningTurn()
      }, 300)
      return () => clearTimeout(timer)
    }
  }, [autoLoop, ws.isConnected, ws.orbState, ws.agentText, ws.isCrisis, audio.isRecording, beginListeningTurn])

  const ensureSessionConnected = useCallback(async (): Promise<string> => {
    if (sessionId && ws.isConnected) return sessionId
    setShowFeedback(false)
    const session = await startSession(language, voiceGender, chatMode, femaleName, maleName)
    setSessionId(session.session_id)
    await ws.connect(buildWsUrl(session.session_id, language, voiceGender, chatMode, femaleName, maleName))
    return session.session_id
  }, [sessionId, language, voiceGender, chatMode, femaleName, maleName, ws])

  const handleOrbClick = useCallback(async () => {
    await ensureSessionConnected()
    if (audio.isRecording) {
      audio.stopSpeechTurn()
      audio.finishWavTurn()
    } else {
      await beginListeningTurn()
    }
  }, [ensureSessionConnected, audio, beginListeningTurn])

  const handleEndSession = useCallback(async () => {
    audio.stopAll()
    ws.sendSessionEnd()
    ws.disconnect()
    if (sessionId) await endSessionApi(sessionId)
    setShowFeedback(true)
  }, [audio, ws, sessionId])

  const handleTextSubmit = useCallback(
    async (e: FormEvent) => {
      e.preventDefault()
      const clean = textDraft.trim()
      if (!clean) return
      setTextDraft('')
      audio.stopSpeechTurn()
      await ensureSessionConnected()
      ws.sendTextTurn(clean)
    },
    [textDraft, audio, ensureSessionConnected, ws]
  )

  const handleRoutine = useCallback(
    async (prompt: string) => {
      audio.stopSpeechTurn()
      await ensureSessionConnected()
      ws.sendTextTurn(prompt)
    },
    [audio, ensureSessionConnected, ws]
  )

  const handleLanguageChange = useCallback(
    (lang: Language) => {
      setLanguage(lang)
      if (ws.isConnected) ws.setLanguage(lang)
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
    <main className="relative flex flex-col items-center justify-between min-h-[100dvh] py-4 px-4 overflow-y-auto">
      <div
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            'radial-gradient(ellipse 65% 50% at 50% 45%, rgba(124,106,247,0.1) 0%, transparent 70%)',
        }}
      />

      <header className="relative z-10 w-full max-w-4xl flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl sm:text-2xl font-semibold text-mentor-text tracking-tight">
            Mentor · {voiceGender === 'female' ? femaleName : maleName}
          </h1>
          <p className="text-mentor-muted text-xs">Laptop &amp; Mobile Emotion-Aware Voice Companion</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs text-emerald-400 bg-emerald-500/10 border border-emerald-500/25 px-3 py-1.5 rounded-full">
            <ShieldCheck size={14} /> Zero-Knowledge RAM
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
                {lang === 'en' ? 'EN' : 'HI / Hinglish'}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 bg-mentor-surface border border-mentor-border rounded-xl p-1">
            {(['female', 'male'] as const).map((g) => (
              <button
                key={g}
                onClick={() => {
                  setVoiceGender(g)
                  if (ws.isConnected) ws.setPersona(g, chatMode)
                }}
                className={`px-3 py-1 rounded-lg text-xs font-medium transition-all ${
                  voiceGender === g
                    ? 'bg-mentor-accent text-white'
                    : 'text-mentor-muted hover:text-mentor-text'
                }`}
              >
                {g === 'female' ? `She · ${femaleName}` : `He · ${maleName}`}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 bg-mentor-surface border border-mentor-border rounded-xl p-1">
            {(['free_talk', 'support'] as const).map((m) => (
              <button
                key={m}
                onClick={() => {
                  setChatMode(m)
                  if (ws.isConnected) ws.setPersona(voiceGender, m)
                }}
                className={`px-3 py-1 rounded-lg text-xs font-medium transition-all ${
                  chatMode === m
                    ? 'bg-mentor-accent text-white'
                    : 'text-mentor-muted hover:text-mentor-text'
                }`}
              >
                {m === 'free_talk' ? 'Free Talk' : 'Care'}
              </button>
            ))}
          </div>

          <button
            onClick={() => setAutoLoop((v) => !v)}
            className={`px-3 py-1.5 rounded-xl text-xs font-medium border transition-all ${
              autoLoop
                ? 'border-emerald-500/40 text-emerald-400 bg-emerald-500/10'
                : 'border-mentor-border text-mentor-muted bg-mentor-surface'
            }`}
          >
            Auto-Loop: {autoLoop ? 'ON' : 'OFF'}
          </button>
        </div>
      </header>

      <section className="relative z-10 flex flex-col items-center gap-5 w-full max-w-xl my-auto py-4">
        <VoiceOrb
          state={displayOrbState}
          volume={audio.volume}
          onClick={handleOrbClick}
          disabled={audio.hasPermission === false}
        />

        {audio.interimText && (
          <p className="text-mentor-accent-light text-xs italic text-center">
            Hearing: &ldquo;{audio.interimText}&rdquo;
          </p>
        )}

        {audio.hasPermission === false && (
          <p className="text-red-400 text-xs text-center">
            Microphone blocked — use HTTPS on mobile or type below.
          </p>
        )}

        <div className="w-full flex gap-2 overflow-x-auto pb-1">
          {GUIDED_ROUTINES.map((r) => (
            <button
              key={r.id}
              onClick={() => handleRoutine(language === 'hi' ? r.hi : r.en)}
              className="shrink-0 inline-flex items-center gap-1.5 text-xs bg-mentor-surface border border-mentor-border hover:border-mentor-accent text-mentor-text px-3 py-1.5 rounded-full"
            >
              <Sparkles size={12} className="text-mentor-accent-light" />
              {r.label}
            </button>
          ))}
        </div>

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
              Total: {Math.round(ws.latency.total_ms)}ms
            </span>
          </div>
        )}

        <FeedbackPrompt isVisible={showFeedback} onFeedback={handleFeedback} />

        <form onSubmit={handleTextSubmit} className="w-full flex items-center gap-2">
          <input
            type="text"
            value={textDraft}
            onChange={(e) => setTextDraft(e.target.value)}
            placeholder="Speak via orb or type in English, Hindi, Hinglish…"
            className="flex-1 min-w-0 bg-mentor-surface border border-mentor-border rounded-xl px-4 py-2.5 text-sm text-mentor-text placeholder:text-mentor-muted focus:outline-none focus:border-mentor-accent"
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
