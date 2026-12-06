/**
 * Mentor — Dual Audio & Live Speech Recognition Hook.
 *
 * 1. Uses Browser Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`)
 *    for instant live voice transcription on Laptop & Mobile without requiring API keys.
 * 2. Fixes Web Audio API WAV capture with silent GainNode(gain=0) (no speaker echo)
 *    and adaptive noise-floor VAD when Whisper WAV mode is used.
 */
import { useCallback, useRef, useState } from 'react'

export type VoiceCaptureMode = 'auto_loop' | 'tap'

export interface AudioCaptureHook {
  isRecording: boolean
  hasPermission: boolean | null
  volume: number
  interimText: string
  browserSpeechSupported: boolean
  startSpeechTurn: (
    lang: 'en' | 'hi',
    onFinalTranscript: (text: string) => void,
    onFallbackWav: () => void
  ) => boolean
  stopSpeechTurn: () => void
  startWavTurn: (autoEndOnSilence: boolean, onUtterance: (wav: ArrayBuffer) => void) => Promise<void>
  finishWavTurn: () => void
  stopAll: () => void
}

function encodeWav16k(float32Samples: Float32Array, inputSampleRate: number): ArrayBuffer {
  const targetRate = 16000
  const ratio = inputSampleRate / targetRate
  const newLen = Math.floor(float32Samples.length / ratio)
  const buffer = new ArrayBuffer(44 + newLen * 2)
  const view = new DataView(buffer)

  const writeStr = (off: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i))
  }

  writeStr(0, 'RIFF')
  view.setUint32(4, 36 + newLen * 2, true)
  writeStr(8, 'WAVE')
  writeStr(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, targetRate, true)
  view.setUint32(28, targetRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  writeStr(36, 'data')
  view.setUint32(40, newLen * 2, true)

  let offset = 44
  for (let i = 0; i < newLen; i++) {
    const sample = Math.max(-1, Math.min(1, float32Samples[Math.floor(i * ratio)]))
    view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true)
    offset += 2
  }
  return buffer
}

export function useAudioCapture(): AudioCaptureHook {
  const audioCtxRef = useRef<AudioContext | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const processorRef = useRef<ScriptProcessorNode | null>(null)
  const gainRef = useRef<GainNode | null>(null)
  const chunksRef = useRef<Float32Array[]>([])
  const activeWavRef = useRef(false)
  const wavCallbackRef = useRef<((wav: ArrayBuffer) => void) | null>(null)
  const speechSeenRef = useRef(false)
  const silenceStartRef = useRef<number | null>(null)
  const noiseFloorRef = useRef(0.01)
  const calibFramesRef = useRef(0)

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const recRef = useRef<any>(null)
  const silenceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const finalAccRef = useRef('')

  const [isRecording, setIsRecording] = useState(false)
  const [hasPermission, setHasPermission] = useState<boolean | null>(null)
  const [volume, setVolume] = useState(0)
  const [interimText, setInterimText] = useState('')

  const SpeechRec =
    typeof window !== 'undefined'
      ? // eslint-disable-next-line @typescript-eslint/no-explicit-any
        ((window as any).SpeechRecognition || (window as any).webkitSpeechRecognition || null)
      : null

  const stopSpeechTurn = useCallback(() => {
    if (silenceTimerRef.current) clearTimeout(silenceTimerRef.current)
    if (recRef.current) {
      try {
        recRef.current.onend = null
        recRef.current.stop()
      } catch {}
      recRef.current = null
    }
    setIsRecording(false)
    setInterimText('')
  }, [])

  const startSpeechTurn = useCallback(
    (
      lang: 'en' | 'hi',
      onFinalTranscript: (text: string) => void,
      onFallbackWav: () => void
    ): boolean => {
      if (!SpeechRec) return false
      stopSpeechTurn()
      finalAccRef.current = ''

      const rec = new SpeechRec()
      rec.lang = lang === 'hi' ? 'hi-IN' : 'en-IN'
      rec.interimResults = true
      rec.continuous = true

      rec.onstart = () => {
        setHasPermission(true)
        setIsRecording(true)
      }

      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      rec.onresult = (event: any) => {
        let finals = ''
        let interim = ''
        for (let i = 0; i < event.results.length; i++) {
          const r = event.results[i]
          if (r.isFinal) finals += r[0].transcript + ' '
          else interim += r[0].transcript
        }
        finalAccRef.current = finals.trim()
        const combined = `${finalAccRef.current} ${interim}`.trim()
        setInterimText(combined)

        if (silenceTimerRef.current) clearTimeout(silenceTimerRef.current)
        if (combined) {
          silenceTimerRef.current = setTimeout(() => {
            const committed = (finalAccRef.current || combined).trim()
            stopSpeechTurn()
            if (committed) onFinalTranscript(committed)
          }, 1200)
        }
      }

      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      rec.onerror = (e: any) => {
        if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
          setHasPermission(false)
          stopSpeechTurn()
        } else if (e.error !== 'no-speech' && e.error !== 'aborted') {
          stopSpeechTurn()
          onFallbackWav()
        }
      }

      rec.onend = () => {
        setIsRecording(false)
      }

      recRef.current = rec
      try {
        rec.start()
        return true
      } catch {
        return false
      }
    },
    [SpeechRec, stopSpeechTurn]
  )

  const finishWavTurn = useCallback(() => {
    if (!activeWavRef.current) return
    activeWavRef.current = false
    setIsRecording(false)
    setVolume(0)

    processorRef.current?.disconnect()
    processorRef.current = null
    gainRef.current?.disconnect()
    gainRef.current = null

    const totalLen = chunksRef.current.reduce((acc, c) => acc + c.length, 0)
    const ctx = audioCtxRef.current
    if (totalLen >= 2000 && ctx && wavCallbackRef.current) {
      const merged = new Float32Array(totalLen)
      let pos = 0
      for (const c of chunksRef.current) {
        merged.set(c, pos)
        pos += c.length
      }
      wavCallbackRef.current(encodeWav16k(merged, ctx.sampleRate))
    }
    chunksRef.current = []
  }, [])

  const startWavTurn = useCallback(
    async (autoEndOnSilence: boolean, onUtterance: (wav: ArrayBuffer) => void) => {
      try {
        if (!audioCtxRef.current || audioCtxRef.current.state === 'closed') {
          audioCtxRef.current = new AudioContext()
        }
        if (audioCtxRef.current.state === 'suspended') {
          await audioCtxRef.current.resume()
        }
        if (!streamRef.current) {
          streamRef.current = await navigator.mediaDevices.getUserMedia({
            audio: {
              channelCount: 1,
              echoCancellation: true,
              noiseSuppression: true,
              autoGainControl: true,
            },
          })
        }
        setHasPermission(true)
        chunksRef.current = []
        speechSeenRef.current = false
        silenceStartRef.current = null
        noiseFloorRef.current = 0.01
        calibFramesRef.current = 0
        wavCallbackRef.current = onUtterance
        activeWavRef.current = true
        setIsRecording(true)

        const source = audioCtxRef.current.createMediaStreamSource(streamRef.current)
        const processor = audioCtxRef.current.createScriptProcessor(4096, 1, 1)
        const silentGain = audioCtxRef.current.createGain()
        silentGain.gain.value = 0
        processorRef.current = processor
        gainRef.current = silentGain

        processor.onaudioprocess = (e) => {
          if (!activeWavRef.current) return
          const input = e.inputBuffer.getChannelData(0)
          chunksRef.current.push(new Float32Array(input))

          let sum = 0
          for (let i = 0; i < input.length; i++) sum += input[i] * input[i]
          const rms = Math.sqrt(sum / input.length)
          setVolume(Math.min(1, rms * 8))

          if (calibFramesRef.current < 4) {
            noiseFloorRef.current =
              (noiseFloorRef.current * calibFramesRef.current + rms) /
              (calibFramesRef.current + 1)
            calibFramesRef.current += 1
          } else if (autoEndOnSilence) {
            const thresh = Math.max(0.012, noiseFloorRef.current * 2.5)
            if (rms > thresh) {
              speechSeenRef.current = true
              silenceStartRef.current = null
            } else if (speechSeenRef.current) {
              if (silenceStartRef.current === null) {
                silenceStartRef.current = performance.now()
              } else if (performance.now() - silenceStartRef.current > 1150) {
                finishWavTurn()
              }
            }
          }
        }

        source.connect(processor)
        processor.connect(silentGain)
        silentGain.connect(audioCtxRef.current.destination)
      } catch {
        setHasPermission(false)
        setIsRecording(false)
      }
    },
    [finishWavTurn]
  )

  const stopAll = useCallback(() => {
    stopSpeechTurn()
    activeWavRef.current = false
    setIsRecording(false)
    setVolume(0)
    processorRef.current?.disconnect()
    processorRef.current = null
    gainRef.current?.disconnect()
    gainRef.current = null
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    chunksRef.current = []
  }, [stopSpeechTurn])

  return {
    isRecording,
    hasPermission,
    volume,
    interimText,
    browserSpeechSupported: !!SpeechRec,
    startSpeechTurn,
    stopSpeechTurn,
    startWavTurn,
    finishWavTurn,
    stopAll,
  }
}
