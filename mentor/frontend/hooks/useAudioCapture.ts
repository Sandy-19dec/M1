/**
 * Mentor — 16kHz Mono PCM16 WAV Audio Capture Hook.
 *
 * Captures clean self-contained RIFF WAV buffers per utterance so Whisper never
 * fails on headerless WebM/Opus chunks. Supports both Tap-to-Talk and Hands-Free VAD.
 */
import { useCallback, useRef, useState } from 'react'

export type VoiceCaptureMode = 'tap' | 'vad'

export interface AudioCaptureHook {
  isRecording: boolean
  hasPermission: boolean | null
  volume: number
  startTurn: (mode: VoiceCaptureMode, onUtterance: (wav: ArrayBuffer) => void) => Promise<void>
  finishTurn: () => void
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
  const chunksRef = useRef<Float32Array[]>([])
  const activeRef = useRef(false)
  const callbackRef = useRef<((wav: ArrayBuffer) => void) | null>(null)
  const speechSeenRef = useRef(false)
  const silenceStartRef = useRef<number | null>(null)

  const [isRecording, setIsRecording] = useState(false)
  const [hasPermission, setHasPermission] = useState<boolean | null>(null)
  const [volume, setVolume] = useState(0)

  const finishTurn = useCallback(() => {
    if (!activeRef.current) return
    activeRef.current = false
    setIsRecording(false)
    setVolume(0)

    if (processorRef.current) {
      processorRef.current.disconnect()
      processorRef.current = null
    }

    const totalLen = chunksRef.current.reduce((acc, c) => acc + c.length, 0)
    const ctx = audioCtxRef.current
    if (totalLen >= 2000 && ctx && callbackRef.current) {
      const merged = new Float32Array(totalLen)
      let pos = 0
      for (const c of chunksRef.current) {
        merged.set(c, pos)
        pos += c.length
      }
      const wav = encodeWav16k(merged, ctx.sampleRate)
      callbackRef.current(wav)
    }
    chunksRef.current = []
  }, [])

  const startTurn = useCallback(
    async (mode: VoiceCaptureMode, onUtterance: (wav: ArrayBuffer) => void) => {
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
            },
          })
        }
        setHasPermission(true)

        chunksRef.current = []
        speechSeenRef.current = false
        silenceStartRef.current = null
        callbackRef.current = onUtterance
        activeRef.current = true
        setIsRecording(true)

        const source = audioCtxRef.current.createMediaStreamSource(streamRef.current)
        const processor = audioCtxRef.current.createScriptProcessor(4096, 1, 1)
        processorRef.current = processor

        processor.onaudioprocess = (e) => {
          if (!activeRef.current) return
          const input = e.inputBuffer.getChannelData(0)
          chunksRef.current.push(new Float32Array(input))

          let sum = 0
          for (let i = 0; i < input.length; i++) sum += input[i] * input[i]
          const rms = Math.sqrt(sum / input.length)
          setVolume(Math.min(1, rms * 8))

          if (mode === 'vad') {
            if (rms > 0.018) {
              speechSeenRef.current = true
              silenceStartRef.current = null
            } else if (speechSeenRef.current) {
              if (silenceStartRef.current === null) {
                silenceStartRef.current = performance.now()
              } else if (performance.now() - silenceStartRef.current > 1250) {
                finishTurn()
              }
            }
          }
        }

        source.connect(processor)
        processor.connect(audioCtxRef.current.destination)
      } catch (err) {
        setHasPermission(false)
        setIsRecording(false)
        console.error('[Mentor] Microphone error:', err)
      }
    },
    [finishTurn]
  )

  const stopAll = useCallback(() => {
    activeRef.current = false
    setIsRecording(false)
    setVolume(0)
    processorRef.current?.disconnect()
    processorRef.current = null
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    chunksRef.current = []
  }, [])

  return { isRecording, hasPermission, volume, startTurn, finishTurn, stopAll }
}
