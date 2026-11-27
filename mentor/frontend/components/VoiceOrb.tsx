/**
 * Mentor — Animated Voice Orb component.
 * States: idle | listening | thinking | speaking | crisis
 */
'use client'
import { motion } from 'framer-motion'
import { clsx } from 'clsx'

export type OrbState = 'idle' | 'listening' | 'thinking' | 'speaking' | 'crisis'

interface VoiceOrbProps {
  state: OrbState
  volume?: number
  onClick?: () => void
  disabled?: boolean
}

const STATE_CONFIG: Record<
  OrbState,
  {
    gradient: string
    glow: string
    label: string
  }
> = {
  idle: {
    gradient: 'from-[#4a4080] via-[#7c6af7] to-[#9b8ff7]',
    glow: 'orb-glow',
    label: 'Tap orb to speak',
  },
  listening: {
    gradient: 'from-[#5b4de8] via-[#7c6af7] to-[#b8aefa]',
    glow: 'orb-glow',
    label: 'Listening… tap to send',
  },
  thinking: {
    gradient: 'from-[#4a3fa0] via-[#6a5de0] to-[#9b8ff7]',
    glow: 'orb-glow',
    label: 'Reflecting…',
  },
  speaking: {
    gradient: 'from-[#7c6af7] via-[#a89cf7] to-[#c8c0fb]',
    glow: 'orb-glow',
    label: 'Speaking…',
  },
  crisis: {
    gradient: 'from-[#991b1b] via-[#ef4444] to-[#f87171]',
    glow: 'orb-glow-crisis',
    label: 'Connecting you to help',
  },
}

export function VoiceOrb({ state, volume = 0, onClick, disabled }: VoiceOrbProps) {
  const cfg = STATE_CONFIG[state]

  const orbVariants = {
    idle: { scale: 1, opacity: 0.88 },
    listening: {
      scale: 1 + volume * 0.14,
      opacity: 1,
    },
    thinking: {
      rotate: [0, 360],
      transition: { repeat: Infinity, duration: 2.8, ease: 'linear' },
    },
    speaking: {
      scale: [1, 1.09, 1, 1.06, 1],
      transition: { repeat: Infinity, duration: 0.7, ease: 'easeInOut' },
    },
    crisis: { scale: 1, opacity: 1 },
  }

  return (
    <div className="flex flex-col items-center gap-5">
      <motion.button
        onClick={onClick}
        disabled={disabled}
        animate={state}
        variants={orbVariants}
        className={clsx(
          'relative w-40 h-40 rounded-full bg-gradient-to-br',
          cfg.gradient,
          cfg.glow,
          'focus:outline-none focus:ring-4 focus:ring-mentor-accent/50 transition-shadow duration-300',
          disabled ? 'cursor-not-allowed opacity-60' : 'cursor-pointer hover:scale-105 active:scale-95'
        )}
        aria-label={cfg.label}
      >
        <div className="absolute inset-3 rounded-full bg-white/10 blur-sm" />
        <div className="absolute inset-6 rounded-full bg-white/5" />

        {state === 'listening' && (
          <div className="absolute inset-0 flex items-center justify-center gap-1">
            {[1, 2, 3, 4, 5].map((i) => (
              <div
                key={i}
                className="wave-bar w-1 h-8 bg-white/75 rounded-full"
                style={{ animationDelay: `${(i - 1) * 0.1}s` }}
              />
            ))}
          </div>
        )}

        {state === 'thinking' && (
          <div className="absolute inset-2 rounded-full border-2 border-white/20 border-t-white/75 animate-spin" />
        )}
      </motion.button>

      <motion.p
        key={state}
        initial={{ opacity: 0, y: 4 }}
        animate={{ opacity: 1, y: 0 }}
        className={clsx(
          'text-sm font-medium tracking-wide',
          state === 'crisis' ? 'text-red-400' : 'text-mentor-muted'
        )}
      >
        {cfg.label}
      </motion.p>
    </div>
  )
}
