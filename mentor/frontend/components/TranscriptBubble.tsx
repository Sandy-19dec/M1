/**
 * Mentor — Real-time transcript & emotion badge overlay.
 */
'use client'
import { motion, AnimatePresence } from 'framer-motion'

interface TranscriptBubbleProps {
  userText: string
  agentText: string
  emotionLabel?: string
  emotionConfidence?: number
}

export function TranscriptBubble({
  userText,
  agentText,
  emotionLabel,
  emotionConfidence,
}: TranscriptBubbleProps) {
  if (!userText && !agentText) return null

  return (
    <div className="w-full max-w-lg space-y-3 px-2">
      <AnimatePresence>
        {userText && (
          <motion.div
            key={userText}
            initial={{ opacity: 0, x: 20 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0 }}
            className="flex justify-end"
          >
            <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-mentor-accent/20 border border-mentor-accent/30 px-4 py-3">
              <p className="text-mentor-text text-sm leading-relaxed">{userText}</p>
              {emotionLabel && (
                <p className="text-mentor-accent-light text-xs mt-1 capitalize">
                  {emotionLabel}
                  {emotionConfidence ? ` · ${Math.round(emotionConfidence * 100)}%` : ''}
                </p>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {agentText && (
          <motion.div
            key={agentText}
            initial={{ opacity: 0, x: -20 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0 }}
            className="flex justify-start"
          >
            <div className="max-w-[85%] rounded-2xl rounded-tl-sm bg-mentor-surface border border-mentor-border px-4 py-3">
              <p className="text-mentor-text text-sm leading-relaxed">{agentText}</p>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
