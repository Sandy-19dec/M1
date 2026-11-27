/**
 * Mentor — Post-Session Explicit Feedback Prompt.
 */
'use client'
import { motion, AnimatePresence } from 'framer-motion'
import { ThumbsUp, ThumbsDown, Minus } from 'lucide-react'

interface FeedbackPromptProps {
  isVisible: boolean
  onFeedback: (helpful: boolean | null) => void
}

export function FeedbackPrompt({ isVisible, onFeedback }: FeedbackPromptProps) {
  return (
    <AnimatePresence>
      {isVisible && (
        <motion.div
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: 24 }}
          transition={{ delay: 0.2 }}
          className="w-full max-w-sm bg-mentor-surface border border-mentor-border rounded-2xl p-5 text-center"
        >
          <p className="text-mentor-text font-medium mb-1">
            Did this conversation help you clarify what you&apos;re feeling?
          </p>
          <p className="text-mentor-muted text-xs mb-5">
            Only an anonymous Yes/No score is saved. Transcripts are wiped immediately.
          </p>
          <div className="flex items-center justify-center gap-3">
            <button
              onClick={() => onFeedback(true)}
              className="flex-1 flex items-center justify-center gap-2 py-3 rounded-xl bg-mentor-accent/20 hover:bg-mentor-accent/30 border border-mentor-accent/40 text-mentor-accent font-medium transition-colors"
            >
              <ThumbsUp size={16} /> Yes
            </button>
            <button
              onClick={() => onFeedback(false)}
              className="flex-1 flex items-center justify-center gap-2 py-3 rounded-xl bg-white/5 hover:bg-white/10 border border-mentor-border text-mentor-muted font-medium transition-colors"
            >
              <ThumbsDown size={16} /> No
            </button>
            <button
              onClick={() => onFeedback(null)}
              className="py-3 px-4 rounded-xl bg-white/5 hover:bg-white/10 border border-mentor-border text-mentor-muted transition-colors"
              aria-label="Skip"
            >
              <Minus size={16} />
            </button>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
