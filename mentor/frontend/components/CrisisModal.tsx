/**
 * Mentor — Crisis Helpline Modal.
 * Triggered immediately when the pre-LLM safety guardrail intercepts a session.
 */
'use client'
import { motion, AnimatePresence } from 'framer-motion'
import { Phone, Heart, X } from 'lucide-react'
import type { HelplineInfo } from '@/hooks/useWebSocket'

const DEFAULT_HELPLINES: HelplineInfo[] = [
  { name: 'Tele-MANAS (Govt. of India)', number: '14416', available: '24/7' },
  { name: 'Vandrevala Foundation', number: '1860-2662-345', available: '24/7' },
  { name: 'iCall (TISS)', number: '9152987821', available: 'Mon-Sat, 8am-10pm' },
  { name: 'AASRA', number: '9820466627', available: '24/7' },
]

interface CrisisModalProps {
  isOpen: boolean
  helplines?: HelplineInfo[]
  onClose: () => void
}

export function CrisisModal({ isOpen, helplines, onClose }: CrisisModalProps) {
  const items = helplines && helplines.length > 0 ? helplines : DEFAULT_HELPLINES

  return (
    <AnimatePresence>
      {isOpen && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
          style={{ backgroundColor: 'rgba(10,10,15,0.85)', backdropFilter: 'blur(8px)' }}
        >
          <motion.div
            initial={{ scale: 0.92, opacity: 0, y: 20 }}
            animate={{ scale: 1, opacity: 1, y: 0 }}
            exit={{ scale: 0.92, opacity: 0 }}
            transition={{ type: 'spring', stiffness: 300, damping: 25 }}
            className="relative w-full max-w-md bg-mentor-crisis-bg border border-red-900/50 rounded-2xl p-6 shadow-2xl"
          >
            <button
              onClick={onClose}
              className="absolute top-4 right-4 text-mentor-muted hover:text-mentor-text transition-colors"
              aria-label="Close"
            >
              <X size={18} />
            </button>

            <div className="flex items-center gap-3 mb-5">
              <div className="w-10 h-10 rounded-full bg-red-900/40 flex items-center justify-center">
                <Heart size={20} className="text-red-400" />
              </div>
              <div>
                <h2 className="text-mentor-text font-semibold text-lg">You’re not alone</h2>
                <p className="text-mentor-muted text-sm">Trained counsellors are ready to listen</p>
              </div>
            </div>

            <div className="space-y-3">
              {items.map((h) => (
                <div
                  key={h.number}
                  className="flex items-center justify-between p-3 rounded-xl bg-red-950/30 border border-red-900/30"
                >
                  <div>
                    <p className="text-mentor-text text-sm font-medium">{h.name}</p>
                    <p className="text-mentor-muted text-xs">{h.available ?? '24/7'}</p>
                  </div>
                  <a
                    href={`tel:${h.number.replace(/[^0-9+]/g, '')}`}
                    className="flex items-center gap-2 bg-red-700 hover:bg-red-600 text-white text-sm font-medium px-3 py-2 rounded-lg transition-colors"
                  >
                    <Phone size={14} />
                    {h.number}
                  </a>
                </div>
              ))}
            </div>

            <p className="text-mentor-muted text-xs text-center mt-5">
              These helplines are free and confidential. Mentor will stay right here with you.
            </p>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
