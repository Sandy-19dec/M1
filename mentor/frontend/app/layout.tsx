import type { Metadata } from 'next'
import './globals.css'

export const metadata: Metadata = {
  title: 'Mentor — Bilingual Emotion-Aware Voice Companion',
  description: 'A bilingual AI companion that helps you understand your emotions through reflective conversation.',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <body className="bg-mentor-bg text-mentor-text antialiased">
        {children}
      </body>
    </html>
  )
}
