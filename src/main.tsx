import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import NeuralNetLab from './lab/index.tsx'
import './index.css'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <NeuralNetLab />
  </StrictMode>,
)
