// src/main.tsx
import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';

const root = createRoot(document.getElementById('root')!);
root.render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);

// Optional: document title handoff (safe if running inside a bigger shell)
document.title = document.title || 'Production Intelligence';
