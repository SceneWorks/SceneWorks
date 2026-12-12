import React from "react";

function I({ d, fill = false, size = 18, ...rest }) {
  return (
    <svg
      aria-hidden="true"
      fill="none"
      height={size}
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth="1.7"
      viewBox="0 0 24 24"
      width={size}
      {...rest}
    >
      {fill ? <path d={d} fill="currentColor" stroke="none" /> : <path d={d} />}
    </svg>
  );
}

export const Icon = {
  Sidebar: ({ collapsed, ...p }) => <I {...p} d={`M3 4h18v16H3zM9 4v16${collapsed ? "M13 9l3 3-3 3" : "M16 9l-3 3 3 3"}`} />,
  Library: (p) => <I {...p} d="M4 5h6v14H4zM14 5h6v14h-6zM10 9h4M10 13h4M10 17h4" />,
  Image: (p) => <I {...p} d="M4 5h16v14H4zM4 16l5-5 4 4 3-3 4 4" />,
  ImageEditor: (p) => <I {...p} d="M7 2v15a1 1 0 001 1h15M2 7h15a1 1 0 011 1v15" />,
  Video: (p) => <I {...p} d="M3 6h12v12H3zM15 9l6-3v12l-6-3z" />,
  // Audio Studio (epic 13400) — a centered waveform glyph (rising/falling bars around a baseline).
  Audio: (p) => <I {...p} d="M4 10v4M7 7v10M10 4v16M13 8v8M16 6v12M19 10v4" />,
  Editor: (p) => <I {...p} d="M3 8h18M3 12h12M3 16h18M16 10l4 2-4 2z" />,
  Train: (p) => <I {...p} d="M5 19V5M12 19V5M19 19V5M3 9h4M10 15h4M17 11h4" />,
  Character: (p) => <I {...p} d="M12 12a4 4 0 100-8 4 4 0 000 8zM4 20a8 8 0 0116 0" />,
  Preset: (p) => <I {...p} d="M4 7h16M7 12h10M10 17h4" />,
  Model: (p) => <I {...p} d="M12 3l8 4.5v9L12 21l-8-4.5v-9zM12 3v9M12 12l8-4.5M12 12l-8-4.5" />,
  Queue: (p) => <I {...p} d="M4 7h16M4 12h16M4 17h10" />,
  Logs: (p) => <I {...p} d="M6 3h9l4 4v14H6zM14 3v5h5M9 12h7M9 16h7M9 8h3" />,
  Chart: (p) => <I {...p} d="M4 4v16h16M8 16v-4M13 16V8M18 16v-7" />,
  Search: (p) => <I {...p} d="M11 19a8 8 0 100-16 8 8 0 000 16zM21 21l-4.3-4.3" />,
  Sparkle: (p) => <I {...p} d="M12 4l1.6 4.4L18 10l-4.4 1.6L12 16l-1.6-4.4L6 10l4.4-1.6zM18 4l.7 1.8L20.5 6.5l-1.8.7L18 9l-.7-1.8L15.5 6.5l1.8-.7z" />,
  Plus: (p) => <I {...p} d="M12 5v14M5 12h14" />,
  Minus: (p) => <I {...p} d="M5 12h14" />,
  Maximize: (p) => <I {...p} d="M8 3H5a2 2 0 00-2 2v3M16 3h3a2 2 0 012 2v3M8 21H5a2 2 0 01-2-2v-3M16 21h3a2 2 0 002-2v-3" />,
  Sun: (p) => <I {...p} d="M12 4v2M12 18v2M4 12H2M22 12h-2M5.6 5.6l1.4 1.4M17 17l1.4 1.4M5.6 18.4l1.4-1.4M17 7l1.4-1.4M12 8a4 4 0 100 8 4 4 0 000-8z" />,
  Moon: (p) => <I {...p} d="M21 13.5A9 9 0 1110.5 3a7 7 0 0010.5 10.5z" />,
  Bell: (p) => <I {...p} d="M6 16V11a6 6 0 0112 0v5l2 2H4zM10 20a2 2 0 004 0" />,
  Folder: (p) => <I {...p} d="M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2z" />,
  Book: (p) => <I {...p} d="M5 4h11a2 2 0 012 2v14H7a2 2 0 00-2 2zM5 4v16M9 8h6M9 12h5" />,
  Info: (p) => <I {...p} d="M12 3a9 9 0 100 18 9 9 0 000-18zM12 8h.01M11 12h1v5h1" />,
  // In-app help (SW-7491): a question mark inside a circle.
  Help: (p) => <I {...p} d="M12 3a9 9 0 100 18 9 9 0 000-18zM9.5 9.5a2.5 2.5 0 014.9.7c0 1.7-2.4 2.2-2.4 3.8M12 17h.01" />,
  // Document Studio quick-start glyphs (design handoff 1a) — a spread of document
  // shapes the compose form can scaffold from. Blank/Guide are page variants,
  // Storyboard/Comic are panel grids, Poster/AdPage/Bars/Lookbook their own marks.
  Blank: (p) => <I {...p} d="M5 4h11a2 2 0 012 2v14H7a2 2 0 00-2 2z" />,
  Guide: (p) => <I {...p} d="M5 4h11a2 2 0 012 2v14H7a2 2 0 00-2 2zM9 8h6M9 12h5" />,
  Storyboard: (p) => <I {...p} d="M3 5h18v14H3zM9 5v14M15 5v14" />,
  Poster: (p) => <I {...p} d="M6 3h12v18H6zM9 8h6M10 17h4" />,
  AdPage: (p) => <I {...p} d="M4 5h16v10H4zM8 19h8M12 15v4" />,
  Bars: (p) => <I {...p} d="M4 20V4M4 20h16M8 16v-5M13 16V8M18 16v-3" />,
  Comic: (p) => <I {...p} d="M3 5h8v6H3zM13 5h8v6h-8zM3 13h8v6H3zM13 13h8v6h-8z" />,
  Lookbook: (p) => <I {...p} d="M4 4h16v16H4zM4 14l4-4 4 4 3-3 5 5" />,
  Eye: ({ size = 18, ...p }) => (
    <svg
      aria-hidden="true"
      fill="none"
      height={size}
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth="1.7"
      viewBox="0 0 24 24"
      width={size}
      {...p}
    >
      <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7z" />
      <circle cx="12" cy="12" r="3" />
    </svg>
  ),
  ChevDown: (p) => <I {...p} d="M6 9l6 6 6-6" />,
  // Two side-by-side panes — the Image Viewer's Original↔Edited compare toggle.
  Columns: (p) => <I {...p} d="M4 4h7v16H4zM13 4h7v16h-7z" />,
  Sliders: (p) => <I {...p} d="M4 6h10M18 6h2M4 12h2M10 12h10M4 18h14M18 18h2M14 4v4M6 10v4M16 16v4" />,
  Play: (p) => <I {...p} fill d="M7 4l13 8-13 8z" />,
  Pause: (p) => <I {...p} fill d="M7 5h4v14H7zM13 5h4v14h-4z" />,
  ArrowLeft: (p) => <I {...p} d="M19 12H5M11 6l-6 6 6 6" />,
  ArrowRight: (p) => <I {...p} d="M5 12h14M13 6l6 6-6 6" />,
  Wand: (p) => <I {...p} d="M15 4l5 5L9 20l-5-5zM14 5l5 5M3 14l3 3" />,
  Star: ({ filled = false, ...p }) => <I {...p} fill={filled} d="M12 2l2.4 7.4H22l-6.2 4.5L18 21l-6-4.4L6 21l2.2-7.1L2 9.4h7.6z" />,
  Stars: (p) => <I {...p} fill d="M12 2l2.4 7.4H22l-6.2 4.5L18 21l-6-4.4L6 21l2.2-7.1L2 9.4h7.6z" />,
  Refresh: (p) => <I {...p} d="M21 12a9 9 0 11-3-6.7L21 8M21 3v5h-5" />,
  Pencil: (p) => <I {...p} d="M12 20h9M16.5 3.5a2.12 2.12 0 013 3L7 19l-4 1 1-4z" />,
  Stethoscope: (p) => <I {...p} d="M6 3v5a4 4 0 008 0V3M10 15v-3M10 15a5 5 0 0010 0v-2M18 11a2 2 0 100-4 2 2 0 000 4z" />,
  Duplicate: (p) => <I {...p} d="M9 9h11v11H9zM15 9V4H4v11h5" />,
  Trash: (p) => <I {...p} d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6M10 11v6M14 11v6" />,
  Save: (p) => <I {...p} d="M5 3h11l5 5v13H5zM8 21v-8h8v8M9 3v5h6" />,
  Close: (p) => <I {...p} d="M18 6L6 18M6 6l12 12" />,
  // Added for the Simple UI shell (design handoff): the phone drawer trigger, the
  // result-tile download affordance, the selected-option tick in a picker sheet, and
  // the preview/warning banner. Additive — no existing render site changes.
  Menu: (p) => <I {...p} d="M4 6h16M4 12h16M4 18h16" />,
  // Three dots — an "options" (⋯) menu trigger.
  More: (p) => <I strokeWidth="3" {...p} d="M5 12h.01M12 12h.01M19 12h.01" />,
  Download: (p) => <I {...p} d="M12 3v11M8 10.5l4 4 4-4M4 19h16" />,
  // "Download, with the embedded recipe struck out" (sc-15953). Sits beside `Download` in the
  // Simple shell, which is the DEFAULT on a phone and where a right-click context menu — the only
  // other place this control exists — is not reachable at all.
  DownloadStripped: (p) => <I {...p} d="M12 3v9M8.5 9l3.5 3.5L15.5 9M4 19h16M5 4l14 13" />,
  Check: (p) => <I {...p} d="M4 12.5L9 17.5 20 6.5" />,
  Warning: (p) => <I {...p} d="M12 3l9.5 17H2.5zM12 9v5M12 17.5h.01" />,
};

