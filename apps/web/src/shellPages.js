// The pages the two shells share. Help's `app:` links (SW-7492) open the Simple screen for an
// Advanced page, and "Back to ..." after a shell swap returns to the page Help was opened from in
// the shell now on screen (SW-F404). In the initial bundle: keep it to these ids.

// Advanced page id -> the Simple screen that does the same job.
export const SIMPLE_SCREEN_FOR_PAGE = Object.freeze({
  Image: "image",
  Video: "video",
  Audio: "audio",
  Library: "assets",
  Models: "models",
  Queue: "queue",
  Settings: "settings",
  Help: "help",
  Licenses: "licenses",
});

// Simple screen id -> the Advanced page that does the same job.
export const PAGE_FOR_SIMPLE_SCREEN = Object.freeze(
  Object.fromEntries(Object.entries(SIMPLE_SCREEN_FOR_PAGE).map(([page, screen]) => [screen, page])),
);
