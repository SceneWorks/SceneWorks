// Help's on-demand loads in flight (SW-F404): topic bodies and the search corpus. Tests wait on
// them as they wait on lazy screens (testUtils/dom.js). Kept here rather than reusing
// LazyScreen's trackedLazyImport: importing that into the Help chunk would add an export to the
// shared initial chunk and rename the minified imports of every route.
export const helpLoads = new Set();

export async function trackHelpLoad(load) {
  const request = load();
  helpLoads.add(request);
  try {
    return await request;
  } finally {
    helpLoads.delete(request);
  }
}
