"""Test the macOS acceptance witness without launching a model or product app."""
from pathlib import Path
import select
import signal
import subprocess
import sys
import unittest

from launch import group_members, stop_process_group
from witness import checkpoint_matches

ADVANCED = """AXWindow | SceneWorks
  AXGroup | Asset preview
    AXButton | Enter full screen
    AXGroup | Image variant
      AXCheckBox | Original | state=1
      AXCheckBox | Upscaled | state=0
    AXButton | Analyze for AI
    AXButton | Edit
"""
SIMPLE = """AXWindow | SceneWorks
  AXGroup | Image preview
    AXButton | Close preview
    AXGroup | Image variant
      AXCheckBox | Original | state=0
      AXCheckBox | Upscaled | state=1
    AXButton | Use as reference
    AXButton | Analyze for AI
"""
EDITOR = """AXWindow | SceneWorks
  AXHeading | Image Editor
  AXStaticText | original
  AXButton | Analyze for AI
  AXButton | Source
"""
UPLOAD = """AXWindow | SceneWorks
  AXHeading | Image Editor
  AXStaticText | native-original.jpg
  AXButton | Analyze for AI
  AXStaticText | Large source scaled from 2304 x 4608 to 2048 x 4096 for reliable WebKit editing.
"""
CHOOSER = """AXWindow | SceneWorks
  AXGroup | Open image
    AXHeading | Open image
    AXTabGroup | Add source
      AXRadioButton | File
      AXRadioButton | Asset Library
    AXButton | Browse files
"""


class NativeCheckpoints(unittest.TestCase):
    def test_each_checkpoint_requires_its_own_visible_surface_and_source(self):
        cases = {
            "advanced": ADVANCED, "simple": SIMPLE, "editor-catalog": EDITOR,
            "editor-upload": UPLOAD, "editor-file-picker": CHOOSER,
        }
        for surface in cases:
            for observed, tree in cases.items():
                with self.subTest(surface=surface, observed=observed):
                    self.assertEqual(checkpoint_matches(tree, surface, "original", Path("native-original.jpg")),
                                     surface == observed)

    def test_preview_requires_native_selected_variant_and_its_own_action(self):
        for wrong in (
            ADVANCED.replace("Original | state=1", "Original | state=0"),
            ADVANCED.replace("Original | state=1", "Original"),
            ADVANCED.replace("    AXButton | Analyze for AI", "  AXButton | Analyze for AI"),
            ADVANCED + "  AXHeading | Analyze for AI\n",
        ):
            self.assertFalse(checkpoint_matches(wrong, "advanced", "original", Path("native-original.jpg")))
        self.assertTrue(checkpoint_matches(ADVANCED, "catalog-preview", "original", Path("native-original.jpg")))
        self.assertFalse(checkpoint_matches(ADVANCED.replace("AXButton | Edit", ""), "catalog-preview",
                                            "original", Path("native-original.jpg")))


class TaskCleanup(unittest.TestCase):
    def test_kills_term_ignoring_descendant_even_after_desktop_exits(self):
        child = ("import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                 "print(os.getpid(), flush=True); time.sleep(30)")
        leader = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', sys.argv[1]]); time.sleep(30)"
        with subprocess.Popen([sys.executable, "-c", leader, child], start_new_session=True,
                              stdout=subprocess.PIPE, text=True) as process:
            try:
                self.assertTrue(select.select([process.stdout], [], [], 5)[0], "test descendant never started")
                pid = int(process.stdout.readline())
                self.assertIn(pid, group_members(process.pid))
                receipt = stop_process_group(process, term_timeout=0.2)
                self.assertIn(pid, receipt["initialPids"])
                self.assertTrue(receipt["escalated"])
                self.assertEqual(receipt["remainingPids"], [])
                self.assertEqual(group_members(process.pid), [])
                self.assertEqual(process.returncode, -signal.SIGTERM)
            finally:
                if group_members(process.pid):
                    stop_process_group(process, term_timeout=0)


if __name__ == "__main__":
    unittest.main()
