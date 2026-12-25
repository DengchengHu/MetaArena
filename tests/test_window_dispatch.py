import unittest

from metaarena.simulation import CONTINUOUS_PLAN, TEAM_PLANS


class DispatchPlaybackTest(unittest.TestCase):
    def setUp(self):
        try:
            import tkinter as tk

            from metaarena.window import GameWindow
        except ImportError as error:
            self.skipTest(f"Tkinter unavailable: {error}")
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk window unavailable: {error}")
        self.addCleanup(self.root.destroy)
        self.root.withdraw()
        self.window = GameWindow(self.root)

    def reach_depletion(self):
        app = self.window
        for _ in range(app.scenario.incident_tick):
            app.advance()
        self.assertTrue(app.needs_dispatch)
        self.assertFalse(app.sim.finished)

    def test_playing_order_resumes_after_any_dispatch_choice(self):
        app = self.window
        for plan in TEAM_PLANS:
            with self.subTest(plan=plan):
                app.load_order(1)
                app.tabs.select(app.review)
                self.reach_depletion()
                self.assertEqual(app.tabs.select(), str(app.controls))
                incident = app.sim.tick
                app.loop()
                self.assertEqual(app.sim.tick, incident)
                app.choices[plan].invoke()
                app.loop()
                self.assertEqual(app.sim.tick, incident + 2)
                self.assertTrue(app.running)
                self.assertFalse(app.sim.finished)

    def test_single_step_stays_paused_after_dispatch(self):
        app = self.window
        self.reach_depletion()
        app.choices[CONTINUOUS_PLAN].invoke()
        tick_after_dispatch = app.sim.tick
        app.loop()
        self.assertEqual(app.sim.tick, tick_after_dispatch)
        self.assertFalse(app.running)
        app.step_button.invoke()
        self.assertEqual(app.sim.tick, tick_after_dispatch + 1)
