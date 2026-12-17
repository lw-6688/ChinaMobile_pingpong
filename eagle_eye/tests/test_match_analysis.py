from pathlib import Path
import json
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "eagle_eye/src"), str(ROOT / "eagle_eye/service")]

from analysis import AnalysisFeed, MatchAnalysis, homography, project


def person(cx, foot_y=380, wrist=None):
    joints = [[cx, 150, 0.9] for _ in range(17)]
    joints[5] = [cx - 40, 150, 0.95]
    joints[6] = [cx + 40, 150, 0.95]
    joints[11] = [cx - 30, 260, 0.9]
    joints[12] = [cx + 30, 260, 0.9]
    joints[15] = [cx - 25, foot_y, 0.9]
    joints[16] = [cx + 25, foot_y, 0.9]
    if wrist:
        joints[9] = [wrist[0], wrist[1], 0.9]
        joints[7] = [wrist[0] - 30, wrist[1] + 20, 0.8]
    return joints


def configured():
    analysis = MatchAnalysis()
    analysis.ingest({"t": "meta", "video_id": "cam", "w": 1000, "h": 600, "fps": 30, "angle": "90"})
    analysis.ingest({"t": "table", "f": 0, "w": 1000, "h": 600,
                     "q": [[100, 100], [900, 100], [900, 500], [100, 500]]})
    return analysis


def wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class HomographyTests(unittest.TestCase):
    def test_maps_corners_center_and_outside(self):
        matrix = homography([(100, 100), (900, 100), (900, 500), (100, 500)],
                            [(0, 0), (1, 0), (1, 1), (0, 1)])
        self.assertAlmostEqual(project(matrix, 100, 100)[0], 0.0)
        self.assertAlmostEqual(project(matrix, 900, 500)[1], 1.0)
        center = project(matrix, 500, 300)
        self.assertAlmostEqual(center[0], 0.5)
        self.assertAlmostEqual(center[1], 0.5)
        outside = project(matrix, 60, 380)
        self.assertLess(outside[0], 0.0)


class MatchAnalysisTests(unittest.TestCase):
    def test_landings_rallies_zones_hits_pose_and_reaction(self):
        analysis = configured()
        snapshot = analysis.snapshot([], None)
        self.assertTrue(snapshot["table"]["ready"])
        self.assertFalse(snapshot["topdown"]["available"])

        analysis.ingest({"t": "pose", "f": 12, "p": [
            person(60, 380, wrist=(180, 220)),
            person(940, 380, wrist=(820, 220))]})
        for frame, x, y in ((10, 160, 220), (12, 180, 220), (14, 160, 220)):
            analysis.ingest({"t": "track", "f": frame, "x": x, "y": y, "c": 0.9})
        snapshot = analysis.snapshot([], None)
        self.assertEqual(len(snapshot["hits"]), 1)
        self.assertEqual(snapshot["hits"][0]["side"], "left")
        self.assertEqual(snapshot["hits"][0]["f"], 12)
        self.assertEqual(snapshot["track"][0][4:], [0.075, 0.3])
        self.assertEqual(snapshot["ball"]["f"], 14)
        self.assertIsNotNone(snapshot["stats"]["speed_mps"])
        self.assertGreater(snapshot["stats"]["max_speed_mps"], 0)

        analysis.ingest({"t": "pose", "f": 24, "p": [
            person(60, 380, wrist=(180, 220)),
            person(900, 380, wrist=(790, 220))]})
        landings = [
            {"frame_id": 40, "x": 300, "y": 200},
            {"frame_id": 70, "x": 700, "y": 300},
            {"frame_id": 300, "x": 500, "y": 300},
        ]
        snapshot = analysis.snapshot(landings, None)
        stats = snapshot["stats"]
        self.assertEqual(stats["landings"], 3)
        self.assertEqual(stats["landings_left"], 1)
        self.assertEqual(stats["landings_right"], 1)
        self.assertEqual(stats["rallies"], 2)
        self.assertEqual(stats["avg_landings"], 1.5)
        self.assertEqual(stats["max_landings"], 2)
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["hits_left"], 1)
        self.assertEqual(stats["recent_rallies"][0]["landings"], 2)
        zones = {(zone["side"], zone["depth"], zone["lateral"]): zone["count"]
                 for zone in stats["zones"]}
        self.assertEqual(zones[("left", "mid", "left")], 1)
        self.assertEqual(zones[("right", "mid", "center")], 1)
        self.assertEqual(zones[("left", "short", "center")], 0)
        self.assertEqual(snapshot["landings"][0]["side"], "left")
        self.assertEqual(snapshot["landings"][0]["depth"], "mid")
        self.assertIsNone(snapshot["landings"][2]["side"])
        self.assertIsNotNone(snapshot["landings"][2]["u"])
        right = snapshot["players"]["right"]
        self.assertTrue(right["present"])
        self.assertAlmostEqual(right["movement"]["distance_m"], 0.14, places=2)
        self.assertAlmostEqual(right["movement"]["speed_mps"], 0.34, places=2)
        self.assertEqual(right["reaction_ms"], 400)
        left = snapshot["players"]["left"]
        self.assertEqual(left["hits"], 1)
        self.assertAlmostEqual(left["average"]["stance"], 0.625, places=3)
        self.assertAlmostEqual(left["average"]["crouch"], 1.5, places=3)
        self.assertEqual(left["posture"]["lean"], 0.0)
        summary = analysis.summary(landings)
        self.assertEqual(summary["rallies"], 2)
        self.assertEqual(summary["hits"], 1)

    def test_hit_near_landing_is_filtered_and_topdown_reported(self):
        analysis = configured()
        analysis.ingest({"t": "pose", "f": 12, "p": [
            person(60, 380, wrist=(180, 220)), person(940, 380)]})
        for frame, x, y in ((10, 160, 220), (12, 180, 220), (14, 160, 220)):
            analysis.ingest({"t": "track", "f": frame, "x": x, "y": y, "c": 0.9})
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            results.mkdir()
            (results / "topdown.jpg").write_bytes(b"\xff\xd8test")
            snapshot = analysis.snapshot(
                [{"frame_id": 13, "x": 300, "y": 200}], tmp)
            self.assertEqual(snapshot["stats"]["hits"], 0)
            self.assertTrue(snapshot["topdown"]["available"])
            self.assertIsNotNone(snapshot["topdown"]["ts"])

    def test_player_position_uses_hip_anchor_and_rejects_distant_people(self):
        analysis = configured()
        analysis.ingest({"t": "pose", "f": 12, "p": [
            person(60, foot_y=620),
            person(2600, foot_y=620),
        ]})
        snapshot = analysis.snapshot([], None)
        left = snapshot["players"]["left"]
        self.assertTrue(left["present"])
        self.assertAlmostEqual(left["pos"][0], -0.05, places=2)
        self.assertAlmostEqual(left["pos"][1], 0.4, places=2)
        self.assertFalse(snapshot["players"]["right"]["present"])

    def test_near_net_landings_stay_neutral(self):
        analysis = configured()
        # table u = (x - 100) / 800; u=0.55 and 0.45 are within 0.06 of the net.
        landings = [
            {"frame_id": 10, "x": 540, "y": 300},  # u=0.55
            {"frame_id": 40, "x": 460, "y": 300},  # u=0.45
            {"frame_id": 70, "x": 600, "y": 300},  # u=0.625
        ]
        snapshot = analysis.snapshot(landings, None)
        sides = [item["side"] for item in snapshot["landings"]]
        self.assertEqual(sides, [None, None, "right"])
        stats = snapshot["stats"]
        self.assertEqual(stats["landings"], 3)
        self.assertEqual(stats["landings_left"], 0)
        self.assertEqual(stats["landings_right"], 1)
        self.assertEqual(sum(zone["count"] for zone in stats["zones"]), 1)

    def test_player_display_snaps_to_table_ends(self):
        analysis = configured()
        left_person = person(60)
        left_person[11] = [30, 560, 0.9]
        left_person[12] = [90, 560, 0.9]
        right_person = person(940)
        right_person[11] = [910, 560, 0.9]
        right_person[12] = [970, 560, 0.9]
        analysis.ingest({"t": "pose", "f": 12, "p": [left_person, right_person]})
        snapshot = analysis.snapshot([], None)
        self.assertEqual(snapshot["players"]["left"]["pos"], [-0.05, 0.5])
        self.assertEqual(snapshot["players"]["right"]["pos"], [1.05, 0.5])

    def test_table_axis_reorients_to_players(self):
        analysis = MatchAnalysis()
        analysis.ingest({"t": "meta", "w": 1000, "h": 600, "fps": 30, "angle": "0"})
        analysis.ingest({"t": "table", "f": 0, "w": 1000, "h": 600,
                         "q": [[100, 100], [100, 500], [900, 500], [900, 100]]})
        analysis.ingest({"t": "pose", "f": 12, "p": [person(60), person(940)]})
        quad = analysis.snapshot([], None)["table"]["quad"]
        dx = quad[1][0] - quad[0][0]
        dy = quad[1][1] - quad[0][1]
        self.assertGreater(abs(dx), abs(dy))
        self.assertGreater(abs(dx), 500)

    def test_table_axis_reorients_for_side_view_perspective(self):
        analysis = MatchAnalysis()
        analysis.ingest({"t": "meta", "w": 960, "h": 540, "fps": 30, "angle": "0"})
        analysis.ingest({"t": "table", "f": 0, "w": 960, "h": 540,
                         "q": [[132.5, 391.9], [260.3, 309.9], [733.9, 302.1], [895.5, 391.5]]})
        analysis.ingest({"t": "pose", "f": 12, "p": [person(180), person(880)]})
        snapshot = analysis.snapshot([{"frame_id": 60, "x": 407, "y": 322}], None)
        quad = snapshot["table"]["quad"]
        dx = quad[1][0] - quad[0][0]
        dy = quad[1][1] - quad[0][1]
        self.assertGreater(abs(dx), 400)
        self.assertLess(abs(dy), 40)
        self.assertAlmostEqual(snapshot["landings"][0]["u"], 0.344, places=2)
        self.assertEqual(snapshot["landings"][0]["side"], "left")

    def test_invalid_table_records_are_ignored(self):
        analysis = MatchAnalysis()
        analysis.ingest({"t": "meta", "w": 1000, "h": 600, "fps": 30, "angle": "45"})
        bad_quads = [
            [[100, 100], [900, 100], [900, 500]],  # wrong point count
            [[100, 100], [900, 100], [500, 300], [100, 500]],  # concave
            [[100, 100], [100, 100], [900, 100], [900, 500]],  # degenerate
            [[-5000, -5000], [9000, -5000], [9000, 6000], [-5000, 6000]],  # far outside frame
        ]
        for quad in bad_quads:
            analysis.ingest({"t": "table", "f": 0, "w": 1000, "h": 600, "q": quad})
        snapshot = analysis.snapshot([], None)
        self.assertFalse(snapshot["table"]["ready"])
        good = configured()
        self.assertTrue(good.snapshot([], None)["table"]["ready"])

    def test_offscreen_landings_not_classified(self):
        analysis = configured()
        landings = [
            {"frame_id": 10, "x": 300, "y": 200},
            {"frame_id": 40, "x": 700, "y": 300},
            {"frame_id": 70, "x": -400, "y": -300},
        ]
        snapshot = analysis.snapshot(landings, None)
        stats = snapshot["stats"]
        self.assertEqual(stats["landings"], 3)
        self.assertEqual(stats["landings_unplaced"], 0)
        self.assertEqual(stats["landings_left"], 2)
        self.assertEqual(stats["landings_right"], 1)
        self.assertEqual(sum(zone["count"] for zone in stats["zones"]), 3)
        self.assertEqual(len(snapshot["landings"]), 3)
        outside = snapshot["landings"][-1]
        self.assertEqual(outside["u"], 0.0)
        self.assertEqual(outside["v"], 0.0)
        self.assertEqual(outside["side"], "left")

    def test_marginal_edge_landings_are_clamped_onto_table(self):
        analysis = configured()
        snapshot = analysis.snapshot([{"frame_id": 10, "x": 95, "y": 300}], None)
        landing = snapshot["landings"][0]
        self.assertEqual(landing["u"], 0.0)
        self.assertEqual(landing["side"], "left")
        self.assertEqual(snapshot["stats"]["landings"], 1)

    def test_landings_without_table_and_reset(self):
        analysis = MatchAnalysis()
        analysis.ingest({"t": "meta", "w": 1000, "h": 600, "fps": 30})
        snapshot = analysis.snapshot([{"frame_id": 10, "x": 100, "y": 100},
                                      {"frame_id": 20, "x": 200, "y": 100}], None)
        self.assertFalse(snapshot["table"]["ready"])
        self.assertEqual(snapshot["stats"]["landings"], 0)
        self.assertEqual(snapshot["stats"]["landings_unplaced"], 2)
        self.assertEqual(snapshot["stats"]["rallies"], 0)
        self.assertEqual(snapshot["landings"], [])
        analysis.reset()
        self.assertEqual(analysis.track_count, 0)
        self.assertEqual(analysis.summary([])["landings"], 0)


class AnalysisFeedTests(unittest.TestCase):
    def test_tail_partial_lines_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "analysis.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            records = []
            feed = AnalysisFeed(on_record=records.append, poll=0.02)
            try:
                feed.set_path(path)
                line = json.dumps({"t": "track", "f": 1, "x": 10, "y": 20, "c": 0.9}) + "\n"
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(line[:12])
                self.assertFalse(wait_until(lambda: len(records) > 0, timeout=0.12))
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(line[12:])
                self.assertTrue(wait_until(lambda: len(records) == 1))
                with path.open("a", encoding="utf-8") as handle:
                    handle.write("not-json\n")
                self.assertTrue(wait_until(lambda: feed.errors == 1))
                self.assertEqual(feed.records, 1)
                self.assertEqual(records[0]["f"], 1)
                feed.set_path(None)
                self.assertEqual(feed.records, 0)
                self.assertEqual(feed.errors, 0)
            finally:
                feed.close()


if __name__ == "__main__":
    unittest.main()
