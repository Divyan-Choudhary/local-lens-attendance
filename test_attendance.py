"""Tests for Local Lens Facial Recognition & Attendance System."""
from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from PIL import Image, ImageDraw

TEST_DIR = tempfile.TemporaryDirectory()
os.environ["LOCAL_LENS_ATTENDANCE_DATA"] = TEST_DIR.name

import app as attendance_app  # noqa: E402


def make_jpeg_bytes(seed: int = 0) -> bytes:
    """Create a textured JPEG image (varying by seed so consecutive frames differ)."""
    img = Image.new("RGB", (240, 240), color=(90 + (seed * 7) % 40, 120, 160))
    draw = ImageDraw.Draw(img)
    # Draw textured features so gradient sharpness check passes
    for x in range(40, 200, 12):
        draw.line([(x, 40), (x + 6, 200)], fill=(20 + seed * 5, 220, 180), width=2)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def make_data_url(seed: int = 0) -> str:
    b64 = base64.b64encode(make_jpeg_bytes(seed)).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def make_landmarks(ear_open: bool = True, yaw_shift: int = 0) -> dict:
    """Return synthetic 68-point facial landmarks with controllable blink (EAR) & yaw."""
    eye_dy = 4 if ear_open else 1
    return {
        "chin": [(40 + i * 10, 180) for i in range(17)],
        "left_eyebrow": [(65 + i * 6, 70) for i in range(5)],
        "right_eyebrow": [(135 + i * 6, 70) for i in range(5)],
        "nose_bridge": [(120 + yaw_shift, 85 + i * 8) for i in range(4)],
        "nose_tip": [(114 + yaw_shift + i * 3, 120) for i in range(5)],
        "left_eye": [
            (70, 90),
            (76, 90 - eye_dy),
            (84, 90 - eye_dy),
            (90, 90),
            (84, 90 + eye_dy),
            (76, 90 + eye_dy),
        ],
        "right_eye": [
            (140, 90),
            (146, 90 - eye_dy),
            (154, 90 - eye_dy),
            (160, 90),
            (154, 90 + eye_dy),
            (146, 90 + eye_dy),
        ],
        "top_lip": [(95, 145), (110, 142), (125, 142), (140, 145)],
        "bottom_lip": [(95, 152), (110, 156), (125, 156), (140, 152)],
    }


class AttendanceTests(unittest.TestCase):
    def setUp(self) -> None:
        for p in Path(TEST_DIR.name).glob("**/*"):
            if p.is_file():
                p.unlink()
        attendance_app._ACTIVE_CHALLENGES.clear()
        attendance_app._LOGIN_FAILURES.clear()
        attendance_app.ensure_storage()
        self.client = TestClient(attendance_app.app)
        # Set up Admin session for test client
        setup_res = self.client.post("/api/admin/setup", data={"password": "admin-secret-123"})
        self.assertEqual(setup_res.status_code, 200, setup_res.text)

    def _enroll_person(self, name: str = "Divyan Choudhary", identifier: str = "23BCON1995") -> tuple[str, np.ndarray]:
        fake_vec = np.ones(128, dtype=np.float64) * 0.25
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[fake_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", return_value=[make_landmarks(True, 0)]),
        ):
            res = self.client.post(
                "/api/enroll",
                data={"name": name, "identifier": identifier},
                files={"file": ("face.jpg", make_jpeg_bytes(1), "image/jpeg")},
            )
            self.assertEqual(res.status_code, 200, res.text)
            body = res.json()["person"]
            self.assertIn("eye_to_nose_ratio", body["feature_map"])
            return body["id"], fake_vec

    def test_static_photo_rejected_for_attendance(self) -> None:
        self._enroll_person()
        res = self.client.post(
            "/api/recognize",
            files={"file": ("photo.jpg", make_jpeg_bytes(1), "image/jpeg")},
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("Static photos are not accepted", res.json()["detail"])

    def test_frozen_frames_rejected_as_spoof(self) -> None:
        self._enroll_person()
        identical_frame = make_data_url(1)
        frames = [identical_frame for _ in range(6)]
        res = self.client.post(
            "/api/recognize",
            data={"frames_base64": json.dumps(frames)},
        )
        self.assertEqual(res.status_code, 403, res.text)
        self.assertIn("static or frozen", res.json()["detail"].lower())

    def test_no_blink_photo_movement_rejected(self) -> None:
        _, fake_vec = self._enroll_person()
        frames = [make_data_url(i) for i in range(6)]
        # All frames have open eyes (no blink) even with slight yaw shift
        landmarks_seq = [[make_landmarks(ear_open=True, yaw_shift=i)] for i in range(6)]
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[fake_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", side_effect=landmarks_seq),
        ):
            res = self.client.post(
                "/api/recognize",
                data={"frames_base64": json.dumps(frames)},
            )
            self.assertEqual(res.status_code, 403, res.text)
            self.assertIn("no natural eye blink", res.json()["detail"].lower())

    def test_swapped_face_mid_scan_rejected(self) -> None:
        _, fake_vec = self._enroll_person()
        other_vec = np.ones(128, dtype=np.float64) * 0.95
        frames = [make_data_url(i) for i in range(6)]
        enc_seq = [[fake_vec], [fake_vec], [other_vec], [other_vec], [other_vec], [other_vec]]
        landmarks_seq = [[make_landmarks(ear_open=(i != 2), yaw_shift=i)] for i in range(6)]
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", side_effect=enc_seq),
            patch.object(attendance_app.face_recognition, "face_landmarks", side_effect=landmarks_seq),
        ):
            res = self.client.post(
                "/api/recognize",
                data={"frames_base64": json.dumps(frames)},
            )
            self.assertEqual(res.status_code, 403, res.text)
            self.assertIn("face changed", res.json()["detail"].lower())

    def test_live_liveness_pass_marks_attendance_and_prevents_duplicate(self) -> None:
        person_id, fake_vec = self._enroll_person()
        ch = self.client.get("/api/liveness/challenge").json()
        token = ch["challenge_token"]

        frames = [make_data_url(i) for i in range(6)]
        # Frame 2 & 3 blink; yaw shifts naturally across frames
        landmarks_seq = [
            [make_landmarks(ear_open=(i not in (2, 3)), yaw_shift=i * 2)]
            for i in range(6)
        ]

        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[fake_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", side_effect=landmarks_seq),
        ):
            rec1 = self.client.post(
                "/api/recognize",
                data={"frames_base64": json.dumps(frames), "challenge_token": token},
            )
            self.assertEqual(rec1.status_code, 200, rec1.text)
            body1 = rec1.json()
            self.assertTrue(body1["liveness_verified"])
            self.assertGreater(body1["liveness_score"], 60.0)
            matched1 = body1["matched"][0]
            self.assertEqual(matched1["name"], "Divyan Choudhary")
            self.assertFalse(matched1["already_marked"])
            self.assertEqual(matched1["confidence"], 100.0)
            self.assertGreater(matched1["feature_similarity"], 85.0)

        # Second scan same day reports already_marked=True
        ch2 = self.client.get("/api/liveness/challenge").json()
        landmarks_seq2 = [
            [make_landmarks(ear_open=(i not in (2, 3)), yaw_shift=i * 2)]
            for i in range(6)
        ]
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[fake_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", side_effect=landmarks_seq2),
        ):
            rec2 = self.client.post(
                "/api/recognize",
                data={"frames_base64": json.dumps(frames), "challenge_token": ch2["challenge_token"]},
            )
            self.assertEqual(rec2.status_code, 200, rec2.text)
            self.assertTrue(rec2.json()["matched"][0]["already_marked"])

        # Attendance log, saved dates, person history, and CSV export
        att = self.client.get("/api/attendance").json()
        self.assertEqual(att["present_count"], 1)
        self.assertEqual(att["absent_count"], 0)
        self.assertEqual(att["records"][0]["person_name"], "Divyan Choudhary")
        self.assertGreater(att["records"][0]["liveness_score"], 60.0)
        self.assertGreater(att["records"][0]["feature_similarity"], 85.0)

        dates = self.client.get("/api/attendance/dates").json()["dates"]
        self.assertEqual(len(dates), 1)
        self.assertEqual(dates[0]["present_count"], 1)

        hist = self.client.get(f"/api/attendance/person/{person_id}").json()["records"]
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["person_name"], "Divyan Choudhary")

        csv_res = self.client.get("/api/attendance/export")
        self.assertEqual(csv_res.status_code, 200)
        self.assertIn("Divyan Choudhary", csv_res.text)
        self.assertIn("Liveness (%)", csv_res.text)
        self.assertIn("Feature Match (%)", csv_res.text)

        # Daily Excel export
        xlsx_daily = self.client.get("/api/attendance/export/excel?mode=daily")
        self.assertEqual(xlsx_daily.status_code, 200)
        wb_daily = load_workbook(io.BytesIO(xlsx_daily.content))
        self.assertIn("Daily Register", wb_daily.sheetnames)
        ws_daily = wb_daily["Daily Register"]
        self.assertEqual(ws_daily.cell(row=2, column=2).value, "Divyan Choudhary")
        self.assertEqual(ws_daily.cell(row=2, column=4).value, "Present")

        # Monthly Excel export
        xlsx_monthly = self.client.get("/api/attendance/export/excel?mode=monthly")
        self.assertEqual(xlsx_monthly.status_code, 200)
        wb_monthly = load_workbook(io.BytesIO(xlsx_monthly.content))
        self.assertEqual(wb_monthly.sheetnames, ["Monthly Summary", "Detailed Logs"])
        ws_sum = wb_monthly["Monthly Summary"]
        self.assertEqual(ws_sum.cell(row=2, column=1).value, "Divyan Choudhary")
        self.assertEqual(ws_sum.cell(row=2, column=3).value, 1)
        self.assertEqual(ws_sum.cell(row=2, column=5).value, 100.0)

        # Delete person
        del_res = self.client.delete(f"/api/people/{person_id}")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(self.client.get("/api/people").json()["people"], [])

    def test_daily_register_tracks_absent_enrolled_people(self) -> None:
        self._enroll_person("Alice", "ID-01")
        att = self.client.get("/api/attendance").json()
        self.assertEqual(att["total_enrolled"], 1)
        self.assertEqual(att["present_count"], 0)
        self.assertEqual(att["absent_count"], 1)
        self.assertEqual(att["absent"][0]["person_name"], "Alice")
        self.assertEqual(att["absent"][0]["status"], "Absent")

    def test_no_face_rejected_on_enroll(self) -> None:
        with patch.object(attendance_app.face_recognition, "face_locations", return_value=[]):
            res = self.client.post(
                "/api/enroll",
                data={"name": "No Face"},
                files={"file": ("blank.jpg", make_jpeg_bytes(), "image/jpeg")},
            )
            self.assertEqual(res.status_code, 400)
            self.assertIn("No face detected", res.json()["detail"])

    def test_admin_lock_blocks_unauthorized_changes(self) -> None:
        # Anonymous client without admin cookie
        anon = TestClient(attendance_app.app)
        self.assertEqual(anon.post("/api/enroll", data={"name": "Hacker"}, files={"file": ("f.jpg", make_jpeg_bytes(), "image/jpeg")}).status_code, 401)
        self.assertEqual(anon.delete("/api/people/nonexistent").status_code, 401)
        self.assertEqual(anon.delete("/api/attendance/nonexistent").status_code, 401)
        self.assertEqual(anon.get("/api/attendance/export").status_code, 401)
        self.assertEqual(anon.get("/api/attendance/export/excel?mode=daily").status_code, 401)
        self.assertEqual(anon.get("/api/attendance/export/excel?mode=monthly").status_code, 401)
        # Second setup attempt rejected
        self.assertEqual(anon.post("/api/admin/setup", data={"password": "other-password"}).status_code, 409)
        # Wrong password rejected and locks out after 5 tries
        for _ in range(4):
            self.assertEqual(anon.post("/api/admin/login", data={"password": "wrong-pw"}).status_code, 401)
        self.assertEqual(anon.post("/api/admin/login", data={"password": "wrong-pw"}).status_code, 429)

    def test_haircut_shave_template_update_matches_new_look(self) -> None:
        person_id, _ = self._enroll_person("Divyan", "23BCON1995")
        shaved_vec = np.ones(128, dtype=np.float64) * 0.36
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[shaved_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", return_value=[make_landmarks(True, 0)]),
        ):
            t_res = self.client.post(
                f"/api/people/{person_id}/templates",
                data={"label": "clean-shaven"},
                files={"file": ("shaved.jpg", make_jpeg_bytes(2), "image/jpeg")},
            )
            self.assertEqual(t_res.status_code, 200, t_res.text)
            self.assertEqual(t_res.json()["template_count"], 2)

        ch = self.client.get("/api/liveness/challenge").json()
        frames = [make_data_url(i) for i in range(6)]
        landmarks_seq = [[make_landmarks(ear_open=(i not in (2, 3)), yaw_shift=i * 2)] for i in range(6)]
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[shaved_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", side_effect=landmarks_seq),
        ):
            rec = self.client.post(
                "/api/recognize",
                data={"frames_base64": json.dumps(frames), "challenge_token": ch["challenge_token"]},
            )
            self.assertEqual(rec.status_code, 200, rec.text)
            self.assertEqual(rec.json()["matched"][0]["confidence"], 100.0)

    def test_duplicate_face_enrollment_rejected(self) -> None:
        _, fake_vec = self._enroll_person("Divyan", "23BCON1995")
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[fake_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", return_value=[make_landmarks(True, 0)]),
        ):
            dup = self.client.post(
                "/api/enroll",
                data={"name": "Divyan Duplicate", "identifier": "9999"},
                files={"file": ("dup.jpg", make_jpeg_bytes(2), "image/jpeg")},
            )
            self.assertEqual(dup.status_code, 409)
            self.assertIn("already enrolled as Divyan", dup.json()["detail"])

    def test_admin_face_setup_and_liveness_unlock_isolated_from_regular_users(self) -> None:
        admin_vec = np.ones(128, dtype=np.float64) * 0.15
        regular_vec = np.ones(128, dtype=np.float64) * 0.85

        # Unauthenticated client cannot register Admin face
        anon = TestClient(attendance_app.app)
        self.assertEqual(
            anon.post("/api/admin/face", files={"file": ("a.jpg", make_jpeg_bytes(), "image/jpeg")}).status_code,
            401,
        )

        # Enroll a regular user (must NOT grant Admin access)
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[regular_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", return_value=[make_landmarks(True, 0)]),
        ):
            self.assertEqual(
                self.client.post(
                    "/api/enroll",
                    data={"name": "Regular User"},
                    files={"file": ("u.jpg", make_jpeg_bytes(2), "image/jpeg")},
                ).status_code,
                200,
            )

        # Admin registers their separate Admin face
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[admin_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", return_value=[make_landmarks(True, 0)]),
        ):
            reg = self.client.post(
                "/api/admin/face",
                files={"file": ("admin.jpg", make_jpeg_bytes(3), "image/jpeg")},
            )
            self.assertEqual(reg.status_code, 200, reg.text)
            self.assertTrue(reg.json()["face_configured"])

        # Regular user's live face scan is rejected for Admin unlock
        frames = [make_data_url(i) for i in range(6)]
        landmarks_seq = [[make_landmarks(ear_open=(i not in (2, 3)), yaw_shift=i * 2)] for i in range(6)]
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[regular_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", side_effect=landmarks_seq),
        ):
            denied = anon.post("/api/admin/face-login", data={"frames_base64": json.dumps(frames)})
            self.assertEqual(denied.status_code, 401)

        # Admin's live face scan unlocks Admin session
        ch = anon.get("/api/liveness/challenge").json()
        landmarks_seq2 = [[make_landmarks(ear_open=(i not in (2, 3)), yaw_shift=i * 2)] for i in range(6)]
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[admin_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", side_effect=landmarks_seq2),
        ):
            ok = anon.post(
                "/api/admin/face-login",
                data={"frames_base64": json.dumps(frames), "challenge_token": ch["challenge_token"]},
            )
            self.assertEqual(ok.status_code, 200, ok.text)
            self.assertTrue(ok.json()["authenticated"])
            self.assertEqual(anon.get("/api/attendance/export").status_code, 200)

    def test_auto_admin_unlock_via_recognize_even_with_zero_people(self) -> None:
        admin_vec = np.ones(128, dtype=np.float64) * 0.12
        stranger_vec = np.ones(128, dtype=np.float64) * 0.88
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[admin_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", return_value=[make_landmarks(True, 0)]),
        ):
            self.assertEqual(
                self.client.post("/api/admin/face", files={"file": ("a.jpg", make_jpeg_bytes(1), "image/jpeg")}).status_code,
                200,
            )

        anon = TestClient(attendance_app.app)
        frames = [make_data_url(i) for i in range(6)]
        landmarks_seq = [[make_landmarks(ear_open=(i not in (2, 3)), yaw_shift=i * 2)] for i in range(6)]
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[stranger_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", side_effect=landmarks_seq),
        ):
            res_stranger = anon.post("/api/recognize", data={"frames_base64": json.dumps(frames)})
            self.assertEqual(res_stranger.status_code, 200, res_stranger.text)
            self.assertFalse(res_stranger.json()["admin_unlocked"])
            self.assertFalse(anon.get("/api/admin/status").json()["authenticated"])

        landmarks_seq2 = [[make_landmarks(ear_open=(i not in (2, 3)), yaw_shift=i * 2)] for i in range(6)]
        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[admin_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", side_effect=landmarks_seq2),
        ):
            res_admin = anon.post("/api/recognize", data={"frames_base64": json.dumps(frames)})
            self.assertEqual(res_admin.status_code, 200, res_admin.text)
            self.assertTrue(res_admin.json()["admin_unlocked"])
            self.assertTrue(anon.get("/api/admin/status").json()["authenticated"])

    def test_stress_concurrent_scans_and_20_person_db(self) -> None:
        target_vec = None
        for idx in range(20):
            vec = np.zeros(128, dtype=np.float64)
            vec[idx] = 1.0
            if idx == 7:
                target_vec = vec
            with (
                patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
                patch.object(attendance_app.face_recognition, "face_encodings", return_value=[vec]),
                patch.object(attendance_app.face_recognition, "face_landmarks", return_value=[make_landmarks(True, 0)]),
            ):
                r = self.client.post(
                    "/api/enroll",
                    data={"name": f"Person {idx}", "identifier": f"ID-{idx:02d}"},
                    files={"file": ("p.jpg", make_jpeg_bytes(idx), "image/jpeg")},
                )
                self.assertEqual(r.status_code, 200, r.text)

        frames = [make_data_url(i) for i in range(6)]
        landmarks_list = [make_landmarks(ear_open=(i not in (2, 3)), yaw_shift=i * 2) for i in range(6)]

        def _scan_once(i: int) -> int:
            c = TestClient(attendance_app.app)
            return c.post("/api/recognize", data={"frames_base64": json.dumps(frames)}).status_code

        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[target_vec]),
            patch.object(
                attendance_app.face_recognition,
                "face_landmarks",
                side_effect=lambda *args, **kwargs: [landmarks_list[2]] if kwargs.get("face_locations") and int(np.mean(args[0])) % 2 == 0 else [landmarks_list[0]],
            ),
        ):
            # Simpler deterministic landmark mock for concurrent threads: alternate open/blink per frame
            pass

        call_counter = {"n": 0}
        def _thread_safe_landmarks(*_args, **_kwargs):
            idx = call_counter["n"] % 6
            call_counter["n"] += 1
            return [landmarks_list[idx]]

        with (
            patch.object(attendance_app.face_recognition, "face_locations", return_value=[(30, 190, 190, 40)]),
            patch.object(attendance_app.face_recognition, "face_encodings", return_value=[target_vec]),
            patch.object(attendance_app.face_recognition, "face_landmarks", side_effect=_thread_safe_landmarks),
        ):
            with ThreadPoolExecutor(max_workers=5) as pool:
                statuses = list(pool.map(_scan_once, range(10)))

        self.assertTrue(all(s == 200 for s in statuses), f"Unexpected statuses: {statuses}")
        att = self.client.get("/api/attendance").json()
        self.assertEqual(att["total_enrolled"], 20)
        self.assertEqual(att["present_count"], 1)
        self.assertEqual(att["records"][0]["person_name"], "Person 7")


if __name__ == "__main__":
    unittest.main()
