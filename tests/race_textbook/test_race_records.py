"""Acceptance cases for the isolated synthetic one-race preparation plan."""

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from race_textbook.race_records import Delivery, JST, RaceRecords

RACE = "2099010405010101"
OTHER = "2099010405010102"
DAY = date(2099, 1, 4)
T = datetime(2099, 1, 4, 9, tzinfo=JST)
EARLY = T - timedelta(hours=1)
LATE = T + timedelta(days=2)
A, B, C, X = (f"{n:010}" for n in range(1, 5))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def day(offset):
    return (DAY - timedelta(days=offset)).strftime("%Y%m%d")


def fixed(kind, kubun, size, fields):
    """Build literal fixed-width fixture bytes at one-based SDK positions."""
    data = bytearray(b" " * size)
    for pos, value in [(1, kind), (3, kubun), (4, "20990103"), *fields]:
        raw = value.encode("cp932")
        data[pos-1:pos-1+len(raw)] = raw
    data[-2:] = b"\r\n"
    assert len(data) == size
    return bytes(data)


def ra(condition="005", kubun="2", count=3):
    return fixed("RA", kubun, 1272, [(12, RACE), (635, condition), (882, f"{count:02}")])


def se(horse, number, trainer, jockey, *, race=RACE, kubun="2"):
    name = "アオ" if horse in (A, B) else "シロ"
    return fixed("SE", kubun, 555, [(12, race), (29, number), (31, horse), (41, name),
                                    (86, trainer), (297, jockey)])


ROSTER = (se(A, "01", "00001", "00011"), se(B, "02", "00002", "00012"), se(C, "03", "00001", "00013"))


def workout(horse, offset, time, kind, centre, *, last="121", kubun="1"):
    fields = [(12, centre), (13, day(offset)), (21, time), (25, horse)]
    if kind == "HC":
        fields += [(35, "0500" "130" "0370" "125" "0245" "124" + last)]
        return fixed("HC", kubun, 60, fields)
    fields += [(35, "210"), (38, "0000" "000" "1130" "130" "1000" "130" "0870" "130"
                                "0740" "130" "0610" "130" "0480" "120" "0360" "120" "0240" "119" + last)]
    return fixed("WC", kubun, 105, fields)


# Independent intended logical rows, including repeated minutes on the eve.
PLAN = ((A, 21, "0615", "HC", "0"), (A, 13, "0620", "WC", "1"), (A, 7, "0625", "WC", "1"),
        (A, 6, "0630", "HC", "0"), (A, 1, "0600", "HC", "0"), (A, 1, "0609", "HC", "0"),
        (A, 1, "0700", "WC", "1"), (B, 2, "0640", "WC", "1"))


def unit(offset, kind, centre):
    return f"{day(offset)}/{kind}/{centre}"


def shipment(key, records, *, edition=1, published=EARLY, received=EARLY):
    payloads = tuple(records)
    return Delivery(key, edition, published, received, payloads, tuple(sorted(digest(r) for r in payloads)))


def source(condition="005"):
    card = shipment("card", (ra(condition), *ROSTER, se(X, "04", "00003", "00014", race=OTHER)))
    batches = [card]
    for n in range(21, 0, -1):
        for kind in ("HC", "WC"):
            for centre in ("0", "1"):
                rows = [workout(*spec) for spec in PLAN if (spec[1], spec[3], spec[4]) == (n, kind, centre)]
                if (n, kind, centre) == (6, "HC", "0"):
                    rows.append(workout(X, n, "0631", kind, centre))
                batches.append(shipment(unit(n, kind, centre), rows))
    for n in (22, 0):
        batches.append(shipment(unit(n, "HC", "0"), [workout(A, n, "0600", "HC", "0")]))
    return batches


def changed(batches, key, replacement):
    return [replacement(b) if b.unit == key else b for b in batches]


def horses(report):
    return {h["blood_registration_no"]: h for h in report["horses"]}


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/work")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "race.sqlite3"
        self.store = RaceRecords(self.path, RACE)
        self.addCleanup(lambda: self.store.close())

    def reopen(self):
        self.store.close()
        self.store = RaceRecords(self.path, RACE)

    def test_exact_rows_and_unit_inventory(self):
        self.store.ingest(source())
        report = self.store.query(T)
        self.assertEqual(report["race_condition_code"], "005")
        rows = horses(report)
        self.assertEqual(set(rows), {A, B, C})
        expected = sorted((h, k, c, day(n), t) for h, n, t, k, c in PLAN)
        actual = sorted((r["blood_registration_no"], r["record_kind"], r["training_center"],
                         r["workout_date"], r["workout_time"]) for h in rows.values() for r in h["workouts"])
        self.assertEqual(actual, expected)
        self.assertEqual(len(report["coverage"]), 84)
        for proof in report["coverage"].values():
            self.assertEqual(proof["reasons"], [])
            self.assertEqual(proof["expected"], proof["received"])
            self.assertEqual(proof["checked"], proof["received"])
            self.assertEqual(proof["received"], sum(proof[k] for k in ("excluded", "duplicates", "committed", "quarantined")))
        mixed = report["coverage"][unit(6, "HC", "0")]
        self.assertEqual((mixed["checked"], mixed["committed"]), (2, 1))
        hill = rows[A]["workouts"][0]
        self.assertEqual(hill["lap_time_tenths"], [130, 125, 124, 121])
        self.assertEqual(hill["cumulative_time_tenths"], [500, 370, 245])
        wood = rows[A]["workouts"][1]
        self.assertEqual((wood["wood_course"], wood["wood_direction"]), ("2", "1"))
        self.assertEqual(len(wood["lap_time_tenths"]), 10)
        self.assertIsNone(wood["lap_time_tenths"][0])
        self.assertIsNone(wood["cumulative_time_tenths"][0])
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM records WHERE item LIKE ?", (X+"%",)).fetchone()[0], 0)

    def test_joins_views_and_reopen(self):
        self.store.ingest(source())
        self.reopen()
        rows = horses(self.store.query(T))
        self.assertEqual(rows[A]["horse_name"], rows[B]["horse_name"])
        for view, counts in {"all": (7, 1, 0), "final": (4, 1, 0), "week_prior": (2, 0, 0),
                             "weekends": (5, 0, 0), "eve_hill": (2, 0, 0), "eve_all": (3, 0, 0)}.items():
            with self.subTest(view=view):
                values = self.store.query(T, view=view)["horses"]
                self.assertEqual(tuple(v["confirmed_total"] for v in values), counts)
        for week, count in ((1, 1), (2, 0)):
            self.assertEqual(horses(self.store.query(T, view="weekends", weekend_weeks_back=week))[A]["observed"], count)
        self.assertEqual(set(horses(self.store.query(T, entry_trainer_code="00001"))), {A, C})
        self.assertEqual(set(horses(self.store.query(T, entry_jockey_code="00012"))), {B})
        self.assertEqual(self.store.query(T, race_condition_code="701")["horses"], [])
        with tempfile.TemporaryDirectory(dir="/work") as other:
            store = RaceRecords(Path(other)/"race.sqlite3", RACE)
            try:
                store.ingest(source(condition="701"))
                self.assertEqual(len(store.query(T, race_condition_code="701")["horses"]), 3)
            finally:
                store.close()

    def test_historical_and_retrospective_evidence(self):
        key = unit(7, "WC", "1")
        for publication in (None, EARLY):
            with self.subTest(publication=publication), tempfile.TemporaryDirectory(dir="/work") as directory:
                store = RaceRecords(Path(directory)/"race.sqlite3", RACE)
                try:
                    store.ingest(changed(source(), key, lambda b: replace(b, source_available_at=publication, received_at=LATE)))
                    prior = horses(store.query(T))[A]
                    self.assertEqual(prior["observed"], 6)
                    self.assertIsNone(prior["confirmed_total"])
                    retro = horses(store.query(LATE, retrospective=True, availability_at=T))[A]
                    self.assertEqual(retro["observed"], 7)
                    row = next(r for r in retro["workouts"] if r["workout_date"] == day(7))
                    self.assertEqual(row["source_at_cutoff"], "unknown" if publication is None else "by_cutoff")
                    self.assertEqual(row["receipt_at_cutoff"], "after_cutoff")
                finally:
                    store.close()

    def test_corrections_deletions_missing_clock_and_jockey(self):
        batches = source()
        self.store.ingest(batches)
        key = unit(1, "HC", "0")
        correction = shipment(key, [workout(A, 1, "0600", "HC", "0", last="000"),
                                    workout(A, 1, "0609", "HC", "0", kubun="0")],
                              edition=2, published=LATE, received=LATE)
        card = shipment("card", [ra(), se(A, "01", "00001", "00099"), *ROSTER[1:]],
                        edition=2, published=LATE, received=LATE)
        self.store.ingest([card, correction, correction])
        prior = horses(self.store.query(T, view="eve_hill"))[A]
        later = horses(self.store.query(LATE, view="eve_hill"))[A]
        self.assertEqual((prior["confirmed_total"], prior["entry_jockey_code"]), (2, "00011"))
        self.assertEqual((later["confirmed_total"], later["entry_jockey_code"]), (1, "00099"))
        self.assertEqual(prior["workouts"][0]["lap_time_tenths"][-1], 121)
        self.assertIsNone(later["workouts"][0]["lap_time_tenths"][-1])

    def test_zero_requires_complete_inventory(self):
        key = unit(15, "WC", "0")
        self.store.ingest(changed(source(), key, lambda b: replace(b, expected=None)))
        report = self.store.query(T)
        rows = horses(report)
        self.assertEqual(report["coverage"][key]["reasons"], ["inventory_unknown"])
        self.assertEqual((rows[C]["observed"], rows[C]["confirmed_total"], rows[C]["coverage_status"]), (0, None, "unknown"))
        self.assertEqual((rows[A]["observed"], rows[A]["confirmed_total"], rows[A]["coverage_status"]), (7, None, "partial"))
        self.assertEqual(horses(self.store.query(T, view="eve_hill"))[C]["confirmed_total"], 0)
        self.store.ingest([shipment(key, [])])
        self.assertEqual(horses(self.store.query(T))[C]["coverage_status"], "confirmed_zero")

    def test_quarantine_and_conflicts(self):
        self.store.ingest(source())
        key = unit(1, "HC", "0")
        good = workout(A, 1, "0600", "HC", "0")
        faults = [(shipment(key, [b"HC"]), "short_record"),
                  (replace(shipment(key, [good]), layout="other"), "unsupported_layout"),
                  (shipment(key, [workout("0000000000", 1, "0600", "HC", "0")]), "invalid_identity_or_field"),
                  (shipment(key, [good, workout(A, 1, "0600", "HC", "0", last="199")]), "conflicting_identity"),
                  (replace(shipment(key, [good]), records=()), "inventory_mismatch"),
                  (replace(shipment(key, [good]), finished=False), "interrupted")]
        for version, (fault, reason) in enumerate(faults, 2):
            with self.subTest(reason=reason):
                self.store.ingest([replace(fault, edition=version)])
                report = self.store.query(T)
                self.assertIn(reason, report["coverage"][key]["reasons"])
                self.assertIsNone(horses(report)[C]["confirmed_total"])
        self.store.ingest([replace(shipment(key, [good]), edition=None)])
        self.assertEqual(self.store.query(T)["coverage"][key]["reasons"], ["version_order_unknown"])

    def test_conflicting_manifests_and_retry_evidence(self):
        self.store.ingest(source())
        key = unit(1, "HC", "0")
        good = workout(A, 1, "0600", "HC", "0")
        full = shipment(key, [good, good], edition=2)
        self.store.ingest([replace(full, records=(good,), finished=False)])
        self.assertIsNone(horses(self.store.query(T))[C]["confirmed_total"])
        self.store.ingest([replace(full, received_at=LATE)])
        proof = self.store.query(LATE)["coverage"][key]
        self.assertEqual((proof["reasons"], proof["committed"], proof["duplicates"]), ([], 1, 1))
        line = horses(self.store.query(LATE, view="eve_hill"))[A]["workouts"][0]
        self.assertEqual(line["received_at"], EARLY.isoformat(timespec="microseconds"))
        self.store.ingest([shipment(key, [], edition=2, published=LATE, received=LATE)])
        self.assertEqual(self.store.query(LATE)["coverage"][key]["reasons"], ["conflicting_manifest"])

    def test_workout_received_before_card_and_unknown_newer_publication(self):
        key = unit(7, "WC", "1")
        earlier = EARLY - timedelta(days=1)
        self.store.ingest(changed(source(), key, lambda b: replace(b, source_available_at=earlier, received_at=earlier)))
        self.assertFalse(self.store.query(earlier)["horses"])
        self.assertEqual(horses(self.store.query(T))[A]["confirmed_total"], 7)
        self.store.ingest([shipment(key, [workout(A, 7, "0625", "WC", "1", last="199")],
                                    edition=2, published=None, received=LATE)])
        past = self.store.query(LATE)
        self.assertIn("source_time_unknown", past["coverage"][key]["reasons"])
        self.assertIsNone(horses(past)[A]["confirmed_total"])
        line = next(r for r in horses(past)[A]["workouts"] if r["workout_date"] == day(7))
        self.assertEqual(line["lap_time_tenths"][-1], 121)
        retro = self.store.query(LATE, retrospective=True, availability_at=T)
        line = next(r for r in horses(retro)[A]["workouts"] if r["workout_date"] == day(7))
        self.assertEqual((line["lap_time_tenths"][-1], line["source_at_cutoff"]), (199, "unknown"))

    def test_invalid_cards_and_missing_staff(self):
        invalid = [
            ([ra(kubun="7"), *ROSTER], "entry_card_unavailable"),
            ([ra(), ROSTER[0], ROSTER[1], se("0000000000", "03", "00001", "00013")], "invalid_identity_or_field"),
            ([ra(), ROSTER[0], ROSTER[1], se(C, "02", "00001", "00013")], "conflicting_entry_number"),
            ([ra(), ROSTER[0], ROSTER[1], se(A, "03", "00001", "00013")], "conflicting_identity"),
            ([ra(), *ROSTER[:2]], "entry_count_mismatch")]
        for version, (records, reason) in enumerate(invalid, 1):
            self.store.ingest([replace(shipment("card", records), edition=version)])
            q = self.store.query(T)
            self.assertEqual(q["horses"], [])
            self.assertIn(reason, q["card"]["reasons"])
        self.store.ingest([replace(shipment("card", [ra(), se(A, "07", "00000", "     "), *ROSTER[1:]]), edition=6)])
        entry = horses(self.store.query(T))[A]
        self.assertEqual(entry["entry_number"], "07")
        self.assertIsNone(entry["entry_trainer_code"])
        self.assertIsNone(entry["entry_jockey_code"])

    def test_result_only_feed_keeps_unknown_card_until_workouts_are_replayed(self):
        batches = source()
        self.store.ingest([shipment("card", [ra(kubun="7"), *ROSTER]), *batches[1:]])
        empty = self.store.query(T)
        self.assertEqual(empty["horses"], [])
        self.assertIn("entry_card_unavailable", empty["card"]["reasons"])
        self.assertEqual(self.store.db.execute(
            "SELECT count(*) FROM records JOIN batches ON batch=id WHERE unit!='card'").fetchone()[0], 0)
        self.store.ingest([replace(batches[0], edition=2)])
        unresolved = self.store.query(T)
        self.assertEqual(unresolved["coverage"][unit(1, "HC", "0")]["reasons"], ["roster_unverified"])
        self.assertIsNone(horses(unresolved)[C]["confirmed_total"])
        self.store.ingest(batches[1:])
        self.assertEqual(horses(self.store.query(T))[A]["confirmed_total"], 7)

    def test_weekend_groups_use_monday_boundaries(self):
        self.store.ingest(source())
        for n in (8, 14, 15):
            self.store.ingest([shipment(unit(n, "HC", "0"), [workout(A, n, "0645", "HC", "0")], edition=2)])
        for week, expected in ((1, (8, 7)), (2, (15, 14))):
            result = self.store.query(T, view="weekends", weekend_weeks_back=week)
            self.assertEqual([row["workout_date"] for row in horses(result)[A]["workouts"]], [day(n) for n in expected])

    def test_replay_digest_and_rollback(self):
        batches = source()
        def broken_feed():
            yield from batches
            raise RuntimeError("synthetic failure before commit")
        with self.assertRaisesRegex(RuntimeError, "before commit"):
            self.store.ingest(broken_feed())
        self.reopen()
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM batches").fetchone()[0], 0)
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM records").fetchone()[0], 0)
        self.store.ingest(batches[:12])
        previous = self.store.query(T)
        def broken_remainder():
            yield from batches[12:]
            raise RuntimeError("synthetic stop before remainder commit")
        with self.assertRaisesRegex(RuntimeError, "before remainder commit"):
            self.store.ingest(broken_remainder())
        self.reopen()
        self.assertEqual(self.store.query(T), previous)
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM batches").fetchone()[0], 12)
        self.store.ingest(batches[12:])
        def logical(store):
            return digest(json.dumps(store.query(T), sort_keys=True, ensure_ascii=False).encode())
        baseline = logical(self.store)
        self.store.ingest([replace(b, received_at=LATE) for b in batches])
        self.reopen()
        self.assertEqual(logical(self.store), baseline)
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM batches").fetchone()[0], 85)
        with tempfile.TemporaryDirectory(dir="/work") as other:
            rebuilt = RaceRecords(Path(other)/"race.sqlite3", RACE)
            try:
                rebuilt.ingest([batches[0], *reversed(batches[1:])])
                self.assertEqual(logical(rebuilt), baseline)
            finally:
                rebuilt.close()

    def test_output_boundary_and_no_payload_log(self):
        stream = io.StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            for path in ("/OneDrive/race.sqlite3", "//share/fixture/race.sqlite3",
                         "/work/../outside/race.sqlite3", self.path.with_name("other.db")):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    RaceRecords(path, RACE)
            link = self.path.parent / "alias"
            try:
                os.symlink("/usr/local/lib", link)
            except PermissionError:
                self.assertFalse(link.is_symlink())
            else:
                with self.assertRaises((ValueError, OSError)):
                    RaceRecords(link/"race.sqlite3", RACE)
                link.unlink()
            with self.assertRaisesRegex(ValueError, "different_race"):
                RaceRecords(self.path, OTHER)
            self.store.ingest(source())
            self.assertEqual(self.store.db.execute("PRAGMA temp_store").fetchone()[0], 2)
            self.assertEqual({p.name for p in self.path.parent.iterdir()}, {"race.sqlite3"})
        self.assertEqual(stream.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
