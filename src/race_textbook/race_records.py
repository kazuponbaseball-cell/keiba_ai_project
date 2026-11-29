"""One-race, invented-fixture preparation. JV-Data 4.9.0.1; no live provider.

A Delivery is the fake supplier's inventory for one card or one day/kind/centre.
Its edition, manifest and timestamps are explicit fixture evidence, not fields
inferred from a JV creation date. A complete later edition replaces the unit.
"""

import hashlib
import json
import sqlite3
import sys
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

JST = timezone(timedelta(hours=9))
CARD = "card"
LAYOUT = "4.9.0.1"
LENGTH = {"RA": 1272, "SE": 555, "HC": 60, "WC": 105}
VIEWS = ("all", "final", "week_prior", "weekends", "eve_hill", "eve_all")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _stamp(value):
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("timezone_required")
    return value.astimezone(JST).isoformat(timespec="microseconds")


def _digits(raw, width, *, nonzero=False):
    if len(raw) != width or not raw.isdigit() or (nonzero and not int(raw)):
        raise ValueError("invalid_identity_or_field")
    return raw.decode("ascii")


def _day(text):
    if len(text) != 8 or not text.isascii() or not text.isdigit():
        raise ValueError("invalid_date")
    try:
        return date(int(text[:4]), int(text[4:6]), int(text[6:]))
    except ValueError:
        raise ValueError("invalid_date") from None


def _code(raw):
    if raw in (b"00000", b"     "):
        return None
    return _digits(raw, 5)


def _clock(raw, width):
    value = int(_digits(raw, width))
    return value or None  # JV missing measurement sentinel; keep the workout.


@dataclass(frozen=True)
class Delivery:
    unit: str  # "card" or YYYYMMDD/HC|WC/0|1
    edition: int | None
    source_available_at: datetime | None
    received_at: datetime
    records: tuple[bytes, ...]
    expected: tuple[str, ...] | None  # independent supplier inventory of payload SHA-256s
    finished: bool = True
    layout: str = LAYOUT


def _parse(raw, race_key, unit, roster):
    if len(raw) < 3:
        raise ValueError("short_record")
    kind = raw[:2].decode("ascii")
    if kind not in LENGTH:
        raise ValueError("unsupported_record")
    if len(raw) != LENGTH[kind] or raw[-2:] != b"\r\n":
        raise ValueError("wrong_length_or_terminator")
    kubun = raw[2:3].decode("ascii")
    if kind in ("RA", "SE"):
        if unit != CARD:
            raise ValueError("unit_mismatch")
        if raw[11:27] != race_key.encode("ascii"):
            return None
        if kubun not in "012345679AB":
            raise ValueError("unsupported_record_version")
        if kubun == "0":
            raise ValueError("entry_card_withdrawn")
        if kubun != "2":
            return None
        if kind == "RA":
            return "RA", {"race_condition_code": _digits(raw[634:637], 3),
                          "_declared_entries": int(_digits(raw[881:883], 2, nonzero=True))}
        horse = _digits(raw[30:40], 10, nonzero=True)
        return horse, {"blood_registration_no": horse, "entry_number": _digits(raw[28:30], 2, nonzero=True),
                       "horse_name": raw[40:76].decode("cp932").strip(),
                       "entry_trainer_code": _code(raw[85:90]), "entry_jockey_code": _code(raw[296:301])}

    if kubun not in ("0", "1"):
        raise ValueError("unsupported_record_version")
    centre = raw[11:12].decode("ascii")
    day = _digits(raw[12:20], 8)
    if "/".join((day, kind, centre)) != unit:
        raise ValueError("unit_mismatch")
    hhmm = _digits(raw[20:24], 4)
    if int(hhmm[:2]) > 23 or int(hhmm[2:]) > 59:
        raise ValueError("invalid_time")
    horse = _digits(raw[24:34], 10, nonzero=True)
    if roster is None:
        raise ValueError("entry_card_unavailable")
    if horse not in roster:
        return None
    key = horse + "/" + hhmm
    data = {"blood_registration_no": horse, "record_kind": kind, "training_center": centre,
            "workout_date": day, "workout_time": hhmm, "data_kubun": kubun}
    if kubun == "0":
        return key, data
    start, furlongs = (34, 4) if kind == "HC" else (37, 10)
    if kind == "WC":
        course, direction = raw[34:35], raw[35:36]
        if course not in (b"0", b"1", b"2", b"3", b"4") or direction not in (b"0", b"1"):
            raise ValueError("invalid_wood_course")
        data.update(wood_course=course.decode(), wood_direction=direction.decode())
    cumulative, laps = [], []
    for pos in range(start, start + 7 * (furlongs - 1), 7):
        cumulative.append(_clock(raw[pos:pos+4], 4))
        laps.append(_clock(raw[pos+4:pos+7], 3))
    laps.append(_clock(raw[-5:-2], 3))
    data.update(cumulative_time_tenths=cumulative, lap_time_tenths=laps)
    return key, data


def _inspect(batch, race_key, roster):
    hashes = sorted(_sha(raw) for raw in batch.records)
    reasons, rows, conflicts = set(), {}, set()
    occurrences = defaultdict(int)
    excluded = 0
    if batch.expected is None:
        reasons.add("inventory_unknown")
    elif sorted(batch.expected) != hashes:
        reasons.add("inventory_mismatch")
    if not batch.finished:
        reasons.add("interrupted")
    if roster is None:
        reasons.add("entry_card_unavailable")
    if batch.layout != LAYOUT:
        reasons.add("unsupported_layout")
    checked = 0
    for raw in batch.records if batch.layout == LAYOUT else ():
        try:
            item = _parse(raw, race_key, batch.unit, roster)
        except UnicodeError:
            reasons.add("invalid_encoding")
            continue
        except ValueError as error:
            reasons.add(str(error))
            continue
        checked += 1
        if item is None:
            excluded += 1
            continue
        key, data = item
        occurrences[key] += 1
        data.update(record_kind=raw[:2].decode("ascii"), data_kubun=raw[2:3].decode("ascii"),
                    payload_sha256=_sha(raw))
        if key in rows and rows[key] != data:
            conflicts.add(key)
        rows[key] = data
    for key in conflicts:
        del rows[key]
    if conflicts:
        reasons.add("conflicting_identity")
    if batch.unit == CARD:
        ra = rows.get("RA")
        entries = [row for key, row in rows.items() if key != "RA"]
        if not ra:
            reasons.add("entry_card_unavailable")
        else:
            if ra.pop("_declared_entries") != len(entries):
                reasons.add("entry_count_mismatch")
        if len({row["entry_number"] for row in entries}) != len(entries):
            reasons.add("conflicting_entry_number")
    duplicates = sum(occurrences[key] - 1 for key in rows)
    counts = {"excluded": excluded, "duplicates": duplicates, "committed": len(rows),
              "quarantined": len(hashes) - excluded - duplicates - len(rows)}
    return rows, sorted(reasons), hashes, checked, counts


def _db_path(path):
    # The approved guest preopens only /work (writable) and the read-only stdlib.
    path = Path(path)
    if sys.platform != "wasi" or not path.is_relative_to("/work") or ".." in path.parts:
        raise ValueError("outside_fixture_directory")
    if path.name != "race.sqlite3" or not path.parent.is_dir():
        raise ValueError("invalid_fixture_database_path")
    targets = [path, *path.parents, *(Path(str(path) + suffix) for suffix in ("-journal", "-wal", "-shm"))]
    if any(p.is_symlink() for p in targets):
        raise ValueError("linked_fixture_path")
    if any(p.is_file() and p.stat().st_nlink > 1 for p in targets):
        raise ValueError("linked_fixture_path")
    return path


class RaceRecords:
    """SQLite store for a single invented race inside the verified offline guest."""

    def __init__(self, path, race_key):
        _digits(race_key.encode("ascii"), 16)
        self.day = _day(race_key[:8])
        if not 1 <= int(race_key[8:10]) <= 10 or any(race_key[i:i+2] == "00" for i in (10, 12, 14)):
            raise ValueError("invalid_JRA_race_key")
        self.race = race_key
        self.units = tuple(f"{self.day - timedelta(days=n):%Y%m%d}/{kind}/{centre}"
                           for n in range(21, 0, -1) for kind in ("HC", "WC") for centre in ("0", "1"))
        self.db = sqlite3.connect(_db_path(path), isolation_level=None)
        self.db.row_factory = sqlite3.Row
        try:
            self.db.execute("PRAGMA temp_store=MEMORY")
            with self._transaction(write=True):
                self.db.execute("CREATE TABLE IF NOT EXISTS race (singleton INTEGER PRIMARY KEY CHECK(singleton=1), race_key TEXT NOT NULL)")
                self.db.execute("INSERT OR IGNORE INTO race VALUES (1, ?)", (race_key,))
                if self.db.execute("SELECT race_key FROM race").fetchone()[0] != race_key:
                    raise ValueError("different_race")
                self.db.execute("""CREATE TABLE IF NOT EXISTS batches (
                    id INTEGER PRIMARY KEY, unit TEXT NOT NULL, edition INTEGER NOT NULL,
                    published TEXT NOT NULL, received TEXT NOT NULL, roster TEXT NOT NULL,
                    fingerprint TEXT NOT NULL, manifest TEXT, expected_count INTEGER,
                    received_count INTEGER NOT NULL, checked_count INTEGER NOT NULL, counts TEXT NOT NULL, reasons TEXT NOT NULL,
                    UNIQUE(unit, edition, published, roster, fingerprint))""")
                self.db.execute("""CREATE TABLE IF NOT EXISTS records (
                    batch INTEGER NOT NULL, item TEXT NOT NULL, data TEXT NOT NULL,
                    PRIMARY KEY(batch,item))""")
        except BaseException:
            self.close()
            raise

    def close(self):
        self.db.close()

    @contextmanager
    def _transaction(self, *, write=False):
        self.db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def ingest(self, deliveries):
        """Atomically import declared card then workout units; replay is idempotent."""
        with self._transaction(write=True):
            for batch in deliveries:
                if batch.unit != CARD and batch.unit not in self.units:
                    # Outside the 21-day window is explicitly out of scope.
                    parts = batch.unit.split("/")
                    if len(parts) != 3 or parts[1] not in ("HC", "WC") or parts[2] not in ("0", "1"):
                        raise ValueError("invalid_unit")
                    _day(parts[0])
                    continue
                received = _stamp(batch.received_at)
                published = _stamp(batch.source_available_at) if batch.source_available_at is not None else ""
                if published > received or (batch.edition is not None and
                                            (type(batch.edition) is not int or batch.edition <= 0)):
                    raise ValueError("invalid_delivery_version_or_time")
                roster = ()
                if batch.unit != CARD:
                    card, proof = self._state(CARD, received, retrospective=True)
                    if proof["reasons"] == ["not_acquired"]:
                        # Historical receipts can predate publication of the race card.
                        # Use the imported card for membership; query still gates both times.
                        last_card = self.db.execute("SELECT max(received) FROM batches WHERE unit=?", (CARD,)).fetchone()[0]
                        if last_card:
                            card, proof = self._state(CARD, last_card, retrospective=True)
                    roster = None if proof["reasons"] else tuple(sorted(k for k in card if k != "RA"))
                rows, reasons, hashes, checked, counts = _inspect(batch, self.race, roster)
                manifest = None if batch.expected is None else _sha(_json(sorted(batch.expected)).encode())
                fingerprint = _sha(_json([manifest, hashes, reasons, batch.layout]).encode())
                identity = (batch.unit, batch.edition or 0, published, _json(roster), fingerprint)
                self.db.execute("""INSERT INTO batches
                    (unit,edition,published,roster,fingerprint,received,manifest,expected_count,
                     received_count,checked_count,counts,reasons) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(unit,edition,published,roster,fingerprint)
                    DO UPDATE SET received=min(received,excluded.received)""",
                    (*identity, received, manifest, None if batch.expected is None else len(batch.expected),
                     len(hashes), checked, _json(counts), _json(reasons)))
                batch_id = self.db.execute("""SELECT id FROM batches WHERE
                    unit=? AND edition=? AND published=? AND roster=? AND fingerprint=?""", identity).fetchone()[0]
                self.db.executemany("INSERT OR IGNORE INTO records VALUES (?,?,?)",
                                    ((batch_id, k, _json(v)) for k, v in rows.items()))

    def _state(self, unit, cutoff, *, retrospective, roster=()):
        batches = self.db.execute("""SELECT * FROM batches WHERE unit=? AND received<=?
            AND roster=? ORDER BY edition,received,published,fingerprint""", (unit, cutoff, _json(roster)))
        editions = defaultdict(list)
        for b in batches:
            editions[b["edition"]].append(b)
        if not editions:
            other_roster = self.db.execute(
                "SELECT 1 FROM batches WHERE unit=? AND received<=? LIMIT 1", (unit, cutoff)).fetchone()
            return {}, {"reasons": ["roster_unverified" if other_roster else "not_acquired"]}
        if 0 in editions:
            return {}, {"reasons": ["version_order_unknown"]}
        reasons = set()
        for edition in sorted(editions, reverse=True):
            candidates = [b for b in editions[edition] if retrospective or b["published"]]
            if candidates:
                break
            reasons.add("source_time_unknown")
        else:
            return {}, {"edition": max(editions), "reasons": sorted(reasons)}
        manifests = {b["manifest"] for b in candidates if b["manifest"] is not None}
        complete = [b for b in candidates if b["reasons"] == "[]"]
        if len(manifests) > 1:
            return {}, {"edition": edition, "reasons": ["conflicting_manifest"]}
        chosen = (complete or candidates)[0]
        # Every complete receipt proves exactly the same multiset. Without a
        # complete receipt, keep only unambiguous observations across attempts.
        rows, conflicts = {}, set()
        certified_keys = None
        for b in [chosen, *(b for b in candidates if b["id"] != chosen["id"])]:
            if not complete:
                reasons.update(json.loads(b["reasons"]))
            for key, data in self.db.execute("SELECT item,data FROM records WHERE batch=? ORDER BY item", (b["id"],)):
                row = json.loads(data)
                if certified_keys is not None and key not in certified_keys:
                    reasons.add("conflicting_inventory")
                if key in rows:
                    if rows[key]["payload_sha256"] != row["payload_sha256"]:
                        conflicts.add(key)
                    else:
                        rows[key]["received_at"] = min(rows[key]["received_at"], b["received"])
                        times = [v for v in (rows[key]["source_available_at"], b["published"]) if v]
                        rows[key]["source_available_at"] = min(times) if times else None
                    continue
                row.update(source_available_at=b["published"] or None, received_at=b["received"], revision_status=edition)
                rows[key] = row
            if complete and b["id"] == chosen["id"]:
                certified_keys = set(rows)
        for key in conflicts:
            del rows[key]
        if conflicts:
            reasons.add("conflicting_identity")
        return rows, {"edition": edition, "expected": chosen["expected_count"], "received": chosen["received_count"],
                      "checked": chosen["checked_count"], **json.loads(chosen["counts"]), "reasons": sorted(reasons)}

    def query(self, as_of, *, view="all", weekend_weeks_back=None, race_condition_code=None,
              entry_trainer_code=None, entry_jockey_code=None, retrospective=False, availability_at=None):
        """Return the card, selected unit proofs, ordered observations and certified totals.

        as_of is the observation horizon. In retrospective mode availability_at
        optionally asks what could have been known at an earlier instant, without
        treating a later receipt as contemporary evidence.
        """
        cutoff = _stamp(as_of)
        at = cutoff if availability_at is None else _stamp(availability_at)
        if at > cutoff or (availability_at is not None and not retrospective):
            raise ValueError("invalid_availability_horizon")
        if view not in VIEWS or (weekend_weeks_back is not None and
                                 (view != "weekends" or weekend_weeks_back not in (1, 2))):
            raise ValueError("invalid_view")
        with self._transaction():
            card, proof = self._state(CARD, cutoff, retrospective=retrospective)
            result = {"race_key": self.race, "race_date": self.day.isoformat(), "as_of": cutoff,
                      "availability_at": at, "retrospective": retrospective, "card": proof,
                      "coverage": {}, "horses": []}
            if proof["reasons"]:
                return result
            race = card.pop("RA")
            result["race_condition_code"] = race["race_condition_code"]
            if race_condition_code is not None and race_condition_code != race["race_condition_code"]:
                return result
            roster = tuple(sorted(card))
            workouts = defaultdict(list)
            week_start = self.day - timedelta(days=self.day.weekday())
            for unit in self.units:
                ymd, kind, _ = unit.split("/")
                day = _day(ymd)
                delta = (self.day - day).days
                if view == "final" and delta > 6:
                    continue
                if view == "week_prior" and not 7 <= delta <= 13:
                    continue
                if view == "weekends":
                    workout_monday = day - timedelta(days=day.weekday())
                    weeks_back = (week_start - workout_monday).days // 7
                    if day.weekday() < 5 or (weekend_weeks_back is not None and weeks_back != weekend_weeks_back):
                        continue
                if view in ("eve_hill", "eve_all") and (delta != 1 or (view == "eve_hill" and kind != "HC")):
                    continue
                rows, unit_proof = self._state(unit, cutoff, retrospective=retrospective, roster=roster)
                if day >= as_of.astimezone(JST).date():
                    unit_proof["reasons"].append("day_not_finished")
                result["coverage"][unit] = unit_proof
                for row in rows.values():
                    if row["data_kubun"] == "0":
                        continue
                    hhmm = row["workout_time"]
                    occurred = datetime(day.year, day.month, day.day, int(hhmm[:2]), int(hhmm[2:]), tzinfo=JST)
                    if occurred > as_of:
                        continue
                    source = row["source_available_at"]
                    row["source_at_cutoff"] = "unknown" if source is None else ("by_cutoff" if source <= at else "after_cutoff")
                    row["receipt_at_cutoff"] = "by_cutoff" if row["received_at"] <= at else "after_cutoff"
                    workouts[row["blood_registration_no"]].append(row)
            complete = all(not v["reasons"] for v in result["coverage"].values())
            for horse, entry in sorted(card.items(), key=lambda item: item[1]["entry_number"]):
                if entry_trainer_code is not None and entry["entry_trainer_code"] != entry_trainer_code:
                    continue
                if entry_jockey_code is not None and entry["entry_jockey_code"] != entry_jockey_code:
                    continue
                lines = sorted(workouts[horse], key=lambda row: (row["workout_date"], row["workout_time"],
                                                                  row["record_kind"], row["training_center"]))
                count = len(lines)
                status = ("recorded" if count else "confirmed_zero") if complete else ("partial" if count else "unknown")
                result["horses"].append(dict(entry, workouts=lines, observed=count, confirmed_total=count if complete else None,
                                             coverage_status=status))
            return result
