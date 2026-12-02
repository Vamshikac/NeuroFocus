"""Generate a local HTML summary from one Last Train Home webcam run."""

import argparse
from bisect import bisect_left
import csv
from html import escape
import math
from pathlib import Path
from statistics import mean
import webbrowser


RESULTS = {
    "boarded": "Boarded",
    "missed_ticket": "Missed ticket",
    "waited_on_pass": "Correctly skipped",
    "pressed_on_pass": "Pressed on pass",
}
MAX_SAMPLE_GAP_S = 0.15
MIN_POSE_COVERAGE = 0.75
MOST_OF_WINDOW = 0.60
YAW_LIMIT_DEG = 20
PITCH_LIMIT_DEG = 15


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def nearest_sample(samples, times, event_time):
    index = bisect_left(times, event_time)
    nearby = times[max(0, index - 1):index + 1]
    if not nearby:
        return "No samples"
    offset = max(0, index - 1)
    closest = offset + min(range(len(nearby)), key=lambda i: abs(nearby[i] - event_time))
    if abs(times[closest] - event_time) > MAX_SAMPLE_GAP_S:
        return "No nearby sample"
    state = "Face detected" if samples[closest]["face_detected"] == "1" else "Face not detected"
    return f"{state} at {times[closest]:.3f} s"


def head_turned(sample):
    if sample["face_detected"] != "1":
        return None
    try:
        pitch = float(sample.get("relative_pitch_deg") or "nan")
        yaw = float(sample.get("relative_yaw_deg") or "nan")
    except ValueError:
        return None
    if not (math.isfinite(pitch) and math.isfinite(yaw)):
        return None
    return abs(pitch) >= PITCH_LIMIT_DEG or abs(yaw) >= YAW_LIMIT_DEG


def pose_during_cue(times, poses, start, end):
    if end <= start:
        return "Cue window unavailable"
    usable = turned = 0.0
    for index in range(bisect_left(times, start), bisect_left(times, end)):
        if poses[index] is None or index + 1 == len(times):
            continue
        interval = min(times[index + 1], end) - times[index]
        if times[index + 1] - times[index] > MAX_SAMPLE_GAP_S:
            continue
        usable += interval
        if poses[index]:
            turned += interval
    duration = end - start
    forward = usable - turned
    unknown = max(0.0, duration - usable)
    coverage = usable / duration
    if coverage < MIN_POSE_COVERAGE:
        label = "Insufficient head-pose data"
    elif turned / duration >= MOST_OF_WINDOW:
        label = "Head turned for most of cue"
    elif forward / duration >= MOST_OF_WINDOW:
        label = "Head near forward for most of cue"
    else:
        label = "Mixed head pose"
    return (f"{label}\n"
            f"Turned {turned:.2f} s · Near forward {forward:.2f} s · Unknown {unknown:.2f} s")


def make_report(run):
    trials = [row for row in read_rows(run / "game_events.csv")
              if row["practice"].strip().lower() == "false"]
    samples = sorted(read_rows(run / "webcam_log.csv"), key=lambda row: float(row["time_s"]))
    times = [float(row["time_s"]) for row in samples]
    poses = [head_turned(row) for row in samples]
    has_calibration = any(pose is not None for pose in poses)
    tickets = sum(row["cue"] == "star_ticket" for row in trials)
    passes = sum(row["cue"] == "station_pass" for row in trials)
    boarded = [row for row in trials if row["result"] == "boarded"]
    skipped = sum(row["result"] == "waited_on_pass" for row in trials)
    reactions = [float(row["reaction_ms"]) for row in boarded if row["reaction_ms"]]
    detected = sum(row["face_detected"] == "1" for row in samples)
    cards = [
        ("Star tickets boarded", f"{len(boarded)} of {tickets}"),
        ("Station passes correctly skipped", f"{skipped} of {passes}"),
        ("Mean reaction time on boardings", f"{mean(reactions):.0f} ms" if reactions else "—"),
        ("Webcam samples with a face", f"{detected:,} of {len(samples):,}" if samples else "—"),
    ]
    card_html = "".join(f'<div class="card"><span>{label}</span><strong>{value}</strong></div>'
                        for label, value in cards)

    table_rows = []
    for row in trials:
        cue = "Star ticket" if row["cue"] == "star_ticket" else "Station pass"
        cue_time = float(row["cue_time_s"])
        response = row["response_time_s"]
        event_time = float(response) if response else cue_time
        event_name = "Keypress" if response else "Cue"
        reaction = f'{float(row["reaction_ms"]):.0f} ms' if row["reaction_ms"] else "—"
        cue_end = row.get("cue_end_s")
        pose_context = "Calibration unavailable"
        if has_calibration:
            pose_context = (pose_during_cue(times, poses, cue_time, float(cue_end))
                            if cue_end else "Cue window unavailable")
        cells = (
            row["trial"], cue, RESULTS[row["result"]], reaction,
            f"{event_name} at {event_time:.3f} s", nearest_sample(samples, times, event_time),
            pose_context,
        )
        table_rows.append("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in cells) + "</tr>")

    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Last Train Home · Session Summary</title>
<style>
  * {{ box-sizing: border-box }}
  body {{ margin: 0; background: #f3f6f5; color: #172b2b; font: 16px/1.5 system-ui, sans-serif }}
  main {{ max-width: 1100px; margin: auto; padding: 42px 24px }}
  header {{ background: #163b3b; color: white; padding: 26px; border-radius: 14px }}
  h1 {{ margin: .15em 0; font-size: clamp(28px, 5vw, 44px) }}
  header p {{ margin: 0; color: #d6ebe6 }}
  section {{ margin-top: 26px }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px }}
  .card {{ background: white; border: 1px solid #d8e5df; border-radius: 10px; padding: 14px }}
  .card strong {{ display: block; font-size: 28px; margin-top: 4px }}
  .table {{ overflow-x: auto; border: 1px solid #d8e5df; border-radius: 10px }}
  table {{ width: 100%; border-collapse: collapse; background: white }}
  th, td {{ text-align: left; padding: 10px 12px }}
  th:last-child {{ min-width: 170px }}
  td:last-child {{ white-space: pre-line }}
  th {{ background: #e2efe9 }}
  tr + tr td {{ border-top: 1px solid #e7efeb }}
  .note {{ color: #3e5955; font-size: 14px }}
</style>
<main>
<header><p>NeuroFocus · Last Train Home</p><h1>Session Summary</h1>
<p>Run {escape(run.name)} · {len(trials)} scored trials</p></header>
<section class="cards" aria-label="Session results">{card_html}</section>
<section>
<h2>Trial timeline</h2>
<p class="note">Practice trials are excluded. Webcam readings are matched to the keypress, or to the
cue when there was no keypress. Matches must be within {MAX_SAMPLE_GAP_S * 1000:.0f} ms.
Webcam counts cover the full logged session, including practice.</p>
<p class="note">Head pose is compared with the forward-facing calibration from cue appearance until
the keypress or timeout. The report needs usable readings for at least {MIN_POSE_COVERAGE:.0%} of
that window. It flags a head turn when at least {YAW_LIMIT_DEG}° of yaw or {PITCH_LIMIT_DEG}° of pitch
is reached for at least {MOST_OF_WINDOW:.0%} of the window. The row also shows the estimated time
above and below the angle limits. Unknown time includes missing angles and gaps in webcam readings.
Head pose describes where the head was pointing. The player's attention still needs other evidence.</p>
{'' if has_calibration else '<p class="note">This run has no calibrated head-pose readings. Start a new webcam round and hold still while facing the screen during calibration.</p>'}
<div class="table"><table>
<thead><tr><th>Trial</th><th>Cue</th><th>Result</th><th>Reaction time</th>
<th>Game event</th><th>Nearest webcam sample</th><th>Head pose during cue</th></tr></thead>
<tbody>{"".join(table_rows)}</tbody>
</table></div>
</section>
</main>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", nargs="?", type=Path,
                        help="folder containing game_events.csv and webcam_log.csv")
    args = parser.parse_args()
    run = args.run_folder
    if run is None:
        root = Path(__file__).resolve().parent / "last_train_logs"
        run = max((path for path in root.iterdir()
                   if (path / "game_events.csv").is_file() and (path / "webcam_log.csv").is_file()),
                  default=None) if root.is_dir() else None
        if run is None:
            parser.error("No paired logs found. Finish a round with --webcam or pass a run folder.")

    output = run.resolve() / "session_summary.html"
    try:
        output.write_text(make_report(run), encoding="utf-8")
    except (OSError, KeyError, ValueError, csv.Error) as error:
        parser.exit(1, f"Could not generate the summary: {error}\n")

    print(f"Session Summary saved to {output}")
    webbrowser.open(output.as_uri())


if __name__ == "__main__":
    main()
