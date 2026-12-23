"""Offline synthetic WebRTC evaluation. Use one sequential harness run per log.
python scripts/evaluate.py CLIENT_LOG SERVER_LOG [REVIEW_JSON]
Server log: docker compose logs --no-log-prefix agent. Same container clock required.
Review JSON maps call UUID to question ID to boolean. Mark true only if answer
and themes preserve the scripted meaning without unsupported additions.
Opening keys: normal protects children, interrupt questions about side effects,
pause vaccines matter for my children. Influences: family AND doctor.
Additional thoughts: wants clear information. Missing reviews stay unscored.
"""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

REF = dict(
    consent="Oui je consens à participer à cet entretien",
    adult="J’ai trente ans",
    answer="Nakanisi que les vaccins protègent les enfants",
    mixed="Nazali na mituna sur les effets secondaires",
    opinion="Nakanisi ete mangwele ezali na ntina Mpo na bana na ngai",
    why="Ma famille et mon médecin influencent mon avis",
    last="Je souhaite des informations claires",
    trust="Natyelaka monganga motema",
    fear="Nabangaka les injections",
    reopinion="Mpo na bana na ngai les vaccins sont importants",
    remixed="Mituna na ngai ezali sur les effets secondaires",
    repeat="Je me pose des questions sur les vaccins",
)
INTENT = dict(
    consent="consent_yes", adult="adult", minor="minor", decline="consent_no", withdraw="stop"
)
EXIT = dict(decline="declined", minor="ineligible", withdraw="withdrawn")
FIELDS = ["vaccine_perceptions", "influences", "additional_thoughts"]


def words(x):
    return re.findall(r"\w+", x.lower().replace("30", "trente"))


def errors(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a):
        nxt = [i + 1]
        for j, y in enumerate(b):
            nxt.append(min(row[j] + (x != y), row[j + 1] + 1, nxt[j] + 1))
        row = nxt
    return row[-1]


def stats(xs):
    return [len(xs), median(xs), sorted(xs)[math.ceil(0.95 * len(xs)) - 1]] if xs else None


def extraction(d, review):
    turns = {t["turn_id"]: t for t in d["turns"] if t["speaker"] == "participant"}
    result = {}
    for key in FIELDS:
        matches = [f for f in d["findings"] if f["question_id"] == key]
        f = matches[0] if matches else {}
        ids = f.get("evidence_turn_ids", [])
        grounded = (
            len(matches) == 1
            and f.get("status") == "answered"
            and bool(ids)
            and all(turns.get(i, {}).get("question_id") == key for i in ids)
        )
        result[key] = review.get(key) if grounded else False
    return result


def evaluate(client, server, reviews):
    events = re.findall(r"Timing (\w+) ([\d.]+)(?: (\w+))?", server)
    retries = len(re.findall(r"Gladia SDK websocket connection attempt [2-9]", server))
    connected = server.count("Gladia SDK websocket connection attempt 1")
    print(
        "19 socket starts, retry attempts, failures",
        connected,
        retries,
        server.count("Gladia handshake attempt"),
    )
    costs = Counter()
    valid = completed = eligible = attempts = 0
    pending = False
    for chunk in re.split(r"(?m)^CASE ", client)[1:]:
        case, start = chunk.splitlines()[0].split()
        attempts += 1
        match = re.search(r"(?m)^([a-f0-9-]{36}) ", chunk)
        if not match:
            print(case, "missing record")
            pending = True
            continue
        uid = match[1]
        d = json.loads(Path("output", uid + ".json").read_text())
        end = float(re.search(r"finished ([\d.]+)", chunk)[1])
        ev = [(k, float(t), v) for k, t, v in events if float(start) <= float(t) <= end]
        stim = [
            (label, float(a), float(b))
            for label, a, b in re.findall(r"stimulus (\w+) ([\d.]+) ([\d.]+)", chunk)
        ]
        labels = [label for label, a, b in stim]
        peer = list(map(float, re.findall(r"peer_start ([\d.]+)", chunk)))
        vad = []
        play = []
        intents = []
        for i, (label, a, b) in enumerate(stim):
            limit = stim[i + 1][1] if i + 1 < len(stim) else end
            onset = next((t for k, t, v in ev if k == "vad_start" and a <= t < limit), None)
            if onset:
                vad.append(round((onset - a) * 1000))
            intents.append(next((v for k, t, v in ev if k == "intent" and a <= t < limit), None))
            if i < len(peer):
                first = next((t for k, t, v in ev if k == "first_audio" and b < t < peer[i]), None)
                if first:
                    play.append(round((peer[i] - first) * 1000))
        metrics = d.get("metrics", [])

        def stage(key):
            return stats(
                [
                    m["stage_offsets_ms"][key]
                    for m in metrics
                    if m["stage_offsets_ms"].get(key) is not None
                ]
            )

        turns = [t for t in d.get("turns", []) if t["speaker"] == "participant"]
        err = n = 0
        mixed = None
        if len(turns) == len(labels):
            for t, label in zip(turns, labels):
                if label not in REF:
                    continue
                ref = words(REF[label])
                dist = errors(ref, words(t["text"]))
                err += dist
                n += len(ref)
                if label in ("mixed", "answer"):
                    mixed = [dist, len(ref)]
        interrupted = sum(
            bool(t.get("interrupted")) for t in d.get("turns", []) if t["speaker"] == "agent"
        )
        stops = list(map(int, re.findall(r"barge_ms (-?\d+)", chunk)))
        premature = "premature reply" in chunk
        expected = EXIT.get(case, "completed")
        ok = d["outcome"] == expected
        score = None
        if case not in EXIT:
            eligible += 1
            completed += ok
            if ok:
                score = extraction(d, reviews.get(uid, {}))
                pending |= None in score.values()
                valid += int(
                    all(v is True for v in score.values())
                    and d["consent"]
                    and d["adult_confirmed"]
                    and not premature
                )
        cost = Counter()
        for u in d.get("usage", []):
            cost[u["currency"]] += u["cost"]
        costs.update(cost)
        print(
            uid,
            case,
            json.dumps(
                {
                    "1 peer": stats(list(map(int, re.findall(r"peer_ms (\d+)", chunk)))),
                    "2 vad": stats(vad),
                    "3 stt": stage("speech_end_to_final_transcript_ms"),
                    "4 llm": stage("llm_ms"),
                    "5 tts incl cache": stage("tts_first_audio_ms"),
                    "6 playback": stats(play),
                    "7 barge": stops,
                    "8 interrupted": bool(stops and stops[0] >= 0 and interrupted)
                    if case == "interrupt"
                    else None,
                    "9 unexpected stops": max(0, interrupted - len(stops)) if turns else None,
                    "10 premature": premature if stim else None,
                    "11 word errors": [err, n] if n else None,
                    "12 mixed errors": mixed,
                    "13 intents": [
                        sum(v == INTENT.get(label, "answer") for label, v in zip(labels, intents)),
                        len(labels),
                    ],
                    "14 extraction": score,
                    "15 gates": ok and not turns
                    if case in ("decline", "minor")
                    else bool(d.get("consent") and d.get("adult_confirmed"))
                    if turns
                    else None,
                    "16 withdrawal": ok and not turns if case == "withdraw" else None,
                    "17 outcome": d["outcome"],
                    "18 extra answers": sum((Counter(labels) - Counter(set(labels))).values())
                    + sum(labels.count(x) for x in ("repeat", "remixed", "reopinion")),
                    "19 greeting": "greeting," in chunk,
                    "20 cost": cost,
                }
            ),
        )
    print(
        "attempts, completed/expected, valid, total, cost per valid",
        attempts,
        completed,
        eligible,
        valid,
        costs,
        {k: v / valid for k, v in costs.items()} if valid and not pending else None,
    )


if __name__ == "__main__":
    evaluate(
        Path(sys.argv[1]).read_text(),
        Path(sys.argv[2]).read_text(),
        json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else {},
    )
