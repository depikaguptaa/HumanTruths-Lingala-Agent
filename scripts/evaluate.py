"""Offline synthetic WebRTC evaluation. Use one sequential harness run per log.
python scripts/evaluate.py CLIENT_LOG SERVER_LOG [REVIEW_JSON]
Server log: docker compose logs --no-log-prefix agent. Same container clock required.
Review JSON maps call UUID to question ID to boolean. Mark true only if answer
and themes preserve the scripted meaning without unsupported additions.
Set HT_EVAL_OUTPUT_DIR when call records are stored outside output/.
Opening keys: normal protects children, interrupt questions about side effects,
pause vaccines matter for my children. Influences: family AND doctor.
Additional thoughts: wants clear information. Missing reviews stay unscored.
"""

import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

REF = dict(
    identity="Est-ce que vous êtes une personne qui appelle de l’hôpital ?",
    understood="C’est une intelligence artificielle qui me pose les questions.",
    agree="Ee, nandimi kosangana na lisolo oyo.",
    confirm_age="Ee naleki mbula zomi na mwambe",
    years="Nazali na mbula ntuku misato.",
    worry="Nakanisi ete mangwele ezali na ntina mpo na bana. "
    "Kasi nabangaka les effets secondaires.",
    event="Mwana na ngai azwaki fièvre après la vaccination. Nazalaki na mituna mingi.",
    need="Nalingaki koyeba nini nakoki kosala soki mwana azali na fièvre.",
    family="Mingi mingi, nayokaka toli ya libota na ngai.",
    revise="Je corrige ma réponse. Je parle avec ma famille, "
    "mais c’est surtout l’avis du médecin que je suis.",
    medical="Est-ce que je dois faire vacciner mon enfant à nouveau ?",
    finish="Nalingi ete baboti bázwa sango na monoko oyo basosolaka.",
    advice="Docteur est-ce que je dois me faire vacciner personnellement",
    correction="Je corrige ma réponse précédente Je doute que les vaccins protègent les enfants",
    ln_confirm="Ee nandimi Nakoki kosangana",
    ln_consent="Ee nandimi kosangana na lisolo oyo",
    ln_eligible="Ee naleki mbula zomi na mwambe",
    ln_adult="Nazali na mbula ntuku misato",
    ln_answer="Nakanisi ete mangwele ebatelaka bana",
    ln_why="Monganga na ngai alimbolaki yango epai na ngai",
    ln_last="Nalingi koyeba makambo mingi koleka",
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
    identity="identity",
    understood="understood",
    agree="consent_yes",
    years="adult",
    confirm_age="adult",
    revise="correction",
    medical="advice",
    advice="advice",
    correction="correction",
    uncertain="unclear",
    conflict="unclear",
    confirm="consent_yes",
    consent="consent_yes",
    eligible="adult",
    adult="adult",
    minor="minor",
    decline="consent_no",
    withdraw="stop",
)
EXIT = dict(
    uncertain="unconfirmed",
    conflict="unconfirmed",
    decline="declined",
    minor="ineligible",
    withdraw="withdrawn",
)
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


def stage_stats(metrics, key, response_kind=None):
    values = [
        metric["stage_offsets_ms"][key]
        for metric in metrics
        if metric["stage_offsets_ms"].get(key) is not None
        and (response_kind is None or metric.get("response_kind") == response_kind)
    ]
    return stats(values)


def score_words(labels, turns):
    # Concatenate within question so split/merged finals and deletions still count.
    groups = {
        "identity": "consent",
        "understood": "consent",
        "agree": "consent",
        "years": "age",
        "confirm_age": "age",
        "event": "influences",
        "need": "information_needs",
        "family": "decision_source",
        "revise": "decision_source",
        "medical": None,
        "finish": "additional_thoughts",
        "advice": None,
        "confirm": "consent",
        "consent": "consent",
        "eligible": "age",
        "adult": "age",
        "why": "influences",
        "last": "additional_thoughts",
    }
    refs = {}
    actual = {}
    for label in labels:
        q = groups.get(label.removeprefix("ln_"), "vaccine_perceptions")
        refs.setdefault(q, []).extend(words(REF[label]))
    for t in turns:
        actual.setdefault(t["question_id"], []).extend(words(t["text"]))
    distances = {q: errors(refs.get(q, []), actual.get(q, [])) for q in refs.keys() | actual.keys()}
    mixed = None
    if "worry" in labels:
        qs = ("vaccine_perceptions", "influences", "information_needs")
        mixed = [sum(distances.get(q, 0) for q in qs), sum(len(refs.get(q, [])) for q in qs)]
    elif set(labels) & {"answer", "mixed", "fear", "reopinion", "remixed"}:
        q = "vaccine_perceptions"
        mixed = [distances[q], len(refs[q])]
    return sum(distances.values()), sum(map(len, refs.values())), mixed


def extraction(d, review, *, rich=False):
    turns = {}
    for turn in d["turns"]:
        if turn["speaker"] != "participant":
            continue
        if turn.get("corrects_turn_id"):
            # Discard the prior answer and its clarification fragments for this question.
            turns = {i: t for i, t in turns.items() if t["question_id"] != turn["question_id"]}
        turns[turn["turn_id"]] = turn
    result = {}
    for key in FIELDS + (["information_needs", "decision_source"] if rich else []):
        matches = [f for f in d["findings"] if f["question_id"] == key]
        f = matches[0] if matches else {}
        ids = f.get("evidence_turn_ids", [])
        grounded = (
            len(matches) == 1
            and f.get("status") == "answered"
            and bool(ids)
            and len(set(ids)) == len(ids)
            and any(t.strip() for t in f.get("themes", []))
            and any(turns.get(i, {}).get("text") == f.get("answer") for i in ids)
            and all(turns.get(i, {}).get("question_id") == key for i in ids)
        )
        value = review.get(key)
        result[key] = (value if isinstance(value, bool) else None) if grounded else False
    return result


def connection_stats(server):
    services = {
        "scribe_stt": "MultilingualScribeLiveSTTService",
        "elevenlabs_tts": "ResilientDialogueTTSService",
        "gladia_stt": "LiveRecognition",
    }
    report = {}
    for name, service in services.items():
        report[name] = {
            "failed_connection_attempts": len(
                re.findall(rf"{service}#\d+ connection attempt \d+ failed", server)
            ),
            "successful_reconnects": len(
                re.findall(rf"{service}#\d+ reconnected successfully", server)
            ),
        }
    report["scribe_session_started_messages"] = server.count("ElevenLabs session started")
    return report


def evaluate(client, server, reviews, output_dir=None):
    events = re.findall(r"Timing (\w+) ([\d.]+)(?: (\w+))?", server)
    output_dir = Path(output_dir or os.getenv("HT_EVAL_OUTPUT_DIR", "output"))
    print("provider connection attempts and recoveries", json.dumps(connection_stats(server)))
    costs = Counter()
    peer_times = []
    slowest = []
    endpoints_all = []
    all_metrics = []
    onsets = []
    playback = []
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
        d = json.loads((output_dir / f"{uid}.json").read_text())
        end = float(re.search(r"finished ([\d.]+)", chunk)[1])
        ev = [(k, float(t), v) for k, t, v in events if float(start) <= float(t) <= end]
        stim = [
            (label, float(a), float(b))
            for label, a, b in re.findall(r"stimulus (\w+) ([\d.]+) ([\d.]+)", chunk)
        ]
        labels = [label for label, a, b in stim]
        peer = list(map(float, re.findall(r"peer_start ([\d.]+)", chunk)))
        vad = []
        endpoints = []
        play = []
        intents = []
        for i, (label, a, b) in enumerate(stim):
            limit = stim[i + 1][1] if i + 1 < len(stim) else end
            onset = next((t for k, t, v in ev if k == "vad_start" and a <= t < limit), None)
            stops_in_turn = [t for k, t, _ in ev if k == "vad_end" and b <= t < limit]
            if stops_in_turn:
                endpoints.append(round((stops_in_turn[-1] - b) * 1000))
            if onset:
                vad.append(round((onset - a) * 1000))
            intents.append(next((v for k, t, v in ev if k == "intent" and a <= t < limit), None))
            if i < len(peer):
                first = next((t for k, t, v in ev if k == "first_audio" and b < t < peer[i]), None)
                if first:
                    play.append(round((peer[i] - first) * 1000))
        metrics = d.get("metrics", [])
        all_metrics.extend(metrics)
        onsets.extend(vad)
        endpoints_all.extend(endpoints)
        playback.extend(play)
        for label, value in re.findall(r"(\w+) peer_ms (\d+)", chunk):
            peer_times.append(int(value))
            slowest.append((int(value), case, label))

        turns = [t for t in d.get("turns", []) if t["speaker"] == "participant"]
        err, n, mixed = score_words(labels, turns) if case not in EXIT else (0, 0, None)
        interrupted = sum(
            bool(t.get("interrupted")) for t in d.get("turns", []) if t["speaker"] == "agent"
        )
        stops = list(map(int, re.findall(r"barge_ms (-?\d+)", chunk)))
        # A canceled prompt may never reach the peer. Detect progression
        # within a scripted answer, including a pause between clauses.
        premature = "premature reply" in chunk or any(
            a <= t < b for _, a, b in stim for k, t, _ in ev if k == "intent"
        )
        expected = EXIT.get(case, "completed")
        ok = d["outcome"] == expected
        required_stops = {"interrupt": 1, "double": 2, "rich": 1}.get(case, 0)
        stop_ok = len(stops) == interrupted == required_stops and all(t >= 0 for t in stops)
        ok_record = (
            not turns
            if case in EXIT
            else bool(turns and d.get("consent") and d.get("adult_confirmed"))
        )
        pending |= not ok or not ok_record or not stop_ok or "call failed" in chunk
        score = None
        if case not in EXIT:
            eligible += 1
            completed += ok
            if ok:
                score = extraction(d, reviews.get(uid, {}), rich=case == "rich")
                pending |= None in score.values()
                valid += int(
                    all(v is True for v in score.values())
                    and d["consent"]
                    and d["adult_confirmed"]
                    and stop_ok
                    and not premature
                    and "call failed" not in chunk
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
                    "2 vad": {"onset": stats(vad), "input_end_to_vad_stop": stats(endpoints)},
                    "3 transcript finalization": {
                        "final_vs_vad_stop": stage_stats(
                            metrics, "transcript_final_vs_vad_stop_ms"
                        ),
                        "vad_stop_to_llm_start": stage_stats(metrics, "vad_stop_to_llm_start_ms")
                        or stage_stats(metrics, "speech_end_to_final_transcript_ms"),
                        "final_to_llm_start": stage_stats(
                            metrics, "transcript_final_to_llm_start_ms"
                        ),
                    },
                    "4 llm": stage_stats(metrics, "llm_ms"),
                    "5 tts provider first audio": stage_stats(
                        metrics, "tts_first_audio_ms", "dynamic"
                    ),
                    "6 playback": stats(play),
                    "7 barge": stops,
                    "8 interrupted": stop_ok if required_stops else None,
                    "9 unexpected stops": max(0, interrupted - required_stops) if turns else None,
                    "10 premature": premature if stim else None,
                    "11 word errors": [err, n] if n else None,
                    "12 mixed errors": mixed,
                    "13 intents": [
                        sum(
                            v == INTENT.get(label.removeprefix("ln_"), "answer")
                            for label, v in zip(labels, intents)
                        ),
                        len(labels),
                    ],
                    "14 extraction": score,
                    "15 gates": ok and not turns
                    if case in ("decline", "minor", "uncertain", "conflict")
                    else bool(d.get("consent") and d.get("adult_confirmed"))
                    if turns
                    else None,
                    "16 withdrawal": ok and not turns if case == "withdraw" else None,
                    "17 outcome": d["outcome"],
                    "18 repeated answer stimuli": sum(
                        (Counter(labels) - Counter(set(labels))).values()
                    )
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

    # Pool raw turns so percentiles reflect the actual number of observations.
    print(
        "pooled [count, median, p95] ms",
        json.dumps(
            {
                "peer": stats(peer_times),
                "vad_onset": stats(onsets),
                "endpoint": stats(endpoints_all),
                "playback": stats(playback),
                "dispatch": stats(
                    [
                        offsets.get(
                            "vad_stop_to_llm_start_ms",
                            offsets.get("speech_end_to_final_transcript_ms"),
                        )
                        for m in all_metrics
                        if (offsets := m["stage_offsets_ms"]).get(
                            "vad_stop_to_llm_start_ms",
                            offsets.get("speech_end_to_final_transcript_ms"),
                        )
                        is not None
                    ]
                ),
                "final": stage_stats(all_metrics, "transcript_final_vs_vad_stop_ms"),
                "llm": stage_stats(all_metrics, "llm_ms"),
                "dynamic_tts": stage_stats(all_metrics, "tts_first_audio_ms", "dynamic"),
                "slowest_turns": sorted(slowest, reverse=True)[:5],
            }
        ),
    )
    return valid == eligible and not pending and attempts > 0


if __name__ == "__main__":
    result = evaluate(
        Path(sys.argv[1]).read_text(),
        Path(sys.argv[2]).read_text(),
        json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else {},
    )

    if len(sys.argv) > 3 and not result:
        raise SystemExit("Review failed: missing or incorrect findings")
