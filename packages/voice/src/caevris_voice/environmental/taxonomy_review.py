"""Local browser-based audio review for environmental taxonomy decisions."""
from __future__ import annotations

import csv
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

DECISIONS = {"KEEP", "REMAP", "MULTI_LABEL", "EXCLUDE"}
CLASSES = {
    "animal_sound", "background_noise", "environmental_sound", "human_speech",
    "human_vocalization", "impact_sound", "mechanical_sound", "music_sound",
}


def load_review_records(source_manifest: str | Path, labels: set[str] | None = None) -> list[dict[str, Any]]:
    """Load source records matching selected original labels."""
    path = Path(source_manifest).resolve()
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Source manifest must contain a records list.")
    selected = []
    for record in records:
        source_labels = [str(item) for item in (record.get("source_labels") or [])]
        if labels and not labels.intersection(source_labels):
            continue
        if not record.get("audio_path"):
            continue
        selected.append({
            "record_id": str(record.get("record_id", "")),
            "source_dataset": str(record.get("source_dataset", "")),
            "source_subsource": str(record.get("source_subsource", "")),
            "source_dataset_id": str(record.get("source_dataset_id", "")),
            "source_labels": source_labels,
            "current_label": str(record.get("label", "")),
            "audio_path": str(Path(str(record["audio_path"])).expanduser().resolve()),
            "split": str(record.get("split", "")),
            "split_group": str(record.get("split_group", "")),
        })
    return selected


def load_decisions(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load existing decisions while preserving prior review work."""
    target = Path(path)
    if not target.exists():
        return {}
    payload = json.loads(target.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("Decision file must contain a JSON object.")
    return payload


def save_decision(path: str | Path, record_id: str, decision: str, mapped_labels: list[str], note: str) -> None:
    """Atomically save one validated review decision."""
    if decision not in DECISIONS:
        raise ValueError(f"Unsupported decision: {decision}")
    if decision == "REMAP" and (not mapped_labels or not set(mapped_labels) <= CLASSES):
        raise ValueError("REMAP requires one or more valid CAEVRIS classes.")
    if decision == "MULTI_LABEL" and (len(mapped_labels) < 2 or not set(mapped_labels) <= CLASSES):
        raise ValueError("MULTI_LABEL requires at least two valid CAEVRIS classes.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = load_decisions(target)
    data[record_id] = {"decision": decision, "mapped_labels": mapped_labels, "note": note.strip()}
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(target)


def export_decisions_csv(decision_path: str | Path, output_path: str | Path) -> int:
    """Export saved review decisions to a portable CSV file."""
    decisions = load_decisions(decision_path)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["record_id", "decision", "mapped_labels", "note"])
        writer.writeheader()
        for record_id, item in sorted(decisions.items()):
            writer.writerow({
                "record_id": record_id,
                "decision": item.get("decision", ""),
                "mapped_labels": ";".join(item.get("mapped_labels", [])),
                "note": item.get("note", ""),
            })
    return len(decisions)


def _build_html(records: list[dict[str, Any]], decisions: dict[str, dict[str, Any]]) -> str:
    """Build the browser review page with audio playback and decision controls."""
    data = json.dumps(records, ensure_ascii=False).replace("</", "<\\/")
    saved = json.dumps(decisions, ensure_ascii=False).replace("</", "<\\/")
    template = r"""<!doctype html>
<html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CAEVRIS Taxonomy Audio Review</title>
<style>
body{font:15px system-ui,sans-serif;max-width:980px;margin:28px auto;padding:0 18px;background:#f6f7f9;color:#20242a}
main{background:white;border:1px solid #d8dde5;border-radius:12px;padding:22px}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:center}.muted{color:#626b78}
audio{width:100%;margin:16px 0}.field{margin:14px 0}label{display:block;font-weight:600;margin-bottom:6px}
select,textarea,button{font:inherit;padding:9px;border:1px solid #b9c1cc;border-radius:7px}
textarea{width:100%;min-height:72px;box-sizing:border-box}button{cursor:pointer;background:#202a36;color:white}
button.secondary{background:#edf0f4;color:#20242a}.checks{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px}
.check{font-weight:400}.status{padding:8px 0}.nav{justify-content:space-between;margin-top:18px}
</style></head><body><main>
<h1>CAEVRIS – Taxonomy Audio Review</h1>
<p class="muted">Original-Labels prüfen. Entscheidungen werden lokal gespeichert.</p>
<div class="row"><strong id="counter"></strong><span id="saved" class="muted"></span></div>
<h2 id="sourceLabel"></h2><p id="metadata" class="muted"></p>
<audio id="player" controls preload="none"></audio>
<div class="field"><label for="decision">Entscheidung</label>
<select id="decision"><option value="KEEP">KEEP – bisheriges Mapping behalten</option><option value="REMAP">REMAP – neu zuordnen</option><option value="MULTI_LABEL">MULTI_LABEL – mehrere Klassen</option><option value="EXCLUDE">EXCLUDE – nicht trainieren</option></select></div>
<div class="field"><label>CAEVRIS-Zielklassen</label><div class="checks" id="classes"></div></div>
<div class="field"><label for="note">Begründung / Beobachtung</label><textarea id="note" placeholder="Was ist tatsächlich zu hören?"></textarea></div>
<div class="row nav"><button class="secondary" id="prev">← Zurück</button><button id="save">Entscheidung speichern</button><button class="secondary" id="next">Weiter →</button></div>
<p class="status" id="status" aria-live="polite"></p>
</main><script>
const records=__RECORDS__, saved=__SAVED__;
const classes=["animal_sound","background_noise","environmental_sound","human_speech","human_vocalization","impact_sound","mechanical_sound","music_sound"];
let index=0;
const el=id=>document.getElementById(id);
function current(){return records[index]}
function render(){
 const r=current(), d=saved[r.record_id]||{};
 el("counter").textContent=`Sample ${index+1} / ${records.length}`;
 el("saved").textContent=d.decision?`Gespeichert: ${d.decision}`:"Noch nicht bewertet";
 el("sourceLabel").textContent=(r.source_labels||[]).join(" · ")||"(kein Original-Label)";
 el("metadata").textContent=`${r.source_dataset} / ${r.source_subsource} · aktuelle Klasse: ${r.current_label} · Split: ${r.split} · ID: ${r.record_id}`;
 el("player").src="/audio?id="+encodeURIComponent(r.record_id);
 el("decision").value=d.decision||"KEEP"; el("note").value=d.note||"";
 el("classes").innerHTML=classes.map(c=>`<label class="check"><input type="checkbox" value="${c}" ${((d.mapped_labels||[]).includes(c))?"checked":""}> ${c}</label>`).join("");
 el("status").textContent="";
}
async function save(){
 const r=current(), decision=el("decision").value;
 const mapped_labels=[...el("classes").querySelectorAll("input:checked")].map(x=>x.value);
 const response=await fetch("/decision",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({record_id:r.record_id,decision,mapped_labels,note:el("note").value})});
 const result=await response.json();
 if(!response.ok){el("status").textContent="Fehler: "+result.error;return}
 saved[r.record_id]={decision,mapped_labels,note:el("note").value};
 el("saved").textContent="Gespeichert: "+decision;el("status").textContent="Entscheidung gespeichert.";
}
el("prev").onclick=()=>{index=Math.max(0,index-1);render()};
el("next").onclick=()=>{index=Math.min(records.length-1,index+1);render()};
el("save").onclick=save;render();
</script></body></html>"""
    return template.replace("__RECORDS__", data).replace("__SAVED__", saved)


def make_handler(records: list[dict[str, Any]], decision_path: Path):
    """Create an HTTP handler bound to review records and local decisions."""
    by_id = {record["record_id"]: record for record in records}

    class ReviewHandler(BaseHTTPRequestHandler):
        """Serve the review UI, audio files, and locally saved decisions."""

        def log_message(self, format: str, *args: Any) -> None:
            """Suppress routine browser request logs."""
            return

        def _send(self, status: int, content_type: str, body: bytes) -> None:
            """Write an HTTP response with explicit content length."""
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            """Serve the review page or a selected audio file."""
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = _build_html(records, load_decisions(decision_path)).encode("utf-8")
                self._send(200, "text/html; charset=utf-8", body)
                return
            if parsed.path == "/audio":
                record_id = parse_qs(parsed.query).get("id", [""])[0]
                record = by_id.get(record_id)
                if not record:
                    self._send(404, "text/plain; charset=utf-8", b"Unknown record")
                    return
                audio_path = Path(record["audio_path"])
                if not audio_path.is_file():
                    self._send(404, "text/plain; charset=utf-8", b"Audio file not found")
                    return
                mime = mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream"
                self._send(200, mime, audio_path.read_bytes())
                return
            self._send(404, "text/plain; charset=utf-8", b"Not found")

        def do_POST(self) -> None:
            """Validate and persist one browser-submitted decision."""
            if urlparse(self.path).path != "/decision":
                self._send(404, "application/json", b'{"error":"not found"}')
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > 64_000:
                    raise ValueError("Request too large")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                record_id = str(payload["record_id"])
                if record_id not in by_id:
                    raise ValueError("Unknown record_id")
                save_decision(
                    decision_path, record_id, str(payload["decision"]),
                    [str(value) for value in payload.get("mapped_labels", [])],
                    str(payload.get("note", "")),
                )
                self._send(200, "application/json; charset=utf-8", b'{"status":"ok"}')
            except Exception as exc:
                body = json.dumps({"error": str(exc)}).encode("utf-8")
                self._send(400, "application/json; charset=utf-8", body)

    return ReviewHandler


def run_review_server(source_manifest: str | Path, decision_path: str | Path, labels: set[str] | None = None, port: int = 8765) -> None:
    """Launch the local review interface until interrupted with Ctrl+C."""
    records = load_review_records(source_manifest, labels)
    if not records:
        raise ValueError("No matching audio records found.")
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(records, Path(decision_path)))
    print(f"Review samples: {len(records)}")
    print(f"Decision file: {Path(decision_path).resolve()}")
    print(f"Open http://127.0.0.1:{port} in your browser. Stop with Ctrl+C.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nReview server stopped.")
    finally:
        server.server_close()
