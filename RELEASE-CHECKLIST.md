# Release Checklist — Orchestrator Gate

This file documents the steps the ORCHESTRATOR must complete at push time.
These steps require human confirmation and/or destructive git history operations
that this executor was explicitly prohibited from running.

---

## MUST DO BEFORE `git push` (in order)

### 1. Confirm license choice (human gate)

The LICENSE file was added as MIT (Klein Panic 2026). Confirm this is the intended license
before making the repo public. Alternatives: Apache-2.0, GPL-3.0, Unlicense.

Command if you want to change it:
```bash
# Edit LICENSE, then:
git add LICENSE && git commit -m "chore: update license to <chosen-license>"
```

---

### 2. Scrub `.planning/` from git history (BLOCKER — B-01)

The face photo `.planning/phases/19-hand-fidelity/evidence-live-skeleton-offset.jpg` has been
removed from the working tree (HEAD is clean), but it remains in prior commit history.
Any `git push` to a public remote will expose it.

**Choose one option and run it on the MAIN branch before creating the remote:**

**Option A (recommended) — exclude all `.planning/` from public history:**
```bash
git filter-repo --path .planning/ --invert-paths
```
This also removes all other GSD planning artifacts from public history, which aligns with
the CLAUDE.md rule ("don't include .planning in PR branches"). The local `.planning/` directory
and files remain on disk (they are gitignored after the filter); they just won't be in the
public repo history.

**Option B — scrub only the photo:**
```bash
git filter-repo --invert-paths --path .planning/phases/19-hand-fidelity/evidence-live-skeleton-offset.jpg
```
Use this if you want the rest of `.planning/` to be visible in the public repo history.

After either option, verify the photo is gone:
```bash
git log --all --full-history -- ".planning/phases/19-hand-fidelity/evidence-live-skeleton-offset.jpg"
# must return empty
```

Note: `git filter-repo` rewrites history — this is safe for a brand-new public repo (no
collaborators yet), but you must push to the new remote immediately after (no force-push
protection issues on a fresh remote).

---

### 3. Verify no secrets in tracked files

```bash
git ls-files | xargs grep -l -E "(password|token|api_key|secret|smtp|credential)" 2>/dev/null | grep -v ".env.example" | grep -v "DEPLOYMENT.md" | grep -v "RELEASE-CHECKLIST.md"
# Must return empty (or only docs with placeholder examples)

git ls-files | grep "\.env$"
# Must return empty

git ls-files | grep -E "\.(jpg|jpeg|png|mp4|h264)$"
# Must return empty after history scrub
```

---

### 4. Create the public GitHub repo

```bash
gh repo create Ai-Pi-Cam --public --source=. --push
```

Or if you prefer to create first then push:
```bash
gh repo create Ai-Pi-Cam --public
git remote add origin https://github.com/<username>/Ai-Pi-Cam.git
git push -u origin main
```

Confirm the repo name (`Ai-Pi-Cam`) and your GitHub username before running.

---

### 5. Tag the release

```bash
git tag -s v1.4.0 -m "Ai-Pi-Cam v1.4.0 — five-mode TFLite appliance for Pi Camera Rev 1.3"
git push origin v1.4.0
```

GPG signing (`-s`) uses the locked key `88081AEE10008045` per CLAUDE.md git identity rules.

---

### 6. Create the GitHub release

```bash
gh release create v1.4.0 \
  --title "Ai-Pi-Cam v1.4.0" \
  --notes "$(cat <<'NOTES'
## Ai-Pi-Cam v1.4.0

Five-mode TFLite object detection appliance for Raspberry Pi 4 + Camera Rev 1.3 (OV5647).

### What's in v1.4

- **Five detection modes:** OBJECTS (80 COCO classes), PEOPLE (persistent person-N labels),
  HANDS (21-pt BlazePalm skeleton), FACE (persistent face-N identity re-acquisition), ANIMALS
- **Adaptive preprocessing:** auto/gamma/CLAHE/grayscale inference enhancement, switchable live
- **Three HUD themes:** phosphor / amber / mono
- **Camera/model view toggle:** see the raw inference input vs the annotated live stream
- **LAN MJPEG web panel** at port 8080 — no cloud, no auth, no phone-home
- **systemd appliance** — reboot-surviving headless service
- **Event recording** — timestamped JPEG snapshots + video clips on detection events

### Hardware

Raspberry Pi 4, Raspberry Pi Camera Rev 1.3 / OV5647, CPU-only (no AI HAT required).
Tested on Raspberry Pi OS Trixie (Debian 13), aarch64, Python 3.13.

### Stack

picamera2 + libcamera, ai-edge-litert (LiteRT / TFLite successor), OpenCV, Flask.
NOTES
)"
```

---

## Summary of Security Gates Resolved in This Phase

| Gate | Status | Notes |
|------|--------|-------|
| B-01 face photo (working tree) | DONE | `git rm` committed in this executor's worktree |
| B-01 face photo (git history) | PENDING | Orchestrator must run filter-repo (step 2 above) |
| B-02 session lock file | DONE | `git rm --cached` + `.gitignore` committed |
| H-01 LAN-only warning | DONE | Added to README.md + docs/DEPLOYMENT.md |
| H-02 Google Fonts CDN | DONE | 3 `<link>` tags removed from control_panel.html |
| LICENSE | DONE | MIT added — confirm choice with user (step 1 above) |
