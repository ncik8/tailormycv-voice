# tailormycv-voice — Voice CV Builder

Local prototype for `build.rezmycv.com`. Asks 7 questions via voice, transcribes answers, extracts a structured CV via M3.

## Run it

```bash
cd ~/tailormycv-voice
./venv/bin/python app.py
# → http://127.0.0.1:9135
```

Open the URL in Chrome/Safari, allow microphone access, talk. The browser's Web Speech API reads the questions aloud (no API key needed for MVP — Henry's MiniMax voice will come later when we have a real TTS secret key).

## Architecture

| Component | Stack | Notes |
|---|---|---|
| Backend | Flask 3.0 on Python 3.11 | runs on `:9135` |
| Frontend | vanilla HTML/JS | MediaRecorder API for mic capture |
| TTS | Web Speech API (browser) | free, no key. Swap for MiniMax speech-01-turbo later |
| STT | faster-whisper (local) | `base` model, ~140MB, runs on M-series |
| LLM | MiniMax M3 (chat completions) | uses Anthropic-compat endpoint with the existing `sk-cp-...` key |
| Persistence | JSON files in `recordings/` | per-session, no DB needed for prototype |

## The 7 questions

1. **Intro** — name, location, current situation
2. **Current job** — title, company, duration
3. **Achievement** — "what are you proud of?" (forces quantified answers)
4. **Career history** — walk back through past roles
5. **Skills** — tools, technologies, soft skills
6. **Education + training** — degrees, certs, bootcamps
7. **Extras** — projects, languages, anything else

All questions + follow-up prompts + extraction prompt live in `prompts/questions.py`. Edit them there, restart the server.

## Endpoints

- `GET /` — landing page, creates session id
- `GET /interview/<sid>` — voice interview UI
- `GET /api/greeting` — first audio (greeting text)
- `GET /api/question/<n>` — question n text + (optional) TTS audio
- `POST /api/answer` — upload answer audio, get transcript
- `POST /api/finish` — extract CV from transcript
- `GET /preview/<sid>` — show extracted CV + CTAs

## File layout

```
~/tailormycv-voice/
├── app.py                    # Flask app
├── prompts/questions.py      # the 7 questions + extraction prompt
├── services/
│   ├── stt.py                # faster-whisper wrapper
│   ├── tts.py                # MiniMax TTS wrapper (optional)
│   └── cv_extract.py         # M3 extraction call
├── templates/
│   ├── index.html            # landing
│   ├── interview.html        # voice UI
│   └── preview.html          # CV preview
├── recordings/               # session JSON + raw audio (gitignored)
├── venv/                     # local Python 3.11 venv
└── .env                      # API keys (gitignored)
```

## TTS pre-warming (optional but recommended)

The TTS audio for each question is sha256-cached in `static/audio/`. First request for each question generates, all later requests serve from disk.

To pre-bake all 8 files (greeting + 7 questions) so the first user also gets instant audio:

```bash
./venv/bin/python scripts/warmup_audio.py
```

Run this when:
- First deploying to a new environment
- Question text in `prompts/questions.py` changes
- Switching to a new voice

## TODO before deploying to build.rezmycv.com

- [ ] Real MiniMax TTS secret key (replace Web Speech API)
- [ ] Save-to-RezMyCV button (POST to rezmycv.com /api/cv/save or similar)
- [ ] PDF download button (use existing xhtml2pdf or new tool)
- [ ] Wait for funnel data on rezmycv.com to confirm the "no CV" segment exists
- [ ] DNS: point `build.rezmycv.com` to wherever this app runs
