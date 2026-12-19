"""Record the HybPath evidence-replay demo in a real browser.

Prerequisites:
  * ``python web/server.py --port 8765`` is already running.
  * Playwright (Python), Edge, and its ffmpeg component are installed.
  * The narration WAV files and segments.json were generated beforehand.

The clip shows the real web frontend and backend serving persisted held-out
pipeline traces.  It is an offline, deterministic replay, not live GPU inference.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


CURSOR_CSS = r"""
#demo-cursor{position:fixed;left:0;top:0;width:18px;height:18px;margin:-9px 0 0 -9px;border-radius:50%;opacity:0;
  background:rgba(15,118,110,.86);border:3px solid rgba(255,255,255,.96);z-index:200000;
  box-shadow:0 3px 12px rgba(0,0,0,.35);pointer-events:none;transition:width .1s,height .1s,margin .1s,background .1s,opacity .25s;}
.demo-ripple{position:fixed;width:18px;height:18px;margin:-9px 0 0 -9px;border-radius:50%;border:2px solid #0f766e;
  z-index:199999;pointer-events:none;animation:demoRipple .48s ease-out forwards;}
@keyframes demoRipple{to{width:62px;height:62px;margin:-31px 0 0 -31px;opacity:0;}}
"""

INTRO_HTML = """
<style>
#demo-intro{position:fixed;inset:0;z-index:100000;display:flex;flex-direction:column;align-items:center;justify-content:center;
  background:radial-gradient(900px 500px at 50% 43%,#fbf9ef 0%,#f2f5e8 52%,#e5efe6 100%);color:#0e3f3a;text-align:center;
  transition:opacity .55s ease, filter .55s ease;}
.di-kicker{font:600 2.25vh "Microsoft YaHei",sans-serif;letter-spacing:.25em;color:#537b72;margin-bottom:2.2vh}
.di-title{font:700 17vh "Georgia","Times New Roman",serif;letter-spacing:-.045em;line-height:1;color:#0c5148}
.di-title span{font-size:8.5vh;font-weight:600;color:#0f766e;margin-left:1.2vh;letter-spacing:-.03em}
.di-sub{font:600 4.3vh "Microsoft YaHei",sans-serif;line-height:1.57;margin-top:3.2vh;color:#1c4b44}
.di-line{height:1px;width:72vh;margin:3.5vh 0 2.6vh;background:linear-gradient(90deg,transparent,#0f766e,transparent)}
.di-meta{font:500 2.35vh "Microsoft YaHei",sans-serif;color:#3c655e;letter-spacing:.05em}
.di-foot{position:absolute;bottom:5.4vh;font:500 2.0vh "Microsoft YaHei",sans-serif;color:#617f78;letter-spacing:.08em}
.di-badge{display:inline-block;margin-top:2.4vh;padding:.8vh 1.8vh;border:1px solid #9bbeb3;border-radius:999px;
  font:600 2.05vh "Microsoft YaHei",sans-serif;color:#23645a;background:rgba(255,255,255,.42)}
</style>
<div id="demo-intro">
  <div class="di-kicker">《人工智能》期末课程论文 · 项目运行 DEMO</div>
  <div class="di-title">HybPath<span>·KGQA</span></div>
  <div class="di-sub">语义引导的启发式—进化混合搜索<br>面向知识图谱多跳问答的可验证推理</div>
  <div class="di-line"></div>
  <div class="di-meta">Qwen 提议　/　BGE 语义先验　/　MCTS × GA　/　KG 执行验证　/　选择性回答</div>
  <div class="di-badge">离线证据回放 · 真实留出集完整推理轨迹</div>
  <div class="di-foot">华南农业大学 · 张嘉鹏 · 202425310225</div>
</div>
"""


OUTRO_HTML = """
<style>
#demo-outro{position:fixed;inset:0;z-index:99998;display:flex;flex-direction:column;align-items:center;justify-content:center;
  background:radial-gradient(850px 500px at 50% 42%,#125b52 0%,#0a3733 56%,#062522 100%);color:#f8f5e9;text-align:center;
  animation:outroIn .5s ease both;}
@keyframes outroIn{from{opacity:0;transform:scale(1.012)}to{opacity:1;transform:scale(1)}}
.do-kicker{font:600 2.25vh "Microsoft YaHei",sans-serif;letter-spacing:.3em;color:#9fd5c8;margin-bottom:3vh}
.do-title{font:700 8.8vh "Microsoft YaHei",sans-serif;line-height:1.25;letter-spacing:-.03em}
.do-title b{color:#f2bf6c;font-weight:700}
.do-sub{font:500 2.7vh "Microsoft YaHei",sans-serif;color:#b9ddd5;margin-top:2.7vh;letter-spacing:.08em}
.do-rule{height:1px;width:92vh;background:linear-gradient(90deg,transparent,#89c5b4,transparent);margin:4.2vh 0 3.3vh}
.do-stats{display:flex;gap:5.8vh}.do-stat{font:500 2.5vh "Microsoft YaHei",sans-serif;color:#cfe9e2}
.do-stat strong{display:block;font:700 5.4vh "Georgia",serif;color:#fff;letter-spacing:-.02em;margin-bottom:.4vh}
.do-foot{position:absolute;bottom:10vh;font:500 2.05vh "Microsoft YaHei",sans-serif;color:#94c7ba;letter-spacing:.08em}
</style>
<div id="demo-outro">
  <div class="do-kicker">HYPATH-KGQA · 课程项目 DEMO</div>
  <div class="do-title">让多跳推理<br><b>可搜索、可验证、可校准。</b></div>
  <div class="do-sub">模型提议 · 搜索发现 · 图谱验证 · 校准决定是否回答</div>
  <div class="do-rule"></div>
  <div class="do-stats">
    <div class="do-stat"><strong>133,582</strong>KG 三元组</div>
    <div class="do-stat"><strong>6,174</strong>候选路径</div>
    <div class="do-stat"><strong>69.4%</strong>留出集 EM</div>
    <div class="do-stat"><strong>5.4%</strong>校准后 ECE</div>
  </div>
  <div class="do-foot">华南农业大学 · 《人工智能》期末课程论文 · 张嘉鹏 · 202425310225</div>
</div>
"""


def wait_until(target: float) -> None:
    while (remaining := target - time.monotonic()) > 0:
        time.sleep(min(remaining, 0.05))


def probe_duration(ffmpeg: str, path: Path) -> float:
    import re
    result = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    match = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", result.stderr)
    if not match:
        raise RuntimeError("Could not measure duration: " + result.stderr[-600:])
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--edge", default=r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    ap.add_argument("--narration", type=Path, default=ROOT / "artifacts/video/narration")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/video")
    ap.add_argument("--gap", type=float, default=0.52)
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright
    import imageio_ffmpeg

    narr = args.narration.resolve()
    outdir = args.output_dir.resolve()
    raw_dir = outdir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    segments = json.loads((narr / "segments.json").read_text(encoding="utf-8"))
    lengths = []
    for seg in segments:
        with wave.open(str(narr / f"{seg['id']}.wav"), "rb") as w:
            lengths.append(w.getnframes() / w.getframerate())

    voice_start = 0.70
    starts = [voice_start]
    for length in lengths[:-1]:
        starts.append(starts[-1] + length + args.gap)
    end_at = starts[-1] + lengths[-1] + 1.55
    print("Narration starts:", [round(s, 2) for s in starts], "planned end", round(end_at, 2), flush=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path=args.edge, args=["--force-device-scale-factor=1"])
        context = browser.new_context(
            viewport={"width": 1440, "height": 900}, device_scale_factor=1,
            record_video_dir=str(raw_dir), record_video_size={"width": 1440, "height": 900},
        )
        page = context.new_page()
        record_t0 = time.monotonic()
        page.add_init_script(
            "(() => { const install=()=>{ if(document.getElementById('demo-cursor')) return;"
            + "const st=document.createElement('style'); st.textContent=" + json.dumps(CURSOR_CSS) + "; document.head.appendChild(st);"
            + "const cur=document.createElement('div'); cur.id='demo-cursor'; cur.style.transform='translate(720px,450px)'; document.body.appendChild(cur);"
            + "document.addEventListener('mousemove',e=>{cur.style.transform=`translate(${e.clientX}px,${e.clientY}px)`;});"
            + "document.addEventListener('mousedown',e=>{cur.style.background='rgba(242,191,108,.95)'; const r=document.createElement('div'); r.className='demo-ripple'; r.style.left=e.clientX+'px'; r.style.top=e.clientY+'px'; document.body.appendChild(r); setTimeout(()=>r.remove(),550);});"
            + "document.addEventListener('mouseup',()=>{cur.style.background='rgba(15,118,110,.86)';});"
            + "}; if(document.readyState==='loading') document.addEventListener('DOMContentLoaded',install); else install(); })();"
        )
        page.goto(args.url, wait_until="networkidle")
        page.evaluate("html => { document.body.insertAdjacentHTML('beforeend', html); }", INTRO_HTML)
        page.evaluate("""(text) => {
          const bar=document.createElement('div'); bar.id='demo-caption'; bar.style.cssText='position:fixed;left:0;right:0;bottom:0;height:64px;z-index:100001;display:flex;align-items:center;justify-content:center;padding:0 46px;background:linear-gradient(90deg,rgba(5,35,32,.93),rgba(7,57,50,.93),rgba(5,35,32,.93));color:#f7f4e9;font:600 20px "Microsoft YaHei",sans-serif;letter-spacing:.04em;box-shadow:0 -8px 28px rgba(0,0,0,.17);opacity:0;transition:opacity .22s ease;pointer-events:none;text-align:center;line-height:1.35;';
          const t=document.createElement('span'); t.id='demo-caption-text'; t.textContent=text; bar.appendChild(t); document.body.appendChild(bar);
        }""", segments[1]["caption"])
        page.mouse.move(720, 440)

        def caption(idx: int) -> None:
            page.evaluate("""(text) => {const b=document.getElementById('demo-caption'); b.style.opacity='1'; document.getElementById('demo-caption-text').textContent=text;}""", segments[idx]["caption"])

        # Intro: the finished application is already rendered beneath the title card.
        wait_until(record_t0 + 1.25)
        page.screenshot(path=str(outdir / "intro_poster.png"))
        wait_until(record_t0 + starts[0] + lengths[0] + 0.24)
        page.evaluate("() => {const el=document.getElementById('demo-intro'); el.style.opacity='0'; el.style.filter='blur(6px)'; el.style.pointerEvents='none';}")
        wait_until(record_t0 + starts[1])
        page.evaluate("() => {document.getElementById('demo-cursor').style.opacity='1';}")
        caption(1)
        page.mouse.move(1110, 235, steps=28)
        wait_until(record_t0 + starts[1] + 1.5)
        page.mouse.move(710, 570, steps=28)
        wait_until(record_t0 + starts[1] + 4.8)
        page.mouse.move(1180, 680, steps=26)

        # One hop: re-run the same cached question to expose the loading/render states.
        wait_until(record_t0 + starts[2])
        caption(2)
        page.locator("#run-button").click()
        page.wait_for_function("!document.getElementById('run-button').disabled")
        page.mouse.move(1015, 500, steps=22)

        # Two hops: switch via the left navigation and let the backend answer.
        wait_until(record_t0 + starts[3])
        caption(3)
        page.locator('.example[data-qid="2hop-14810"]').click()
        page.wait_for_function("!document.getElementById('run-button').disabled")
        page.mouse.move(735, 506, steps=26)
        wait_until(record_t0 + starts[3] + 2.0)
        page.mouse.move(1010, 720, steps=24)

        # Three hops (success): the hybrid search corrects an incomplete LLM plan.
        wait_until(record_t0 + starts[4])
        caption(4)
        page.locator('.example[data-qid="3hop-12102"]').click()
        page.wait_for_function("!document.getElementById('run-button').disabled")
        page.mouse.move(910, 490, steps=24)
        wait_until(record_t0 + starts[4] + 2.15)
        page.mouse.move(1260, 405, steps=24)

        # Low confidence: the system withholds the candidate answer.
        wait_until(record_t0 + starts[5])
        caption(5)
        page.locator('.example[data-qid="3hop-13779"]').click()
        page.wait_for_function("!document.getElementById('run-button').disabled")
        page.mouse.move(1220, 443, steps=25)
        wait_until(record_t0 + starts[5] + 1.8)
        page.mouse.move(720, 565, steps=24)

        # Outro summary card, still while the real UI trace is visible underneath.
        wait_until(record_t0 + starts[6] - 0.20)
        caption(6)
        page.evaluate("() => {document.getElementById('demo-cursor').style.opacity='0';}")
        page.evaluate("html => { document.body.insertAdjacentHTML('beforeend', html); }", OUTRO_HTML)
        page.mouse.move(1085, 468, steps=26)
        wait_until(record_t0 + end_at)
        page.screenshot(path=str(outdir / "outro_poster.png"))
        video_path = Path(page.video.path())
        context.close()
        browser.close()
        raw_path = outdir / "hyppath_demo_raw.webm"
        shutil.copyfile(video_path, raw_path)

    video_duration = probe_duration(imageio_ffmpeg.get_ffmpeg_exe(), raw_path)
    print("Raw video duration", round(video_duration, 3), flush=True)
    # Put each narration segment on a silent timeline using the measured video origin.
    # The raw clip starts a little before record_t0; measured default is about 0.12 s.
    lead_correction = max(0.0, voice_start)
    audio_len = max(video_duration, end_at + 0.25)
    sr = 22050
    pcm = bytearray(round(audio_len * sr) * 2)
    for seg, start, length in zip(segments, starts, lengths):
        with wave.open(str(narr / f"{seg['id']}.wav"), "rb") as w:
            assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, sr, 2)
            frames = w.readframes(w.getnframes())
        # record_t0 follows page creation by a few milliseconds; voice_start keeps safe margin.
        offset = round((start - lead_correction) * sr) * 2
        pcm[offset:offset + len(frames)] = frames
    full_wav = outdir / "hyppath_narration_timeline.wav"
    with wave.open(str(full_wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm)
    final_mp4 = outdir / "HybPath_DEMO.mp4"
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw_path), "-i", str(full_wav),
           "-c:v", "libx264", "-preset", "slow", "-crf", "19", "-pix_fmt", "yuv420p", "-r", "25",
           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-shortest", str(final_mp4)]
    subprocess.run(cmd, check=True)
    final_duration = probe_duration(ffmpeg, final_mp4)
    manifest = {"url": args.url, "mode": "offline evidence replay of real held-out traces", "fps": 25,
                "width": 1440, "height": 900, "raw_video_duration": video_duration, "final_video_duration": final_duration,
                "voice_starts": starts, "voice_durations": lengths, "captions": [s["caption"] for s in segments],
                "output": str(final_mp4.relative_to(ROOT))}
    (outdir / "demo_video_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
