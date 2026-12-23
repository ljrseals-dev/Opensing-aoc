"""
Text -> phonemes -> syllables -> notes -> token ids (and back), plus an HTML piano-roll viewer.

Token = (phoneme, pitch, duration), one id each, so phonemes always round-trip exactly.
  id = 3 + (phoneme_idx * 24 + pitch_idx) * 4 + dur_idx        (3 = <pad>,<bos>,<eos>)
Settings come from the exhaustive search: minor pentatonic, 24 pitches from MIDI 48, durations (.25,.5,.75,1).

Pronunciations: pass a CMUdict file (cmudict-0.7b or cmudict.dict) to load_lexicon(path) for real coverage.
Without one, a ~65-word built-in lexicon is used and unknown words fall back to crude spelling rules (flagged).
"""
from __future__ import annotations
import json, random, re, sys
from pathlib import Path

VOWELS = ["IY","IH","EH","AE","AH","AA","AO","UH","UW","ER","AW","AY","EY","OW","OY"]
CONSONANTS = ["P","B","T","D","K","G","CH","JH","F","V","TH","DH","S","Z","SH","ZH","HH","M","N","NG","L","R","W","Y"]
PHONEMES = VOWELS + CONSONANTS + ["SP"]          # SP = pause between words
SCALE, BASE, N_PITCH = (0, 3, 5, 7, 10), 48, 24
DURS = (0.25, 0.5, 0.75, 1.0)
N_SPECIAL = 3
PITCHES = [BASE + 12 * (i // 5) + SCALE[i % 5] for i in range(N_PITCH)]
VOCAB = N_SPECIAL + len(PHONEMES) * N_PITCH * len(DURS)

BUILTIN = """the DH AH0|a AH0|and AE1 N D|i AY1|you Y UW1|me M IY1|my M AY1|we W IY1|it IH1 T|on AA1 N|put P UH1 T
some S AH1 M|white W AY1 T|girl G ER1 L|scratch S K R AE1 CH|straight S T R EY1 T|murder M ER1 D ER0|killing K IH1 L IH0 NG
mustard M AH1 S T ER0 D|love L AH1 V|music M Y UW1 Z IH0 K|sing S IH1 NG|song S AO1 NG|voice V OY1 S|note N OW1 T|beat B IY1 T
hot HH AA1 T|fire F AY1 ER0|night N AY1 T|day D EY1|heart HH AA1 R T|soul S OW1 L|baby B EY1 B IY0|money M AH1 N IY0|hey HH EY1
yeah Y AE1|hello HH AH0 L OW1|world W ER1 L D|let L EH1 T|go G OW1|now N AW1|up AH1 P|down D AW1 N|hands HH AE1 N D Z|say S EY1
all AO1 L|good G UH1 D|feel F IY1 L|dance D AE1 N S|play P L EY1|real R IY1 L|time T AY1 M|one W AH1 N|two T UW1|three TH R IY1
four F AO1 R|is IH1 Z|in IH1 N|of AH1 V|to T UW1|be B IY1|with W IH1 DH|west W EH1 S T|coast K OW1 S T|bounce B AW1 N S""".replace("\n", "|")


def _parse_entry(word: str, phones: list[str]):
    out = []
    for p in phones:
        m = re.fullmatch(r"([A-Za-z]+)([012])?", p)
        if not m or m.group(1).upper() not in PHONEMES:
            return None
        out.append((m.group(1).upper(), int(m.group(2)) if m.group(2) else None))
    return out


class Lexicon:
    def __init__(self):
        self.words: dict[str, list] = {}
        self.rev: dict[tuple, str] = {}

    def add(self, word: str, entry):
        w = word.lower()
        if w in self.words:
            return
        self.words[w] = entry
        self.rev.setdefault(tuple(p for p, _ in entry), w)

    def get(self, w: str):
        return self.words.get(w.lower()) or self.words.get(w.lower().replace("'", ""))


def load_lexicon(cmudict_path: str | Path | None = None) -> Lexicon:
    lx = Lexicon()
    if cmudict_path:
        for line in Path(cmudict_path).read_text(errors="ignore").splitlines():
            if not line.strip() or line.startswith(";;;"):
                continue
            parts = line.split()
            word = re.sub(r"\(\d+\)$", "", parts[0])
            e = _parse_entry(word, parts[1:])
            if e:
                lx.add(word, e)
    for item in BUILTIN.split("|"):
        parts = item.split()
        if parts:
            lx.add(parts[0], _parse_entry(parts[0], parts[1:]))
    return lx


# --- crude fallback letter-to-sound (flagged as approximate) ---------------------------
_DIG = [("tch","CH"),("sch","S K"),("igh","AY"),("sh","SH"),("ch","CH"),("th","TH"),("ph","F"),("ng","NG"),("ck","K"),
        ("qu","K W"),("wh","W"),("kn","N"),("wr","R"),("oo","UW"),("ee","IY"),("ea","IY"),("ai","EY"),("ay","EY"),
        ("oa","OW"),("ou","AW"),("ow","OW"),("oi","OY"),("oy","OY")]
_LET = dict(a="AE",e="EH",i="IH",o="AA",u="AH",b="B",c="K",d="D",f="F",g="G",h="HH",j="JH",k="K",l="L",m="M",n="N",
            p="P",q="K",r="R",s="S",t="T",v="V",w="W",x="K S",y="Y",z="Z")
_LONG = dict(AE="EY", EH="IY", IH="AY", AA="OW", AH="UW")


def guess_pron(word: str):
    w, out, i = re.sub(r"[^a-z]", "", word.lower()), [], 0
    silent_e = len(w) > 2 and w.endswith("e") and w[-2] not in "aeiouy" and any(c in "aeiou" for c in w[:-2])
    if silent_e:
        w = w[:-1]
    while i < len(w):
        for g, ph in _DIG:
            if w.startswith(g, i):
                out += ph.split(); i += len(g); break
        else:
            out += _LET.get(w[i], "").split(); i += 1
    if silent_e:
        for k in range(len(out) - 1, -1, -1):
            if out[k] in _LONG:
                out[k] = _LONG[out[k]]; break
    ent, done = [], False
    for p in out:
        if p in VOWELS and not done:
            ent.append((p, 1)); done = True
        else:
            ent.append((p, 0 if p in VOWELS else None))
    return ent


# --- syllables -------------------------------------------------------------------------
_L2 = {(a, b) for a in "P B K G F".split() for b in ("L", "R")} | {(a, "R") for a in ("T", "D", "TH", "SH")} \
    | {(a, "W") for a in ("T", "D", "K", "G", "TH")} \
    | {(a, "Y") for a in "P B T D K G F V M N L HH Z TH".split()}
_L3: set = set()


def _legal_onset(c: tuple) -> bool:
    return len(c) == 0 or (len(c) == 1 and c[0] != "NG") or (len(c) == 2 and c in _L2) or (len(c) == 3 and c in _L3)


def syllabify(entry):
    """entry: [(phone, stress)] -> [{'onset':[..],'nucleus':ph,'coda':[..],'stress':n}]"""
    idx = [i for i, (p, _) in enumerate(entry) if p in VOWELS]
    if not idx:
        return [{"onset": [p for p, _ in entry], "nucleus": None, "coda": [], "stress": 0}]
    syl = [{"onset": [], "nucleus": entry[i][0], "coda": [], "stress": entry[i][1] or 0} for i in idx]
    syl[0]["onset"] = [p for p, _ in entry[:idx[0]]]
    syl[-1]["coda"] = [p for p, _ in entry[idx[-1] + 1:]]
    for a, b in zip(range(len(idx) - 1), range(1, len(idx))):
        cl = tuple(p for p, _ in entry[idx[a] + 1: idx[b]])
        k = next(k for k in range(len(cl) + 1) if _legal_onset(cl[k:]))
        syl[a]["coda"], syl[b]["onset"] = list(cl[:k]), list(cl[k:])
    return syl


# --- tokens ----------------------------------------------------------------------------
def token_id(ph: str, pitch_idx: int, dur_idx: int) -> int:
    return N_SPECIAL + (PHONEMES.index(ph) * N_PITCH + pitch_idx) * len(DURS) + dur_idx


def token_parts(tid: int):
    k = tid - N_SPECIAL
    if not 0 <= k < len(PHONEMES) * N_PITCH * len(DURS):
        raise ValueError(f"not a note token: {tid}")
    pd, di = divmod(k, len(DURS)); pi, pit = divmod(pd, N_PITCH)
    return PHONEMES[pi], pit, di


def encode(text: str, lex: Lexicon | None = None, seed: int = 7, groove: bool = True):
    """-> (ids, notes). groove=True pads rests before a word so its stressed first vowel lands on beat 2 or 4. notes: dicts with ph, pitch_idx, midi, dur, t (beats), word, approx."""
    lex = lex or load_lexicon()
    rnd, pos, t = random.Random(seed), 9, 0.0
    ids, notes = [1], []                                   # <bos>

    def emit(ph, pit, di, word=None, approx=False):
        nonlocal t
        ids.append(token_id(ph, pit, di))
        notes.append({"ph": ph, "pitch_idx": pit, "midi": PITCHES[pit], "dur": DURS[di], "t": t,
                      "word": word, "approx": approx})
        t += DURS[di]

    for m in re.finditer(r"[A-Za-z']+|[,.;:!?]", text):
        tok = m.group(0)
        if not tok[0].isalpha():
            emit("SP", 0, 3); continue
        entry, approx = lex.get(tok), False
        if entry is None:
            entry, approx = guess_pron(tok), True
        if notes and notes[-1]["ph"] != "SP":
            emit("SP", 0, 1)
        ss = syllabify(entry)
        if groove and ss[0]["nucleus"] and ss[0]["stress"] == 1:
            gap = (1 - (t + 0.25 * len(ss[0]["onset"]))) % 2      # beats until the next backbeat
            while gap > 1e-9:
                d = max(x for x in DURS if x <= gap + 1e-9); emit("SP", 0, DURS.index(d)); gap -= d
        first = True
        for s in ss:
            st = s["stress"]
            step = rnd.choice([1, 2, 3]) if st == 1 else rnd.choice([0, 1]) if st == 2 else rnd.choice([-2, -1, 0, 1])
            pos = min(18, max(4, pos + (step if pos < 15 else -abs(step))))
            seq = [(p, 0) for p in s["onset"]] + ([(s["nucleus"], {1: 3, 2: 2}.get(st, 1))] if s["nucleus"] else []) \
                + [(p, 0) for p in s["coda"]]
            for ph, di in seq:
                emit(ph, pos, di, tok if first else None, approx); first = False
    ids.append(2)                                          # <eos>
    return ids, notes


def decode_notes(ids):
    out, t = [], 0.0
    for tid in ids:
        if tid < N_SPECIAL:
            if tid == 2:
                break
            continue
        ph, pit, di = token_parts(tid)
        out.append({"ph": ph, "midi": PITCHES[pit], "dur": DURS[di], "t": t}); t += DURS[di]
    return out


def decode_words(ids, lex: Lexicon | None = None) -> str:
    lex = lex or load_lexicon()
    words, cur = [], []
    for n in decode_notes(ids) + [{"ph": "SP"}]:
        if n["ph"] != "SP":
            cur.append(n["ph"])
        elif cur:
            words.append(lex.rev.get(tuple(cur)) or "<" + " ".join(cur) + ">"); cur = []
    return " ".join(words)


# --- HTML viewer -----------------------------------------------------------------------
def build_html(text: str, notes: list, bpm: int = 100) -> str:
    return HTML.replace("__DATA__", json.dumps({"text": text, "bpm": bpm, "notes": notes}))


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Phoneme piano roll</title>
<meta name="claude:search" content="A piano-roll viewer that shows speech as notes. Each phoneme of a lyric is a labeled note block on a pitch grid, with the words underneath. Press play to hear the notes over an optional swung drum beat, or speak to hear the words read aloud. Similar to a MIDI piano roll or a lyric visualizer.">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>
:root{box-sizing:border-box;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px);--bg:#f6f5f1;--fg:#1c1b19;--card:#fff;--mut:#6b6860;--v:#1d6b57;--c:#b86a1d;--hl:#e0a030;--bd:#dedbd2}
html{scroll-padding-top:env(safe-area-inset-top,0px)}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#161614;--fg:#eceae4;--card:#201f1d;--mut:#9a978e;--v:#5fc4a6;--c:#e8a15a;--bd:#35332f}}
:root[data-theme="dark"]{--bg:#161614;--fg:#eceae4;--card:#201f1d;--mut:#9a978e;--v:#5fc4a6;--c:#e8a15a;--bd:#35332f}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:900px;margin:0 auto;padding:18px 14px 36px}
h1{font-size:20px;margin:0 0 4px}p.s{color:var(--mut);margin:0 0 14px;font-size:13px}
.c{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:12px;margin-bottom:12px}
.r{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
button{background:var(--v);color:#111;border:0;border-radius:7px;padding:9px 14px;font-size:14px;cursor:pointer}
button.g{background:transparent;color:var(--v);border:1px solid var(--v)}
.sc{overflow-x:auto;border:1px solid var(--bd);border-radius:8px;background:var(--bg)}
canvas{display:block}.k{font-size:12px;color:var(--mut)}.k b{display:inline-block;width:10px;height:10px;border-radius:2px;vertical-align:-1px;margin:0 4px 0 10px}
</style></head><body><main>
<h1>Phoneme piano roll</h1>
<p class="s">Every sound is a note: the label is the phoneme, the height is the pitch, the width is the length. Words sit underneath. Stressed words are placed on beats 2 and 4.</p>
<div class="c"><div class="r"><button id="play">Play notes</button><button class="g" id="say">Say it</button><button class="g" id="stop">Stop</button>
<label class="k">swing <input type="range" id="sw" min="0" max="33" value="16"></label><label class="k"><input type="checkbox" id="dr" checked> drums</label>
<span class="k"><b style="background:var(--v)"></b>vowel<b style="background:var(--c)"></b>consonant</span></div></div>
<div class="sc" id="sc"><canvas id="cv"></canvas></div>
<p class="s" id="info" style="margin-top:10px"></p>
<script>
const D=__DATA__,N=D.notes,PX=84,H=300,PADL=8,LBL=34;
const cv=document.getElementById('cv'),sc=document.getElementById('sc'),isV=p=>"IY IH EH AE AH AA AO UH UW ER AW AY EY OW OY".split(' ').includes(p);
const real=N.filter(n=>n.ph!=='SP'),lo=Math.min(...real.map(n=>n.midi))-2,hi=Math.max(...real.map(n=>n.midi))+2;
const end=N.length?N[N.length-1].t+N[N.length-1].dur:1,W=Math.max(Math.ceil(end*PX)+PADL*2,320);
let cur=-1;
function col(v){return getComputedStyle(document.documentElement).getPropertyValue(v).trim()}
function draw(){const r=window.devicePixelRatio||1;cv.width=W*r;cv.height=H*r;cv.style.width=W+'px';cv.style.height=H+'px';
 const g=cv.getContext('2d');g.setTransform(r,0,0,r,0,0);g.clearRect(0,0,W,H);
 const rows=hi-lo+1,rh=(H-LBL)/rows,y=m=>(hi-m)*rh;
 g.strokeStyle=col('--bd');g.lineWidth=1;for(let b=0;b<=end;b++){g.beginPath();g.moveTo(PADL+b*PX,0);g.lineTo(PADL+b*PX,H-LBL);g.stroke()}
 g.textAlign='center';g.textBaseline='middle';g.font='600 11px system-ui,sans-serif';
 N.forEach((n,i)=>{if(n.ph==='SP')return;const x=PADL+n.t*PX,w=n.dur*PX-2,h=Math.max(rh-1,8),yy=y(n.midi);
  g.fillStyle=i===cur?col('--hl'):(isV(n.ph)?col('--v'):col('--c'));g.fillRect(x,yy,w,h);
  g.fillStyle='#111';g.fillText(n.ph.toLowerCase(),x+w/2,yy+h/2+.5);
  if(n.word){g.fillStyle=col('--fg');g.textAlign='left';g.font='13px system-ui,sans-serif';g.fillText(n.word+(n.approx?'*':''),x,H-LBL/2);g.textAlign='center';g.font='600 11px system-ui,sans-serif'}});}
draw();matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);
const words=[...new Set(N.filter(n=>n.word).map(n=>n.word))].length;
document.getElementById('info').textContent=N.length+' tokens · '+words+' words · '+D.bpm+' BPM'+(N.some(n=>n.approx)?' · * = guessed pronunciation (spelling rules, not a dictionary)':'');
let ctx=null,timers=[];
function stopAll(){timers.forEach(clearTimeout);timers=[];if(ctx){ctx.close();ctx=null}try{speechSynthesis.cancel()}catch(e){}cur=-1;draw()}
document.getElementById('stop').onclick=stopAll;
document.getElementById('play').onclick=async()=>{stopAll();ctx=new(window.AudioContext||window.webkitAudioContext)();await ctx.resume();
 const spb=60/D.bpm,t0=ctx.currentTime+.1,sw=(+document.getElementById('sw').value)/100,drums=document.getElementById('dr').checked;
 const off=t=>Math.round(t*4)%2===1?sw*.5:0;
 const nbuf=(()=>{const b=ctx.createBuffer(1,Math.floor(ctx.sampleRate*.3),ctx.sampleRate),a=b.getChannelData(0);for(let i=0;i<a.length;i++)a[i]=Math.random()*2-1;return b})();
 const kick=s=>{const o=ctx.createOscillator(),g=ctx.createGain();o.frequency.setValueAtTime(130,s);o.frequency.exponentialRampToValueAtTime(42,s+.14);g.gain.setValueAtTime(.7,s);g.gain.exponentialRampToValueAtTime(.001,s+.22);o.connect(g).connect(ctx.destination);o.start(s);o.stop(s+.25)};
 const noise=(s,len,f,type,gain)=>{const src=ctx.createBufferSource(),fl=ctx.createBiquadFilter(),g=ctx.createGain();src.buffer=nbuf;fl.type=type;fl.frequency.value=f;g.gain.setValueAtTime(gain,s);g.gain.exponentialRampToValueAtTime(.001,s+len);src.connect(fl).connect(g).connect(ctx.destination);src.start(s);src.stop(s+len+.02)};
 if(drums){const bars=Math.ceil(end/4);for(let bar=0;bar<bars;bar++){const B=bar*4;
  [0,2.5].forEach(x=>kick(t0+(B+x)*spb));
  [1,3].forEach(x=>{noise(t0+(B+x)*spb,.13,1800,'bandpass',.5);noise(t0+(B+x)*spb,.05,300,'highpass',.2)});
  for(let h=0;h<8;h++){const x=h*.5;noise(t0+(B+x+(h%2?sw*.5:0))*spb,.04,7000,'highpass',h%2?.08:.14)}}}
 N.forEach((n,i)=>{if(n.ph==='SP')return;const s=t0+(n.t+off(n.t))*spb,d=n.dur*spb*.92,o=ctx.createOscillator(),g=ctx.createGain(),v=isV(n.ph);
  o.type=v?'triangle':'square';o.frequency.value=440*Math.pow(2,(n.midi-69)/12);const a=v?.22:.05;
  g.gain.setValueAtTime(0,s);g.gain.linearRampToValueAtTime(a,s+.01);g.gain.exponentialRampToValueAtTime(.001,s+d);
  o.connect(g).connect(ctx.destination);o.start(s);o.stop(s+d+.05);
  timers.push(setTimeout(()=>{cur=i;draw();sc.scrollLeft=Math.max(0,PADL+n.t*PX-sc.clientWidth/3)},(s-ctx.currentTime)*1000))});
 timers.push(setTimeout(()=>{cur=-1;draw()},(end*spb+.3)*1000))};
document.getElementById('say').onclick=()=>{stopAll();if(!('speechSynthesis' in window)){document.getElementById('info').textContent='This browser has no speech voice.';return}
 const u=new SpeechSynthesisUtterance(D.text);u.rate=.9;speechSynthesis.speak(u)};
</script></main></body></html>"""


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("text"); ap.add_argument("--cmudict"); ap.add_argument("--html"); ap.add_argument("--bpm", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--no-groove", action="store_true")
    a = ap.parse_args(argv)
    lx = load_lexicon(a.cmudict)
    ids, notes = encode(a.text, lx, a.seed, groove=not a.no_groove)
    print("tokens:", ids)
    print("decoded:", decode_words(ids, lx))
    if a.html:
        Path(a.html).write_text(build_html(a.text, notes, a.bpm)); print("wrote", a.html)


if __name__ == "__main__":
    main()
