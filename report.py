"""Builds the picks page (output/report.html). It is laid out for a phone and also works on a computer.

The page is one file: the picks are stored inside it as data, and the script at the bottom draws them.
Game times are shown in the time zone of whatever phone or computer opens the page.
"""
import json

import pandas as pd

NFL_NAMES = dict(ARI="Cardinals", ATL="Falcons", BAL="Ravens", BUF="Bills", CAR="Panthers", CHI="Bears", CIN="Bengals",
                 CLE="Browns", DAL="Cowboys", DEN="Broncos", DET="Lions", GB="Packers", HOU="Texans", IND="Colts",
                 JAX="Jaguars", KC="Chiefs", LA="Rams", LAC="Chargers", LV="Raiders", MIA="Dolphins", MIN="Vikings",
                 NE="Patriots", NO="Saints", NYG="Giants", NYJ="Jets", PHI="Eagles", PIT="Steelers", SEA="Seahawks",
                 SF="49ers", TB="Buccaneers", TEN="Titans", WAS="Commanders")
NBA_NAMES = dict(ATL="Hawks", BKN="Nets", BOS="Celtics", CHA="Hornets", CHI="Bulls", CLE="Cavaliers", DAL="Mavericks",
                 DEN="Nuggets", DET="Pistons", GS="Warriors", HOU="Rockets", IND="Pacers", LAC="Clippers", LAL="Lakers",
                 MEM="Grizzlies", MIA="Heat", MIL="Bucks", MIN="Timberwolves", NO="Pelicans", NY="Knicks", OKC="Thunder",
                 ORL="Magic", PHI="76ers", PHX="Suns", POR="Trail Blazers", SA="Spurs", SAC="Kings", TOR="Raptors",
                 UTAH="Jazz", WSH="Wizards")
NAMES = {"NFL": NFL_NAMES, "NBA": NBA_NAMES}


def _name(league, team):
    return NAMES.get(league, {}).get(team, team)


def _text(v):
    return "" if pd.isna(v) else str(v)


def render(picks, hist, warnings, now):
    games = [{"lg": r.league, "t": r.start.isoformat(), "a": _name(r.league, r.away_team), "h": _name(r.league, r.home_team),
              "p": round(float(r.p_home), 3), "m": None if pd.isna(r.market) else round(float(r.market), 3),
              "why": r.why, "aq": _text(r.away_key), "hq": _text(r.home_key), "ao": r.away_out, "ho": r.home_out,
              "note": r.note, "n": bool(r.neutral)} for r in picks.itertuples()]
    done = hist[hist.correct.isin(["yes", "no"])]
    results = [{"lg": r.league, "t": pd.Timestamp(r.start).isoformat(), "pick": _name(r.league, r.pick),
                "c": round(float(r.chance), 3), "ok": r.correct == "yes",
                "s": f"{_name(r.league, r.away_team)} {r.away_score:.0f}, {_name(r.league, r.home_team)} {r.home_score:.0f}"}
               for r in done.itertuples()][::-1]
    data = {"at": now.isoformat(), "games": games, "results": results, "warn": list(dict.fromkeys(warnings))}
    # "<" is written as a code so that no text in the data can ever act as part of the page
    return PAGE.replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Game day picks</title>
<meta name="description" content="Predicted winners for upcoming NFL and NBA games, with each team's chance of winning, injuries, reasons and a running record. Filter by league and tap a game for details. Orange scoreboard look, made for a phone. Also: sports predictions, game picks.">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="apple-mobile-web-app-title" content="Picks"><meta name="theme-color" content="#f26a1b">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;800&family=Barlow:wght@400;600&display=swap">
<style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#17100b);--ink:light-dark(#1a120c,#fbeee4);--dim:light-dark(#6b5a4e,#bda797);
--line:light-dark(#e6dcd4,#3a2b21);--hot:#f26a1b;--lose:light-dark(#e6dcd4,#493629);--warn:light-dark(#8f3a00,#ffb07a)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.45 Barlow,system-ui,sans-serif;overflow-x:clip}
header,main{padding-inline:max(16px,calc(50vw - 360px))}
header{background:var(--hot);color:#1a120c;padding-block:20px 24px}
h1,h2,h3,.big,.t b,button{font-family:"Barlow Condensed","Arial Narrow",sans-serif}
h1{font-size:34px;line-height:1.05;margin:0;font-weight:800}header p{margin:4px 0 0}
.big{font-size:clamp(52px,17vw,92px);font-weight:800;line-height:.95;margin:18px 0 6px;display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}
.bar{height:10px;display:flex;gap:3px}.bar i{background:var(--lose)}.bar i.w{background:var(--hot)}
header .bar{height:16px}header .bar i{background:#c94f08}header .bar i.w{background:#1a120c}
nav{display:flex;gap:8px;padding:16px 0 4px}button{font-size:19px;font-weight:600;min-height:44px;padding:0 20px;border:2px solid var(--ink);background:none;color:var(--ink);border-radius:4px;cursor:pointer}
button[aria-pressed=true]{background:var(--ink);color:var(--bg)}:focus-visible{outline:3px solid var(--hot);outline-offset:2px}
h2{font-size:28px;font-weight:800;margin:28px 0 4px}h3{font-size:22px;font-weight:800;margin:24px 0 2px}
details{border-bottom:1px solid var(--line)}summary{list-style:none;cursor:pointer;padding:12px 0 14px}summary::-webkit-details-marker{display:none}
.k{display:flex;justify-content:space-between;color:var(--dim);font-size:14px}.t{display:flex;justify-content:space-between;color:var(--dim)}
.t b{font-size:25px;line-height:1.2;font-weight:600;font-variant-numeric:tabular-nums}.t.w{color:var(--ink)}.t.w b{font-weight:800}
summary .bar{margin-top:7px}.d{padding:0 0 14px;font-size:15px}.d p{margin:3px 0}.warn{color:var(--warn);font-size:15px}
.r{display:flex;justify-content:space-between;gap:12px;border-bottom:1px solid var(--line);padding:9px 0}.r b.no{color:var(--dim)}
footer a{color:inherit}footer{color:var(--dim);font-size:14px;padding:28px 0 48px}
</style></head><body>
<header><h1>Game day picks</h1><p id="at"></p><div id="hero"></div></header>
<main><nav aria-label="League" id="nav"></nav><p style="color:var(--dim);margin:8px 0 0">Tap a game for the reasons, injuries and odds.</p><div id="warn"></div><div id="list"></div>
<h2>Track record</h2><div id="rec"></div>
<footer>The percentage is the model's chance that a team wins. A 60% pick should lose about 4 times in 10. Betting odds are shown for comparison and are not used in the picks. For information only, not betting advice.<br><br>NBA injuries: the picks assume that whoever missed a team's last game is still out.<br><br>Data: <a href="https://github.com/nflverse/nflverse-data">nflverse</a> and <a href="https://github.com/sportsdataverse/sportsdataverse-data">SportsDataverse</a>, used under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> and turned into predictions here. Not affiliated with the NFL or NBA.</footer></main>
<script>{
const D=__DATA__,$=i=>document.getElementById(i),pc=x=>Math.round(x*100);
const E=s=>String(s).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
const day=t=>new Date(t).toLocaleDateString('en-US',{weekday:'long',month:'long',day:'numeric'});
const hr=t=>new Date(t).toLocaleTimeString('en-US',{hour:'numeric',minute:'2-digit',timeZoneName:'short'});
const bar=p=>`<div class="bar"><i class="${p<.5?'w':''}" style="width:${100-pc(p)}%"></i><i class="${p>=.5?'w':''}" style="width:${pc(p)}%"></i></div>`;
let lg='All';try{lg=localStorage.getItem('lg')||'All'}catch{}
const all=['All',...new Set(D.games.map(g=>g.lg))];if(!all.includes(lg))lg='All';
function row(g){const h=g.p>=.5,home=pc(g.p),away=100-home,q=[];
 q.push(`<p>Why ${E(h?g.h:g.a)}: ${E(g.why)}</p>`);
 if(g.aq)q.push(`<p>Quarterbacks: ${E(g.aq)} (${E(g.a)}), ${E(g.hq)} (${E(g.h)})</p>`);
 if(g.ao)q.push(`<p>${E(g.a)} without: ${E(g.ao)}</p>`);if(g.ho)q.push(`<p>${E(g.h)} without: ${E(g.ho)}</p>`);
 if(g.m!=null)q.push(`<p>Betting odds: ${E(g.m>=.5?g.h:g.a)} ${pc(Math.max(g.m,1-g.m))}%${(g.m>=.5)!==h?'. They favor the other team.':''}</p>`);
 if(g.note)q.push(`<p class="warn">${E(g.note[0].toUpperCase()+g.note.slice(1))}</p>`);
 return `<details><summary><div class="k"><span>${new Date(g.t)<new Date()?'Started, ':''}${hr(g.t)}</span><span>${g.lg}${g.n?', neutral site':''}</span></div>
 <div class="t ${h?'':'w'}"><b>${E(g.a)}</b><b>${away}%</b></div><div class="t ${h?'w':''}"><b>${g.n?'':'at '}${E(g.h)}</b><b>${home}%</b></div>${bar(g.p)}</summary><div class="d">${q.join('')}</div></details>`}
function draw(){
 $('nav').innerHTML=all.map(x=>`<button id="b-${x}" aria-pressed="${x===lg}">${x}</button>`).join('');
 for(const x of all)$('b-'+x).onclick=()=>{lg=x;try{localStorage.setItem('lg',x)}catch{}draw();$('b-'+x).focus()};
 const G=D.games.filter(g=>lg==='All'||g.lg===lg);let last='',out='';
 for(const g of G){const d=day(g.t);if(d!==last)out+=`<h3>${d}</h3>`;last=d;out+=row(g)}
 $('list').innerHTML=out||'<p>No games in the next few days.</p>';
 const n=G.find(g=>new Date(g.t)>new Date()),h=n&&n.p>=.5;
 $('hero').innerHTML=n?`<div class="big"><span>${E(h?n.h:n.a)}</span><span>${pc(Math.max(n.p,1-n.p))}%</span></div>${bar(n.p)}<p>Next up: ${E(n.a)} ${n.n?'vs':'at'} ${E(n.h)}, ${new Date(n.t).toLocaleDateString('en-US',{weekday:'short'})} ${hr(n.t)}</p>`:'';
 $('warn').innerHTML=D.warn.map(w=>`<p class="warn">${E(w)}</p>`).join('');
 const R=D.results.filter(r=>lg==='All'||r.lg===lg),ok=R.filter(r=>r.ok).length;
 $('rec').innerHTML=R.length?`<p>${ok} of ${R.length} picks right (${pc(ok/R.length)}%).</p>`+R.slice(0,30).map(r=>`<div class="r"><span>${E(r.s)}<br><small>Picked ${E(r.pick)}, ${pc(r.c)}%</small></span><b class="${r.ok?'':'no'}">${r.ok?'Right':'Wrong'}</b></div>`).join(''):'<p>No picks have been graded yet. Results show up here after the first games finish.</p>'}
$('at').textContent='Updated '+day(D.at)+', '+hr(D.at);draw();
}</script></body></html>
"""
